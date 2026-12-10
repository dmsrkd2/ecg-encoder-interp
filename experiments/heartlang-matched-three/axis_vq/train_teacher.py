"""Single-GPU production trainer for the three MIMIC/A0 teacher controls."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from axis_vq.model import axis_vqhbr
from axis_vq.production_data import A0ManifestDataset
from axis_vq.targets import AXIS_NAMES, measure_axes
from modeling_vqhbr import vqhbr
from utils.norm_ema_quantizer import NormEMAVectorQuantizer, ema_inplace, norm_ema_inplace
from utils.optim_factory import get_parameter_groups

ROOT = Path(__file__).resolve().parents[1]
PEAK_LR = 5e-5
MIN_LR = 1e-5


class AccumulatingBook(NormEMAVectorQuantizer):
    """Original index, commitment and EMA equations, one update per effective batch."""
    def forward(self, z):
        normalized = F.normalize(z, dim=-1)
        flat = normalized.flatten(0, -2)
        self.embedding.init_embed_(flat)
        weight = self.embedding.weight
        with torch.no_grad():
            distances = (flat.square().sum(1, keepdim=True) + weight.square().sum(1)
                         - 2 * torch.einsum('nd,kd->nk', flat, weight))
            ids = distances.argmin(1)
            if self.pending_counts is None:
                self.pending_counts = torch.zeros_like(self.cluster_size)
                self.pending_vectors = torch.zeros_like(weight)
            self.pending_counts.add_(torch.bincount(ids, minlength=self.num_tokens))
            self.pending_vectors.index_add_(0, ids, flat.detach().float())
        vectors = self.embedding(ids).reshape_as(normalized)
        commitment = self.beta * F.mse_loss(vectors.detach(), normalized)
        return normalized + (vectors - normalized).detach(), commitment, ids

    @torch.no_grad()
    def finish_batch(self):
        counts = self.pending_counts
        ema_inplace(self.cluster_size, counts, self.decay)
        means = F.normalize(self.pending_vectors / counts.clamp_min(1)[:, None], dim=-1)
        means = torch.where((counts == 0)[:, None], self.embedding.weight, means)
        norm_ema_inplace(self.embedding.weight, means, self.decay)
        self.pending_counts = self.pending_vectors = None

    @classmethod
    def from_original(cls, source):
        result = cls(source.num_tokens, source.codebook_dim, source.beta,
                     decay=source.decay, kmeans_init=True)
        result.load_state_dict(source.state_dict())
        result.pending_counts = result.pending_vectors = None
        return result


def teacher_for(arm):
    if arm == 'original':
        model = vqhbr(n_code=8192, code_dim=128, quantize_kmeans_init=True)
        model.quantize = AccumulatingBook.from_original(model.quantize)
        return model, [model.quantize]
    model = axis_vqhbr(axis_loss_weight=float(arm == 'axis'), quantize_kmeans_init=True)
    for i, book in enumerate(model.quantize.books):
        model.quantize.books[i] = AccumulatingBook.from_original(book)
    return model, list(model.quantize.books)


def json_file(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')
    os.replace(tmp, path)


def save_torch(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def learning_rate(step, per_epoch, epochs, warmup):
    warm_steps = warmup * per_epoch
    if step < warm_steps:
        return PEAK_LR * step / max(1, warm_steps - 1)
    fraction = (step - warm_steps) / max(1, epochs * per_epoch - warm_steps)
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * fraction))


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_update(model, books, optimizer, scaler, arm, packs, device):
    optimizer.zero_grad(set_to_none=True)
    packs = [tuple(t.to(device, non_blocking=True) for t in batch) for batch in packs]
    axis_data = []
    if arm == 'axis':
        axis_data = [measure_axes(x, channels) for x, channels, _ in packs]
        counts = torch.stack([valid.sum((0, 1)) for _, valid in axis_data]).sum(0)
    logs = torch.zeros(3, device=device)
    aux_sum = torch.zeros(len(AXIS_NAMES), device=device)
    for i, (x, channels, times) in enumerate(packs):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            coded, _, commitment = model.encode(x, channels, times)
            reconstructed = model.decode(coded, channels, times)
            reconstruction = model.calculate_rec_loss(reconstructed.float(), x)
            loss = (reconstruction + commitment) / len(packs)
            if arm == 'axis':
                truth, valid = axis_data[i]
                errors = ((model.predict_axes(coded) - truth) / model.axis_scales).square()
                sums = torch.where(valid, errors, 0.0).sum((0, 1))
                auxiliary = (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
                loss = loss + auxiliary
                aux_sum += sums.detach()
        scaler.scale(loss).backward()
        logs[0] += reconstruction.detach() / len(packs)
        logs[1] += commitment.detach() / len(packs)
        logs[2] += loss.detach()
    if not torch.isfinite(logs).all():
        raise FloatingPointError('Non-finite VQ objective: ' + str(logs.tolist()))
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'),
                                         error_if_nonfinite=False) if not scaler.is_enabled() else None
    if grad is not None and not torch.isfinite(grad):
        raise FloatingPointError('Non-finite teacher gradient')
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    for book in books:
        book.finish_batch()
    result = dict(zip(('reconstruction_loss', 'commitment_loss', 'total_loss'), logs.tolist()))
    result['amp_skipped'] = scaler.get_scale() < scale_before
    if axis_data:
        result['axis_loss'] = float(((aux_sum / counts.clamp_min(1)).sum() /
                                     (counts > 0).sum().clamp_min(1)).item())
        result['axis_valid'] = dict(zip(AXIS_NAMES, counts.tolist()))
    return result


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    if args.microbatch <= 0 or args.effective_batch % args.microbatch or args.effective_batch <= 0:
        raise ValueError('effective-batch must be a positive multiple of microbatch')
    if not (0 <= args.warmup_epochs <= args.epochs and args.epochs > 0):
        raise ValueError('warmup-epochs must be between 0 and epochs')
    if min(args.log_interval, args.save_interval) < 1 or args.workers < 0:
        raise ValueError('Invalid logging, save interval or worker count')
    device = torch.device(args.device)
    seed_all(args.seed)
    ds = A0ManifestDataset(args.cache_root, args.manifest, limit=args.limit)
    steps_per_epoch = len(ds) // args.effective_batch
    if steps_per_epoch == 0:
        raise ValueError('Not enough training records for one optimizer batch')
    total = steps_per_epoch * args.epochs
    output = args.output
    model, books = teacher_for(args.arm)
    model.to(device)
    groups = get_parameter_groups(model, weight_decay=1e-4)
    optimizer = torch.optim.AdamW(groups, lr=PEAK_LR, betas=(.9, .99), eps=1e-8)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    git = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(arm=args.arm, manifest_sha256=ds.manifest_sha256,
                    record_ids_sha256=ds.record_ids_sha256, records=len(ds),
                    cache_root=str(args.cache_root.resolve()), seed=args.seed, epochs=args.epochs,
                    warmup_epochs=args.warmup_epochs, effective_batch=args.effective_batch,
                    microbatch=args.microbatch, optimizer='AdamW', weight_decay=1e-4,
                    betas=[.9, .99], peak_lr=PEAK_LR, min_lr=MIN_LR, git=git,
                    steps_per_epoch=steps_per_epoch, domain_weight=int(args.arm == 'axis'),
                    codebook_choices=8192, quantize_kmeans_init=True, limit=args.limit,
                    device_type=device.type)
    config = output/'config.json'
    if config.exists() and json.loads(config.read_text())['identity'] != identity:
        raise RuntimeError('Outstanding training directory does not match requested run identity')
    if not config.exists():
        json_file(config, dict(identity=identity, manifest=str(args.manifest.resolve()),
                               created_utc=utc(), torch=str(torch.__version__),
                               gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None))
    checkpoint = output/'latest.pth'
    final = output/'teacher.pth'
    if final.exists() and (output/'complete.json').exists():
        return
    step = 0
    amp_skips = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume checkpoint has different settings')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        step, amp_skips = state['step'], state['amp_skips']
        torch.set_rng_state(state['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['rng_cuda'], device=device)
        random.setstate(state['rng_py'])
        np.random.set_state(state['rng_np'])
        del state
    stop = min(args.stop_after_updates or total, total)
    print(json.dumps(dict(event='start', step=step, total=total, **identity)), flush=True)
    while step < stop:
        epoch = step // steps_per_epoch
        offset = (step % steps_per_epoch) * args.effective_batch
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed + epoch))
        sampler = order[offset:steps_per_epoch * args.effective_batch].tolist()
        loader = DataLoader(ds, batch_size=args.microbatch, sampler=sampler, num_workers=args.workers,
                            pin_memory=device.type == 'cuda', prefetch_factor=1 if args.workers else None,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        if offset == 0:
            for book in books:
                book.cluster_size.zero_()
        batches = iter(loader)
        model.train()
        until = min((epoch + 1) * steps_per_epoch, stop)
        while step < until:
            started = time.monotonic()
            lr = learning_rate(step, steps_per_epoch, args.epochs, args.warmup_epochs)
            for group in optimizer.param_groups:
                group['lr'] = lr
            packs = [next(batches) for _ in range(args.effective_batch // args.microbatch)]
            metrics = run_update(model, books, optimizer, scaler, args.arm, packs, device)
            step += 1
            amp_skips += int(metrics['amp_skipped'])
            if step in (1, 2, 5) or step % args.log_interval == 0 or step == until or metrics['amp_skipped']:
                record = dict(step=step, epoch=epoch+1, step_in_epoch=(step-1)%steps_per_epoch+1,
                              steps_per_epoch=steps_per_epoch, total=total, lr=lr, utc=utc(),
                              seconds_per_update=time.monotonic()-started, amp_skips=amp_skips, **metrics)
                json_file(output/'progress.json', record)
                with (output/'steps.jsonl').open('a') as log:
                    log.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
            if step in (1, 2) or step % args.save_interval == 0 or step == until:
                save_torch(checkpoint, dict(identity=identity, step=step, model=model.state_dict(),
                                            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                            amp_skips=amp_skips, rng_py=random.getstate(),
                                            rng_np=np.random.get_state(), rng_cpu=torch.get_rng_state(),
                                            rng_cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
        del batches, loader
    if step == total:
        save_torch(final, {'model': model.state_dict(), 'epoch': args.epochs, 'identity': identity})
        digest = hashlib.sha256()
        with final.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
        json_file(output/'complete.json', dict(completed_utc=utc(), step=step, epoch=args.epochs,
                                               amp_skips=amp_skips, teacher_sha256=digest.hexdigest(),
                                               manifest_sha256=ds.manifest_sha256, git=git))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=['original','product','axis'], required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--cache-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--effective-batch', type=int, default=512)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--warmup-epochs', type=int, default=10)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--limit', type=int)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--save-interval', type=int, default=250)
    p.add_argument('--stop-after-updates', type=int, help='Absolute optimizer-batch cursor; saves before exit.')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'teacher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == '__main__':
    main()
