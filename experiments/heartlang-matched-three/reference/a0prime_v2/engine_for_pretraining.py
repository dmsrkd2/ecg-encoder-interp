# --------------------------------------------------------
# Reading Your Heart: Learning ECG Words and Sentences via Pre-training ECG Language Model
# By Jiarui Jin and Haoyu Wang
# Based on BEiT-v2, timm, DeiT, DINO and LaBraM code bases
# https://github.com/microsoft/unilm/tree/master/beitv2
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit/
# https://github.com/facebookresearch/dino
# https://github.com/935963004/LaBraM
# ---------------------------------------------------------

import numpy as np
from pathlib import Path
import time
from utils.phase2_training import add_leakage, publish_leakage
import math
import sys
from typing import Iterable
import torch
import torch.nn as nn
from contextlib import nullcontext
import utils.utils as utils


def random_masking(x, mask_ratio):
    N, L, D = x.shape
    len_keep = int(L * (1 - mask_ratio))

    noise = torch.rand(N, L, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    mask = torch.ones([N, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return mask.to(torch.bool)


def train_one_epoch(model: torch.nn.Module, vqhbr: torch.nn.Module,
                    data_loader_list: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, lr_scheduler=None, start_steps=None,
                    lr_schedule_values=None, wd_schedule_values=None, args=None):
    model.train()
    accumulation = args.gradient_accumulation_steps
    optimizer.zero_grad()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    loss_fn = nn.CrossEntropyLoss()

    leak_file = Path(args.leakage_output or (Path(args.output_dir or ".")/"leakage.json"))
    leak_batches = 0
    collect = args.leakage_batches if epoch == 1 else 0
    counts = np.zeros((6,3), dtype=np.int64)
    step_loader = 0
    for data_loader in data_loader_list:
        updates = len(data_loader) // accumulation
        if updates == 0:
            continue
        for step, (batch) in enumerate(
                metric_logger.log_every(data_loader, print_freq * args.gradient_accumulation_steps, header)):
            # assign learning rate & weight decay for each step
            if step >= updates * accumulation:
                break
            batch_start = time.perf_counter()
            it = start_steps + step_loader + step // accumulation
            if lr_schedule_values is not None or wd_schedule_values is not None:
                for i, param_group in enumerate(optimizer.param_groups):
                    if lr_schedule_values is not None:
                        param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
                    if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                        param_group["weight_decay"] = wd_schedule_values[it]

            # samples [bs,seq_len,embed_dim]
            samples = batch[0]
            samples = samples.float().to(device, non_blocking=True)
            in_chan_matrix = batch[1].to(device, non_blocking=True)
            in_time_matrix = batch[2].to(device, non_blocking=True)

            # bool_masked_pos [bs,seq_len]
            bool_masked_pos = random_masking(samples, mask_ratio=0.5).to(device, non_blocking=True)
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    input_ids = vqhbr.get_codebook_indices(samples)
                labels = input_ids[bool_masked_pos]

            if leak_batches < collect:
                for i, masked in zip(batch[-1].tolist(), bool_masked_pos.detach().cpu().numpy()):
                    add_leakage(counts,data_loader.dataset.physical_support(i),masked,
                                args.tokenizer_variant,args.input_mask)
                leak_batches += 1
            if args.input_mask == "own":
                samples = samples * batch[3].to(device, dtype=samples.dtype)
            my_context = model.no_sync if args.distributed and (
                    step + 1) % args.gradient_accumulation_steps != 0 else nullcontext
            with my_context():
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):  # enabled=False
                    x_rec = model(samples, mask_bool_matrix=bool_masked_pos, in_chan_matrix=in_chan_matrix,
                                  in_time_matrix=in_time_matrix, return_qrs_tokens=False, return_all_tokens=False)
                    loss = loss_fn(x_rec, labels)

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print(f"Loss is {loss_value}, stopping training at rank {utils.get_rank()}", force=True)
                sys.exit(1)

            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= args.gradient_accumulation_steps
            grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
                                    parameters=model.parameters(), create_graph=is_second_order,
                                    update_grad=(step + 1) % args.gradient_accumulation_steps == 0)
            loss_scale_value = loss_scaler.state_dict().get("scale", 1.0)
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.zero_grad()

            if device.type == "cuda":
                torch.cuda.synchronize()
            metric_logger.update(batch_seconds=time.perf_counter()-batch_start)

            mlm_acc = (x_rec.max(-1)[1] == labels).float().mean().item()
            metric_logger.update(mlm_acc=mlm_acc)

            if log_writer is not None:
                log_writer.update(mlm_acc=mlm_acc, head="loss")

            metric_logger.update(loss=loss_value)
            metric_logger.update(loss_scale=loss_scale_value)
            min_lr = 10.
            max_lr = 0.
            for group in optimizer.param_groups:
                min_lr = min(min_lr, group["lr"])
                max_lr = max(max_lr, group["lr"])

            metric_logger.update(lr=max_lr)
            metric_logger.update(min_lr=min_lr)
            weight_decay_value = None
            for group in optimizer.param_groups:
                if group["weight_decay"] > 0:
                    weight_decay_value = group["weight_decay"]
            metric_logger.update(weight_decay=weight_decay_value)
            metric_logger.update(grad_norm=grad_norm)

            if log_writer is not None:
                log_writer.update(loss=loss_value, head="loss")
                log_writer.update(loss_scale=loss_scale_value, head="opt")
                log_writer.update(lr=max_lr, head="opt")
                log_writer.update(min_lr=min_lr, head="opt")
                log_writer.update(weight_decay=weight_decay_value, head="opt")
                log_writer.update(grad_norm=grad_norm, head="opt")

                log_writer.set_step()

            if lr_scheduler is not None and (step + 1) % accumulation == 0:
                lr_scheduler.step_update(it)
        step_loader += updates
    if collect:
        publish_leakage(counts, device, leak_file, leak_batches)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
