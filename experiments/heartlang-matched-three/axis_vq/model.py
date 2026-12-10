"""A0 HeartLang tokenizer with an 8192-way product vocabulary and three axis heads."""
import math

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from timm.models.registry import register_model

from modeling_vqhbr import VQHBR, get_model_default_params
from utils.norm_ema_quantizer import NormEMAVectorQuantizer
from .targets import AXIS_NAMES, measure_axes


GROUP_SIZES = (8, 8, 8, 16)
GROUP_NAMES = (*AXIS_NAMES, 'residual')
# Auxiliary MSE is in units of 100 ms or one input-amplitude unit, respectively.
AXIS_SCALES = (100.0, 1.0, 1.0)


def _distributed():
    return dist.is_available() and dist.is_initialized()


class ProductQuantizer(nn.Module):
    """Independent normalized EMA codebooks with mixed-radix joint IDs."""
    def __init__(self, code_dim, decay, kmeans_init):
        super().__init__()
        if code_dim <= 0 or code_dim % len(GROUP_SIZES):
            raise ValueError('code_dim must be positive and divisible by four')
        self.n_e = math.prod(GROUP_SIZES)
        self.group_dim = code_dim // len(GROUP_SIZES)
        self.books = nn.ModuleList([
            NormEMAVectorQuantizer(size, self.group_dim, beta=1.0, decay=decay,
                                   kmeans_init=kmeans_init)
            for size in GROUP_SIZES
        ])
        self.register_buffer('cluster_size', torch.zeros(self.n_e), persistent=False)

    def reset_cluster_size(self, device=None):
        self.cluster_size.zero_()
        for book in self.books:
            book.cluster_size.zero_()

    @torch.no_grad()
    def _initialize(self, book, features):
        embedding = book.embedding
        if embedding.initted.item():
            return
        if not self.training:
            raise RuntimeError('Uninitialized axis codebook: fit it on training data before evaluating')
        if not _distributed() or dist.get_rank() == 0:
            samples = F.normalize(features.flatten(0, -2), dim=-1)
            embedding.init_embed_(samples)
        if _distributed():
            for tensor in (embedding.weight, embedding.cluster_size, embedding.initted):
                dist.broadcast(tensor.detach(), src=0)

    def forward(self, features):
        parts, losses, indices = [], [], []
        for book, part in zip(self.books, features.split(self.group_dim, dim=-1)):
            self._initialize(book, part)
            if self.training:
                # An exact zero (common on padded A0 patches) has no direction.
                # Preserve its assignment, EMA contribution and reconstruction value,
                # and use a zero subgradient instead of F.normalize's 1/eps derivative.
                has_direction = part.ne(0).any(dim=-1, keepdim=True)
                stable_part = torch.where(has_direction, part, part.detach())
                quantized, loss, ids = book(stable_part)
            else:
                # Frozen teachers never update EMA statistics or perform distributed collectives.
                normalized = F.normalize(part, dim=-1)
                weights = book.embedding.weight
                distances = weights.square().sum(-1) - 2 * (normalized @ weights.T)
                ids = distances.argmin(-1)
                quantized = book.embedding(ids)
                loss = F.mse_loss(quantized, normalized)
            parts.append(quantized)
            losses.append(loss)
            indices.append(ids.reshape(features.shape[:-1]))
        joint = indices[0]
        for size, ids in zip(GROUP_SIZES[1:], indices[1:]):
            joint = joint * size + ids
        # Preserve the unit norm of the original single normalized VQ input to the decoder.
        quantized = torch.cat(parts, dim=-1) / math.sqrt(len(parts))
        return quantized, torch.stack(losses).mean(), joint

    @staticmethod
    def split_ids(joint):
        digits = []
        for size in reversed(GROUP_SIZES):
            digits.append(joint.remainder(size))
            joint = torch.div(joint, size, rounding_mode='floor')
        return torch.stack(list(reversed(digits)), dim=-1)

    @torch.no_grad()
    def record_usage(self, joint):
        counts = torch.bincount(joint.flatten(), minlength=self.n_e)
        if _distributed():
            dist.all_reduce(counts)
        self.cluster_size.add_(counts)
        grid = counts.reshape(GROUP_SIZES)
        return [grid.sum(dim=tuple(i for i in range(grid.ndim) if i != group)).gt(0).sum()
                for group in range(grid.ndim)]


class AxisVQHBR(VQHBR):
    def __init__(self, encoder_config, decoder_config, code_dim=128, decay=0.99,
                 quantize_kmeans_init=True, axis_loss_weight=1.0, **kwargs):
        if not math.isfinite(axis_loss_weight) or axis_loss_weight < 0:
            raise ValueError('axis_loss_weight must be finite and nonnegative')
        super().__init__(encoder_config, decoder_config, n_embed=math.prod(GROUP_SIZES),
                         codebook_embed_dim=code_dim, decay=decay,
                         quantize_kmeans_init=quantize_kmeans_init, model='axis_vqhbr', **kwargs)
        self.quantize = ProductQuantizer(code_dim, decay, quantize_kmeans_init)
        self.axis_loss_weight = axis_loss_weight
        self.axis_heads = nn.ModuleList([nn.Linear(self.quantize.group_dim, 1) for _ in AXIS_NAMES])
        self.axis_heads.apply(self._init_weights)
        self.register_buffer('axis_scales', torch.tensor(AXIS_SCALES))

    def encode(self, x, in_chan_matrix=None, in_time_matrix=None):
        hidden = self.encoder(x, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix,
                              return_qrs_tokens=True)
        # Keep EMA assignments and distance computations in float32 even under autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            features = self.encode_task_layer(hidden.float())
            coded, loss, joint = self.quantize(features)
        return coded, joint, loss

    def predict_axes(self, coded):
        """Return continuous predictions in ms/native amplitude, one head per physical axis."""
        parts = coded.split(self.quantize.group_dim, dim=-1)
        values = torch.cat([head(part) for head, part in zip(self.axis_heads, parts)], dim=-1)
        return values.float() * self.axis_scales

    def forward(self, x, in_chan_matrix=None, in_time_matrix=None, **kwargs):
        coded, joint, commitment = self.encode(x, in_chan_matrix, in_time_matrix)
        reconstructed = self.decode(coded, in_chan_matrix, in_time_matrix)
        reconstruction = self.calculate_rec_loss(reconstructed.float(), x.float())
        if in_chan_matrix is None:
            # The measurement only needs the real-patch flag; encoder metadata stays unchanged.
            channels = x.ne(0).any(dim=-1).long()
        else:
            channels = in_chan_matrix
        truth, valid = measure_axes(x, channels)
        predictions = self.predict_axes(coded)
        errors = (predictions - torch.where(valid, truth, 0.0)) / self.axis_scales
        sums = torch.where(valid, errors.square(), 0.0).sum(dim=(0, 1))
        counts = valid.sum(dim=(0, 1))
        world = 1
        if self.training and _distributed():
            # DDP averages gradients between ranks. Use a global valid count per head.
            dist.all_reduce(counts)
            world = dist.get_world_size()
        per_axis = sums * world / counts.clamp_min(1)
        auxiliary = per_axis.sum() / counts.gt(0).sum().clamp_min(1)
        total = reconstruction + commitment + self.axis_loss_weight * auxiliary
        usage = self.quantize.record_usage(joint)
        prefix = 'train/' if self.training else 'val/'
        log = {'quant_loss': commitment, 'rec_loss': reconstruction,
               'axis_loss': auxiliary, 'total_loss': total}
        for i, name in enumerate(AXIS_NAMES):
            log[name + '_loss'] = per_axis[i]
            log[name + '_coverage'] = valid[..., i].float().mean()
        for name, used in zip(GROUP_NAMES, usage):
            log[name + '_used_in_batch'] = used.float()
        return total, {prefix + key: value.detach() for key, value in log.items()}


@register_model
def axis_vqhbr(pretrained=False, pretrained_weight=None, as_tokenzer=False,
               n_code=8192, code_dim=128, seq_len=256, embed_dim=768,
               heads=2, mlp_dim=2048, encoder_depth=4, decoder_depth=2, **kwargs):
    if n_code != math.prod(GROUP_SIZES):
        raise ValueError('The axis vocabulary requires exactly 8192 joint codes')
    config = get_model_default_params()
    config.update(seq_len=seq_len, embed_dim=embed_dim, heads=heads, mlp_dim=mlp_dim)
    encoder = dict(config, depth=encoder_depth, Encoder=True)
    decoder = dict(config, depth=decoder_depth, code_dim=code_dim, Encoder=False)
    model = AxisVQHBR(encoder, decoder, code_dim=code_dim, **kwargs)
    if pretrained or as_tokenzer:
        if not pretrained or not pretrained_weight:
            raise ValueError('A pretrained tokenizer requires pretrained=True and pretrained_weight')
        # The upstream training checkpoint contains its argparse.Namespace as well as model tensors.
        checkpoint = torch.load(pretrained_weight, map_location='cpu', weights_only=False)
        weights = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        model.load_state_dict(weights, strict=True)
    return model
