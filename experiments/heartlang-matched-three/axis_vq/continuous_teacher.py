"""Continuous HeartLang teacher on original A0 patches, with an optional local Rel slot.

Targets are (batch, patch, K) in ms, degrees and relative amplitude; NaN means
unknown. A real patch carries its zero-based beat ordinal, including when several
beats share a HeartLang time code. Sentence padding has channel 0 and ordinal -1.
"""
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from backbone_vqhbr import VqhbrBackbone


ANGLE_AXES = frozenset(("p_axis", "qrs_axis", "t_axis"))
SHARED_AXES = ANGLE_AXES | {
    "rr_interval", "p_duration", "pr_segment", "qrs_duration", "jt_interval",
}


def _sum_by_beat(values, beat_ids):
    """Reduce patch-aligned values in a fixed-width table of per-record beats."""
    indices = beat_ids.clamp_min(0).unsqueeze(-1).expand_as(values)
    return torch.zeros_like(values).scatter_add_(1, indices, values)


class ContinuousAxisTeacher(nn.Module):
    """Shared axes are predicted once per beat. Rel is predicted once per patch.

    Each decoder input contains only predictions, together with the standard
    lead/time addresses. Its input dimension includes a deterministic sine and
    cosine for each angle, encoding one periodic scalar without adding a degree
    of freedom. No codebook, physical target, mask or encoder skip is supplied.
    """
    def __init__(self, shared_axes: Sequence[str], *, include_rel=True, centers=None, scales=None,
                 seq_len=256, time_window=96, embed_dim=768, encoder_depth=4,
                 decoder_depth=2, heads=2, mlp_dim=2048, latent_dim=128):
        super().__init__()
        self.shared_axes = tuple(shared_axes)
        if (len(set(self.shared_axes)) != len(self.shared_axes)
                or not set(self.shared_axes) <= SHARED_AXES):
            raise ValueError("Choose distinct shared dictionary axes")
        if include_rel and len(self.shared_axes) > 6:
            raise ValueError("The Rel model supports up to six shared axes")
        if not include_rel and not self.shared_axes:
            raise ValueError("At least one shared axis is required when Rel is omitted")
        self.include_rel = include_rel
        self.axis_names = self.shared_axes + (("rel",) if include_rel else ())
        n_axes = len(self.axis_names)
        self.angle_indices = tuple(i for i, a in enumerate(self.axis_names) if a in ANGLE_AXES)
        angular = torch.tensor([a in ANGLE_AXES for a in self.axis_names])
        center = torch.zeros(n_axes) if centers is None else torch.as_tensor(centers, dtype=torch.float)
        scale = torch.ones(n_axes) if scales is None else torch.as_tensor(scales, dtype=torch.float)
        if center.shape != (n_axes,) or scale.shape != (n_axes,):
            raise ValueError("Expected one fit center and scale per coordinate in axis_names order")
        if not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Fit centers and scales must be finite and scales positive")
        self.register_buffer("centers", center.clone())
        self.register_buffer("scales", scale.clone())
        self.register_buffer("angular", angular)
        common = dict(seq_len=seq_len, time_window=time_window, embed_dim=embed_dim,
                      heads=heads, mlp_dim=mlp_dim, dropout=0., emb_dropout=0.)
        self.encoder = VqhbrBackbone(**common, depth=encoder_depth, Encoder=True)
        self.decoder = VqhbrBackbone(**common, depth=decoder_depth, Encoder=False,
                                     code_dim=n_axes + len(self.angle_indices))
        self.encode_task_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.Tanh(), nn.Linear(embed_dim, latent_dim))
        self.shared_head = nn.Linear(latent_dim, len(self.shared_axes)) if self.shared_axes else None
        self.rel_head = nn.Linear(latent_dim, 1) if include_rel else None
        self.decode_task_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.Tanh(), nn.Linear(embed_dim, time_window))
        for head in (self.encode_task_layer, self.shared_head, self.rel_head, self.decode_task_layer):
            if head is not None:
                for module in head.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.trunc_normal_(module.weight, std=0.02)
                        nn.init.zeros_(module.bias)

    def to_physical(self, axes):
        """Convert from standardized scalar / radians to ms / degrees / Rel."""
        # Signed angles are reported on [-180, 180); the model uses the circle.
        angle = torch.remainder(torch.rad2deg(axes) + 180., 360.) - 180.
        return torch.where(self.angular, angle, axes * self.scales + self.centers)

    def encode_axes(self, x, channels, times, beat_ids):
        """Return K model-space targets for every slot, or zero at padding."""
        channels, times, beat_ids = channels.long(), times.long(), beat_ids.long()
        if x.ndim != 3 or any(t.shape != x.shape[:2] for t in (channels, times, beat_ids)):
            raise ValueError("Expected aligned [batch, patches] channel/time/beat metadata")
        live = (channels != 0) & (beat_ids >= 0)
        embedded = self.encoder(x, in_chan_matrix=channels, in_time_matrix=times,
                                return_qrs_tokens=True)
        latent = F.normalize(self.encode_task_layer(embedded).float(), dim=-1)
        coordinates = []
        if self.shared_head is not None:
            # Pool normalized patch features before reading angular coordinates;
            # averaging angles directly would create a discontinuity at +/-180.
            weights = live.unsqueeze(-1).to(latent.dtype)
            pooled = _sum_by_beat(latent * weights, beat_ids)
            pooled = pooled / _sum_by_beat(weights, beat_ids).clamp_min(1.)
            shared = self.shared_head(pooled)
            index = beat_ids.clamp_min(0).unsqueeze(-1).expand(-1, -1, len(self.shared_axes))
            coordinates.append(shared.gather(1, index))
        if self.rel_head is not None:
            coordinates.append(self.rel_head(latent))
        axes = torch.cat(coordinates, dim=-1)
        return axes.masked_fill(~live.unsqueeze(-1), 0.)

    def decode_axes(self, axes, channels, times):
        """Decode only the bottleneck; numerical zero is a valid real coordinate."""
        axes = axes.float()
        if self.angle_indices:
            angle = axes[..., list(self.angle_indices)]
            axes = torch.cat((torch.where(self.angular, axes.sin(), axes), angle.cos()), dim=-1)
        live = (channels != 0).unsqueeze(-1)
        axes = axes.masked_fill(~live, 0.)
        # forward_feature is needed here: the VQ backbone's waveform shortcut
        # tests all-zero features, whereas a valid standardized vector can be zero.
        features = self.decoder.forward_feature(axes, in_chan_matrix=channels.long(),
                                                in_time_matrix=times.long())[:, 1:]
        return self.decode_task_layer(features.masked_fill(~live, 0.))

    def supervision(self, predictions, targets, channels, beat_ids):
        """Mean per-axis loss, averaging over available leads then beats.

        Intervals and Rel use squared error in training-standardized units.
        Angles use squared chord distance on the unit circle.
        """
        if targets.shape != predictions.shape:
            raise ValueError("Targets must match the selected coordinates in model.axis_names order")
        predictions, targets, beat_ids = predictions.float(), targets.float(), beat_ids.long()
        valid = torch.isfinite(targets) & ((channels != 0) & (beat_ids >= 0)).unsqueeze(-1)
        safe = targets.masked_fill(~valid, 0.)
        standard = torch.where(self.angular, torch.deg2rad(safe), (safe - self.centers) / self.scales)
        delta = predictions - standard
        residual = torch.where(self.angular, 2. * torch.sin(0.5 * delta), delta)
        errors = residual.square().masked_fill(~valid, 0.)
        per_beat_count = _sum_by_beat(valid.float(), beat_ids)
        per_beat_loss = _sum_by_beat(errors, beat_ids) / per_beat_count.clamp_min(1.)
        counts = (per_beat_count > 0).sum((0, 1))
        per_axis = per_beat_loss.sum((0, 1)) / counts.clamp_min(1)
        loss = per_axis.sum() / (counts > 0).sum().clamp_min(1)
        return loss, per_axis, counts

    def masked_distillation_loss(self, student_axes, teacher_axes, mask):
        """Score matched masked patches in model space, including blank targets.

        The caller obtains teacher_axes from encode_axes on the clean record;
        the student may return the full sequence or only the masked rows.
        """
        if mask.dtype != torch.bool or mask.shape != teacher_axes.shape[:2]:
            raise ValueError("Expected a boolean mask matching the clean teacher sequence")
        target = teacher_axes.detach()[mask].float()
        if student_axes.shape == teacher_axes.shape:
            student_axes = student_axes[mask]
        if student_axes.shape != target.shape:
            raise ValueError("Student and frozen teacher must have matching K coordinates")
        delta = student_axes.float() - target
        error = torch.where(self.angular, 2. * torch.sin(0.5 * delta), delta).square()
        return error.sum() / max(error.numel(), 1)

    def forward(self, x, channels, times, beat_ids, targets=None):
        axes = self.encode_axes(x, channels, times, beat_ids)
        reconstruction = self.decode_axes(axes, channels, times)
        reconstruction_loss = F.mse_loss(reconstruction.float(), x.float())
        if targets is None:
            axis_loss = axes.sum() * 0.
            per_axis = axes.new_zeros(len(self.axis_names))
            counts = torch.zeros_like(per_axis, dtype=torch.long)
        else:
            axis_loss, per_axis, counts = self.supervision(axes, targets, channels, beat_ids)
        return dict(loss=reconstruction_loss + axis_loss, reconstruction_loss=reconstruction_loss,
                    axis_loss=axis_loss, per_axis_loss=per_axis, valid_beats=counts,
                    axes=axes, reconstruction=reconstruction)
