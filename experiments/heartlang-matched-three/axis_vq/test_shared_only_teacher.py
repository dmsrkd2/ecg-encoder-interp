"""Eight shared physiological targets, including incomplete measurements."""
import math
import unittest

import torch

from .continuous_gates import SHARED
from .continuous_teacher import ContinuousAxisTeacher


class SharedOnlyTeacherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = ContinuousAxisTeacher(
            SHARED, include_rel=False, centers=[800., 0., 0., 0., 90., 70., 90., 280.],
            scales=[90., 1., 1., 1., 20., 20., 20., 40.], seq_len=6, embed_dim=16,
            encoder_depth=1, decoder_depth=1, heads=1, mlp_dim=24, latent_dim=12)
        self.x = torch.randn(1, 6, 96)
        self.x[:, -1] = 0.
        self.channels = torch.tensor([[1, 1, 2, 2, 3, 0]])
        self.times = torch.tensor([[1, 1, 1, 1, 1, 0]])
        self.beats = torch.tensor([[0, 1, 0, 1, 0, -1]])

    def test_eight_shared_axes_without_local_coordinate_or_target_shortcut(self):
        m = self.model
        self.assertEqual(m.axis_names, SHARED)
        self.assertIsNone(m.rel_head)
        self.assertFalse(any(name.startswith("rel_head.") for name in m.state_dict()))
        self.assertEqual(m.shared_head.out_features, 8)
        self.assertEqual(m.decoder.token_embed.tokenConv.in_channels, 11)

        targets = m.centers.expand(1, 6, 8).clone()
        targets[0, [0, 2, 4], 0] = float("nan")  # No preceding RR for beat zero.
        targets[:, :, 1] = float("inf")  # P axis could not be measured.
        targets[0, 5] = 999.  # Padding is never a labeled beat.
        result = m(self.x, self.channels, self.times, self.beats, targets)
        axes = result["axes"]
        self.assertEqual(axes.shape, (1, 6, 8))
        torch.testing.assert_close(axes[0, 0], axes[0, 2])
        torch.testing.assert_close(axes[0, 0], axes[0, 4])
        torch.testing.assert_close(axes[0, 1], axes[0, 3])
        self.assertEqual(axes[0, 5].count_nonzero().item(), 0)
        torch.testing.assert_close(result["valid_beats"], torch.tensor([1, 0, 2, 2, 2, 2, 2, 2]))
        torch.testing.assert_close(result["reconstruction"], m.decode_axes(axes, self.channels, self.times))
        unlabeled = m(self.x, self.channels, self.times, self.beats, torch.full_like(targets, float("nan")))
        torch.testing.assert_close(unlabeled["reconstruction"], result["reconstruction"])
        torch.testing.assert_close(unlabeled["loss"], result["reconstruction_loss"])

        axis_gradient = torch.autograd.grad(result["axis_loss"], axes, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(axis_gradient).all())
        self.assertEqual(axis_gradient[..., 1].count_nonzero().item(), 0)
        self.assertEqual(axis_gradient[0, [0, 2, 4], 0].count_nonzero().item(), 0)
        result["loss"].backward()
        for layer in (m.encoder.token_embed.tokenConv, m.shared_head, m.decoder.token_embed.tokenConv):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)

    def test_three_angular_coordinates_wrap_in_decoder_and_both_objectives(self):
        m = self.model
        self.assertEqual(tuple(SHARED[i] for i in m.angle_indices), ("p_axis", "qrs_axis", "t_axis"))
        codes = torch.randn(1, 6, 8)
        equivalents = codes.clone()
        equivalents[..., list(m.angle_indices)] += 2 * math.pi
        torch.testing.assert_close(m.decode_axes(codes, self.channels, self.times),
                                   m.decode_axes(equivalents, self.channels, self.times))
        loss, _, _ = m.supervision(equivalents, m.to_physical(codes), self.channels, self.beats)
        self.assertLess(loss.item(), 1e-10)
        self.assertLess(m.masked_distillation_loss(equivalents, codes, self.channels > 0).item(), 1e-10)

    def test_empty_shared_only_bottleneck_rejected(self):
        with self.assertRaisesRegex(ValueError, "one shared axis"):
            ContinuousAxisTeacher([], include_rel=False)


if __name__ == "__main__":
    unittest.main()
