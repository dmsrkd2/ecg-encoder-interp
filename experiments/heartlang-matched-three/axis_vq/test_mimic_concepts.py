import numpy as np
import unittest

from axis_vq.mimic_concepts import extract, INDEPENDENT, LEADS, LANDMARKS, SHARED_AXES


def example(p_scale=.15, t_scale=.30):
    samples = np.arange(1000)
    r = np.arange(50, 1000, 100)
    x = np.zeros(1000)
    for k in r:
        x += (p_scale * np.exp(-.5*((samples-k+18)/2.7)**2)
              + np.exp(-.5*((samples-k)/2)**2)
              + t_scale * np.exp(-.5*((samples-k-24)/5.5)**2))
    half_sqrt3 = np.sqrt(3)/2
    # Frontal vector (1,1) projects at 45 degrees; precordials are arbitrary gains.
    gain = np.array([1., .5+half_sqrt3, -.5+half_sqrt3, -.75-half_sqrt3/2,
                     .75-half_sqrt3/2, half_sqrt3, 1., .8, .7, .9, .6, .8])
    return gain[:, None] * x, r, gain


class TestMimicConcepts(unittest.TestCase):
    def test_known_angles_relative_amplitudes_and_duration_identities(self):
        signal, r, gain = example()
        out = extract(signal, r)
        out_shared = dict(zip(SHARED_AXES, out["shared"].T))
        pts = dict(zip(LANDMARKS, out["landmarks"].T))
        np.testing.assert_array_equal(out_shared["rr_interval"][1:], 1000)
        assert np.isnan(out_shared["rr_interval"][0])
        for axis in ("p_axis", "qrs_axis", "t_axis"):
            np.testing.assert_allclose(out_shared[axis], 45, atol=.01)
        for name, start, end in (("qrs_duration", "qrs_onset", "qrs_end"),
                                 ("p_duration", "p_onset", "p_end"),
                                 ("pr_segment", "p_end", "qrs_onset"),
                                 ("jt_interval", "qrs_end", "t_end")):
            assert (pts[start] >= 0).all()
            np.testing.assert_array_equal(out_shared[name], 10 * (pts[end] - pts[start]))
        expected_rel = np.abs(gain) / np.abs(gain[INDEPENDENT]).mean()
        np.testing.assert_allclose(out["rel"], np.broadcast_to(expected_rel, out["rel"].shape), rtol=2.e-5)
        assert out["g_lead_count"] == 8


    def test_gain_shift_and_lead_order(self):
        signal, r, _ = example()
        original = extract(signal, r)
        transformed = 2 * signal + np.arange(12)[:, None]
        order = list(reversed(range(12)))
        changed = extract(transformed[order], r, lead_names=[LEADS[k] for k in order])
        np.testing.assert_allclose(changed["rel"], original["rel"])
        np.testing.assert_allclose(changed["g"], 2 * original["g"])
        np.testing.assert_allclose(changed["shared"], original["shared"], atol=1.e-5)


    def test_unobserved_and_undetectable_values(self):
        signal, r, _ = example(p_scale=0., t_scale=0.)
        signal[0] = np.nan
        out = extract(signal, r)
        measure = dict(zip(SHARED_AXES, out["shared"].T))
        assert np.isfinite(measure["qrs_duration"]).all()
        assert np.isnan(measure["p_duration"]).all()
        assert np.isnan(measure["jt_interval"]).all()
        assert out["shared_opportunity"][:, SHARED_AXES.index("p_duration")].all()
        assert np.isnan(out["rel"][:, 0]).all()
        assert not out["rel_opportunity"][:, 0].any()
        assert out["g_lead_count"] == 7
        blank = extract(signal * 0, np.array([0, 999]))
        assert np.isnan(blank["rel"]).all()
        assert np.isnan(blank["g"])
        assert not blank["shared_opportunity"][:, SHARED_AXES.index("qrs_duration")].any()
        empty = extract(signal, [])
        assert empty["shared"].shape == (0, 8)
        assert empty["rel"].shape == (0, 12)


    def test_reject_bad_r_coordinates(self):
        signal, _, _ = example()
        for peaks in ([2, 2], [-1], [1000], [2.2]):
            with self.subTest(peaks=peaks), self.assertRaises(ValueError):
                extract(signal, peaks)
