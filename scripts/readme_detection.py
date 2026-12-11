"""Read README detection metrics from the Phase 1b summaries."""
import json
import math
from pathlib import Path


FIELDS = ("metric", "dataset", "variant", "value", "numerator", "denominator")
COHORTS = {
    "mimic": ("MIMIC-IV-ECG", 20000, "10ea25ef9d4c73a4732e843e8f6932d9c9a2ba67ef3730463cf04e1c395c0e8e"),
    "csn": ("CSN", 23026, "ae2c6daca83efd1908a94baa9dbdcdec73a0504e08b0ac3d70763124a5bdd4ff"),
}
VARIANTS = (("A0", "A0"), ("A0prime_v2", "v2"))


def load_summary(root, cohort):
    dataset, count, order = COHORTS[cohort]
    path = root / cohort / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(dataset=dataset, selected=count, compared=count, failed=0, cohort_sha256=order)
    if cohort == "mimic":
        expected.update(phase1_cohort_verified=True, phase1_peak_mismatches=0)
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected the complete original {dataset} cohort in {path}")
    return data


def counts(fraction):
    n, total = fraction["n"], fraction["denominator"]
    if (type(n) is not int or type(total) is not int or total <= 0 or not 0 <= n <= total
            or not math.isclose(fraction["rate"], n / total, rel_tol=1e-12)):
        raise ValueError("Inconsistent Phase 1b aggregate counts or rate")
    return n, total


def make_rows(metrics):
    errors, doubled, truncated = [], [], []
    for (_, name), (mean, valid, double, overflow) in zip(VARIANTS, metrics):
        if (type(valid) is not int or not 0 < valid <= COHORTS["mimic"][1]
                or not math.isfinite(mean) or mean < 0 or double[1] != valid or overflow[1] != COHORTS["csn"][1]):
            raise ValueError(f"Invalid HR statistics or denominator for {name}")
        # Match the original report's four decimals for MAE. Rates retain the exact counts.
        errors.append(dict(metric="heart_rate_mae_bpm", dataset="MIMIC-IV-ECG", variant=name,
                           value=f"{mean:.4f}", numerator=None, denominator=valid))
        for dest, title, cohort, (n, total) in (
                (doubled, "double_heart_rate_percent", "mimic", double),
                (truncated, "truncated_records_percent", "csn", overflow)):
            if not 0 <= n <= total:
                raise ValueError(f"Invalid {title} count for {name}")
            dest.append(dict(metric=title, dataset=COHORTS[cohort][0], variant=name,
                             value=100 * n / total, numerator=n, denominator=total))
    return errors + doubled + truncated


def detection_rows(phase1b_root):
    """Read just the two aggregate summary.json files written by Phase 1b."""
    root = Path(phase1b_root)
    mimic, csn = load_summary(root, "mimic"), load_summary(root, "csn")
    metrics = []
    for key, _ in VARIANTS:
        hr = mimic["variants"][key]
        measures = hr["hr_abs_error_bpm"]
        metrics.append((measures["mean"], measures["n"], counts(hr["double_hr"]),
                        counts(csn["variants"][key]["truncated"])))
    return make_rows(metrics)
