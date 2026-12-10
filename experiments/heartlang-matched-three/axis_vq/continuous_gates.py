"""Select-split reliability gates for original-A0 physiological measurements.

Inputs are trusted sequential gzip pickle streams produced by our extractor. Stage
two accepts only a locked subset and the exact select report which supplied its
fit-only scalers. The module never reads diagnostic labels or machine values.
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np


SHARED = ("rr_interval", "p_axis", "qrs_axis", "t_axis", "p_duration",
          "pr_segment", "qrs_duration", "jt_interval")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
ANGLES = {"p_axis", "qrs_axis", "t_axis"}
FORMS = ("base", "noise", "shift")
MIN_COVERAGE = 0.90
RELATIVE_LIMIT = 0.10
ANGLE_LIMIT = 10.0


def digest(values):
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def patient_hash(patient_id):
    return hashlib.sha256(("axis-gates-patient-v1|" + patient_id).encode()).hexdigest()


def read_split(path, forms):
    """Stack just 20 measurements and flags per beat; discard all waveform data."""
    values = {form: [] for form in forms}
    eligible = {form: [] for form in forms}
    subject_index, studies = {}, set()
    beat_patients = []
    empty_records = 0
    with gzip.open(path, "rb") as stream:
        while stream.peek(1):
            row = pickle.load(stream)
            subject, study = str(row["subject_id"]), str(row["study_id"])
            if not subject or not study or study in studies:
                raise ValueError("Missing ID or duplicate study in measurement stream")
            studies.add(study)
            sid = subject_index.setdefault(subject, len(subject_index))
            beats = None
            for form in forms:
                data = row[form]
                shared = np.asarray(data["shared"], dtype=np.float32)
                rel = np.asarray(data["rel"], dtype=np.float32)
                so = np.asarray(data["shared_opportunity"])
                ro = np.asarray(data["rel_opportunity"])
                if shared.ndim != 2 or shared.shape[1] != len(SHARED) or rel.shape != (len(shared), len(LEADS)):
                    raise ValueError(f"Invalid measurement shapes for {study}/{form}")
                if so.shape != shared.shape or ro.shape != rel.shape or so.dtype != np.bool_ or ro.dtype != np.bool_:
                    raise ValueError(f"Expected boolean observation opportunity masks for {study}/{form}")
                if beats is not None and beats != len(shared):
                    raise ValueError(f"Perturbation beat counts differ for {study}")
                beats = len(shared)
                values[form].append(np.column_stack((shared, rel)))
                eligible[form].append(np.column_stack((so, ro)))
            empty_records += beats == 0
            beat_patients.append(np.full(beats, sid, dtype=np.int32))
    if not studies:
        raise ValueError(f"No studies in {path}")
    return {
        "values": {k: np.concatenate(v) for k, v in values.items()},
        "opp": {k: np.concatenate(v) for k, v in eligible.items()},
        "sid": np.concatenate(beat_patients),
        "subjects": set(subject_index), "studies": studies,
        "empty_records": int(empty_records),
    }


def public_counts(split):
    return {"patients": len(split["subjects"]), "records": len(split["studies"]),
            "beats": len(split["sid"]), "records_no_beats": split["empty_records"],
            "study_ids_sha256": digest(split["studies"])}


def weighted_quantiles(values, weights, quantiles):
    """Inverse weighted empirical CDF, averaging the endpoints on exact boundaries."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    running = np.cumsum(weights[order], dtype=np.float64)
    cutoffs = np.asarray(quantiles) * running[-1]
    inds = np.searchsorted(running, cutoffs, side="left").clip(0, len(values) - 1)
    result = ordered[inds].astype(np.float64)
    on_edge = np.isclose(running[inds], cutoffs, rtol=1e-13, atol=1e-13) & (inds+1 < len(ordered))
    result[on_edge] = (ordered[inds[on_edge]].astype(float) + ordered[inds[on_edge]+1]) / 2
    return result


def equal_patient_weights(sid):
    n = np.bincount(sid)
    return 1.0/n[sid]


def fit_one(values, sid, angular=False):
    if not len(values):
        return {"center": None, "scale": None, "iqr": None, "n": 0,
                "patients": 0, "nondegenerate": False}
    weights = equal_patient_weights(sid)
    if angular:
        radians = np.radians(values.astype(np.float64))
        vec = np.average(np.exp(1j*radians), weights=weights)
        center = float(np.degrees(np.angle(vec))) if abs(vec) > 1e-12 else 0.
        local = (values.astype(np.float64) - center + 180.) % 360. - 180.
        q1, median, q3 = weighted_quantiles(local, weights, [.25, .50, .75])
        center = float((center + median + 180.) % 360. - 180.)
        scale = 180.  # signed circular deviations in degrees / 180
        nondegenerate = bool(np.ptp(local) > 1e-6)
    else:
        q1, center, q3 = weighted_quantiles(values, weights, [.25, .50, .75])
        scale = float(q3 - q1)
        nondegenerate = scale > 0
    return {"center": float(center), "scale": scale, "iqr": float(q3-q1),
            "n": len(values), "patients": int(np.unique(sid).size),
            "nondegenerate": nondegenerate}


def fit_scaling(split):
    base = split["values"]["base"]
    valid = split["opp"]["base"] & np.isfinite(base)
    sid = split["sid"]
    scaling = {"shared": {}, "rel_by_lead": {}}
    for i, key in enumerate(SHARED+LEADS):
        mask = valid[:, i]
        group = "shared" if i < len(SHARED) else "rel_by_lead"
        scaling[group][key] = fit_one(base[mask, i], sid[mask], key in ANGLES)
    local = base[:, len(SHARED):]
    r, lead = np.nonzero(valid[:, len(SHARED):])
    scaling["rel"] = fit_one(local[r, lead], sid[r])
    return scaling


def rate_with_counts(sid, good, opportunity, n_subjects):
    numerator = np.bincount(sid[good & opportunity], minlength=n_subjects)
    denominator = np.bincount(sid[opportunity], minlength=n_subjects)
    eligible = denominator > 0
    rate = float(np.mean(numerator[eligible]/denominator[eligible])) if eligible.any() else None
    return {"patient_mean": rate, "valid_beats": int(numerator.sum()),
            "eligible_beats": int(denominator.sum()), "eligible_patients": int(eligible.sum())}


def score_one(split, i, key, scaling):
    base = split["values"]["base"][:, i]
    opportunity = split["opp"]["base"][:, i]
    sid = split["sid"]
    n_subjects = len(split["subjects"])
    base_valid = opportunity & np.isfinite(base)
    result = {"coverage": {}, "unconditional": {}, "paired": {},
              "fit_nondegenerate": bool(scaling["nondegenerate"])}
    angular = key in ANGLES
    limit = ANGLE_LIMIT if angular else (RELATIVE_LIMIT*scaling["iqr"] if scaling["iqr"] is not None else None)
    passed = bool(scaling["nondegenerate"])
    any_beat = np.ones(len(sid), dtype=bool)
    for form in FORMS:
        val = split["values"][form][:, i]
        good = split["opp"][form][:, i] & np.isfinite(val)
        rate = rate_with_counts(sid, good, opportunity, n_subjects)
        rate["margin_vs_0.90"] = None if rate["patient_mean"] is None else rate["patient_mean"] - MIN_COVERAGE
        result["coverage"][form] = rate
        result["unconditional"][form] = rate_with_counts(sid, good, any_beat, n_subjects)
        passed = passed and rate["patient_mean"] is not None and rate["patient_mean"] >= MIN_COVERAGE
        if form == "base":
            continue
        paired = base_valid & good
        difference = val[paired].astype(np.float64)-base[paired]
        if angular:
            difference = (difference+180.) % 360. - 180.
        median = None
        if len(difference):
            median = float(weighted_quantiles(abs(difference), equal_patient_weights(sid[paired]), [.5])[0])
        result["paired"][form] = {
            "n": int(paired.sum()), "patients": int(np.unique(sid[paired]).size),
            "median_abs_change": median, "limit": limit,
            "margin_limit_minus_change": None if limit is None or median is None else limit-median,
            "median_over_fit_iqr": median/scaling["iqr"] if median is not None and scaling["iqr"] else None,
        }
        passed = passed and median is not None and limit is not None and median <= limit
    result["pass"] = bool(passed)
    return result


def assess(split, scaling, shared_names):
    shared = {key: score_one(split, SHARED.index(key), key, scaling["shared"][key]) for key in shared_names}
    local = {lead: score_one(split, len(SHARED)+i, lead, scaling["rel_by_lead"][lead])
             for i, lead in enumerate(LEADS)}
    return {"shared": shared, "rel_by_lead": local}


def run_select(fit_path, select_path):
    fit = read_split(fit_path, ("base",))
    scaling = fit_scaling(fit)
    fit_count = public_counts(fit)
    fit_subjects, fit_studies = fit["subjects"], fit["studies"]
    del fit
    select = read_split(select_path, FORMS)
    if fit_subjects & select["subjects"] or fit_studies & select["studies"]:
        raise ValueError("Fit and select overlap")
    metrics = assess(select, scaling, SHARED)
    return {
        "stage": "select", "version": 1,
        "method": "Each eligible patient receives equal weight. Within a patient each eligible beat receives equal weight. Coverage uses fixed unperturbed opportunities; a failed remeasurement stays in its denominator. Empty studies are reported separately. Missing paired measurements are excluded only from observed change, never from coverage.",
        "thresholds": {"coverage": MIN_COVERAGE, "repeat_linear_fit_iqr_fraction": RELATIVE_LIMIT,
                       "repeat_angle_deg": ANGLE_LIMIT},
        "counts": {"fit": fit_count, "select": public_counts(select)},
        "seen_patient_hashes": sorted(patient_hash(s) for s in fit_subjects | select["subjects"]),
        "scaling": scaling, "metrics": metrics,
        "mandatory_pass": all(x["pass"] for x in metrics["rel_by_lead"].values()),
        "eligible_shared": [key for key in SHARED if metrics["shared"][key]["pass"]],
    }


def run_check(check_path, selection_path, locked_path):
    selected_bytes = Path(selection_path).read_bytes()
    selected = json.loads(selected_bytes)
    locked = json.loads(Path(locked_path).read_text())
    selection_hash = hashlib.sha256(selected_bytes).hexdigest()
    if (selected.get("stage") != "select" or not selected["mandatory_pass"] or
            locked.get("gate_report_sha256") != selection_hash):
        raise ValueError("Check requires a passing select-stage Rel gate and its matching signed-off subset")
    names = locked.get("selected_shared")
    if (not isinstance(names, list) or len(names) > 6 or len(set(names)) != len(names)
            or not set(names).issubset(selected["eligible_shared"])):
        raise ValueError("Locked axes must be unique eligible select axes (at most six)")
    check = read_split(check_path, FORMS)
    if {patient_hash(s) for s in check["subjects"]} & set(selected["seen_patient_hashes"]):
        raise ValueError("Check includes a fit/select patient")
    metrics = assess(check, selected["scaling"], names)
    return {"stage": "check", "version": 1, "gate_report_sha256": selection_hash,
            "locked_file_sha256": hashlib.sha256(Path(locked_path).read_bytes()).hexdigest(),
            "selected_shared": names, "counts": public_counts(check), "metrics": metrics,
            "mandatory_pass": all(x["pass"] for x in metrics["rel_by_lead"].values()),
            "selected_shared_all_pass": all(x["pass"] for x in metrics["shared"].values())}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            tmp_path = Path(out.name)
            json.dump(value, out, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "select", "check", "selection-report", "locked", "output"):
        parser.add_argument("--"+name, type=Path, required=name == "output")
    args = parser.parse_args()
    if args.fit and args.select and not any((args.check, args.selection_report, args.locked)):
        result = run_select(args.fit, args.select)
    elif args.check and args.selection_report and args.locked and not any((args.fit, args.select)):
        result = run_check(args.check, args.selection_report, args.locked)
    else:
        parser.error("use --fit/--select, or --check/--selection-report/--locked")
    atomic_json(args.output, result)
    print(json.dumps({"stage": result["stage"], "mandatory_pass": result["mandatory_pass"],
                      "axes": result.get("eligible_shared", result.get("selected_shared"))}))


if __name__ == "__main__":
    main()
