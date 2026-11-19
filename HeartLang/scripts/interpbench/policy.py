"""Resolve the current protocol without altering historical registrations."""
import json


def amendment(root):
    registration = json.loads((root / "preregistration.json").read_text())
    entries = registration.get("amendments", [])
    return entries[-1] if entries else None


def active_manifest(root):
    entry = amendment(root)
    return root / entry["manifest"] if entry else root / "results/multiscale_sae/training_manifest.csv"


def revised(root):
    entry = amendment(root)
    return bool(entry and entry.get("include_all_cells"))
