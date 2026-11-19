"""Draw exportable figures from completed aggregate tables only."""
from pathlib import Path

import numpy as np


def make_plots(root, surface):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from grid import read_csv
    from policy import amendment

    entry = amendment(root)
    models, layers, expansions = entry["models"], entry["layers"], entry["expansions"]
    output = root / "report"
    output.mkdir(exist_ok=True)
    figure, axes = plt.subplots(3, 4, figsize=(16, 11), squeeze=False)
    for column, model in enumerate(models):
        for row, (metric, label) in enumerate((("val_R2", "Validation reconstruction R2"), ("val_dead", "Validation dead fraction"), ("fidelity_pass_fraction", "Fidelity-pass fraction"))):
            values = np.full((len(layers), len(expansions)), np.nan)
            for cell in surface:
                if cell["model"] == model:
                    values[layers.index(cell["layer"]), expansions.index(cell["E"])] = cell[metric]
            axis = axes[row, column]
            picture = axis.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
            axis.set(xticks=range(5), xticklabels=expansions, yticks=range(5), yticklabels=layers, xlabel="Expansion E", ylabel="Layer", title=model if row == 0 else label)
            for i, j in np.ndindex(values.shape):
                if np.isfinite(values[i, j]):
                    axis.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", color="white" if values[i,j] < .5 else "black", fontsize=8)
            figure.colorbar(picture, ax=axis, label=label)
    figure.tight_layout()
    figure.savefig(output / "all_cells_fidelity.png", dpi=180)
    plt.close(figure)
    path = root / "results/all_cells_summary/layer_family_contrasts.csv"
    if path.exists():
        families = ["RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"]
        comparisons = ["trained_v2_minus_A0", "random_v2_minus_A0", "difference_of_differences"]
        data = [row for row in read_csv(path) if row["metric"] == "semantic_alignment" and row["family"] in families and row["comparison"] in comparisons]
        limit = max((abs(float(row["difference"])) for row in data), default=.01)
        limit = max(limit, .01)
        figure, axes = plt.subplots(1, 3, figsize=(19, 5), squeeze=False)
        for axis, comparison in zip(axes[0], comparisons):
            values = np.full((5, 5), np.nan)
            selected = [row for row in data if row["comparison"] == comparison]
            for row in selected:
                values[layers.index(int(row["layer"])), families.index(row["family"])] = float(row["difference"])
            picture = axis.imshow(values, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
            axis.set(xticks=range(5), xticklabels=families, yticks=range(5), yticklabels=layers, ylabel="Layer", title=comparison)
            axis.tick_params(axis="x", rotation=30)
            for row in selected:
                i, j = layers.index(int(row["layer"])), families.index(row["family"])
                axis.text(j, i, f"{float(row['difference']):+.3f}\n[{float(row['ci_low']):+.3f},{float(row['ci_high']):+.3f}]", ha="center", va="center", fontsize=6)
            figure.colorbar(picture, ax=axis, label="Difference in accessibility AUC")
        figure.tight_layout()
        figure.savefig(output / "clinical_accessibility_auc.png", dpi=180)
        plt.close(figure)
