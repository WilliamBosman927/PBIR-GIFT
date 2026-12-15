"""Plot the prespecified contrasts from a complete six-stock holdout report."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = (11, 29, 47)
GROUPS = [(panel, source) for panel in ("holdout_A", "holdout_B")
          for source in ("pure_gift", "pbir")]
CONTRASTS = {"pbir_minus_zero": "PBIR minus zero auxiliary reward",
             "pbir_minus_matched_direct": "PBIR minus scale-matched direct reward"}


def load_pairs(report_path):
    report = json.loads(report_path.read_bytes())
    if report["study"] != "holdout" or report["verified_runs"] != 48:
        raise ValueError("The complete 48-run holdout report is required")
    groups = {}
    for panel, result in report["conditions"].items():
        for group in result["function_groups"]:
            cfg = group["condition"]
            key = (panel, cfg["source_method"])
            if key in groups or cfg["target"] != panel or cfg["test_scored_days"] != 168:
                raise ValueError(f"Unexpected or repeated group {key}")
            groups[key] = {}
            for contrast in CONTRASTS:
                pairs = group["contrasts"][contrast]["pairs"]
                if sorted(p["ppo_seed"] for p in pairs) != list(SEEDS):
                    raise ValueError(f"Incorrect seed pairing for {key}, {contrast}")
                groups[key][contrast] = {p["ppo_seed"]: p for p in pairs}
    if set(groups) != set(GROUPS):
        raise ValueError("Both panels and both frozen function sources are required")
    return groups


def draw(groups, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ("#306A8D", "#BC6A39", "#368175")
    row_labels = ["A  /  GIFT-selected", "A  /  PBIR-selected", "B  /  GIFT-selected", "B  /  PBIR-selected"]
    metrics = [("delta_test_sharpe", "Out-of-sample Sharpe difference"),
               ("delta_validation_sharpe_auc", "Normalized validation Sharpe AUC difference")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), sharex="row", sharey=True)
    for (metric, axis_label), row in zip(metrics, axes):
        for ax, (contrast, title) in zip(row, CONTRASTS.items()):
            ax.axvline(0, color="#737373", linewidth=1)
            for index, group in enumerate(GROUPS):
                values = [groups[group][contrast][seed][metric] for seed in SEEDS]
                y = len(GROUPS) - 1 - index
                for offset, value, color, seed in zip((.11, 0, -.11), values, colors, SEEDS):
                    ax.scatter(value, y + offset, s=26, color=color, label=f"PPO seed {seed}" if index == 0 else None)
                ax.scatter(mean(values), y, s=42, marker="D", facecolors="none", edgecolors="#202020",
                           linewidth=1.3, label="Three-seed mean" if index == 0 else None)
            ax.set(yticks=range(4), yticklabels=row_labels[::-1], ylim=(-.45, 3.45), xlabel=axis_label)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", alpha=.15)
            if metric == "delta_test_sharpe":
                ax.set_title(title, fontsize=11, loc="left", pad=9)
    fig.suptitle("Paired reward comparisons on two disjoint six-stock panels", x=.02, ha="left", fontsize=16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .016))
    fig.tight_layout(rect=(0, .085, 1, .945), h_pad=2.1, w_pad=1.7)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"holdout_paired_effects.{ext}", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("holdout_report", type=Path)
    p.add_argument("output_dir", type=Path)
    args = p.parse_args()
    draw(load_pairs(args.holdout_report), args.output_dir)
