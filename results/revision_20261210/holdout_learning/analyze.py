"""Reproduce paired validation checkpoints and descriptive seed dispersion on the verified holdout."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))

from summarize_revision_holdout import REFERENCES, signs, summarize
from supplemental_experiment_utils import file_sha256, read_json
from run_revision_experiments import ARMS


def paired_stats(values):
    return {"mean": mean(values), **signs(values)}


def build(archive):
    formal = archive / "holdout/formal"
    primary_file = archive / "holdout_paired_readout.json"
    primary = summarize(formal, "Tesla T4")  # read_arm checks every result, curve and config.
    if primary != read_json(primary_file):
        raise ValueError("Fresh 48-receipt verification does not equal the official readout")
    seeds = primary["ppo_seeds"]
    blocks = []
    all_pairs = {ref: [] for ref in REFERENCES}
    expected_steps = list(range(0, 5251, 525))
    all_receipts = {}
    for block in primary["blocks"]:
        panel, source = block["target"], block["source_method"]
        data = {}
        for seed in seeds:
            for arm in ARMS:
                directory = formal / panel / panel / "portfolio_5stocks/W1/seed_42" / source / "generated" / f"ppo_{seed}" / arm
                curve = read_json(directory / "learning_curve.json")
                result = read_json(directory / "result.json")
                points = curve["points"]
                if [p["training_steps"] for p in points] != expected_steps:
                    raise ValueError("Inconsistent validation step grid")
                values = [p["validation_sharpe"] for p in points]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("Nonfinite validation Sharpe")
                data[seed, arm] = (values, curve["normalized_validation_sharpe_auc"],
                                   result["test_metrics"]["test_sharpe"])
                receipt = directory / "completed.json"
                all_receipts[receipt.relative_to(formal).as_posix()] = file_sha256(receipt)
        dispersion = {arm: stdev(data[s,arm][2] for s in seeds) for arm in ARMS}
        comparisons = {}
        for ref in REFERENCES:
            pairs = []
            for s in seeds:
                shaped, base = data[s,"pbir"], data[s,ref]
                values = [a-b for a,b in zip(shaped[0], base[0])]
                delta = shaped[1] - base[1]
                reconstructed = mean((a+b)/2 for a,b in zip(values, values[1:]))
                if not math.isclose(reconstructed, delta, rel_tol=1e-9, abs_tol=1e-10):
                    raise ValueError("Pointwise trapezoid integral differs from the paired AUC")
                pairs.append({"ppo_seed": s, "paired_validation_sharpe": values,
                              "paired_auc": delta, "paired_final_test_sharpe": shaped[2]-base[2]})
            all_pairs[ref].extend(pairs)
            comparisons[ref] = {"pairs": pairs, "auc": paired_stats([p["paired_auc"] for p in pairs]),
                                "validation_curve": [mean(p["paired_validation_sharpe"][i] for p in pairs)
                                                     for i in range(len(expected_steps))],
                                "test_sd_difference": dispersion["pbir"] - dispersion[ref]}
        blocks.append({"panel": panel, "function_source": source, "test_sharpe_seed_sample_sd": dispersion,
                       "comparisons": comparisons})
    overall = {}
    for ref, pairs in all_pairs.items():
        auc = paired_stats([p["paired_auc"] for p in pairs])
        official_means = primary["overall_arm_means"]
        expected_auc = official_means["pbir"]["validation_sharpe_auc"] - official_means[ref]["validation_sharpe_auc"]
        if not math.isclose(auc["mean"], expected_auc, abs_tol=1e-10):
            raise ValueError("Overall paired validation AUC disagrees with the official readout")
        overall[ref] = {"auc": auc,
                        "blocks_with_positive_mean_auc": sum(b["comparisons"][ref]["auc"]["mean"]>0 for b in blocks),
                        "checkpoint_validation_sharpe": [paired_stats([p["paired_validation_sharpe"][i] for p in pairs])
                                                         for i in range(len(expected_steps))],
                        "test_sd_difference": paired_stats([b["comparisons"][ref]["test_sd_difference"] for b in blocks])}
    return {"verified_runs": primary["verified_runs"], "matched_quartets": len(all_pairs["zero"]),
            "inputs": {"formal_root": formal.relative_to(PROJECT).as_posix(),
                       "official_readout_sha256": file_sha256(primary_file), "receipt_sha256": all_receipts},
            "steps": expected_steps, "ppo_seeds": seeds, "validation_scored_sessions": 42,
            "test_scored_sessions": primary["test_scored_days"], "blocks": blocks, "overall": overall,
            "mean_within_block_test_sharpe_seed_sd": {
                a: mean(b["test_sharpe_seed_sample_sd"][a] for b in blocks) for a in ARMS},
            "estimands": {"validation_auc": "Trapezoid area under validation Sharpe against training steps, divided by 5250. Paired PBIR minus each reference; four blocks and three seeds equally weighted.",
                          "test_sd": "Sample SD (ddof=1) of final test Sharpe across three PPO seeds within each panel and frozen function. Average four SDs with equal block weights."}}


def draw(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for ax, ref, title in zip(axes, REFERENCES, ("PBIR minus zero auxiliary", "PBIR minus scale-matched direct")):
        ax.axhline(0, lw=1, color="#858585")
        for block, color in zip(report["blocks"], colors):
            label = block["panel"][-1] + " / " + ("GIFT" if block["function_source"] == "pure_gift" else "PBIR")
            ax.plot(report["steps"], block["comparisons"][ref]["validation_curve"], color=color,
                    linestyle="-" if block["panel"] == "holdout_A" else "--", label=label, lw=1.3)
        ax.plot(report["steps"], [v["mean"] for v in report["overall"][ref]["checkpoint_validation_sharpe"]],
                label="Four-block mean", marker="o", markersize=3.5, lw=2.3, color="#202428")
        ax.set(xlabel="Training environment steps", title=title, xticks=report["steps"][::2])
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Paired validation Sharpe difference")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(bottom=.23, top=.90, left=.09, right=.98, wspace=.09)
    fig.savefig(HERE / "paired_validation_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    result = build(PROJECT / "results/revision_20261204/colab_holdout_complete")
    dest = HERE / "holdout_learning.json"
    if dest.exists() and read_json(dest) != result:
        raise SystemExit("Existing readout differs; inspect the inputs before publishing")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(result)
    for name, values in result["overall"].items():
        print(name, values["auc"], values["test_sd_difference"], flush=True)
    print("Mean within-block seed SD", result["mean_within_block_test_sharpe_seed_sd"])
