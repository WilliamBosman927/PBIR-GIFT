"""Exploratory fixed-path audit of cash allocations in a fully verified D2 window.

This does not fit a model. A counterfactual keeps each recorded target cash
fraction and divides its risky budget equally. Never use the target selected
at date t to earn date t's return. The paired paths share all bootstrap dates.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_d2_colab import FUNCTION_SEEDS, SEEDS, sha, stash
from scripts.d2_window_stats import verified_panel
from scripts.d2_diagnostics import reprice
from scripts.d2_intervals import sr
from scripts.d2_evaluate import accepted
from metrics import max_drawdown

LABELS = ("pbir", "pbir_cash", "gift", "gift_cash", "equal")
NAMES = ("PBIR 原路径", "PBIR 现金比例，五股等分", "GIFT 原路径", "GIFT 现金比例，五股等分", "原等权基线")
EFFECTS = ("full", "cash", "pbir_stock", "gift_stock", "relative_stock", "pbir_vs_equal", "gift_vs_equal")
EFFECT_TITLES = ("完整 PBIR 减完整 GIFT", "两条等分路径之差，PBIR 减 GIFT",
                 "PBIR 原路径减自身等分路径", "GIFT 原路径减自身等分路径",
                 "两条原路径相对自身等分路径的差中之差", "完整 PBIR 减等权", "完整 GIFT 减等权")
SCENARIOS = (("previous_target", 10), ("drifted", 10), ("previous_target", 0))


def cash_control(weights):
    w = np.asarray(weights, float)
    if (w.ndim != 2 or w.shape[1] < 2 or not len(w) or not np.isfinite(w).all()
            or np.any(w < 0) or np.any(w > 1) or not np.allclose(w.sum(1), 1, rtol=0, atol=2e-7)):
        raise ValueError("Invalid long-only path")
    n = w.shape[1] - 1
    return np.column_stack([np.repeat((1 - w[:, -1:])/n, n, axis=1), w[:, -1]])


def effects(scores):
    """Last two axes hold the matched seeds and the five strategies."""
    if scores.ndim < 2 or scores.shape[-1] != len(LABELS) or not np.isfinite(scores).all():
        raise ValueError("Invalid score panel")
    p, pc, g, gc, eq = np.moveaxis(scores, -1, 0)
    result = np.stack((p-g, pc-gc, p-pc, g-gc, (p-pc)-(g-gc), p-eq, g-eq), axis=-1)
    np.testing.assert_allclose(result[..., 0], result[..., 1] + result[..., 4], rtol=0, atol=1e-11)
    return result


def compare(paths, block, reps, seed):
    """Resample dates across the panel once per draw, including the single shared equal-weight path."""
    if (paths.ndim != 3 or paths.shape[:2] != (9, len(LABELS)) or block < 1 or block > paths.shape[-1]
            or reps < 2 or not np.isfinite(paths).all() or not np.all(paths[:, 4] == paths[0, 4])):
        raise ValueError("Incomplete daily paths or mismatched equal-weight baseline")
    rng = np.random.default_rng(seed)
    n = paths.shape[-1]
    delta = effects(sr(paths))
    boot = np.empty((reps, len(EFFECTS)))
    for i in range(0, reps, 24):
        b = min(reps-i, 24)
        start = rng.integers(n, size=(b, (n+block-1)//block))
        idx = ((start[..., None] + np.arange(block)) % n).reshape(b,-1)[:, :n]
        boot[i:i+b] = effects(np.moveaxis(sr(paths[..., idx]), -1, 0)).mean(axis=1)
    return {k:dict(mean=float(delta[:, j].mean()), n_above=int((delta[:, j]>0).sum()),
                   ci=np.quantile(boot[:, j],[.025,.975]).tolist(),
                   paired=delta[:, j].tolist()) for j,k in enumerate(EFFECTS)}


def price_returns(spec):
    market = pickle.loads(Path(spec["data"]).read_bytes())
    days = spec["scored_dates"]
    cal = sorted(market)
    i = cal.index(days[0])
    if i == 0 or cal[i:i+len(days)] != days:
        raise ValueError("Missing prior close or scoring date")
    prices = np.array([[market[t]["price"][ticker]["adjusted_close"] for ticker in spec["tickers"]]
                       for t in [cal[i-1], *days]], float)
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("Invalid closing price")
    return np.c_[np.diff(prices,axis=0)/prices[:-1], np.zeros(len(days))]


def replay(r, control, returns, basis, fee):
    start = np.asarray(r["initial_weights"], float)
    w = np.asarray(r["daily_weights"], float)
    if control:
        w = cash_control(w)
    net, turn, cost = reprice(w, start, returns, basis, fee, r["arm"] != "equal_weight" and not control)
    if not control and (basis, fee) == SCENARIOS[0]:
        np.testing.assert_allclose(net, r["daily_returns"], rtol=1e-8, atol=2e-8)
        np.testing.assert_allclose(turn, r["daily_turnover"], rtol=1e-8, atol=2e-8)
    return net, np.array([sr(net), 100*(np.prod(1+net)-1), max_drawdown(net),
                          100*w[:, -1].mean(), 100*turn.mean(), 100*cost.sum()])


def analysis(root, window):
    info, cube, original, _, spec = verified_panel(root, window)
    cfg = info["protocol"]
    returns = price_returns(spec)
    eq = accepted(root/window/"baselines"/"equal_weight")
    pairs = []
    for i, f in enumerate(FUNCTION_SEEDS):
        for j, s in enumerate(SEEDS):
            def row(src, arm):
                return accepted(root/window/"paired"/src/f"seed_{f}"/f"ppo_{s}"/arm)
            p, g = row("pbir","pbir"), row("pure_gift","direct")
            np.testing.assert_array_equal([p["daily_returns"], g["daily_returns"]],
                                          [cube[i,j,1,3],cube[i,j,0,1]])
            pairs.append([(p, False), (p, True), (g, False), (g, True), (eq, False)])
    out = dict(window=window, status="post_hoc_fixed_path_diagnostic",
               assembly_sha256=sha((root/"assembly.json").read_bytes()), protocol=cfg,
               pair_order=[[f,s] for f in FUNCTION_SEEDS for s in SEEDS], dates=spec["scored_dates"],
               scenarios={})
    metrics = ("sharpe","total_return_pct","max_drawdown_pct","average_cash_pct","turnover_pct","sum_cost_pct")
    for basis, fee in SCENARIOS:
        raw = [[replay(r, c, returns, basis, fee) for r,c in pair] for pair in pairs]
        paths = np.asarray([[item[0] for item in row] for row in raw])
        means = np.asarray([[item[1] for item in row] for row in raw]).mean(axis=0)
        stats = compare(paths, cfg["bootstrap_block"], cfg["replicates"], cfg["bootstrap_seed"])
        if (basis,fee) == SCENARIOS[0]:
            np.testing.assert_allclose([stats["full"]["mean"], *stats["full"]["ci"]],
                                       [original["point"]["end_to_end"],
                                        *original["intervals"][str(cfg["bootstrap_block"])]["end_to_end"]],
                                       atol=1e-9,rtol=0)
        out["scenarios"][f"{basis}_{fee}"] = dict(
            averages={k:dict(zip(metrics,row.tolist())) for k,row in zip(LABELS,means)}, effects=stats)
    return out


def render(data):
    panels = list(data["scenarios"].values())
    a = panels[0]
    lines = [f'# D2 {data["window"]}　保留现金比例，五只股票等分', '',
             '本项为查看 W1 结果后设计的补充诊断，不更改主比较或训练。它检验当每日现金比例保持不变时，'
             '各股票之间的主动分配是否带来额外的风险调整表现。', '',
             '每条路径保留交易日收盘时记录的目标现金比例，把其余仓位平均分给五只股票。'
             '前一天持仓赚取当天收益，收盘后根据新权重扣费。所有策略从原始六资产等分状态出发。'
             '干预后的下一期动作仍沿用已保存路径，策略不会对改变后的持仓作出新反应。', '',
             '| 路径 | 净 Sharpe | 累计净收益 | 最大回撤 | 平均目标现金比例 | 日均单边换手 |',
             '|---|---:|---:|---:|---:|---:|']
    for name, x in zip(NAMES, a['averages'].values()):
        lines.append(f'| {name} | {x["sharpe"]:.3f} | {x["total_return_pct"]:.2f}% | '
                     f'{x["max_drawdown_pct"]:.2f}% | {x["average_cash_pct"]:.2f}% | {x["turnover_pct"]:.2f}% |')
    lines.extend(['','每种完整流程包含 9 条策略，等分路径与原路径一一对应。原等权基线始终只有一条。'
                  '下表为各自 Sharpe 之差，原口径按 10 个基点扣费。补充列分别按漂移后持仓计费与免手续费重放。','',
                  '| 比较 | 原口径 | 点态 95% 区间 | 正差 / 9 | 漂移后 | 免手续费 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for name,k in zip(EFFECT_TITLES,EFFECTS):
        x,y,z = [p["effects"][k] for p in panels]
        lines.append(f'| {name} | {x["mean"]:+.3f} | [{x["ci"][0]:+.3f}, {x["ci"][1]:+.3f}] | '
                     f'{x["n_above"]} / 9 | {y["mean"]:+.3f} | {z["mean"]:+.3f} |')
    lines.extend(['','区间按同一窗全部路径同步抽取日期区块，长度 10 日，共 5,000 次，仅反映已拟合策略在本段行情上的日期不确定性。'
                  '这些诊断未做多重检验调整。','',
                  '完整流程差等于两组等分路径之差，加上两组相对自身等分路径的差中之差。'
                  '主动分配同时改变了风险暴露和交易成本。这里不推断现金择时、选股或奖励形式具有独立因果效果。','',
                  '[全部配对结果](cash-check.json) · [复算程序](../../../scripts/d2_cash_replay.py)'])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", required=True, choices=[f"W{i}" for i in range(1,7)])
    p.add_argument("--results-root", required=True, type=Path)
    args = p.parse_args()
    root = args.results_root.resolve()
    data = analysis(root, args.window)
    out = root.parent / "readout"
    stash(out / "cash-check.json", (json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
    (out / "cash-check.md").write_text(render(data),encoding="utf-8")
    print("Verified fixed-path cash comparisons for", args.window, "in", out)
