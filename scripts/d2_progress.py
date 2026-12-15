"""Accumulate a chronological prefix of complete D2 windows without optional stopping.

The resampling kernel also accepts a second already verified panel for paired
comparisons after D1 is completed. This CLI reads the frozen D2 study only.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_d2_colab import sha, stash
from scripts.d2_intervals import CONTRASTS, calculate, load, sr
from scripts.d2_study import PLAN
from scripts.d2_window_stats import benchmarks, contrasts, verified_panel

KEYS = (*CONTRASTS, "pbir_minus_direct", "matched_minus_direct", "source_effect")
TITLES = ("完整流程 PBIR 减 GIFT", "同函数 PBIR 减零辅助", "同函数 PBIR 减匹配直接",
          "同函数 PBIR 减直接", "同函数匹配直接减直接", "函数和规则来源项")


def effect_means(scores):
    """Average paired contrasts after scoring each strategy. Preserve leading axes."""
    data = contrasts(scores)
    out = np.stack([data[k].reshape(scores.shape[:-4]+(-1,)).mean(axis=-1) for k in KEYS], axis=-1)
    np.testing.assert_allclose(out[..., 0], out[..., 3]+out[..., 5], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out[..., 3], out[..., 2]+out[..., 4], rtol=0, atol=1e-10)
    return out


def validate_calendar(entries):
    """Each entry has one or two (dates, fitted daily paths) tuples, in D2, D1 order."""
    if not entries or len(entries[0]) not in (1,2):
        raise ValueError("One or two panels required per window")
    last = None
    count = 0
    for groups in entries:
        if len(groups) != len(entries[0]):
            raise ValueError("Unequal panel coverage")
        days = tuple(groups[0][0])
        if (not days or tuple(sorted(set(days))) != days
                or (last is not None and days[0] <= last)):
            raise ValueError("Overlapping, repeated or unordered dates")
        for calendar, panel in groups:
            if tuple(calendar) != days:
                raise ValueError("Paired panels must use the same dates in the same order")
            if panel.shape != (3,3,2,4,len(days)) or not np.isfinite(panel).all():
                raise ValueError("Incomplete return panel")
        last = days[-1]
        count += len(days)
    return count


def block_estimates(entries, length, reps, seed):
    """One circular date draw for every policy in both panels; separate draws across windows."""
    n_dates = validate_calendar(entries)
    if length <= 0 or reps < 2 or any(len(row[0][0]) < length for row in entries):
        raise ValueError("Invalid resampling settings")
    p = len(entries[0])
    rng = np.random.default_rng(seed)
    means = np.empty((len(entries), p, len(KEYS)))
    boot = np.zeros((reps, p, len(KEYS)))
    for i, groups in enumerate(entries):
        panel = np.stack([g[1] for g in groups])
        means[i] = effect_means(sr(panel))
        n = panel.shape[-1]
        for offset in range(0, reps, 12):
            batch = min(12, reps - offset)
            start = rng.integers(n, size=(batch, (n+length-1)//length))
            days = ((start[..., None] + np.arange(length)) % n).reshape(batch,-1)[:, :n]
            scores = np.moveaxis(sr(panel[..., days]), -1, 0)
            boot[offset:offset+batch] += effect_means(scores)
    boot /= len(entries)
    names = ("D2",)
    if p == 2:
        means = np.concatenate((means, (means[:,0]-means[:,1])[:,None,:]), axis=1)
        boot = np.concatenate((boot, (boot[:,0]-boot[:,1])[:,None,:]), axis=1)
        names = ("D2","D1","D2_minus_D1")
    estimates = {}
    for j, panel in enumerate(names):
        stats = {}
        for k,key in enumerate(KEYS):
            seq = means[:,j,k]
            stats[key] = dict(mean=float(seq.mean()), positive_windows=int(np.sum(seq>0)),
                              by_window=seq.tolist(), interval=np.quantile(boot[:,j,k],[.025,.975]).tolist(),
                              omit_one_window=[float(np.delete(seq,i).mean()) for i in range(len(seq))]
                                              if len(seq)>1 else [])
        estimates[panel] = stats
    return dict(common_dates=n_dates, windows=len(entries), estimates=estimates)


def check_sequence(names, plan, require_all):
    w = plan["windows"]
    if not names or names != w[:len(names)]:
        raise ValueError("Use consecutive complete windows beginning with W1")
    if require_all and names != w:
        raise ValueError("Final inference requires all six complete windows")


def gather(roots, require_all=False):
    plan = json.loads(PLAN.read_bytes())
    roots = [p.resolve() for p in roots]
    names = [json.loads((r/"assembly.json").read_bytes())["scope"].upper() for r in roots]
    check_sequence(names, plan, require_all)
    profiles, entries, seen, fingerprints, independent = [], [], set(), set(), []
    cfg = plan["analysis"]
    for w, root in zip(names, roots):
        info, cube, original, ids, spec = verified_panel(root,w)
        if len(benchmarks(root,spec,info["runtime"])) != 8:
            raise ValueError("Missing independent baseline")
        if seen.intersection(ids):
            raise ValueError("A provider response was reused across windows")
        seen.update(ids)
        fingerprints.add(json.dumps(info["runtime"],sort_keys=True))
        if (len(fingerprints)!=1 or info["model"]!=plan["llm"]["model"]
                or info["tickers"]!=plan["panels"]["D2"]):
            raise ValueError("Inconsistent model, universe or runtime")
        # Verify the archived per-window outputs independently before aggregation.
        z, hashes = load(root,w.lower())
        if hashes != original["verified_result_sha256"]:
            raise ValueError("Window inputs changed")
        point = effect_means(sr(cube))
        np.testing.assert_allclose(point[:len(CONTRASTS)], [original["point"][k] for k in CONTRASTS],
                                   rtol=0, atol=1e-10)
        independent.extend(z)
        days = info["scored_dates"]
        entries.append([(days,cube)])
        profiles.append(dict(window=w,start=days[0],end=days[-1],days=len(days),paths=72,unique_responses=len(ids),
                             trained_candidates=sum(s["trained"] for s in info["sources"]),
                             assembly_sha256=sha((root/"assembly.json").read_bytes()),
                             date_report_sha256=sha((root/"reports"/w.lower()/"paired_date_block_intervals.json").read_bytes())))
    count = validate_calendar(entries)
    complete = names == plan["windows"]
    if complete and count != 629:
        raise ValueError("Incorrect complete calendar")
    estimates = {}
    for b in (cfg["bootstrap_block"], *cfg["sensitivity"]):
        boot = block_estimates(entries,b,cfg["replicates"],cfg["bootstrap_seed"])["estimates"]["D2"]
        point, ci = calculate(independent,b,cfg["replicates"],cfg["bootstrap_seed"])
        for i,k in enumerate(CONTRASTS):
            np.testing.assert_allclose([boot[k]["mean"],*boot[k]["interval"]],[point[i],*ci[i]],
                                       atol=1e-10,rtol=0)
        estimates[str(b)] = boot
    return dict(stage="complete" if complete else "interim", windows=names, common_dates=count, paths=72*len(names),
                pending=plan["windows"][len(names):], unique_responses=len(seen), inputs=profiles,
                protocol=cfg,model=info["model"],tickers=info["tickers"],runtime=info["runtime"],effects=estimates)


def brief(out):
    data = out["effects"]["10"]
    status = "六窗已齐" if not out["pending"] else "阶段记录"
    lines = [f'# D2 {status}　{"、".join(out["windows"])}', '',
             f'纳入 {out["paths"]} 条正式四臂路径，覆盖 {out["common_dates"]} 个不同计分日。'
             '先对各策略计算净测试 Sharpe，再对同窗配对差与各窗均值依次等权平均。']
    if out["pending"]:
        lines.extend(["", "尚缺 " + "、".join(out["pending"]) + "。以下为按既定顺序完成的窗口，不用于提前停止、改参数或替代六窗结果。"])
    lines.extend(["", "| 窗口 | 实际计分期间 | 天数 | 完整流程差 | 相对零辅助 | 相对匹配直接 |",
                  "|---|---|---:|---:|---:|---:|"])
    for i,row in enumerate(out["inputs"]):
        vals = " | ".join(f'{data[k]["by_window"][i]:+.3f}' for k in CONTRASTS)
        lines.append(f'| {row["window"]} | {row["start"]} 至 {row["end"]} | {row["days"]} | {vals} |')
    lines.extend(["","| 对照 | 等窗均差 | 正向窗口 | 10 日区间 | 5 日区间 | 20 日区间 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label,k in zip(TITLES,KEYS):
        x = data[k]
        cis = " | ".join("[{:+.3f}, {:+.3f}]".format(*out["effects"][b][k]["interval"])
                         for b in ("10","5","20"))
        lines.append(f'| {label} | {x["mean"]:+.3f} | {x["positive_windows"]} / {len(out["windows"])} | {cis} |')
    lines.extend(["", "各窗独立抽取循环日期区块，同一窗内所有方法、入选函数和 PPO 种子共享抽样日期。"
                  "每个区间为 5,000 次重抽得到的点态 95% 区间，固定已训练的策略和已观察到的窗口。"
                  "这些区间没有校正在多个中期节点反复查看的影响。","",
                  "每窗完整流程差有 9 对，每类同函数机制对照有 18 对。D1 历史记录未并入。"
                  "独立时间长度按实际计分日期统计。", "", "[输入摘要、逐窗差和逐一留窗结果](progress.json)"])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=Path, nargs="+", required=True)
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = gather(args.roots, args.require_all)
    target = args.output / ("through_" + result["windows"][-1].lower())
    stash(target/"progress.json",(json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    (target/"progress.md").write_text(brief(result),encoding="utf-8")
    print("D2", result["stage"], result["paths"], "paths,", result["common_dates"], "dates in", target)
