"""Build an auditable numeric appendix and figures for one completed D2 window."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, ticker

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_d2_colab import ARMS, FUNCTION_SEEDS, SEEDS, SETS, stash
from d2_window_stats import intake

NAMES = dict(end_to_end="完整流程　PBIR − GIFT",
             pbir_minus_zero="同函数　PBIR − 零辅助",
             pbir_minus_matched_direct="同函数　PBIR − 匹配直接",
             pbir_minus_direct="同函数　PBIR − 直接",
             matched_minus_direct="同函数　匹配直接 − 直接",
             direct_minus_zero="同函数　直接 − 零辅助",
             matched_minus_zero="同函数　匹配直接 − 零辅助",
             source_effect="函数来源项", source_interaction="来源和奖励模式的交互差")
A = dict(zero="零辅助", direct="直接奖励", matched_direct="匹配尺度直接奖励", pbir="PBIR",
         ppo_matched="同预算 PPO", equal_weight="等权")
S = dict(pure_gift="直接来源", pbir="PBIR 来源")
C = dict(zero="#637083", direct="#AE5126", matched_direct="#3861AA", pbir="#007865")
INK, MID, EDGE = "#172E42", "#4F6575", "#DCE6EA"


def f(x):
    return f"{x:+.3f}".replace("-", "−")


def ci(z):
    return f"[{f(z[0])}, {f(z[1])}]"


def triplet(v):
    return " / ".join(f(x) for x in v)


def table(columns, rows):
    out = ["| " + " | ".join(columns) + " |",
           "|---|" + "---:|" * (len(columns)-1)]
    for values in rows:
        if len(values) != len(columns):
            raise ValueError("Unequal table width")
        out.append("| " + " | ".join(map(str, values)) + " |")
    return "\n".join(out)


def tables(folder):
    files = ("units", "paired_differences", "paired_diagnostics", "within_function_seed_sd",
             "fixed_path_differences", "validation_points")
    frames = {k:pd.read_csv(folder/(k+".csv")) for k in files}
    if [len(frames[k]) for k in files] != [76, 99, 81, 25, 792, 825]:
        raise ValueError("Incomplete diagnostic table")
    return frames


def summaries(info, frames):
    z = info["stats"]
    units = frames["units"]
    group = units[units.arm.isin(ARMS)]
    if group.groupby(["function_seed","source","arm"]).size().tolist() != [3]*24:
        raise ValueError("Incomplete three-seed groups")
    def native(source, arm):
        return units[(units.source == source) & (units.arm == arm)]
    methods = {"PBIR 完整流程":native("pbir","pbir"),"GIFT 完整流程":native("pure_gift","direct"),
               "同预算 PPO":units[units.arm=="ppo_matched"],"等权":units[units.arm=="equal_weight"]}
    for key, g in pd.DataFrame(info["baselines"]).groupby("method"):
        methods[key] = g
    baselines = []
    for method, g in methods.items():
        sd = f"{g.sharpe.std():.3f}" if len(g)>1 else "—"
        baselines.append([method, len(g), f"{g.sharpe.mean():.4f}", sd,
                          f"{g.total_return_pct.mean():.2f}%", f"{g.max_drawdown_pct.mean():.2f}%",
                          f"{100*g.mean_daily_turnover.mean():.2f}%"])
    curves = frames["paired_diagnostics"]
    costs = frames["fixed_path_differences"]
    differences = frames["paired_differences"]
    outcomes, diagnostics, fees = {}, {}, {}
    for key in ("end_to_end", "pbir_minus_zero", "pbir_minus_matched_direct", "pbir_minus_direct"):
        label = "end_to_end_pbir_minus_gift" if key == "end_to_end" else key
        p = differences[differences.contrast == label]
        if len(p)!=z[key]["n"] or not np.isclose(p.sharpe.mean(),z[key]["mean"]):
            raise ValueError("Mismatch between daily records and paired ledger")
        outcomes[key] = {k:float(p[k].mean()) for k in
                         ("sharpe","total_return_pct","max_drawdown_pct","mean_daily_turnover","validation_sharpe_auc")}
        d = curves[curves.contrast == label]
        diagnostics[key] = {m:dict(mean=float(d[m].mean()), smaller=int((d[m]<0).sum()),
                                    larger=int((d[m]>0).sum()), count=len(d))
                            for m in ("validation_sharpe_auc","value_rmse_discounted_return","raw_advantage_variance")}
        q = costs[costs.contrast == label]
        fees[key] = {b:{str(bp):float(k.sharpe.mean()) for bp,k in v.groupby("bp")}
                     for b,v in q.groupby("basis")}
    dispersions = frames["within_function_seed_sd"].groupby("arm").test_sharpe_sd.mean().to_dict()
    return dict(baselines=baselines, differences=outcomes, diagnostics=diagnostics,
                mean_seed_sd=dispersions, fixed_path=fees)


def appendix(info, frames, extra):
    w, days, z, rows = info["window"], info["scored_dates"], info["stats"], info["sources"]
    validation_n = frames["validation_points"]["validation_scored_steps"].unique().tolist()
    steps = int(frames["validation_points"].training_steps.max())
    if len(validation_n) != 1:
        raise ValueError("Inconsistent validation segment")
    result = [f"# D2 {w} 统计附录",
        f"{days[0]} 至 {days[-1]} 共 {len(days)} 个计分日，股票为 {', '.join(info['tickers'])}。"
        f"每条 PPO 路径训练 50 回合，共 {steps:,} 步。每隔 5 回合用同一段 {validation_n[0]} 个计分日验证，含初始状态共 11 个点。",
        "## 一　净测试 Sharpe 配对差",
        "每项差值均为表中左侧减右侧。标准差描述配对差的离散程度。区间固定入选函数、拟合策略和观察时期，用 10 日循环区块同步抽取所有路径的日期，5,000 次，随机种子 20261210。",
        table(["比较", "均值", "标准差", "中位数", "正差 / 配对", "点态 95% 区间"],
              [[name, f(z[k]["mean"]), f'{z[k]["sd"]:.3f}', f(z[k]["median"]),
                f'{z[k]["positive"]} / {z[k]["n"]}', ci(z[k]["interval"]["10"])] for k,name in NAMES.items()]),
        "年化 Sharpe 采用净日收益均值除以总体标准差，再乘 √252。完整流程按生成种子和 PPO 种子配对。"
        "同函数差固定特征和规则，覆盖两个选函数来源。先在每条路径上算 Sharpe，再平均配对差。"
        "函数来源项取 PBIR、直接奖励两臂各自的跨来源差，再平均。它与同函数 PBIR 减直接奖励之和等于完整流程差。"
        "交互差取 PBIR 来源内的模式差减去直接来源内的模式差。分解只作描述。",
        "## 二　区块长度与敏感性",
        table(["比较", "5 日 95% 区间", "10 日 95% 区间", "20 日 95% 区间", "近似 p", "Holm p"],
              [[name, *[ci(z[k]["interval"][b]) for b in ("5","10","20")],
                *([f'{z[k][p]:.4f}' for p in ("p","holm")] if "p" in z[k] else ["—","—"])]
               for k,name in list(NAMES.items())[:4]]),
        "区块重抽假定窗内局部相关结构可近似重现。序列短，非平稳及区块边界都会影响覆盖率。"
        "9 对或 18 对共享市场，不能按独立样本做 t 检验。探索性双侧检验以平均净 Sharpe 差为效应量，"
        "在 10 日区块下统计重抽差偏离原均值的绝对值达到原均值绝对值的次数，分子和分母各加 1。"
        "对完整流程和两项预设机制比较共三项做窗内 Holm 校正。区间未作多重校正，跨窗口多次查看也未校正。"
        "p 值仅作补充，未对重新生成或重新训练的总体效果做显著性推断。区间跨零无法证明等效。",
        "## 三　检查个别种子的影响",
        table(["对比", "按生成种子 42 / 123 / 456", "按 PPO 种子 11 / 29 / 47", "逐一去掉一个生成种子"],
              [[NAMES[k], triplet(v["by_generation"]), triplet(v["by_ppo"]),
                triplet([(sum(v["by_generation"])-x)/2 for x in v["by_generation"]])]
               for k,v in z.items() if k in list(NAMES)[:4]]),
        table(["生成种子", "PPO 11", "PPO 29", "PPO 47", "完整流程均差"],
              [[i, *[f(x) for x in a], f(np.mean(a))] for i,a in zip(FUNCTION_SEEDS,z["end_to_end"]["values"])]),
        "## 四　生成、筛选和尺度校准",
        f'每个来源 5 轮，每轮 3 份代码和 1 组风险规则。使用 {info["model"]}。保留 {sum(s["responses"] for s in rows)} 份模型响应、'
        f'{sum(s["trained"] for s in rows)} 份候选训练结果及 {sum(s["failure_records"] for s in rows)} 条调用或训练失败记录。响应数不代表 API 账单。',
        table(["生成种子与来源","训练 / 15","无效代码","因规则跳过","入选轮 / 槽","筛选期 Sharpe","直接 SD","PBIR SD","乘数"],
              [[str(r["function_seed"])+" "+S[r["source"]], r["trained"], r["invalid_code"], r["skipped_rules"],
                f'{r["round"]} / {r["slot"]}', f'{r["train_sharpe"]:.3f}',
                *[f'{r["calibration"][k]:.4f}' for k in ("direct_std","pbir_std","direct_scale")]] for r in rows]),
        f'尺度只用训练段 {rows[0]["calibration"]["n_transitions"]} 次转移拟合，未用验证或测试收益。匹配标准差不会同时匹配均值、时间相关或单日极值。']
    dr = []
    for r in rows:
        for a in ARMS:
            u = frames["units"]
            g = u[(u.function_seed == r["function_seed"]) & (u.source == r["source"]) & (u.arm == a)].sort_values("ppo_seed")
            dr.append([str(r["function_seed"])+" "+S[r["source"]], A[a], triplet(g.sharpe),
                       f"{g.sharpe.mean():.3f} ± {g.sharpe.std():.3f}", f"{g.total_return_pct.mean():.2f}%",
                       f"{g.max_drawdown_pct.mean():.2f}%", f"{g.validation_sharpe_auc.mean():.3f}"])
    result += ["## 五　完整策略与独立基线", table(["方法", "条数","净 Sharpe","SD","累计收益","最大回撤","日均单边换手"],extra["baselines"]),
        "绝对收益和回撤按各路径净收益计算后取平均。SD 为各条结果的样本标准差，单条策略留空。"
        "技术指标和 XGBoost 的记录包含逐日净收益与汇总换手，未保存逐日目标权重，所以不进入固定持仓费用重算。",
        "## 六　每份函数的四臂结果", table(["来源","奖励","Sharpe 11 / 29 / 47","均值 ± SD","收益","回撤","验证面积"],dr),
        "## 七　学习曲线与费用",
        table(["比较","验证面积差","价值 RMSE 差","RMSE 较小","优势方差差","方差较小"],
              [[NAMES[k], f(t["validation_sharpe_auc"]["mean"]), f'{t["value_rmse_discounted_return"]["mean"]:+.5g}',
                f'{t["value_rmse_discounted_return"]["smaller"]} / {z[k]["n"]}',f'{t["raw_advantage_variance"]["mean"]:+.5g}',
                f'{t["raw_advantage_variance"]["smaller"]} / {z[k]["n"]}'] for k,t in extra["diagnostics"].items()]),
        "验证面积采用梯形积分后除以总训练步数。价值误差和标准化前的优势方差先在 50 次更新内取平均。"
        "各臂价值目标包含各自的奖励，数值较小无法单独证明预测投资收益更准。",
        "每份入选函数内三个 PPO 种子的测试 Sharpe 样本标准差，再对六份函数取平均。" +
        "、".join(f'{A[k]} {extra["mean_seed_sd"][k]:.3f}' for k in ARMS) + "。",
        table(["比较","计费口径","0 bp","5 bp","10 bp","20 bp"],
              [[NAMES[k],"相邻目标" if b=="previous_target" else "价格漂移后", *[f(v[str(j)]) for j in (0,5,10,20)]]
               for k,q in extra["fixed_path"].items() for b,v in q.items()]),
        "主口径取相邻目标权重差的绝对值之和的一半，费率为 0.1%。另一口径先按当日复权收益更新权重，再对交易前净值扣费。"
        "两者都固定原目标路径，只反映机械费用影响，未用新费率重新训练。",
        "## 八　复核入口",
        f'[验收清单](../analysis_input/assembly.json) · [配对明细](../analysis_input/reports/{w.lower()}/paired_differences.csv) · '
        f'[诊断记录](../analysis_input/reports/{w.lower()}/paired_diagnostics.csv) · [可机读统计](summary.json)',
        f'验收清单 SHA-256 为 `{info["assembly_sha256"]}`。']
    return "\n\n".join(result) + "\n"


def save_figure(fig, directory, name):
    for ext in ("pdf", "png"):
        fig.savefig(directory / (name + "." + ext), dpi=175, facecolor="white",
                    metadata={"CreationDate":None, "ModDate":None} if ext == "pdf" else {})
    plt.close(fig)


def figures(info, frames, directory):
    directory.mkdir(parents=True, exist_ok=True)
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "WenQuanYi Micro Hei")
                 if n in available), None)
    if not font:
        raise RuntimeError("A Chinese font is required for these figures")
    plt.rcParams.update({"font.family":font,"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "axes.unicode_minus":False,"xtick.color":MID,"ytick.color":INK,"text.color":INK})
    w, z = info["window"], info["stats"]
    fig = plt.figure(figsize=(10.8, 5.55))
    ax = fig.add_axes([.32,.20,.40,.58])
    fig.text(.045,.922,f"D2   /   {w}      净测试 Sharpe 的配对差", fontsize=17, weight="bold")
    fig.text(.046,.842,"圆点为平均差，横线为同步抽取交易日得到的 95% 区间。正值表示 PBIR 较高。",color=MID,fontsize=10.7)
    ax.axvline(0,color=INK,lw=1.0)
    ax.grid(axis="x",color=EDGE)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=9)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    names = list(NAMES)[:4]
    for i,k in enumerate(names):
        row = z[k]
        y = 3-i
        lo, hi = row["interval"]["10"]
        ink = C["pbir"] if i==0 else C["direct"] if i==3 else C["matched_direct"]
        ax.plot([lo,hi],[y,y],lw=2.6,color=ink,solid_capstyle="round")
        ax.plot(row["mean"],y,"o",ms=10,color=ink,markeredgecolor="white",markeredgewidth=1.3)
        ax.text(1.075,y,f(row["mean"]),ha="left",va="center",color=ink,fontsize=11,weight="bold",transform=ax.get_yaxis_transform())
        ax.text(1.26,y,ci([lo,hi]),ha="left",va="center",color=MID,fontsize=9.6,transform=ax.get_yaxis_transform())
    ax.set_yticks([3,2,1,0],labels=[NAMES[k] for k in names])
    ax.set_ylim(-.46,3.46)
    ax.margins(x=.09)
    ax.set_xlabel("年化 Sharpe 差",color=MID,labelpad=10)
    fig.text(.045,.044,f"完整流程 9 对，同函数比较各 18 对。共用 {len(info['scored_dates'])} 个计分日。10 日循环区块，5,000 次重抽，固定训练结果。",fontsize=9.5,color=MID)
    save_figure(fig,directory,"paired")

    fig = plt.figure(figsize=(10.8, 6.0))
    fig.text(.046,.916,f"D2   /   {w}      控制奖励幅度后，各函数的结果",fontsize=17, weight="bold")
    fig.text(.047,.844,"同一份函数、规则和 PPO 种子下，PBIR 减去匹配尺度直接奖励的净测试 Sharpe。",fontsize=10.7,color=MID)
    ax = fig.add_axes([.242,.19,.60,.565])
    vals = np.asarray(z["pbir_minus_matched_direct"]["values"]).transpose(2,0,1).reshape(6,3)
    ax.axhspan(-.51,2.5,color="#EFF7F6",zorder=0)
    ax.axvline(0,lw=1,color=INK)
    ax.grid(axis="x",color=EDGE)
    ax.set_axisbelow(True)
    ax.set_ylim(-.49,5.49)
    ax.tick_params(length=0,pad=9)
    for i, row in enumerate(vals):
        y=5-i
        ax.plot([min(row),max(row)],[y,y],color="#CDD8DD",lw=1.6,zorder=2)
        ax.text(1.05,y,f(row.mean()),fontsize=11,weight="bold",transform=ax.get_yaxis_transform(),va="center")
    for j,(seed,color,marker) in enumerate(zip(SEEDS,["#2355A6","#AB501B","#007B71"],("o","s","D"))):
        ax.scatter(vals[:,j], np.arange(5,-1,-1)+.12*(1-j),marker=marker,s=48,c=color,
                   linewidth=.7,edgecolor="white",label=f"PPO {seed}",zorder=3)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.006),ncol=3,frameon=False,handletextpad=.35)
    ax.text(1.05,1.025,"均差",transform=ax.transAxes,color=MID)
    ax.set_yticks(np.arange(5,-1,-1),labels=[f"{S[s]}   /   {seed}" for s in SETS for seed in FUNCTION_SEEDS])
    fig.text(.046,.055,"每行是一份入选函数，三枚标记对应三个 PPO 种子。灰线只标出最小值到最大值。右列为三次配对的均值。",color=MID,fontsize=9.5)
    save_figure(fig,directory,"by_source")

    fig = plt.figure(figsize=(10.8, 5.5))
    fig.text(.046,.917,f"D2   /   {w}      训练中的独立验证表现",fontsize=17, weight="bold")
    fig.text(.046,.842,"每个来源各有 3 份入选函数，每条线为 3 个生成种子 × 3 个 PPO 种子的平均值。两图使用相同纵轴。",color=MID,fontsize=10.4)
    first=None
    for i,src in enumerate(SETS):
        ax=fig.add_axes([.101+.459*i,.24,.385,.492],sharey=first)
        if first is None:
            first=ax
            ax.set_ylabel("验证 Sharpe",color=MID,labelpad=8)
        ax.set_title(S[src],loc="left",pad=11,color=INK,fontweight="bold")
        ax.set_xticks(np.arange(0,51,10))
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color=EDGE)
        ax.set_xlabel("训练回合",color=MID,labelpad=10)
        df=frames["validation_points"]
        for a,style in zip(ARMS,(":", "--","-","-")):
            series=df[(df.source==src)&(df.arm==a)].groupby("episode").validation_sharpe
            if len(series)!=11 or not (series.size()==9).all():
                raise ValueError("Unbalanced validation curve")
            ax.plot(series.mean(),color=C[a],label=A[a],lw=2.4 if a=="pbir" else 1.8,ls=style,
                    marker="o" if a=="pbir" else None,ms=4)
    fig.legend(*first.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.018),ncol=4,frameon=False)
    save_figure(fig,directory,"validation")


def catalog(info, extra):
    w = info["window"]
    s = info["stats"]
    tag = w.lower()
    a = s["pure_gift_pbir_minus_matched_direct"]
    b = s["pbir_pbir_minus_matched_direct"]
    area = extra["differences"]["pbir_minus_matched_direct"]["validation_sharpe_auc"]
    return f"""# D2 {w} 图表索引

## 1　净测试 Sharpe 的配对差

[PNG](figures/paired.png) · [PDF](figures/paired.pdf) · [同步日期区间](../analysis_input/reports/{tag}/paired_date_block_intervals.json) · [全部数字](summary.json)

用于区分端到端比较和同函数机制比较。完整流程均差 {f(s["end_to_end"]["mean"])}，固定函数并匹配幅度后的均差 {f(s["pbir_minus_matched_direct"]["mean"])}。图注应标明每行不同的配对数、净 Sharpe 方向、10 日区块、5,000 次重抽和固定策略条件。阅读时核对零线及区间宽度。横线是点态区间，不覆盖新市场或重新拟合的变异。

## 2　按来源和种子拆开幅度对照

[PNG](figures/by_source.png) · [PDF](figures/by_source.pdf) · [配对明细](../analysis_input/reports/{tag}/paired_differences.csv)

用于识别同一来源下的异质性。直接来源均差 {f(a['mean'])}，PBIR 来源均差 {f(b['mean'])}。图注要交代每行的生成种子与每枚标记的 PPO 种子。检查方向是否由少数策略驱动。灰线显示样本极差，不表示置信区间。

## 3　独立验证曲线

[PNG](figures/validation.png) · [PDF](figures/validation.pdf) · [逐点记录](../analysis_input/reports/{tag}/validation_points.csv)

用于判断测试差能否在训练过程中观察到。PBIR 相对匹配尺度直接奖励的归一化验证面积差为 {f(area)}。图注要交代每个来源的九次训练、每五回合验证和共同纵轴。查看两来源差异、曲线交叉及初始点。每个检查点复用同一段验证行情，曲线上的点不能视为独立样本。
"""


def run(root, window):
    root = root.resolve()
    info = intake(root, window)
    folder = root / "reports" / window.lower()
    frames = tables(folder)
    extra = summaries(info, frames)
    out = root.parent / "readout"
    info["traditional_records"] = info.pop("baselines")
    raw = json.dumps(dict(**info, **extra), ensure_ascii=False, allow_nan=False, indent=2)
    stash(out / "summary.json", (raw + "\n").encode())
    figures(info, frames, out / "figures")
    (out / "stats-appendix.md").write_text(appendix(info, frames, extra), encoding="utf-8")
    (out / "figure-catalog.md").write_text(catalog(info, extra), encoding="utf-8")
    for k in NAMES:
        v = info["stats"][k]
        print(k, format(v["mean"], "+.4f"), ci(v["interval"]["10"]).replace("−","-"),
              v["positive"], "/", v["n"])
    print("Readout:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", required=True, choices=[f"W{i}" for i in range(1,7)])
    p.add_argument("--results-root", type=Path, required=True)
    a = p.parse_args()
    run(a.results_root, a.window)
