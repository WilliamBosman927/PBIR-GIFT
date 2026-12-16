# PBIR-GIFT
Potential-based intrinsic reward shaping for LLM-guided financial reinforcement learning

## Resume D2 and prepare matched D1 windows

Use the [single-T4 queue guide](configs/revision/D2_单卡并行与验收.md) to recover verified outputs. Up to two separate workers can process different windows on one Tesla T4. For an interrupted window, the scheduler can pair its remaining tasks with two fresh windows. It retains the original order within each window and leaves the frozen training engine unchanged. The timing report distinguishes observed task durations from projected time.

The [matched-panel guide](configs/revision/D1_D2_同步验收.md) explains D1's independent generation, the per-window intake and the synchronized comparison. The joint report checks all six windows by default. Both panels share the same date draws.

    python -m pytest -q tests/test_d2_parallel_queue.py tests/test_d2_queue_status.py tests/test_d1_parallel.py tests/test_matched_panel_readout.py
    python scripts/build_d2_handoff_v15.py

Tests requiring private inputs skip when those inputs are absent. The ZIP contains code, tests and protocols. Keep data, runnable notebooks and all outputs in private storage and keep credentials in Colab Secrets. Check changed sources against REVISION_SHA256.json and the original release against SHA256SUMS. The original [license notice](LICENSE_SELECTION_REQUIRED.md) still applies.

## D2 evaluation and replication

The [D2 runbook](configs/revision/D2_六窗运行.md) covers the two sources, four reward arms, three PPO seeds, and six retrospective windows. It includes the T4 batch builder, receipt checks, paired date intervals, learning diagnostics, and fixed-target fee analysis. The D2 market inputs, model responses and private notebooks stay outside this code update.

For an offline check of the task counts, run `python scripts/d2_run.py plan --scope full`. For the historical stock split study, the verified 288-run archive can be analyzed with `python bootstrap_revision_sensitivity.py PATH_TO_ARCHIVE`.

## Reward mechanism experiments

The [four-arm protocol](REWARD_MECHANISM_EXPERIMENTS.md) provides training, validation and paired analysis commands. It replays fixed functions from a local Stage B run archive or an exported interface directory. It also supports a hand-designed score, a disjoint portfolio and alternative transaction-cost accounting.

批量检查、先导训练、全量训练和配对汇总见[实验运行指南](实验运行指南.md)。

## 拆股与六股留出实验

拆股敏感性实验在六个历史组合–窗口上运行 288 次。新股票检验在两个不重合的六股组合上运行 48 次。两项实验各用三枚 PPO 种子、两份冻结函数和四种奖励。完整选股规则、时期与主指标见[修订实验协议](configs/revision/实验协议.md)。

在仓库根目录安装 `requirements.txt`。将已有的冻结输入包中的 `evidence/mechanism_sources/` 按原结构放入仓库，或将完整 Stage B 归档置于 `results/stage_b_final/`。复核原实验时将私有行情快照放在 `data/revision/`。如果需要重新取数，运行 `python scripts/prepare_revision_holdout.py --download`。不同时间获取的行情可能随供应商修订；保存本次输出的来源清单和 SHA-256。使用相同缓存时，省略 `--download` 可离线重建并核对文件。

```bash
python run_revision_experiments.py sensitivity check
python run_revision_experiments.py holdout check
python run_revision_experiments.py sensitivity run --batch 1
python run_revision_experiments.py sensitivity run --batch 2
python run_revision_experiments.py holdout run
python run_revision_experiments.py sensitivity run
```

前两批在同一函数和种子上配对比较原观测与拆股校正观测。整组 `run` 会核验并复用已完成的回执。工程测试可使用 `python -m pytest -q tests/test_expanded_replay.py tests/test_split_adjustment.py`，测试会在临时目录生成行情和函数。正式汇总位于 `results/revision_20261204/formal/`。

Colab 用户将已有的私有 `PBIR_colab_runtime.zip` 和 `PBIR_colab_inputs.zip` 放入本地 `output/`，准备好上述行情后运行 `python scripts/build_revision_colab.py`。生成的 T4 笔记本内嵌运行输入，应保存在非共享 Drive。使用 `python scripts/build_revision_colab.py --help` 查看恢复训练与提取已核验批次的方法。
