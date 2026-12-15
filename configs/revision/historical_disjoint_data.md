# 历史不重股 D2 行情准备和验收

本面板单独输出到 `data/revision/historical_disjoint_v1/`。旧 D1、旧 D2、原六窗配置和训练代码均可保持不变。选择结果来自 `historical_disjoint_panel_v1.json`。新 D2 依序为 CSCO、NKE、UNH、XOM、CAT，与旧 D1 的五只股票没有交集。此处替换了三个共享名称，仍使用相同的美国股票市场和历史日期。

## 重建

在项目根目录运行。示例中的 `GENERAL_DATA` 和 `SIX_PANEL_DATA` 分别指向已保存的五个补充行业面板数据目录和六个原行业面板数据目录。仓库无需包含这些输入。命令中的两个 CSV 校验和 JNJ 校验用于核对同一批旧记录的字段口径。

```powershell
$general = $env:GENERAL_DATA
$six = $env:SIX_PANEL_DATA
python scripts/prepare_historical_disjoint_data.py `
  --panel CSCO "$general/portfolio_general_technology.pkl" `
  --panel NKE "$general/portfolio_general_consumer.pkl" `
  --panel UNH "$six/portfolio_healthcare.pkl" `
  --panel XOM "$six/portfolio_energy.pkl" `
  --panel CAT "$six/portfolio_industrials.pkl" `
  --check-source CSCO "$general/csv/portfolio_general_technology.csv" `
  --check-source NKE "$general/csv/portfolio_general_consumer.csv" `
  --check-source JNJ "$six/portfolio_healthcare.pkl"
```

也可向 `--finsaber-csv` 提供已获取的 [FINSABER](https://huggingface.co/datasets/finsaber-team/FINSABER-reproduce) 同字段整表，使用 `--out` 指向另一新目录。程序仍要求保留股的全部字段与旧 D2 精确吻合。此次构建实际使用本地归档面板，未下载整表。不同来源的文件即使产生相同价格，也会生成不同的来源回执。

## 验收

```shell
python scripts/prepare_historical_disjoint_data.py --verify-only
python -m pytest -q -p no:cacheprovider tests/test_historical_disjoint_data.py
```

每个日期必须完整覆盖五个代码，开高低收须满足 OHLC 约束，复权收盘价须为正的有限数，成交量须为正整数。以旧 D1 和旧 D2 的实际日期核对交易日历。没有删除缺失日、补价、换股或改写六窗。程序复用正式代码划分每窗适应、验证和测试，计分区间从测试子段的第 22 个交易日开始。

本次数据含 2019-01-02 至 2023-12-29 的 1,258 个交易日，合计 6,290 个股票日。CSV 与训练使用的 pickle 六字段完全相同，共核验 37,740 个值。两只保留股 XOM、CAT 在独立行业文件和旧 D2 中的 15,096 个字段值全部相同。CSCO、NKE 同时通过同批 CSV 和 pickle 的一致性校验，UNH 来自旧医疗股文件，该文件内的 JNJ 与本项目旧 D2 的记录完全相同。上述交叉比对可以检查转换是否出错，无法独立验证原始供应商的报价。

| 窗口 | 实际计分范围 | 日数 |
|---|---|---:|
| W1 | 2021-02-01 至 2021-06-30 | 105 |
| W2 | 2021-08-04 至 2021-12-31 | 105 |
| W3 | 2022-01-31 至 2022-06-30 | 105 |
| W4 | 2022-08-03 至 2022-12-30 | 105 |
| W5 | 2023-01-31 至 2023-06-30 | 105 |
| W6 | 2023-08-03 至 2023-12-29 | 104 |

原始 OHLC 和成交量保持归档口径，收益计算使用另列 `adjusted_close`。五只股票在 2019–2023 年的发行人拆股历史已核对，拆股事件账为空，各发行人页面记录于 `splits.json`。股息仍可能造成收盘价与复权收盘价不同。所有输入文件、配置文件及产物的 SHA‑256 和每窗计分范围均记录于 `provenance.json`。相同输入可重复构建，已有目录内若有不同字节的同名产物，脚本会停止。
