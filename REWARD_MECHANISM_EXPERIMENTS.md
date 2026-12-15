# Reward mechanism experiment

This protocol compares four uses of the same frozen financial function. Its first question is whether PBIR changes learning at a fixed PPO budget after controlling for the scale of the direct auxiliary reward. Its second question is whether the result holds for functions selected by either historical pipeline.

## Experimental unit and outcomes

Within a source panel, source window, function-selection seed and source method, use the same feature function, risk rules, PPO settings, market data and PPO seed in all four arms.

| Arm | Auxiliary term |
| --- | --- |
| `zero` | Zero. Keep the revised observation, base reward and risk rules. |
| `direct` | The bounded portfolio-average score at the next date, as in the direct-reward replay. |
| `matched_direct` | The same direct signal multiplied by SD(PBIR) / SD(direct). |
| `pbir` | The configured multiple of the discounted next potential minus the current potential, using the PPO discount and the configured terminal boundary. |

Fit the multiplier on the training path before updating PPO. Use the daily auxiliary terms after the environment's aggregation, terminal handling and clipping. Freeze the multiplier for validation and final testing. Matching standard deviation leaves the signal mean and temporal dependence free to differ. The calibration record reports both standard deviations. A constant direct signal cannot be rescaled to match a variable target.

The learning-efficiency outcome is the trapezoidal area under validation Sharpe against training environment steps, divided by total training steps. Include the untrained policy, scheduled checkpoints and the final checkpoint. Report final held-out Sharpe separately. Inspect the raw, pre-standardization GAE variance and the value predictions' RMSE against discounted rollout returns. The latter uses each arm's shaped reward units. These are training diagnostics. Assess portfolio performance from net market returns.

Use seed-matched differences within each function, then average over PPO seeds within that function. Report direct-selected and PBIR-selected functions separately. Multiple seeds on the same dates share a market history. Keep experimental budgets separate when summarizing.

## Run from the repository root

Install the repository dependencies. With a local copy of the frozen inputs, extract its `evidence/mechanism_sources` directory into the repository root. Alternatively, pass `--source-root /path/to/results/stage_b_final` to read both winning functions directly from the existing complete Stage B tree. The inputs cover two panels, six windows, three function-selection seeds (42, 123, 456) and two source methods. Each manifest links back to the selected Stage B iteration and verifies the generated code and rule file. Cached runs use zero LLM calls.

Inspect a 24-run matrix for one window, one function seed, two sources, four arms and three PPO seeds:

```bash
python run_reward_mechanism.py --dataset portfolio_5stocks --window W1 --function-seeds 42 --ppo-seeds 11 29 47 --dry-run
```

For an end-to-end smoke test, use a separate output directory:

```bash
python run_reward_mechanism.py --dataset portfolio_5stocks --window W1 --function-seeds 42 --ppo-seeds 11 --episodes 1 --every-episodes 1 --results-dir results/mechanism_smoke
python analyze_reward_mechanism.py --results-dir results/mechanism_smoke --expected-ppo-seeds 11
```

For the historical D1/W1 experiment at the frozen 50-episode budget:

```bash
python run_reward_mechanism.py --dataset portfolio_5stocks --window W1 --function-seeds 42 123 456 --ppo-seeds 11 29 47 --results-dir results/reward_mechanism
python analyze_reward_mechanism.py --results-dir results/reward_mechanism --expected-ppo-seeds 11 29 47 --output results/reward_mechanism_summary.json
```

Repeat the training command for `portfolio_5stocks2` and W2 through W6 to populate the full matrix. The full generated-score design contains 864 training runs (2 panels × 6 windows × 3 function seeds × 2 sources × 3 PPO seeds × 4 arms). Reissuing a command checks completed outputs and resumes. Use a separate results directory for a new budget, transaction-cost condition or software revision.

## Chronology and replication

The historical Stage B selection training interval must end before the target replay begins. Within the target window, reserve the second half of trading dates for the final test. Split the first half chronologically, using the first two thirds for PPO training and the remainder for validation. Each segment starts with its own observation warm-up. For D1/W1 the resulting training, validation and test date ranges are 2020-07-01 to 2020-10-28, 2020-10-29 to 2020-12-29 and 2020-12-30 to 2021-06-30. Validation measures learning without selecting or restoring a checkpoint. The final policy is evaluated on the final segment. This validation split changes the historical adaptation budget, so use freshly paired arms for comparisons.

For the hand-designed score add `--score-source manual`. This replaces only the score with a bounded five-day log momentum divided by a risk scale derived from the trailing 20 adjusted closing prices. The generated feature function and risk rules stay fixed. Use the same four arms and PPO seeds for each score source.

For a new target, provide a YAML in the same format as `config_W1.yaml` through `--target-config`. Its data file must contain the target five equities and the target dates. Use `--require-disjoint-tickers --require-unseen-period` to enforce disjointness from both historical panels and a start after the historical W6 period. Freeze the target and split before inspecting returns.

Historical runs use `--turnover-basis previous_target`. To evaluate transaction costs under end-of-day rebalancing, use `--turnover-basis drifted --transaction-cost 0.001` and a dedicated output root. The risk assets first earn the day's return at the previous target weights. The trade then moves from the price-drifted weights to the new target. Vary the fee within a fixed accounting convention and rerun all four arms.

Each completed arm stores its resolved configuration, code and rule fingerprints, calibration (when applicable), a learning curve, daily test returns and a hash receipt. The original Stage A–I evidence and its reported +0.278 Sharpe comparison describe the earlier protocol.
