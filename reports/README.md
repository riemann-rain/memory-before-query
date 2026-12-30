# Learning what to read

[Run the two scenarios](https://riemann-rain.github.io/memory-before-query/lab.html) · [Research map](../docs/research-map.md) · [JavaScript learner](../active_memory/learner.js) · [Back to project](../README.md)

## 从论文到一个可以训练的模型

一次预测只有两次读数。第一次问哪一位，读到 0 和 1 以后分别该去哪里，最后应报多少概率，都从记录中计算。模型不接收正确选址、隐含规则、训练世界的种子或未购买的数值。网页是本地模拟器，生成数据和评分的代码与学习器分开。它有两个可复现的入口。

* **从零找规律**。两台模型都从空白开始。第一台先把预算均匀分给所有信号对，第二台每次直接选择估计损失最小的两步计划。每题只给模型两次读取和一次事后反馈。学习过程中界面会暂停更新，在一批固定的新题上试答，不使用这些答案更新参数。换组能看到单次演示的波动。
* **旧规律变了**。两台模型先用 256 条完整历史学习。后来有两个目标突然换了正反方向，一个模型根据反馈修正，另一个直接沿用旧规律。切换 A、B、C、D 可以看到四个目标分别改变了什么。另一组完全换线的结果也列在下方。

这项工作把原研究里的四个问题接成一段程序。以下是本次实现和对应的边界。

| 原问题 | 在同一模型中实际做了什么 | 保留的假设 |
|---|---|---|
| 目标迟到，摘要要留下什么 | 写入时汇总每个目标与每对输入的联合计数。事后选择目标，不必重放完整历史 | 已知目标列集合。当前摘要支持两读策略，无法回答任意新问题 |
| 第一问没用，为什么还值得问 | 枚举第一次选择，分别对 0 和 1 两个分支优化第二次选择 | 分支深度为两层，观察为二值。没有训练一个通用推理网络 |
| 旧关系何时能借，何时要推翻 | 每个环境、目标分别更新沿用、反向、本地和无信息四种解释的权重 | 反向假说和更新规则由人指定，数据决定各自权重 |
| 记住答案怎样变成继续学习 | 保存联合计数、各目标信念与局部计数，载入后继续更新。冻结旧档，单独记录新环境 | 保持旧档由结构保证。没有证明学习算法本身逐轮改善 |

## 1. From zero, how much do two reads teach?

After the initial learner failed on new wiring, we added a [separate follow-up](discovery-plan.md). Each of 32 new seeds has eight fair inputs and four outputs. Two outputs route through a selector, another depends on a pair jointly, and one copies or inverts a single input. Positions and signs change with the seed, and the structured outcomes have independent 4% noise. One target is requested per example. No complete row enters either blank learner.

The coverage rule picks the least sampled unordered pair for that target. The immediate policy uses its current two-step plan on every trial, with deterministic ties. Both predict before seeing the outcome. After 3,584 trials we reload and freeze the models and score 512 fresh examples. Values are per-query binary Brier loss, lower is better. The constant 1/2 forecast scores 0.25.

| Method | First 448 | All 3,584 learning trials | Next 512 frozen | All 4,096 |
|---|---:|---:|---:|---:|
| Balanced pair coverage, then adaptive reading | .25320 | .24797 | **.06200** | .22473 |
| Immediate use of the current plan | .23431 | .22272 | .21852 | **.22219** |
| Random pairs, then adaptive reading † | — | .24722 | .07017 | .22509 |
| Balanced coverage, then best fixed pair † | — | .24797 | .11635 | .23152 |

The frozen losses for the first two rows have across-seed sample SD .02150 and .02914. Coverage won the frozen comparison on all 32 seeds. During learning, exhaustive coverage spends many trials on irrelevant pairs. **The combined loss over this horizon is slightly worse than immediate use.** Each model receives 7,168 purchased bits and 3,584 outcome bits in training. Evaluation adds 1,024 purchased bits. The comparator is vulnerable to early commitment. The random-pair control shows that much of the gain comes from trying different pairs.

† Added after seeing the first comparison. The random schedule samples distinct inputs uniformly within a trial. The fixed-pair control reuses the coverage counts and picks the best pair before either bit arrives. Two additional methods in the [raw results](discovery.json) have 256 extra full source rows during a different wiring. They have a different information budget. [Control results](controls.json) include the combined means. The first browser world is seed 4096 and reproduces the first row of the seed-level results. The dashboard reports that world, not the 32-world average.

## 2. Which decisions matter?

[Initial protocol](protocol.md) · [Per-seed results](synthetic.json)

Train on 256 complete rows from each of seeds 1024–1055. All four outputs are visible in complete training rows. At deployment, reveal only the chosen input values and score one target. The model sees no examples of correct actions.

| Frozen evaluation | Plan both reads | Best fixed pair | Greedy first read |
|---|---:|---:|---:|
| All 8,192 queries | .03894 | .09189 | .12682 |
| Selector outputs | .03857 | .14462 | .14491 |
| Joint-only output | .04053 | .04053 | .17936 |
| Single-input output | .03808 | .03777 | .03808 |

The selector benefits from changing the second address. The joint-only problem needs planning even though neither input alone predicts the answer. A fixed pair already suffices there. The mean paired advantage over fixed pairs across all queries was .05295, with sample SD .00950 across 32 seeds.

## 3. Can old experience be corrected?

All methods below start from the same complete archive. The four-explanation reader, sign-only reader and fixed-pair variant get post-prediction outcomes. Direct reuse ignores feedback. The fixed variant reselects a pair between examples, but must commit both addresses before seeing either value. Losses use matched rows.

| Phase | Adaptive mixture | Direct reuse | Sign only | Fixed pair |
|---|---:|---:|---:|---:|
| Same rule, first 128 | .04446 | **.04087** | .04156 | .09617 |
| Hidden reversal, first 32 | .20315 | .45535 | **.19599** | .24149 |
| Hidden reversal, next 224 | .04054 | .45250 | **.03941** | .09770 |
| Only the two unchanged outputs in that last block | .03872 | **.03832** | .03843 | .09460 |
| New wiring, fresh context | .25869 | .45242 | .37882 | .25747 |
| Random outcomes, fresh context | .27826 | .44824 | .38441 | .27662 |

The sign baseline restricts predictions to the original and inverted readers, renormalizing those two weights from the same four-way filter. This simpler prediction rule handled literal reversals better. The mixture limits damage on unrelated tasks but still scores worse than 0.25. The original frozen policies were checked for equality after adaptation. New-context scores on unchanged outputs still change. The second browser mode uses the selected demo seed and a separate 512-row monitoring panel from the changed distribution, so the plot and this sequential table measure different things.

## 4. Weather development check

The earlier research archive includes transformed [NOAA ISD-Lite](https://registry.opendata.aws/noaa-isd/) measurements. We reused the two **training** batches of the shared anonymous-slot version for 64 fully observed station records across eight year groups, 144 earlier and 22 later days per station. A bit records an increase relative to the previous day for one of four variables in one of eight time windows. Rows are shuffled within each batch. Each of the last four slots becomes a separate target with two reads from the first 28. The four requests cost eight reads per station-day. They do not share outcome feedback across targets.

| 5,632 same-day predictions | Binary Brier loss |
|---|---:|
| Fixed pair with feedback | **.15205** |
| Greedy first read with feedback | .15318 |
| Direct reuse | .15586 |
| Sign only | .15664 |
| Adaptive mixture | .15737 |
| Local counts, no prior rows | .24509 |

The fixed-pair reader beat the adaptive mixture in seven of eight year groups, by .00532 on average. These are selected sites with complete observations. This is a development check of imputation with same-day evidence, not forecasting, an independent test or a claim about the NOAA product. [Aggregate results](weather.json) give means by year group. The original evaluation data were excluded. Transformed packets are not part of the release. The converter requires those exact prior packets, so the aggregate weather scores cannot be reconstructed from this repository alone.

## 5. What is learned and saved

[Model](../active_memory/learner.js) · [Generated worlds](../examples/world.js) · [Binary CSV utility](../examples/table.cjs)

For d input columns and t targets the global archive contains 8t times the number of unordered input pairs in counters. With eight inputs and four targets this is 896 counters. Each complete observation increments one cell per pair and target. For every candidate pair and target the archive has counts for (first bit, second bit, outcome). Add one per cell. These define the input-pair mass and the base conditional probability q. With no complete records the pair mass is uniform. Each context additionally records counts on the paths it actually purchased.

For a given target and context the reporting options are q, 1 − q, the local Laplace-smoothed frequency and 1/2. Their initial weights are .68, .04, .23 and .05. Multiply weights by the likelihood of the observed outcome, normalize, then mix in 1% of the initial weights. This restart keeps alternatives available. Context names are caller-supplied. A change in direction does not trigger an automatic reset.

For each candidate root i, evaluate each branch a separately. For every j different from i, sum the two possible leaf losses, each input-pair mass times p(1 − p), using the mixture probability p. Minimize over j separately for each a. The root minimizing the sum of the two branch minima wins. These probabilities are estimates. Partial observations can bias local counts and the historical input distribution can become stale. The learner has no general guarantee of identifying a new wiring or finding an optimal policy outside this finite class.

The one-bit theorem in the original essay is a motivation, not the storage budget of this learner. Counters scale quadratically with feature count and retained contexts add state. In the eight-input transfer run, serialized JSON averaged 2,711 bytes at the start and 3,491 bytes after adaptation. The application saves two models, progress, a simulator seed and display history. Only completed events are saved. The model API alone does not store the simulator seed, future examples or unobserved inputs.

## 6. Reproduction

Node 20+ with no npm dependencies. Run from the repository root. Printed JSON goes to standard output. The first three commands use only generated inputs.

```sh
node examples/evaluate.cjs
node examples/discover.cjs
node examples/controls.cjs
node --test tests/*.test.cjs
node examples/build.cjs
```

The last command rebuilds the standalone page in docs from the same source as the command-line tests. For users with the original development packets only, run `python examples/prepare_weather.py INPUTS weather.local.json` with NumPy, followed by `node examples/evaluate.cjs weather.local.json`.

The initial Node 24.22.1 run measured about 0.02 CPU seconds for fitting the 32 synthetic archives, 0.20 for frozen adaptive evaluation and 0.94 for its online trials. Weather fitting took 0.03 CPU seconds and the adaptive trial loop took 2.59. The separate four-method discovery script took about 12.47 CPU seconds. Times depend on the machine and JavaScript runtime. Model fitting and trial loops exclude data preparation, interface work, earlier development and human time. They do not establish a total-cost speedup or recursive self-improvement.
