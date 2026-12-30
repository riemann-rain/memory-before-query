# Reproducing the experiments

[Home](../README.md) · [Mathematical model](model.md) · [中文研究索引](research-map.md)

Run the commands from the repository root. The recorded run used Python 3.12.14. All code uses the Python standard library. The learner has access to the two stream laws and the family of candidate votes. No training row contains a recommended action.

## 1. What happens in one episode?

```sh
python -m beforequery.play --episode 7
python -m beforequery.play --episode 7 --flip
```

Both policies train on 128 full layout rows, seed 7. The episode seed controls a separate simulator. Each layout entry is a fair sign, with +1 meaning A is on the left. The writer keeps the majority sign of its first *k* entries. A new task is drawn uniformly **after** writing. The reader gets the stored sign and the task index, then the free readings, then two adaptive readings. A uniformly chosen side is scored. The simulator retains the truth needed to generate signals. The reader gets the layout at prediction time only in stage 2.

The unflipped trace was chosen to illustrate a branching decision. Task 18 is inside the 29-vote writer's coverage and outside the 9-vote writer's coverage. The first extra read disagrees with the left free sign. Stage 2 repeats left and reports 1/4 for a positive left signal. Stage 3 splits the budget and reports 1/2. The trace changes both coverage and disclosure. For a controlled contrast that changes only disclosure, compare the two columns for **the same width** in the table experiment.

## 2. What is known exactly?

```sh
python -m beforequery.witnesses
python -m beforequery table --tasks 29
python -m beforequery exact
```

The four small witnesses use no training. The table uses exact fractions and rounds only for display. The exact search enumerates every deterministic binary map for n = 1 through 4, merging complements. Its entries are maxima **above the no-memory score**. Parentheses count maximizing maps up to label swap.

| n | Maps | Before prediction | Never |
|---:|---:|---:|---:|
| 1 | 2 | 3/4 (1) | 1 (1) |
| 2 | 8 | 3/8 (6) | 1/2 (2) |
| 3 | 128 | 3/8 (4) | 11/32 (4) |
| 4 | 32,768 | 9/32 (496) | 33/128 (16) |

For n = 29 the search in the table is over 15 odd prefix widths. It does not exhaust binary maps.

## 3. Can finite calibration find a good width?

```sh
python -m beforequery sweep --tasks 29 --rows 128 --seeds 32
python -m beforequery sweep --tasks 29 --rows 2048 --seeds 32
```

Each seed from 0 to 31 supplies the same full training rows for all widths and both disclosure rules. The larger run includes the smaller run as a prefix. One pass updates prefix sums and agreement counts. Fitting uses n fair signs per row, O(n × rows) integer operations and O(n) counters. The reader needs only the selected global parameters plus one sign per deployment record. These are information and operation counts. They omit development, infrastructure and wall time.

For each odd k, pool k votes per row to estimate how often a covered sign agrees with the majority. Those votes are dependent. The estimate goes into the protocol-specific gain, weighted by k/n. Choose the highest estimate, resolving ties toward smaller k. Evaluate the frozen rule under the known **population law**, independently of the training frequencies. Report the sample standard deviation over training seeds. There is no sampled test set or test-set standard error.

| Disclosure | Rows | Selected k × count | Mean net G | SD | Mean after sign flip | SD after flip |
|---|---:|---|---:|---:|---:|---:|
| Before prediction | 128 | 27×2, 29×30 | 0.111843 | 0.000951 | −0.111843 | 0.000951 |
| Before prediction | 2,048 | 29×32 | 0.112084 | 0 | −0.112084 | 0 |
| Never | 128 | 1×3, 3×7, 5×6, 7×6, 9×6, 11×4 | 0.034526 | 0.001571 | −0.107541 | 0.025160 |
| Never | 2,048 | 3×7, 5×21, 7×4 | 0.035828 | 0.000298 | −0.095956 | 0.009620 |

For comparison, storing one chosen coordinate gives 0.025862 and 0.034483 respectively. The best widths with known probabilities give 0.112084 and 0.036032. The 128-row never-reveal average is very close to simply keeping one coordinate. The learner benefits from the supplied law and candidate set. No advantage over an informed analytic choice is claimed.

### A controlled intervention

Flip only the stored sign at deployment. The fitted rule still trusts it. Freeze the chosen first side and the repeat decision on each path. Now give an ideal reporter the true prior, respecting the same disclosure rule. Its gain over the fitted reporter is the report gap. Also let an ideal planner choose both actions. Its additional gain is the action gap. Both gaps keep the writer's width fixed. They exclude regret from choosing a suboptimal width.

| Protocol, flipped | Rows | Mean action gap | Mean report gap |
|---|---:|---:|---:|
| Before prediction | 128 | 0.223686 | 0 |
| Before prediction | 2,048 | 0.224169 | 0 |
| Never | 128 | 0.102590 | 0.039519 |
| Never | 2,048 | 0.094760 | 0.037025 |

## 4. Does the saved policy work after reloading?

```sh
python -m beforequery fit --reveal never --rows 128 --seed 7 --save reader.local.json
python -m beforequery replay reader.local.json
python -m unittest discover -s tests -v
```

Use a new filename for each save. The JSON stores n, width, agreements, trials and disclosure rule. Its confidence is agreements divided by trials. No training histories are needed for replay. Replaying the same rule checks serialization. It supplies no evidence of improvement through repeated training.

Tests include a 203-prior comparison of analytic values to an independently optimized decision tree, 80 fixed-policy checks using the joint outcome law, a full n ≤ 4 map search, storage and reload checks, and unit tests of the four witnesses. Historical studies in the [research map](research-map.md) are outside this test suite.
