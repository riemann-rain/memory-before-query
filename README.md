# Memory Before Query

**问题还没来，该记住什么？**　[打开自学实验](https://riemann-rain.github.io/memory-before-query/lab.html) · [中文研究导读](https://riemann-rain.github.io/memory-before-query/) · [论文脉络](docs/research-map.md) · [实验结果](reports/README.md)

一个可以直接在浏览器里训练的学习器。面对八个信号，它每次只能读两个，先给预测，再得到一次反馈。它要自己找出哪些信号有用，以及第一次读到不同结果时，第二次应该去哪里。可以从空白开始，也可以让两条旧规律突然反过来，看它怎样纠错。学习进度可以保存、重载和继续训练。

[**Run the live learner →**](https://riemann-rain.github.io/memory-before-query/lab.html)　·　[Seven-page essay in Chinese](docs/essay-zh.pdf)　·　[English derivation](docs/model.md)

## Learn which question to ask next

One learner tries every pair of signals before settling on a two-step decision tree. Another uses its current best plan from the start. Both receive two bits and one outcome per trial. Neither is told which inputs matter.

[![The first simulated world after 3,584 feedback events. A first read of signal 6 leads to signal 8 or 3 depending on its value.](docs/learning.png)](https://riemann-rain.github.io/memory-before-query/lab.html)

*The first demo seed, 4096. The table below averages 32 worlds. All entries use binary Brier loss, lower is better.*

| Starting from no records | During 3,584 learning trials | Next 512 with learning frozen | Combined |
|---|---:|---:|---:|
| Cover all pairs, then plan both reads | 0.2480 | **0.0620** | 0.2247 |
| Use the current best plan immediately | **0.2227** | 0.2185 | **0.2222** |
| Random pairs, then plan both reads | 0.2472 | 0.0702 | 0.2251 |
| Cover all pairs, then commit to a fixed pair | 0.2480 | 0.1164 | 0.2315 |

Exploration bought a better policy for later queries. Its cost had not been recovered at the end of these 4,096 trials. The last two rows are follow-up controls. On a separate weather imputation check, committing to a fixed pair did slightly better than the adaptive reader. [Read the protocol, reversal test and limitations](reports/README.md).

The learner combines **joint memory**, **adaptive evidence selection** and **feedback-based correction**. It learns counts, which signal to read first, how to branch, and how much to trust older predictions. The two-read budget, exploration schedule and update rules are supplied. The original one-bit experiment below asks a narrower mathematical question. This new learner stores more than one bit.

### Run it locally

Download the repository and open [docs/lab.html](docs/lab.html) in a browser. It runs offline. For the command line, use Node 20+ with no packages to install.

```sh
node examples/discover.cjs
node examples/evaluate.cjs
node examples/controls.cjs
node --test tests/*.test.cjs
```

Use your own headerless binary CSV files with the same column order. Here the first eight columns are inputs and the remaining columns are targets. Each full training row updates all targets. At evaluation the reader chooses exactly two input columns per target. Keep fresh examples for evaluation. The files and model stay local.

```sh
node examples/table.cjs train 8 train.csv first.local.json
node examples/table.cjs extend first.local.json more.csv next.local.json
node examples/table.cjs evaluate next.local.json check.csv
```

To train from feedback alone, call the [learner](active_memory/learner.js) once per interaction. In a real application, supply a function that returns only the requested bit. The learner should receive the target value after committing its prediction.

```js
const {Learner} = require("./active_memory/learner.js");
const model = new Learner(8, 4);
const sensors = [1, 0, 0, 1, 1, 0, 1, 0];
const reply = model.ask(0, i => sensors[i], {context: "room", mode: "probe"});
console.log(reply.reads, reply.p);
model.feedback(reply, 1);
const resumed = Learner.load(model.dump());
console.log(resumed.plan(0, {context: "room", mode: "local"}));
```

## The one-bit experiment

A learner can keep **one bit** about 29 tasks. Tomorrow it finds out which task matters. Should it spread the bit across all 29 or preserve a strong hint about just a few?

Each task has two sensors. The learner gets two extra readings and must predict a future signal. Change just one promise about what the reader will know.

* **Reveal the sensor types after both reads, before prediction.** A majority vote over all 29 tasks is optimal. Even a weak hint improves where the learner looks first.
* **Never reveal the types.** The same bit is worth exactly zero. Among majority votes of odd size, **five** gives the highest gain. The best arbitrary one-bit map in this regime is left open here.

![At 29 tasks, the gain from a larger vote rises with disclosure but peaks at five votes and drops to zero without it.](docs/one-bit.svg)

The vertical axis is the improvement over using no memory **under the same disclosure rule**. One unit equals a reduction of 1/96 in two-class Brier loss. The plotted lines are exact model values at odd vote sizes, joined for readability.

### Try an episode from the one-bit model

From the repository root, with Python 3.10 or later. All computations run locally using the standard library.

```sh
python -m beforequery.play --episode 7
python -m beforequery table --tasks 29
python -m beforequery sweep --rows 128 --seeds 32
python -m unittest discover -s tests
```

In episode 7 the two fitted policies see the same free signs and buy the same first reading. It contradicts the free sign on the left. One policy reads left again, the other switches right. Both have spent exactly two reads. This trace illustrates a decision. The population comparison integrates over all outcomes.

| Vote width | Reveal before prediction | Never reveal |
|---:|---:|---:|
| 1 | 0.025862 | 0.034483 |
| 3 | 0.038793 | 0.035560 |
| **5** | 0.048491 | **0.036032** |
| **29** | **0.112084** | 0.000000 |

The [interactive article](docs/index.html) is a single file. Download it and open it locally to change both task count and vote width. No server, account or external assets are required.

### What the one-bit learner does

[Training](beforequery/calibration.py) estimates how often a bit agrees with a covered task, then chooses a width using that estimate. The family of writers, the stream laws and the scoring rule are supplied. The one-bit budget applies to each new record. The fitted policy is shared across records.

With 128 simulated training rows and 32 seeds, the learner picked all 29 votes in 30 runs with disclosure and five votes in 6 runs without it. In the latter setting several nearby widths perform almost equally well. The [experiment log](docs/experiments.md) separates selecting a width, choosing where to look and reporting a probability.

## How the papers connect

| Future operation | What today's answer can hide | Where to look |
|---|---|---|
| Read a sequence | A second-to-last symbol invisible to two attention layers | [82-symbol example](beforequery/witnesses.py) |
| Prepend a program | A map on four states has 256 possible behaviors | [Composition and recurrence](docs/research-map.md#composition) |
| Sample twice | Equal one-draw costs can hide different joint costs | [Exact rereading](docs/model.md#reread) |
| Choose evidence | A promise of future information changes a present action | [Decision tree](beforequery/streams.py) |
| Write before task selection | A useful correlation can fall below the action threshold | [One-bit search](beforequery/memory.py) |
| Learn again | Equal predictions can diverge after one Adam step | [Updates and transfer](docs/research-map.md#updates) |

A curated research project by **riemann-rain**, drawn from machine-learning notes and manuscripts dated 12–30 December 2026. The finite experiments and proofs are self-contained. Historical results are labeled in the [research map](docs/research-map.md). The release contains code, aggregate research results and generated examples. Original manuscripts, raw weather records and private logs remain outside the repository. AI tools assisted with the underlying work, synthesis, code and checks. This is a research demonstration. It makes no claim of independent peer review, priority or recursive self-improvement.
