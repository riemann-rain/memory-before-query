# Memory Before Query

**问题还没来，该记住什么？**　[中文交互文章](https://riemann-rain.github.io/memory-before-query/) · [七页图文版](docs/essay-zh.pdf) · [论文与实验脉络](docs/research-map.md) · [English derivation](docs/model.md)

A learner can keep **one bit** about 29 tasks. Tomorrow it finds out which task matters. Should it spread the bit across all 29 or preserve a strong hint about just a few?

Each task has two sensors. The learner gets two extra readings and must predict a future signal. Change just one promise about what the reader will know.

* **Reveal the sensor types after both reads, before prediction.** A majority vote over all 29 tasks is optimal. Even a weak hint improves where the learner looks first.
* **Never reveal the types.** The same bit is worth exactly zero. Among majority votes of odd size, **five** gives the highest gain. The best arbitrary one-bit map in this regime is left open here.

![At 29 tasks, the gain from a larger vote rises with disclosure but peaks at five votes and drops to zero without it.](docs/one-bit.svg)

The vertical axis is the improvement over using no memory **under the same disclosure rule**. One unit equals a reduction of 1/96 in two-class Brier loss. The plotted lines are exact model values at odd vote sizes, joined for readability.

## Try an episode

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

## What the learner does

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

A curated research project by **riemann-rain**, drawn from machine-learning notes and manuscripts dated 12–30 December 2026. The finite experiments and proofs are self-contained. Historical results are labeled in the [research map](docs/research-map.md). The release contains no original submission files, datasets, weights or private logs. AI tools assisted with the underlying work, synthesis, code and checks. This is a research demonstration. It makes no claim of independent peer review, priority or recursive self-improvement.
