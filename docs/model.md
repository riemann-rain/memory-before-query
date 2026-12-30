# What a bit is worth before a decision

[Home](../README.md) · [Run the experiments](experiments.md) · [Chinese essay](essay-zh.pdf)

## 1. A common test

Fix the budget, feedback, terminal loss and the class of policies. A policy specifies a complete contingent plan, including what to do after every observation. For finitely many histories and plans let $L_h(u)$ be expected loss, with costs included. If several positive-probability histories share a message cell $C$, their regret from merging is

$$
\min_u \mathbb E[L_H(u)\mid C] - \mathbb E[\min_u L_H(u)\mid C].
$$

This vanishes exactly when one plan is optimal for every history in that cell. Subtract each history's minimum from the loss of the best common plan. Every term is nonnegative, so a zero sum forces each term to vanish. Pairwise tests can miss failure. The optimal action sets $\{a,b\},\{b,c\},\{a,c\}$ intersect in pairs and have empty triple intersection.

For deterministic exact continuation, histories can share a state if they give the same answer for every allowed continuation, including the empty one. When the continuations are all finite strings, prepending one operation to each future string shows that equal rows stay equal after one step. Keeping the row identifier is sufficient. In the four-state example this gives four rows with fixed start and arbitrary suffixes, and 256 maps when prefixes are allowed as well.

<a id="reread"></a>
## 2. Exact rereading

A reader knows a family of possible finite output laws $P_h$. One payment reveals the whole state. Computation and private randomization are free. Exactness is required separately under every state. The minimum probability of paying is

$$
D=1-\sum_y \min_h P_h(y).
$$

Before payment, the chance of emitting any given $y$ is shared by all states, so it cannot exceed their minimum. Emit this common mass for free, then pay on the residual branch and sample from its normalized remainder.

For two independent Bernoulli draws conditional on a fixed unknown $p\in[a,b]$, use the four paths as outputs. The free masses of 00 and 11 are $(1-b)^2$ and $a^2$. Each mixed path contributes $\min\{a(1-a),b(1-b)\}$. The cost is $(b-a)(1+|a+b-1|)$. If the next output must also be correct conditional on the public prefix and no earlier payment, apply the one-step bound anew on every unpaid branch. The cost is then $1-(1-b+a)^2$.

| Possible p | One draw | Exact pair | Exact again after unpaid prefix |
|---|---:|---:|---:|
| [1/4, 3/4] | 1/2 | 1/2 | 3/4 |
| [0, 1/2] | 1/2 | 3/4 | 3/4 |

## 3. Two decisions before one prediction

One stream of each type sits on the left and right, in unknown order. Each independently draws a permanent bias $U$. Given its bias, successive signs satisfy $P(X=x\mid U)=(1+xU)/2$ independently.

* Type A has equal mass at $\pm1/\sqrt2$.
* Type B has masses $1/4,1/2,1/4$ at $-1,0,1$.

Observe one free sign per stream. Buy two more signs, choosing a side for each after seeing all previous signs. A uniformly sampled side is then named. Predict its next sign. A disclosure, if promised, tells which side is A. It never reveals the biases. The loss $R$ is expected squared distance from the predicted two-class probability vector to the one-hot outcome. Split the two paid reads evenly for a baseline $R=1/3$. Define $G=96(1/3-R)$.

A particular sign string has probability $2^{-j}\mathbb E\prod_{i=1}^j(1+x_iU)$. Both laws have first three moments $0,1/2,0$ and fourth moments $1/4,1/2$. Each stream has at most three observed signs, so every fixed observation path has equal probability under both layouts. The prediction can require the fourth moment.

If the posterior mean and variance of a stream's bias are $m,v$, the increase in expected squared posterior mean from another observation is $v^2/(1-m^2)$. Indeed, the conditional mean given the next binary sign is affine in it with slope $v/(1-m^2)$. A deterministic sign needs no further observation.

| Signs on the first chosen side | Probability | Revisit A | Revisit B | Switch |
|---|---:|---:|---:|---:|
| Equal | 3/4 | 1/180 | 4/45 | 1/12 |
| Different | 1/4 | 1/4 | 0 | 1/12 |

The Brier risk of one side is $(1-m^2)/2$. The target is uniform, so multiply the improvement over switching by 24 and average over the branches. If the layout is known at the second purchase, starting on A gives 1 and starting on B gives 1/10.

Write $p\ge 1/2$ for the larger prior probability of a side being A. If the first side has probability $r$ of being A and disclosure comes just before prediction, the best gain is

$$
F_2(r)=[(1-15r)/10]_+ + [(3r-1)/2]_+ .
$$

Here $[x]_+=\max(0,x)$. With no disclosure the posterior variances must be mixed before squaring. They are $(4-3r)/18$ on agreement and $r/2$ on disagreement. Thus

$$
F_3(r)=[((4-3r)^2-15)/10]_+ + [(3r^2-1)/2]_+ .
$$

In both expressions the branches cannot contribute positively together. The first term of $F_2$ is at most 1/10, whereas the second term at $p$ is at least 1/4. The first term of $F_3$ can be positive only for $r<(4-\sqrt{15})/3$, where the other side has probability above 0.95 and beats 1/10. The second terms increase with $r$. Choosing $r=p$ is optimal in both cases.

| Layout disclosed | Optimal G | G at p = 1/2 |
|---|---:|---:|
| Before the first paid read | $1$ | 1 |
| Between purchases | $(1+9p)/10$ | 0.55 |
| Before prediction | $(3p-1)/2$ | 0.25 |
| Never | $[(3p^2-1)/2]_+$ | 0 |

[The tree solver](../beforequery/streams.py) independently sums observation probabilities and minimizes over actions. These values reoptimize the plan at each disclosure time. Giving the layout unexpectedly to a reader who already split the purchases has no value at the last step.

## 4. Choose the bit before the task

A fresh record is $n$ independent fair signs $X_i$ denoting the layouts. Write one bit $Z$ after seeing the record. An independent uniform task $I$ is picked afterwards. Fresh biases and observations are generated only for that task. The reader sees $Z,I$, knows the writer and has no other history channel. Let $t=|\mathbb E[X_I\mid I,Z]|$. Substituting $p=(1+t)/2$ and subtracting the respective no-memory baselines gives

$$
\Delta_2=\tfrac34\mathbb E t,\qquad \Delta_3=\mathbb E g(t),\qquad
g(t)=\tfrac18[3t^2+6t-1]_+.
$$

**Before prediction.** Encode $Z$ by signs. Since each $X_i$ is fair, its unnormalized means on the two cells cancel. Thus $\mathbb E|\mathbb E[X_i\mid Z]|=|\mathbb E X_iZ|$. For fixed signs $s_i$ chosen to align the correlations,

$$
\sum_i |\mathbb E X_i Z|=\max_s\mathbb E\left[Z\sum_i s_i X_i\right]
\le \mathbb E\left|\sum_i X_i\right|.
$$

For odd $n$ equality requires a signed majority on all coordinates, and each such majority attains it. Each included sign has conditional absolute bias equal to the chance the other votes tie. For a majority of odd width $k$, this bias is

$$
a_k=2^{1-k}\binom{k-1}{(k-1)/2},\qquad a_{k+2}=\frac{k}{k+1}a_k .
$$

Uncovered signs have zero bias. At 29 votes $a_{29}\approx0.149446$ falls below $2/\sqrt3-1\approx0.154701$. All the before-prediction optimizers therefore have zero net gain without disclosure for odd $n\ge29$.

**Never disclose.** Restrict the search to odd-width majority votes. Before clipping, put $H_k=k(3a_k^2+6a_k-1)/8$. Then

$$
8(H_{k+2}-H_k)=-3ka_k^2/(k+1)^2+6ka_k/(k+1)-2.
$$

The first three values of $H_k$ are $1,33/32,535/512$. The difference is negative at 5. For $k\ge7$, $a_k\le5/16$ and the positive term is less than 2. Clipping cannot restore a higher peak. Hence for $n\ge5$, five votes maximize the gain **within this family** at $535/(512n)$.

For any nonconstant bit, write $B=(Z-\mathbb E Z)/\sqrt{\mathrm{Var}(Z)}$. Every centered function of the bit is a multiple of $B$. Orthonormality of the signs gives $\sum_i\mathbb E(\mathbb E[X_i\mid Z])^2=\sum_i(\mathbb E X_iB)^2\le1$. Since $g(t)\le 3t^2/2$, the unrestricted gain is at most $3/(2n)$. The two bounds leave a gap.

## 5. Separate acquisition from reporting

When the reader thinks its first choice is A with probability $q\ge1/2$, its actual probability $p$ can differ, especially under a flipped bit. Under late disclosure, revisit on disagreement. The actual gain on covered tasks is $(3p-1)/2$ and the final report is ideal. With no disclosure and $3q^2\le1$, split the purchases for zero gain. Otherwise revisit on disagreement. An ideal reporter on this path achieves $(3p^2-1)/2$. On that branch, if the revisited side is scored, the predictive mean is off by $(q-p)/2$ in magnitude up to sign. The branch probability 1/4, target probability 1/2 and Brier scaling give a report gap of $3(p-q)^2/2$.

Subtracting the ideal fixed-path gain from the optimized gain gives the action gap. Multiplying both gaps by $k/n$ accounts for the task coverage. [The fixed-policy test](../tests/test_policy.py) computes all three quantities directly from the joint signs. [The training log](experiments.md) shows what changes when the confidence is estimated.

## 6. What a training update can reveal

The [rotation example](../beforequery/witnesses.py) uses a logit $aw_1/\sqrt{1+a^2\|w\|^2/3}$ and weights $(1,1,0)$ and $(1,1/\sqrt2,1/\sqrt2)$. A rotation fixing the first axis maps one to the other. Since the loss depends only on the logit, the gradient rotates with the parameters. Ordinary SGD with matched scalar steps preserves agreement. Adam's coordinatewise denominator need not rotate with the gradient. For input 1, target 0, zero moments, learning rate 0.1, bias correction and epsilon $10^{-8}$, the two probabilities after one step are 0.667244 and 0.665834. Accuracy before updating would miss this difference.
