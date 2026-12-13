# ppi-metric-estimator

An unbiased population metric from a judge that labeled everything plus a few humans who labeled a little, with a confidence interval that stays honest.

```ts
import { estimateMetric } from 'ppi-metric-estimator';

const result = estimateMetric({
  // Every item the judge scored. `judge` is the metric contribution it predicts.
  frame: [
    { id: 'trace-1', judge: 1, stratum: 'clean' },
    { id: 'trace-2', judge: 0, stratum: 'flagged' },
    // ...1,998 more: the frame the worked example below uses
  ],
  // The human labeled subset, on the same scale.
  gold: [
    { id: 'trace-2', value: 1 },
    // ...
  ],
  // How that subset was chosen. Required, and never inferred.
  design: {
    kind: 'stratified',
    sampleSizes: { flagged: 300, clean: 200 },
  },
});

result.estimate;   // 0.690  population pass rate, not the judge's 0.700
result.lower;      // 0.661
result.upper;      // 0.719
result.diagnostics.effectiveGoldLabels;  // what the judge bought you
```

Zero runtime dependencies.

## What it computes

```
theta = judgeMean + (average amount the judge is wrong by)
```

The judge ran on every item in the frame, so `judgeMean` is known exactly and costs nothing. The second term is estimated from the few hundred human labels. That is prediction-powered inference: the judge supplies the precision, the humans supply the correctness, and the result is unbiased for the true metric over the whole population rather than over the labeled corner of it.

All of that rests on one condition, and the condition is not about the judge. It is about how the human labeled subset was chosen.

## The bug: label the flagged failures

Here is the frame the tests use. 2000 items. The judge passes 1400 of them and flags 600. It is a decent judge but not a perfect one: 120 of the flagged items are actually fine, and 140 of the passed ones are actually broken.

- True pass rate: **0.690**
- Judge pass rate: 0.700

A team has budget for 500 human labels. The efficient-feeling move is obvious. Why spend labels on items the judge is confident about? Send the annotators 300 flagged items and 200 clean ones, weighted toward where the judge might be wrong.

Now compute the correction the four line way, by averaging the judge's error over the labeled items:

```ts
const residuals = gold.map((g) => g.value - judgeOf(g.id));
const estimate = judgeMean + mean(residuals);   // 0.780
const halfWidth = 1.96 * stderr(residuals);     // 0.034
```

That is **0.780, plus or minus 0.034**. The truth is 0.690. The interval is `[0.746, 0.814]` and it does not come close to containing the answer. Run the same thing over 500 independent draws and it covers the truth zero times out of 500.

The bias has a simple source. Flagged items are where the judge is wrong in the optimistic direction, and they were sampled at three and a half times the rate of the clean ones. The average residual measured there gets applied to a population that is mostly clean.

The part that makes this the worst available failure is the interval. It is computed from the label count, so it shrinks as `1/sqrt(n)` no matter how the labels were chosen. Label more flagged failures and the number does not move toward the truth, it just acquires tighter error bars. Narrower reads as more confident. The output looks most authoritative exactly when it is most wrong, and nothing in it says so.

## What this module does instead

### The design is an argument, and non-probability designs are refused

`design` is required. If it names something that is not a probability sample, nothing is computed:

```ts
estimateMetric({ frame, gold, design: { kind: 'judgeFlagged' } });
// PpiError [nonProbabilityDesign]: The gold subset was declared with design kind
// "judgeFlagged", which means the human labels went to items the judge itself
// picked out. That is not a probability sample. The items the judge did not flag
// had inclusion probability zero, so nothing in the labeled data says anything
// about how the judge behaves on them, and the correction term would quietly
// extrapolate. [...] To spend the labeling budget on flagged items and keep the
// guarantee, randomize: put flagged and unflagged items in separate strata and
// sample both at known rates (design kind "stratified"), or give every item its
// own selection probability (design kind "poisson").
```

The refused kinds are `judgeFlagged`, `convenience`, and `unknown`. They are in the type union on purpose. They are accurate descriptions of how most gold sets actually get built, and a caller who describes their situation honestly deserves a specific explanation rather than a type error.

The same refusal reaches designs that are non-probability in disguise. A stratified design that gives the clean stratum a sample size of zero is the flagged-only plan written down formally, and it fails positivity:

```ts
design: { kind: 'stratified', sampleSizes: { flagged: 300, clean: 0 } }
// PpiError [positivityViolation]: Stratum "clean" contains 1400 frame items and
// the design samples none of them, so every item in it has inclusion probability
// zero. [...] the estimator would report a number as though that gap were zero.
```

### Sampling on the judge is fine. Sampling deterministically is not

This is the distinction the whole module turns on, and it is the opposite of what people usually assume.

Concentrating labels on flagged items is not the sin. It is usually the better design, because labels are worth most where the judge error is. The sin is choosing deterministically and then dividing as though you had not.

So the same 300 flagged and 200 clean items, declared as what they are, produce the right answer:

```ts
design: { kind: 'stratified', sampleSizes: { flagged: 300, clean: 200 } }
// estimate 0.690, exactly the truth
```

or, per item:

```ts
design: {
  kind: 'poisson',
  inclusionProbabilities: { 'trace-1': 1 / 7, 'trace-2': 0.5, /* every item */ },
}
// estimate 0.690
```

Same labels. Same judge. The difference between 0.780 and 0.690 is entirely that each residual is divided by the probability its item had of being labeled. A flagged item counts for 2 items of the population; a clean item counts for 7.

Which is why the inclusion probability is carried per item rather than as a single `n / N`. A uniform sample is the special case where every entry happens to be equal, not the assumption the code is built on.

### The audit: the declared design gets checked against the sample that arrived

Everything above is a structural check. It cannot catch the one case that matters most: a design declared as uniform when it was not. That data is perfectly well formed. 500 labels, all ids valid, all values in range. Only the content gives it away.

There is an asymmetry here unique to this setting. **The judge ran on the whole frame, so the population judge mean is known exactly rather than estimated.** Take the labeled subset, reweight the judge scores by the declared inclusion probabilities, and that known number has to come back. The spread of that estimate is also pinned down exactly by the design, with no estimation anywhere:

```
Poisson:      Var = (1/N^2) * sum over frame of f_i^2 * (1 - pi_i) / pi_i
SRSWOR:       Var = (1 - n/N) * S_f^2 / n
Stratified:   Var = sum over strata of (N_h/N)^2 * (1 - n_h/N_h) * S_h^2 / n_h
```

For the cherry-picked sample above, declared as a uniform draw of 500:

- Reweighted judge mean from the labeled subset: **0.400**
- Judge mean over the frame: **0.700**
- Standard error under the declared design: **0.0178**
- Gap: **16.9 standard errors**

That gets rejected, with all four numbers in the message. Both of them are exact, so this is not a small sample artefact. A tilt half that size, 250 flagged and 250 clean where uniform would have given 150 and 350, is still caught at 11 standard errors.

The threshold defaults to 4 standard errors, roughly a two-sided p of 6e-5, so an honest sample essentially never trips it. Across 500 honest draws in the test suite it fires zero times. You can set `auditThreshold: Infinity` to switch it off, and the value you used is echoed in `diagnostics.audit.threshold` so the choice stays visible to whoever reads the output.

### Missing labels are nonresponse, not a smaller sample

If a design declares 500 and 480 come back, this refuses rather than treating 480 as the sample size. The 20 that never returned are disproportionately the long, the ambiguous, and the ones two annotators argued about, which is to say the items where the judge is wrong. Pass `drawn: [...ids]` to make the check exact under any design; without it, `diagnostics.nonresponseChecked` reports `false` rather than pretending.

### The judge is not automatically an improvement

The classic estimator puts full weight on the judge. If the judge is uncorrelated with the truth, that adds its noise to the correction and produces an interval **wider** than ignoring the judge altogether. Teams adopt a judge to get a tighter number and can quietly get a looser one.

`diagnostics.varianceRatioVsGoldOnly` reports this whether or not you asked for it. Below 1 means the judge helped; the Poisson variant of the example above reports 0.125, so its 500 labels do the work of about 4000. The stratified variant reports exactly 1, because a binary judge that is constant inside each stratum has already given the stratification everything it has. Above 1 means it hurt. `tuning: 'optimal'` picks the variance-minimising weight instead, which is never worse asymptotically.

### Small gold sets get a t interval

The default critical value comes from Student's t, not the normal. At 20 gold labels the normal quantile is 1.960 where the honest one is 2.093, a seven percent understatement of the width in the direction of looking more settled than the evidence allows. Gold budgets in evaluation work are small, so the wide tail is the consistent default. Pass `quantile: 'normal'` if you want the other one.

## Before the labels exist: plan, then draw

Everything above assumes a gold set already came back. The two decisions that determine whether it is any good are made earlier: how many labels to buy and where to spend them, and how the items actually get picked. Both are one call.

```ts
import { drawSample, estimateMetric, planLabels } from 'ppi-metric-estimator';

// 1. A small pilot, drawn rather than picked. The seed is the audit trail.
const pilot = drawSample({ frame, design: { kind: 'srswor', sampleSize: 200 }, seed: 1 });
const pilotGold = await sendToAnnotators(pilot.ids);

// 2. How many labels for a pass rate within two points either way, and where do they go?
const plan = planLabels({
  frame,
  pilot: { gold: pilotGold, design: pilot.design },
  targetHalfWidth: 0.02,      // or: budget: 500
});
plan.totalLabels;             // 566
plan.design;                  // { kind: 'stratified', sampleSizes: { 'pass-sure': 254, 'fail-unsure': 60, ... } }
plan.proportionalHalfWidth;   // 0.0221: what the same 566 would give spread evenly

// 3. Draw that design, label it, estimate.
const sample = drawSample({ frame, design: plan.design, seed: 2 });
const gold = await sendToAnnotators(sample.ids);
estimateMetric({ frame, gold, design: sample.design });
```

`examples/plan-draw-estimate.mjs` runs this end to end on a synthetic frame of 5000 traces and prints the numbers quoted here.

### `drawSample` is the randomizer the refusals tell you to use

It draws from exactly the design you declare, `srswor`, `stratified`, or `poisson`, with a seeded generator, so the same frame and seed give the same ids on any machine. A design the estimator would refuse is refused here, with the same message, before any annotator time is spent on it. The design it returns has `drawn` filled in, which turns the nonresponse check from skipped into exact: if 566 ids went out and 565 labels came back, `estimateMetric` stops and says so.

### `planLabels` puts the labels where the judge is erratic

The pilot shows how much `gold - judge` varies inside each stratum. The variance of the final estimate is

```
sum over strata of (N_h / N)^2 * S_h^2 * (1 / n_h - 1 / N_h)
```

and it is minimised by sampling each stratum in proportion to its size times that spread. A stratum where the judge is nearly always right needs few labels however large it is. A stratum where it is a coin flip needs many. That is the instinct behind "label the flagged ones", made exact, and with every stratum still sampled at a known positive rate.

On the frame the tests use, a 550 label budget goes 200 to flagged and 350 to clean, for an expected standard error of 0.01196. The test suite checks that split against every other way of dividing 550 labels, and checks that the half width the plan predicts is the one the estimator reports over 300 fresh draws.

The allocation is built one label at a time, each going to the stratum where it removes the most variance. For this objective that is exactly optimal in whole numbers, so nothing is rounded afterwards and no stratum is ever asked for more items than it holds. Every stratum gets at least `minPerStratum` labels (default 2), because a stratum with none has inclusion probability zero.

Give `targetHalfWidth` or `budget`, not both. With both, one would have to be ignored without saying so.

## Known limitations

**The interval is a normal or t approximation, not an exact one.** It relies on a central limit theorem over the number of *influential* observations, not the label count. If the correction is carried by a handful of rare items with small inclusion probabilities, coverage degrades even when the label count looks comfortable. An early version of the test suite had 400 labels, a well behaved standard error, and 92 percent coverage at the nominal 95, purely because only about four items carrying a weight of 14 were doing the work. Check `effectiveGoldLabels`, and design the allocation so no small group of items dominates.

**`tuning: 'optimal'` estimates lambda from the same labels it then corrects with.** That makes unbiasedness asymptotic rather than exact. With a few dozen labels the difference is real. `tuning: 'none'` is the default for that reason.

**The audit detects designs that are wrong about the judge, and only that.** It compares the reweighted judge mean against the true one. A gold set steered by something the judge score does not see, annotator availability, item language, time of day, sails through. The audit is a floor, not a certificate.

**Nonresponse is refused, not modelled.** If sampled items never came back labeled, this tells you and stops. Reweighting for nonresponse needs a model of why the labels are missing, and inventing one silently would be the same class of mistake this module is about.

**The estimate is not clamped to the metric's natural range.** A rate estimate can come back above 1 when a rare high-residual stratum is upweighted. Clamping would look tidier and would destroy unbiasedness, so the number stands and `outOfRange` goes up. Treat it as a signal that the allocation is too thin somewhere.

**Poisson variance is the standard Horvitz Thompson estimator, which assumes independent selection across items.** If your sampler drew without replacement in a way you approximated as Poisson, the reported variance is conservative rather than wrong.

**A plan is only as good as its pilot.** `planLabels` takes the spread of the judge error in each stratum from the pilot labels and treats it as known. A stratum where a thin pilot happened to see no disagreement gets only the floor, and the expected half width is a forecast, not a guarantee. The pilot has to be a `srswor` or `stratified` sample with at least two labels in every stratum.

**The planned sample is a fresh draw, not a top-up.** The sizes in the plan depend on the pilot labels, so appending the pilot to the new sample is not the design `drawSample` drew. A label is a fixed property of its item, though, so when the fresh draw lands on an item the pilot already labeled, reuse that label rather than buying it twice.

**One metric per call, and no ratio metrics.** The target is a population mean of a per-item value. Accuracy, pass rate, and mean score fit. A ratio of two estimated totals, or a metric defined only over a judge-selected subpopulation, does not.

## Test

```bash
npm install
npm test   # 101 tests: refusals, positivity, the design audit, unbiasedness under
           # repeated sampling, the naive estimator failing on the same data, and
           # the label planner checked against brute force and against fresh draws
```

The adversarial tests run the four line implementation over the same frames and assert that it misses. `test/estimate.test.ts` includes a 500 replication Monte Carlo showing this estimator unbiased and covering at the stated rate under a judge-dependent Poisson design, while the naive one is biased by nine points and covers zero times out of 500.

## License

MIT
