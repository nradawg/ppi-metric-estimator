import { describe, expect, it } from 'vitest';
import { PpiError, estimateMetric, judgeMeanOf, type Design, type FrameItem } from '../src/index.js';
import {
  CLEAN,
  CLEAN_RATE,
  CLEAN_SAMPLE,
  FLAGGED,
  FLAGGED_SAMPLE,
  FRAME_SIZE,
  JUDGE_PASS_RATE,
  TRUE_PASS_RATE,
  buildFrame,
  goldValueOf,
  honestSampleIds,
  labelsFor,
  mulberry32,
  naiveEstimate,
  poissonProbabilities,
} from './helpers.js';

const STRATIFIED: Design = {
  kind: 'stratified',
  sampleSizes: { flagged: FLAGGED_SAMPLE, clean: CLEAN_SAMPLE },
};

function pick(pool: readonly string[], count: number, random: () => number): string[] {
  const copy = [...pool];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    const a = copy[i];
    const b = copy[j];
    if (a === undefined || b === undefined) continue;
    copy[i] = b;
    copy[j] = a;
  }
  return copy.slice(0, count);
}

function drawSrswor(
  frame: readonly FrameItem[],
  ids: readonly string[],
  sampleSize: number,
  random: () => number,
) {
  const drawn = pick(ids, sampleSize, random);
  return estimateMetric({
    frame,
    gold: labelsFor(drawn),
    design: { kind: 'srswor', sampleSize, drawn },
  });
}

describe('the honest designs land on the truth', () => {
  it('recovers the population pass rate exactly under a stratified design', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const result = estimateMetric({ frame, gold, design: STRATIFIED });
    expect(result.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
    expect(result.judgeMean).toBeCloseTo(JUDGE_PASS_RATE, 12);
    expect(result.lower).toBeLessThan(TRUE_PASS_RATE);
    expect(result.upper).toBeGreaterThan(TRUE_PASS_RATE);
  });

  it('recovers it under a Poisson design that deliberately oversamples the flagged items', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const result = estimateMetric({
      frame,
      gold,
      design: { kind: 'poisson', inclusionProbabilities: poissonProbabilities() },
    });
    expect(result.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
    // The flagged items were seven times more likely to be labeled than
    // the clean ones. That is allowed, and it is where the efficiency
    // comes from, because the probability was known in advance.
    expect(result.diagnostics.minInclusionProbability).toBeCloseTo(CLEAN_RATE, 12);
  });

  it('reports the correction term separately from the judge mean', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const result = estimateMetric({ frame, gold, design: STRATIFIED });
    expect(result.rectifier).toBeCloseTo(TRUE_PASS_RATE - JUDGE_PASS_RATE, 12);
    expect(result.lambda).toBe(1);
  });

  it('computes a hand checkable simple random sample', () => {
    // Eight items, half labeled. Judge mean 0.5. The judge is wrong on
    // exactly one labeled item, in the direction of pessimism, so the
    // correction is +1/4 and the estimate is 0.75.
    const frame: FrameItem[] = [
      { id: 'a', judge: 1 },
      { id: 'b', judge: 1 },
      { id: 'c', judge: 1 },
      { id: 'd', judge: 1 },
      { id: 'e', judge: 0 },
      { id: 'f', judge: 0 },
      { id: 'g', judge: 0 },
      { id: 'h', judge: 0 },
    ];
    const gold = [
      { id: 'a', value: 1 },
      { id: 'c', value: 1 },
      { id: 'e', value: 0 },
      { id: 'g', value: 1 },
    ];
    const result = estimateMetric({ frame, gold, design: { kind: 'srswor', sampleSize: 4 } });
    expect(result.estimate).toBeCloseTo(0.75, 12);
    expect(result.standardError).toBeCloseTo(Math.sqrt(0.03125), 12);
    expect(result.degreesOfFreedom).toBe(3);
    expect(result.criticalValue).toBeCloseTo(3.18244630, 6);
  });

  it('does not depend on the order the gold labels arrive in', () => {
    const frame = buildFrame();
    const ids = honestSampleIds();
    const forward = estimateMetric({ frame, gold: labelsFor(ids), design: STRATIFIED });
    const backward = estimateMetric({
      frame,
      gold: labelsFor([...ids].reverse()),
      design: STRATIFIED,
    });
    expect(backward.estimate).toBeCloseTo(forward.estimate, 12);
    expect(backward.standardError).toBeCloseTo(forward.standardError, 12);
  });
});

describe('the mistake this module exists to stop', () => {
  const frame = buildFrame();
  const gold = labelsFor(honestSampleIds());

  it('the naive estimator on this exact data is confidently wrong', () => {
    // Same items, same labels. The only difference is that the naive
    // version averages the judge error without dividing by the chance
    // each item had of being labeled.
    const naive = naiveEstimate(frame, gold);
    expect(naive.estimate).toBeCloseTo(0.78, 12);
    expect(naive.lower).toBeGreaterThan(TRUE_PASS_RATE);
    // Nine points high, and the interval is under four points wide, so it
    // never touches the truth.
    expect(naive.upper - naive.lower).toBeLessThan(0.08);
  });

  it('weighting by the inclusion probability is the entire difference', () => {
    const weighted = estimateMetric({
      frame,
      gold,
      design: { kind: 'poisson', inclusionProbabilities: poissonProbabilities() },
    });
    const naive = naiveEstimate(frame, gold);
    expect(weighted.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
    expect(Math.abs(naive.estimate - TRUE_PASS_RATE)).toBeGreaterThan(0.08);
    expect(Math.abs(weighted.estimate - TRUE_PASS_RATE)).toBeLessThan(1e-12);
  });

  it('refuses the same data when it is declared as a uniform random sample', () => {
    let code = '';
    try {
      estimateMetric({ frame, gold, design: { kind: 'srswor', sampleSize: 500 } });
    } catch (error) {
      if (error instanceof PpiError) code = error.code;
    }
    expect(code).toBe('designMismatch');
  });

  it('a naive implementation would have returned that biased number without complaint', () => {
    // This is the point of the refusal above. Nothing about the shape of
    // the data is wrong: 500 labels, all ids valid, all values in range.
    // Only the content gives the design away.
    const naive = naiveEstimate(frame, gold);
    expect(naive.estimate).toBeGreaterThan(0.77);
    expect(naive.lower).toBeGreaterThan(0.74);
    expect(naive.upper).toBeLessThan(0.82);
    expect(TRUE_PASS_RATE).toBeLessThan(naive.lower);
  });

  it('the audit reports the exact gap in standard errors when the threshold is lifted', () => {
    const result = estimateMetric({
      frame,
      gold,
      design: { kind: 'srswor', sampleSize: 500 },
      auditThreshold: Number.POSITIVE_INFINITY,
    });
    // The escape hatch produces a number, and the number is the biased
    // one, with the evidence against it sitting in the diagnostics.
    expect(result.estimate).toBeCloseTo(0.78, 12);
    expect(result.diagnostics.audit.z).toBeLessThan(-15);
    expect(result.diagnostics.audit.populationJudgeMean).toBeCloseTo(0.7, 12);
    expect(result.diagnostics.audit.sampledJudgeMean).toBeCloseTo(0.4, 12);
    expect(result.diagnostics.audit.threshold).toBe(Number.POSITIVE_INFINITY);
  });

  it('the audit passes cleanly when the design is declared honestly', () => {
    const result = estimateMetric({
      frame,
      gold,
      design: { kind: 'poisson', inclusionProbabilities: poissonProbabilities() },
    });
    expect(result.diagnostics.audit.z).toBeCloseTo(0, 10);
    expect(result.diagnostics.audit.sampledJudgeMean).toBeCloseTo(0.7, 12);
  });

  it('catches a merely tilted sample, and accepts the same items once they are declared honestly', () => {
    // Half the labels on flagged items where a uniform draw would have
    // given a quarter. Not the extreme case, just a thumb on the scale.
    const random = mulberry32(4242);
    const tilted = [
      ...pick(
        Array.from({ length: FLAGGED }, (_, k) => `f${k}`),
        250,
        random,
      ),
      ...pick(
        Array.from({ length: CLEAN }, (_, k) => `u${k}`),
        250,
        random,
      ),
    ];
    const tiltedGold = labelsFor(tilted);

    let code = '';
    try {
      estimateMetric({ frame, gold: tiltedGold, design: { kind: 'srswor', sampleSize: 500 } });
    } catch (error) {
      if (error instanceof PpiError) code = error.code;
    }
    expect(code).toBe('designMismatch');

    // The tilt itself was never the problem. Declared as what it is, the
    // same 500 labels give a perfectly good estimate.
    const honest = estimateMetric({
      frame,
      gold: tiltedGold,
      design: { kind: 'stratified', sampleSizes: { flagged: 250, clean: 250 } },
    });
    expect(honest.lower).toBeLessThan(TRUE_PASS_RATE);
    expect(honest.upper).toBeGreaterThan(TRUE_PASS_RATE);
  });
});

describe('repeated sampling', () => {
  it('is unbiased and covers at the stated rate under a judge dependent Poisson design', () => {
    const frame = buildFrame();
    const probabilities = poissonProbabilities();
    const random = mulberry32(20260815);
    let total = 0;
    let covered = 0;
    let naiveTotal = 0;
    let naiveCovered = 0;
    const replications = 500;

    for (let replication = 0; replication < replications; replication += 1) {
      const drawn: string[] = [];
      for (let k = 0; k < FLAGGED; k += 1) if (random() < 0.5) drawn.push(`f${k}`);
      for (let k = 0; k < CLEAN; k += 1) if (random() < CLEAN_RATE) drawn.push(`u${k}`);
      const gold = labelsFor(drawn);
      const result = estimateMetric({
        frame,
        gold,
        design: { kind: 'poisson', inclusionProbabilities: probabilities, drawn },
      });
      total += result.estimate;
      if (result.lower <= TRUE_PASS_RATE && TRUE_PASS_RATE <= result.upper) covered += 1;

      const naive = naiveEstimate(frame, gold);
      naiveTotal += naive.estimate;
      if (naive.lower <= TRUE_PASS_RATE && TRUE_PASS_RATE <= naive.upper) naiveCovered += 1;
    }

    expect(Math.abs(total / replications - TRUE_PASS_RATE)).toBeLessThan(0.005);
    expect(covered / replications).toBeGreaterThan(0.9);
    expect(covered / replications).toBeLessThan(0.995);

    // The same 500 draws, run through the four line version. The bias is
    // roughly six times the width of its own interval, and it never once
    // covers the truth.
    expect(naiveTotal / replications).toBeGreaterThan(0.77);
    expect(naiveCovered).toBe(0);
  });

  it('is unbiased under a plain uniform sample too', () => {
    const frame = buildFrame();
    const ids = frame.map((item) => item.id);
    const random = mulberry32(7);
    let total = 0;
    let covered = 0;
    const replications = 200;
    const sampleSize = 400;

    for (let replication = 0; replication < replications; replication += 1) {
      const result = drawSrswor(frame, ids, sampleSize, random);
      total += result.estimate;
      if (result.lower <= TRUE_PASS_RATE && TRUE_PASS_RATE <= result.upper) covered += 1;
    }

    expect(Math.abs(total / replications - TRUE_PASS_RATE)).toBeLessThan(0.005);
    expect(covered / replications).toBeGreaterThan(0.9);
  });
});

describe('what the judge is actually worth', () => {
  const frame = buildFrame();
  const gold = labelsFor(honestSampleIds());

  it('reports a variance ratio below one when the judge is informative', () => {
    const result = estimateMetric({
      frame,
      gold,
      design: { kind: 'poisson', inclusionProbabilities: poissonProbabilities() },
    });
    expect(result.diagnostics.varianceRatioVsGoldOnly).toBeLessThan(0.2);
    expect(result.diagnostics.effectiveGoldLabels).toBeGreaterThan(result.goldCount * 5);
  });

  it('reports a ratio above one when the judge is noise, instead of hiding it', () => {
    // The judge here is uncorrelated with the truth. Putting full weight
    // on it adds its noise to the correction and produces an interval
    // WIDER than ignoring the judge, which is the opposite of what anyone
    // adopting a judge expects.
    const noisyFrame: FrameItem[] = [];
    for (let k = 0; k < 600; k += 1) noisyFrame.push({ id: `n${k}`, judge: k % 2 });
    const random = mulberry32(99);
    const drawn: string[] = [];
    for (let k = 0; k < 600; k += 1) if (random() < 0.25) drawn.push(`n${k}`);
    const noisyGold = drawn.map((id) => ({ id, value: Number(id.slice(1)) % 3 === 0 ? 1 : 0 }));
    const probabilities: Record<string, number> = {};
    for (const item of noisyFrame) probabilities[item.id] = 0.25;

    const classic = estimateMetric({
      frame: noisyFrame,
      gold: noisyGold,
      design: { kind: 'poisson', inclusionProbabilities: probabilities },
    });
    expect(classic.diagnostics.varianceRatioVsGoldOnly).toBeGreaterThan(1);
    expect(classic.diagnostics.effectiveGoldLabels).toBeLessThan(classic.goldCount);

    const tuned = estimateMetric({
      frame: noisyFrame,
      gold: noisyGold,
      design: { kind: 'poisson', inclusionProbabilities: probabilities },
      tuning: 'optimal',
    });
    expect(tuned.diagnostics.varianceRatioVsGoldOnly).toBeLessThanOrEqual(1);
    expect(tuned.standardError).toBeLessThan(classic.standardError);
  });

  it('keeps lambda at one unless tuning is asked for', () => {
    const result = estimateMetric({ frame, gold, design: STRATIFIED });
    expect(result.lambda).toBe(1);
  });

  it('picks a lambda that does not widen the interval', () => {
    const design: Design = { kind: 'poisson', inclusionProbabilities: poissonProbabilities() };
    const classic = estimateMetric({ frame, gold, design });
    const tuned = estimateMetric({ frame, gold, design, tuning: 'optimal' });
    expect(tuned.standardError).toBeLessThanOrEqual(classic.standardError);
    expect(tuned.lambda).not.toBe(1);
    expect(tuned.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
  });

  it('falls back to lambda one when the judge is constant inside every stratum', () => {
    // Nothing within a stratum distinguishes the items by judge score, so
    // no weight on the judge reduces the within-stratum spread and the
    // minimisation has no unique answer. Returning the classic estimator
    // beats dividing by zero.
    const tuned = estimateMetric({ frame, gold, design: STRATIFIED, tuning: 'optimal' });
    expect(tuned.lambda).toBe(1);
  });

  it('falls back to the classic estimator when the judge is constant', () => {
    const flat: FrameItem[] = [];
    for (let k = 0; k < 100; k += 1) flat.push({ id: `c${k}`, judge: 0.5 });
    const gold100 = Array.from({ length: 20 }, (_, k) => ({
      id: `c${k * 5}`,
      value: k % 4 === 0 ? 0 : 1,
    }));
    const result = estimateMetric({
      frame: flat,
      gold: gold100,
      design: { kind: 'srswor', sampleSize: 20 },
      tuning: 'optimal',
    });
    expect(result.lambda).toBe(1);
    expect(Number.isFinite(result.estimate)).toBe(true);
  });
});

describe('intervals', () => {
  const frame = buildFrame();
  const gold = labelsFor(honestSampleIds());

  it('widens as the confidence level rises', () => {
    const ninety = estimateMetric({ frame, gold, design: STRATIFIED, level: 0.9 });
    const ninetyNine = estimateMetric({ frame, gold, design: STRATIFIED, level: 0.99 });
    expect(ninetyNine.upper - ninetyNine.lower).toBeGreaterThan(ninety.upper - ninety.lower);
  });

  it('is wider under t than under the normal, at the same level', () => {
    const withT = estimateMetric({ frame, gold, design: STRATIFIED });
    const withNormal = estimateMetric({ frame, gold, design: STRATIFIED, quantile: 'normal' });
    expect(withT.criticalValue).toBeGreaterThan(withNormal.criticalValue);
    expect(withT.estimate).toBeCloseTo(withNormal.estimate, 12);
  });

  it('narrows as the gold budget grows', () => {
    const random = mulberry32(31337);
    const ids = frame.map((item) => item.id);
    const small = drawSrswor(frame, ids, 100, random);
    const large = drawSrswor(frame, ids, 500, random);
    expect(large.standardError).toBeLessThan(small.standardError);
    expect(large.standardError / small.standardError).toBeLessThan(0.6);
  });

  it('collapses to a point when the whole frame was labeled', () => {
    const everything = buildFrame().map((item) => ({ id: item.id, value: goldValueOf(item.id) }));
    const result = estimateMetric({
      frame: buildFrame(),
      gold: everything,
      design: { kind: 'srswor', sampleSize: FRAME_SIZE },
    });
    expect(result.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
    expect(result.standardError).toBe(0);
    expect(result.lower).toBe(result.upper);
    expect(result.criticalValue).toBe(0);
  });

  it('handles a census of one stratum alongside a sample of another', () => {
    const ids = [
      ...Array.from({ length: FLAGGED }, (_, k) => `f${k}`),
      ...Array.from({ length: CLEAN_SAMPLE }, (_, k) => `u${k * 7}`),
    ];
    const result = estimateMetric({
      frame: buildFrame(),
      gold: labelsFor(ids),
      design: { kind: 'stratified', sampleSizes: { flagged: FLAGGED, clean: CLEAN_SAMPLE } },
    });
    expect(result.estimate).toBeCloseTo(TRUE_PASS_RATE, 12);
    // The censused stratum contributes no uncertainty and spends no
    // degrees of freedom on being estimated.
    expect(result.degreesOfFreedom).toBe(CLEAN_SAMPLE - 1);
  });

  it('reports an estimate outside the declared range instead of clamping it', () => {
    // A rare stratum with a large residual and a small inclusion
    // probability can push a rate estimate past 1. Clamping would look
    // tidier and would destroy unbiasedness, so the number stands and the
    // flag goes up.
    const wide: FrameItem[] = [];
    const probabilities: Record<string, number> = {};
    for (let k = 0; k < 95; k += 1) {
      wide.push({ id: `p${k}`, judge: 1 });
      probabilities[`p${k}`] = 0.5;
    }
    for (let k = 0; k < 5; k += 1) {
      wide.push({ id: `q${k}`, judge: 0 });
      probabilities[`q${k}`] = 0.1;
    }
    const rareGold = [
      ...Array.from({ length: 48 }, (_, k) => ({ id: `p${k}`, value: 1 })),
      ...Array.from({ length: 5 }, (_, k) => ({ id: `q${k}`, value: 1 })),
    ];
    const result = estimateMetric({
      frame: wide,
      gold: rareGold,
      design: { kind: 'poisson', inclusionProbabilities: probabilities },
      range: [0, 1],
    });
    expect(result.estimate).toBeCloseTo(1.45, 12);
    expect(result.outOfRange).toBe(true);
    expect(result.lower).toBeGreaterThan(1);
  });
});

describe('diagnostics', () => {
  it('says plainly when nonresponse could not be checked', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const withoutDrawn = estimateMetric({
      frame,
      gold,
      design: { kind: 'poisson', inclusionProbabilities: poissonProbabilities() },
    });
    expect(withoutDrawn.diagnostics.nonresponseChecked).toBe(false);

    const withDrawn = estimateMetric({
      frame,
      gold,
      design: {
        kind: 'poisson',
        inclusionProbabilities: poissonProbabilities(),
        drawn: honestSampleIds(),
      },
    });
    expect(withDrawn.diagnostics.nonresponseChecked).toBe(true);
  });

  it('reports the frame size, the gold count, and the design kind', () => {
    const result = estimateMetric({
      frame: buildFrame(),
      gold: labelsFor(honestSampleIds()),
      design: STRATIFIED,
    });
    expect(result.frameSize).toBe(FRAME_SIZE);
    expect(result.goldCount).toBe(FLAGGED_SAMPLE + CLEAN_SAMPLE);
    expect(result.diagnostics.designKind).toBe('stratified');
  });

  it('exposes the population judge mean on its own', () => {
    expect(judgeMeanOf(buildFrame())).toBeCloseTo(JUDGE_PASS_RATE, 12);
  });
});
