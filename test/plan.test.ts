import { describe, expect, it } from 'vitest';
import {
  PpiError,
  drawSample,
  estimateMetric,
  planLabels,
  type Design,
  type FrameItem,
} from '../src/index.js';
import {
  CLEAN,
  FLAGGED,
  FRAME_SIZE,
  TRUE_PASS_RATE,
  buildFrame,
  honestSampleIds,
  labelsFor,
} from './helpers.js';

const PILOT_DESIGN: Design = { kind: 'stratified', sampleSizes: { flagged: 300, clean: 200 } };

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof PpiError) return error.code;
    throw error;
  }
  return 'did not throw';
}

describe('drawSample', () => {
  it('draws exactly the declared stratum sizes and is replayable from the seed', () => {
    const frame = buildFrame();
    const first = drawSample({ frame, design: PILOT_DESIGN, seed: 7 });
    const again = drawSample({ frame, design: PILOT_DESIGN, seed: 7 });
    const other = drawSample({ frame, design: PILOT_DESIGN, seed: 8 });
    expect(first.ids).toEqual(again.ids);
    expect(first.ids).not.toEqual(other.ids);
    expect(new Set(first.ids).size).toBe(500);
    expect(first.ids.filter((id) => id.startsWith('f'))).toHaveLength(300);
    expect(first.ids.filter((id) => id.startsWith('u'))).toHaveLength(200);
    expect(first.design.drawn).toEqual(first.ids);
  });

  it('hands back a design the estimator accepts, with the nonresponse check switched on', () => {
    const frame = buildFrame();
    const sample = drawSample({ frame, design: PILOT_DESIGN, seed: 11 });
    const result = estimateMetric({ frame, gold: labelsFor(sample.ids), design: sample.design });
    expect(result.diagnostics.nonresponseChecked).toBe(true);
    expect(result.lower).toBeLessThan(TRUE_PASS_RATE);
    expect(result.upper).toBeGreaterThan(TRUE_PASS_RATE);
    // One label going missing is now a refusal instead of a quietly smaller sample.
    const short = labelsFor(sample.ids.slice(1));
    expect(codeOf(() => estimateMetric({ frame, gold: short, design: sample.design }))).toBe(
      'designMismatch',
    );
  });

  it('gives every item the declared inclusion probability under a simple random sample', () => {
    const frame: FrameItem[] = Array.from({ length: 10 }, (_, k) => ({ id: `i${k}`, judge: k % 2 }));
    const hits = new Map<string, number>();
    const draws = 4000;
    for (let seed = 0; seed < draws; seed += 1) {
      const sample = drawSample({ frame, design: { kind: 'srswor', sampleSize: 3 }, seed });
      expect(sample.ids).toHaveLength(3);
      for (const id of sample.ids) hits.set(id, (hits.get(id) ?? 0) + 1);
    }
    // Declared probability is 3 / 10. The binomial standard error at 4000 draws is 0.0072.
    for (const item of frame) {
      expect((hits.get(item.id) ?? 0) / draws).toBeGreaterThan(0.3 - 0.03);
      expect((hits.get(item.id) ?? 0) / draws).toBeLessThan(0.3 + 0.03);
    }
  });

  it('draws a Poisson sample at the per item rates', () => {
    const frame = buildFrame();
    const inclusionProbabilities: Record<string, number> = {};
    for (const item of frame) inclusionProbabilities[item.id] = item.stratum === 'flagged' ? 0.5 : 0.1;
    const sample = drawSample({ frame, design: { kind: 'poisson', inclusionProbabilities }, seed: 3 });
    const flagged = sample.ids.filter((id) => id.startsWith('f')).length;
    const clean = sample.ids.length - flagged;
    // Expected 300 and 140, with binomial standard deviations of 12.2 and 11.2.
    expect(Math.abs(flagged - 300)).toBeLessThan(50);
    expect(Math.abs(clean - 140)).toBeLessThan(45);
    const result = estimateMetric({ frame, gold: labelsFor(sample.ids), design: sample.design });
    expect(Math.abs(result.estimate - TRUE_PASS_RATE)).toBeLessThan(4 * result.standardError);
  });

  it('refuses what the estimator would refuse, before any labels are bought', () => {
    const frame = buildFrame();
    expect(codeOf(() => drawSample({ frame, design: { kind: 'judgeFlagged' }, seed: 1 }))).toBe(
      'nonProbabilityDesign',
    );
    expect(
      codeOf(() =>
        drawSample({ frame, design: { kind: 'stratified', sampleSizes: { flagged: 300, clean: 0 } }, seed: 1 }),
      ),
    ).toBe('positivityViolation');
    expect(codeOf(() => drawSample({ frame, design: { kind: 'srswor', sampleSize: 5000 }, seed: 1 }))).toBe(
      'badDesign',
    );
    expect(codeOf(() => drawSample({ frame, design: PILOT_DESIGN, seed: 0.5 }))).toBe('badOptions');
  });
});

describe('planLabels', () => {
  const frame = buildFrame();
  const pilot = { gold: labelsFor(honestSampleIds()), design: PILOT_DESIGN };

  // The pilot holds 300 flagged labels of which 60 are passes and 200 clean
  // labels of which 20 are failures, so the residual variances are
  // 0.2 * 0.8 * 300 / 299 and 0.1 * 0.9 * 200 / 199.
  const flaggedVariance = (0.16 * 300) / 299;
  const cleanVariance = (0.09 * 200) / 199;
  const varianceAt = (flagged: number, clean: number): number =>
    0.3 * 0.3 * flaggedVariance * (1 / flagged - 1 / FLAGGED) +
    0.7 * 0.7 * cleanVariance * (1 / clean - 1 / CLEAN);

  it('spends a fixed budget on the allocation no other split beats', () => {
    const plan = planLabels({ frame, pilot, budget: 550 });
    expect(plan.totalLabels).toBe(550);
    // Neyman allocation by hand: N_h * S_h is 600 * 0.4007 = 240.4 and
    // 1400 * 0.3008 = 421.1, so the flagged share is 0.3634 of 550, or 200.
    expect(plan.design).toEqual({ kind: 'stratified', sampleSizes: { flagged: 200, clean: 350 } });
    expect(plan.strata.find((s) => s.key === 'flagged')?.residualSd).toBeCloseTo(Math.sqrt(flaggedVariance), 12);
    expect(plan.strata.find((s) => s.key === 'clean')?.residualSd).toBeCloseTo(Math.sqrt(cleanVariance), 12);
    expect(plan.expectedStandardError).toBeCloseTo(Math.sqrt(varianceAt(200, 350)), 12);
    expect(plan.expectedStandardError).toBeCloseTo(0.011964, 5);

    let bestVariance = Infinity;
    for (let flagged = 2; flagged <= 548; flagged += 1) {
      bestVariance = Math.min(bestVariance, varianceAt(flagged, 550 - flagged));
    }
    expect(plan.expectedStandardError ** 2).toBeCloseTo(bestVariance, 14);
    expect(plan.expectedHalfWidth).toBeLessThanOrEqual(plan.proportionalHalfWidth);
    expect(plan.targetMet).toBe(false);
  });

  it('finds the fewest labels that reach a target half width', () => {
    const plan = planLabels({ frame, pilot, targetHalfWidth: 0.02 });
    expect(plan.targetMet).toBe(true);
    expect(plan.expectedHalfWidth).toBeLessThanOrEqual(0.02);
    const sizes = plan.design.sampleSizes;
    const flagged = sizes['flagged'] ?? 0;
    const clean = sizes['clean'] ?? 0;
    // Taking one label back from either stratum must miss the target even
    // at the normal quantile, which is the smallest critical value there is.
    expect(1.959964 * Math.sqrt(varianceAt(flagged - 1, clean))).toBeGreaterThan(0.02 * 0.999);
    expect(1.959964 * Math.sqrt(varianceAt(flagged, clean - 1))).toBeGreaterThan(0.02 * 0.999);
    expect(plan.totalLabels).toBe(flagged + clean);
    expect(plan.totalLabels).toBeLessThan(FRAME_SIZE);
  });

  it('predicts the interval the estimator then reports on fresh draws from the plan', () => {
    const plan = planLabels({ frame, pilot, targetHalfWidth: 0.025 });
    let widthTotal = 0;
    let covered = 0;
    const replications = 300;
    for (let seed = 0; seed < replications; seed += 1) {
      const sample = drawSample({ frame, design: plan.design, seed });
      const result = estimateMetric({ frame, gold: labelsFor(sample.ids), design: sample.design });
      widthTotal += (result.upper - result.lower) / 2;
      if (result.lower <= TRUE_PASS_RATE && TRUE_PASS_RATE <= result.upper) covered += 1;
    }
    expect(widthTotal / replications).toBeGreaterThan(plan.expectedHalfWidth * 0.95);
    expect(widthTotal / replications).toBeLessThan(plan.expectedHalfWidth * 1.05);
    expect(covered / replications).toBeGreaterThan(0.91);
  });

  it('stops at a census when the target is tighter than the frame can give', () => {
    const plan = planLabels({ frame, pilot, targetHalfWidth: 1e-9 });
    expect(plan.totalLabels).toBe(FRAME_SIZE);
    expect(plan.expectedHalfWidth).toBe(0);
    expect(plan.targetMet).toBe(true);
  });

  it('refuses requests it could only answer by guessing', () => {
    expect(codeOf(() => planLabels({ frame, pilot }))).toBe('badOptions');
    expect(codeOf(() => planLabels({ frame, pilot, budget: 500, targetHalfWidth: 0.02 }))).toBe('badOptions');
    expect(codeOf(() => planLabels({ frame, pilot, budget: 3 }))).toBe('badOptions');
    expect(codeOf(() => planLabels({ frame, pilot, targetHalfWidth: 0 }))).toBe('badOptions');
    expect(
      codeOf(() => planLabels({ frame, pilot: { gold: pilot.gold, design: { kind: 'convenience' } }, budget: 500 })),
    ).toBe('nonProbabilityDesign');
    const inclusionProbabilities: Record<string, number> = {};
    for (const item of frame) inclusionProbabilities[item.id] = 0.25;
    expect(
      codeOf(() =>
        planLabels({ frame, pilot: { gold: pilot.gold, design: { kind: 'poisson', inclusionProbabilities } }, budget: 500 }),
      ),
    ).toBe('badOptions');
  });

  it('refuses a pilot that left a stratum unseen', () => {
    // A proportional uniform pilot: every fourth item, 150 flagged and 350 clean.
    const ids: string[] = [];
    for (let k = 0; k < FLAGGED; k += 4) ids.push(`f${k}`);
    for (let k = 0; k < CLEAN; k += 4) ids.push(`u${k}`);
    const withRare = frame.map((item) =>
      item.id === 'u1' || item.id === 'u2' || item.id === 'u3' ? { ...item, stratum: 'rare' } : item,
    );
    const uniform = { gold: labelsFor(ids), design: { kind: 'srswor', sampleSize: 500 } as Design };
    expect(planLabels({ frame, pilot: uniform, budget: 500 }).totalLabels).toBe(500);
    expect(codeOf(() => planLabels({ frame: withRare, pilot: uniform, budget: 500 }))).toBe('badGold');
  });
});
