import type { FrameItem, GoldLabel } from '../src/index.js';

/**
 * A population where the judge and the humans disagree in a structured
 * way, which is the only case where any of this matters.
 *
 * 600 items the judge marks as failures, of which 120 are actually fine.
 * 1400 items the judge passes, of which 140 are actually broken.
 * True pass rate 0.690, judge pass rate 0.700.
 *
 * The numbers are laid out so that the "honest" sample below is exactly
 * proportional inside each stratum, which lets tests assert the estimate
 * to the last decimal instead of within a tolerance.
 */
export const FLAGGED = 600;
export const CLEAN = 1400;
export const FRAME_SIZE = FLAGGED + CLEAN;
export const TRUE_PASS_RATE = 0.69;
export const JUDGE_PASS_RATE = 0.7;
export const FLAGGED_SAMPLE = 300;
export const CLEAN_SAMPLE = 200;
export const CLEAN_RATE = 1 / 7;

export function buildFrame(): FrameItem[] {
  const frame: FrameItem[] = [];
  for (let k = 0; k < FLAGGED; k += 1) {
    frame.push({ id: `f${k}`, judge: 0, stratum: 'flagged' });
  }
  for (let k = 0; k < CLEAN; k += 1) {
    frame.push({ id: `u${k}`, judge: 1, stratum: 'clean' });
  }
  return frame;
}

/** The human verdict for every item, whether or not it would ever be labeled. */
export function goldValueOf(id: string): number {
  const index = Number(id.slice(1));
  if (id.startsWith('f')) return index % 5 === 0 ? 1 : 0;
  return index % 10 === 0 ? 0 : 1;
}

export function labelsFor(ids: readonly string[]): GoldLabel[] {
  return ids.map((id) => ({ id, value: goldValueOf(id) }));
}

/**
 * 300 flagged and 200 clean, chosen on a stride so the sample is exactly
 * proportional within each stratum. Under the stratified or Poisson design
 * that produced it, the estimate lands on the truth exactly, which is what
 * lets the tests below assert equality rather than closeness.
 */
export function honestSampleIds(): string[] {
  const ids: string[] = [];
  for (let k = 0; k < FLAGGED; k += 2) ids.push(`f${k}`);
  for (let k = 0; k < CLEAN; k += 7) ids.push(`u${k}`);
  return ids;
}

export function poissonProbabilities(): Record<string, number> {
  const probabilities: Record<string, number> = {};
  for (let k = 0; k < FLAGGED; k += 1) probabilities[`f${k}`] = 0.5;
  for (let k = 0; k < CLEAN; k += 1) probabilities[`u${k}`] = CLEAN_RATE;
  return probabilities;
}

/**
 * What a four line implementation computes: the judge mean plus the
 * unweighted average of the judge's error on the labeled items. Correct
 * only when every item was equally likely to be labeled.
 */
export function naiveEstimate(
  frame: readonly FrameItem[],
  gold: readonly GoldLabel[],
): { estimate: number; lower: number; upper: number } {
  let judgeTotal = 0;
  const judgeById = new Map<string, number>();
  for (const item of frame) {
    judgeTotal += item.judge;
    judgeById.set(item.id, item.judge);
  }
  const judgeMean = judgeTotal / frame.length;
  const residuals = gold.map((label) => label.value - (judgeById.get(label.id) ?? 0));
  const mean = residuals.reduce((a, b) => a + b, 0) / residuals.length;
  let squares = 0;
  for (const r of residuals) squares += (r - mean) * (r - mean);
  const standardError = Math.sqrt(squares / (residuals.length - 1) / residuals.length);
  const estimate = judgeMean + mean;
  return {
    estimate,
    lower: estimate - 1.959963985 * standardError,
    upper: estimate + 1.959963985 * standardError,
  };
}

/** Deterministic PRNG so the Monte Carlo tests are reproducible in CI. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
