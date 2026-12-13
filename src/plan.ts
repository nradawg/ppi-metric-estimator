/**
 * The two steps that come before the estimator: deciding how many human
 * labels to buy and where to spend them, and then actually drawing them.
 *
 * The estimator refuses a gold set that was not a probability sample and
 * tells the caller to randomize. That advice is only worth something if
 * randomizing is one function call, so `drawSample` is that call: it takes
 * a frame and a declared design, draws from exactly that design with a
 * seeded generator, and hands back the design with `drawn` filled in, so
 * the nonresponse check downstream is exact rather than skipped.
 *
 * `planLabels` answers the question that precedes it. A small pilot round
 * shows how much the judge's error varies inside each stratum, and from
 * that the allocation that minimises the variance of the final estimate
 * follows directly. Labels go where the stratum is large and the judge is
 * erratic, which is the formal version of "label the flagged ones", minus
 * the part where the clean ones get nothing.
 */

import { PpiError } from './errors.js';
import {
  resolveDesign,
  validateFrame,
  type Design,
  type FrameItem,
  type GoldLabel,
  type ProbabilityDesign,
  type StratifiedDesign,
} from './design.js';
import { estimateMetric } from './estimate.js';
import { criticalValue, inverseNormalCdf, unbiasedVariance, type QuantileKind } from './stats.js';

export interface DrawRequest {
  /** Every item the judge scored. */
  readonly frame: readonly FrameItem[];
  /** The design to draw from. Any `drawn` list already on it is ignored and replaced. */
  readonly design: Design;
  /**
   * Seed for the generator. Required, because a draw that cannot be
   * replayed cannot be audited, and "we shuffled it" is how a convenience
   * sample gets recorded as a random one.
   */
  readonly seed: number;
}

export interface DrawnSample {
  /** The ids to send to the annotators, in frame order. */
  readonly ids: readonly string[];
  /** The same design with `drawn` filled in. Pass it to `estimateMetric` unchanged. */
  readonly design: ProbabilityDesign;
}

/**
 * Draws the human labeling sample from a declared probability design.
 *
 * Non-probability designs are refused with the same explanation the
 * estimator gives, and a structurally wrong design fails here, before any
 * annotator time has been spent on it.
 */
export function drawSample(request: DrawRequest): DrawnSample {
  if (request === null || typeof request !== 'object') {
    throw new PpiError(
      'drawSample takes a single request object with "frame", "design", and "seed".',
      'badOptions',
    );
  }
  const { frame, design, seed } = request;
  if (typeof seed !== 'number' || !Number.isInteger(seed)) {
    throw new PpiError(
      `The seed must be an integer, and it was ${String(seed)}. Record it next to the labels: ` +
        'the seed plus the frame is the proof that the sample was drawn and not chosen.',
      'badOptions',
    );
  }
  const frameById = validateFrame(frame);
  const random = mulberry32(seed);
  const chosen = new Set<string>();

  if (design !== null && typeof design === 'object' && design.kind === 'srswor') {
    const ids = frame.map((item) => item.id);
    for (const id of takeWithoutReplacement(ids, design.sampleSize, random)) chosen.add(id);
  } else if (design !== null && typeof design === 'object' && design.kind === 'stratified') {
    const pools = new Map<string, string[]>();
    for (const item of frame) {
      if (item.stratum === undefined) continue;
      const pool = pools.get(item.stratum);
      if (pool === undefined) pools.set(item.stratum, [item.id]);
      else pool.push(item.id);
    }
    const sizes = design.sampleSizes ?? {};
    for (const [key, pool] of pools) {
      for (const id of takeWithoutReplacement(pool, sizes[key] ?? 0, random)) chosen.add(id);
    }
  } else if (design !== null && typeof design === 'object' && design.kind === 'poisson') {
    const probabilities = design.inclusionProbabilities ?? {};
    for (const item of frame) {
      const pi = probabilities[item.id];
      if (typeof pi === 'number' && random() < pi) chosen.add(item.id);
    }
  }

  const ids = frame.filter((item) => chosen.has(item.id)).map((item) => item.id);
  if (ids.length === 0 && design !== null && typeof design === 'object' && design.kind === 'poisson') {
    // Checked against the empty selection first so that a malformed
    // probability table gets its own specific message from the resolver.
    resolveDesign(frame, frameById, [], { ...design, drawn: undefined });
    throw new PpiError(
      'The Poisson draw selected no items at all. Every inclusion probability is small enough ' +
        'that an empty sample was a live outcome, which means the expected label count is too ' +
        'low to estimate anything from. Raise the probabilities, or use a fixed size design.',
      'badDesign',
    );
  }

  // The resolver is the single place that decides whether a design is a
  // valid probability sample. Running the realised draw through it means a
  // design this function accepts is one the estimator will accept too.
  const withDrawn = { ...design, drawn: ids } as Design;
  resolveDesign(frame, frameById, ids, withDrawn);
  return { ids, design: withDrawn as ProbabilityDesign };
}

/** Partial Fisher Yates: uniform over subsets of the requested size. */
function takeWithoutReplacement(
  pool: readonly string[],
  count: number,
  random: () => number,
): string[] {
  const wanted = Number.isInteger(count) ? Math.max(0, Math.min(count, pool.length)) : 0;
  const copy = [...pool];
  for (let i = 0; i < wanted; i += 1) {
    const j = i + Math.floor(random() * (copy.length - i));
    const a = copy[i];
    const b = copy[j];
    if (a === undefined || b === undefined) continue;
    copy[i] = b;
    copy[j] = a;
  }
  return copy.slice(0, wanted);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface PlanRequest {
  /** Every item the judge scored, each with a `stratum`. */
  readonly frame: readonly FrameItem[];
  /**
   * A first round of human labels and the design that produced it. It has
   * to be a simple random or stratified sample, so that the labels inside
   * each stratum are an equal probability sample of that stratum.
   */
  readonly pilot: { readonly gold: readonly GoldLabel[]; readonly design: Design };
  /** Stop adding labels once the expected interval half width is at or below this. */
  readonly targetHalfWidth?: number;
  /** Or: spend exactly this many labels as well as they can be spent. Give one of the two. */
  readonly budget?: number;
  /** Two sided coverage level. Defaults to 0.95. */
  readonly level?: number;
  /** Critical value family for the expected half width. Defaults to `'t'`, like the estimator. */
  readonly quantile?: QuantileKind;
  /** Passed to the pilot estimate; the plan is made for the lambda it returns. Defaults to `'none'`. */
  readonly tuning?: 'none' | 'optimal';
  /** Floor on labels per stratum. Defaults to 2, the fewest a variance can be computed from. */
  readonly minPerStratum?: number;
}

export interface PlannedStratum {
  readonly key: string;
  readonly frameCount: number;
  readonly pilotCount: number;
  /** Standard deviation of `gold - lambda * judge` among the pilot labels in this stratum. */
  readonly residualSd: number;
  /** Labels the plan assigns here. */
  readonly sampleSize: number;
}

export interface LabelPlan {
  /** Ready to hand to `drawSample`. */
  readonly design: StratifiedDesign;
  readonly totalLabels: number;
  readonly expectedStandardError: number;
  readonly expectedHalfWidth: number;
  /** Half width the same number of labels would give if spread proportionally to stratum size. */
  readonly proportionalHalfWidth: number;
  /** Whether the expected half width is at or below `targetHalfWidth`. Always false when a budget was given instead. */
  readonly targetMet: boolean;
  readonly lambda: number;
  readonly level: number;
  readonly strata: readonly PlannedStratum[];
}

/**
 * Plans a stratified labeling round from a pilot.
 *
 * The expected variance of the stratified estimate is
 *
 *   sum over strata of (N_h / N)^2 * S_h^2 * (1 / n_h - 1 / N_h)
 *
 * where S_h is the spread of the judge's error in stratum h. It is
 * separable and convex in the n_h, so adding one label at a time to
 * whichever stratum buys the largest drop is exactly optimal for integer
 * sample sizes, caps at the stratum size included. That is Neyman
 * allocation without the rounding step and without ever asking for more
 * items than a stratum has.
 */
export function planLabels(request: PlanRequest): LabelPlan {
  if (request === null || typeof request !== 'object' || request.pilot === undefined) {
    throw new PpiError(
      'planLabels takes a request object with "frame", "pilot", and one of "targetHalfWidth" or "budget".',
      'badOptions',
    );
  }
  const { frame, pilot, targetHalfWidth, budget } = request;
  const level = request.level ?? 0.95;
  const quantile = request.quantile ?? 't';
  const minPerStratum = request.minPerStratum ?? 2;

  if ((targetHalfWidth === undefined) === (budget === undefined)) {
    throw new PpiError(
      'Give exactly one of "targetHalfWidth" (how tight the interval has to be) or "budget" ' +
        '(how many labels there is money for). With both, one of them would be silently ignored.',
      'badOptions',
    );
  }
  if (targetHalfWidth !== undefined && !(typeof targetHalfWidth === 'number' && targetHalfWidth > 0)) {
    throw new PpiError(
      `targetHalfWidth must be a positive number on the metric's own scale, and it was ` +
        `${String(targetHalfWidth)}. For a pass rate within two points either way, pass 0.02.`,
      'badOptions',
    );
  }
  if (budget !== undefined && !(Number.isInteger(budget) && budget > 0)) {
    throw new PpiError(
      `budget must be a positive whole number of labels, and it was ${String(budget)}.`,
      'badOptions',
    );
  }
  if (!(Number.isInteger(minPerStratum) && minPerStratum >= 2)) {
    throw new PpiError(
      `minPerStratum must be a whole number of at least 2, and it was ${String(minPerStratum)}. ` +
        'A stratum with one label has no spread to compute a variance from.',
      'badOptions',
    );
  }
  if (pilot.design?.kind === 'poisson') {
    throw new PpiError(
      'The pilot was drawn with a Poisson design, so labels inside a stratum were not equally ' +
        'likely and their unweighted spread is not the stratum spread. Plan from a pilot drawn ' +
        'with design kind "srswor" or "stratified".',
      'badOptions',
    );
  }

  // Running the estimator over the pilot validates the frame, the gold
  // labels and the design, audits the pilot, and settles lambda.
  const pilotEstimate = estimateMetric({
    frame,
    gold: pilot.gold,
    design: pilot.design,
    level,
    quantile,
    tuning: request.tuning ?? 'none',
  });
  const lambda = pilotEstimate.lambda;

  const judgeById = new Map<string, FrameItem>();
  const frameCounts = new Map<string, number>();
  for (const item of frame) {
    if (item.stratum === undefined) {
      throw new PpiError(
        `Frame item ${JSON.stringify(item.id)} has no stratum. The plan is an allocation across ` +
          'strata, so every frame item needs one. Bucketing by the judge verdict, or by judge ' +
          'score band, is the usual choice.',
        'badFrame',
      );
    }
    judgeById.set(item.id, item);
    frameCounts.set(item.stratum, (frameCounts.get(item.stratum) ?? 0) + 1);
  }
  const residuals = new Map<string, number[]>();
  for (const label of pilot.gold) {
    const item = judgeById.get(label.id);
    if (item === undefined || item.stratum === undefined) continue;
    const bucket = residuals.get(item.stratum) ?? [];
    bucket.push(label.value - lambda * item.judge);
    residuals.set(item.stratum, bucket);
  }

  const frameSize = frame.length;
  const keys = [...frameCounts.keys()];
  const counts: number[] = [];
  const spreads: number[] = [];
  const pilotCounts: number[] = [];
  for (const key of keys) {
    const frameCount = frameCounts.get(key) ?? 0;
    const bucket = residuals.get(key) ?? [];
    if (bucket.length < 2 && bucket.length < frameCount) {
      throw new PpiError(
        `The pilot has ${bucket.length} label${bucket.length === 1 ? '' : 's'} in stratum ` +
          `${JSON.stringify(key)}, which holds ${frameCount} frame items. The spread of the ` +
          'judge error there is unknown, and a plan that guessed it would put either nothing or ' +
          'everything into that stratum. Label at least two pilot items in every stratum.',
        'badGold',
      );
    }
    counts.push(frameCount);
    spreads.push(Math.sqrt(unbiasedVariance(bucket)));
    pilotCounts.push(bucket.length);
  }

  const sizes = counts.map((frameCount) => Math.min(minPerStratum, frameCount));
  const varianceOf = (allocation: readonly number[]): number => {
    let total = 0;
    for (let h = 0; h < keys.length; h += 1) {
      const frameCount = counts[h] ?? 0;
      const spread = spreads[h] ?? 0;
      const size = allocation[h] ?? 0;
      const share = frameCount / frameSize;
      total += share * share * spread * spread * (1 / size - 1 / frameCount);
    }
    return Math.max(0, total);
  };
  const halfWidthOf = (allocation: readonly number[], kind: QuantileKind): number => {
    const standardError = Math.sqrt(varianceOf(allocation));
    if (standardError === 0) return 0;
    let degreesOfFreedom = 0;
    for (let h = 0; h < keys.length; h += 1) {
      const size = allocation[h] ?? 0;
      if (size < (counts[h] ?? 0)) degreesOfFreedom += size - 1;
    }
    return criticalValue(level, kind, Math.max(1, degreesOfFreedom)) * standardError;
  };
  const totalOf = (allocation: readonly number[]): number => {
    let total = 0;
    for (const size of allocation) total += size;
    return total;
  };

  const floorTotal = totalOf(sizes);
  if (budget !== undefined && budget < floorTotal) {
    throw new PpiError(
      `A budget of ${budget} labels cannot cover ${keys.length} strata at ${minPerStratum} labels ` +
        `each, which needs ${floorTotal}. A stratum left without labels has inclusion ` +
        'probability zero, and the estimator would refuse the result. Raise the budget or merge strata.',
      'badOptions',
    );
  }

  const normal = inverseNormalCdf(1 - (1 - level) / 2);
  const reached = (): boolean => {
    if (targetHalfWidth === undefined) return false;
    // The normal quantile is a lower bound on the t one, so it is a cheap
    // way to skip the bisection until the answer is close.
    if (normal * Math.sqrt(varianceOf(sizes)) > targetHalfWidth) return false;
    return halfWidthOf(sizes, quantile) <= targetHalfWidth;
  };

  let total = floorTotal;
  while (!(budget !== undefined ? total >= budget : reached())) {
    let best = -1;
    let bestGain = -1;
    let bestRoom = 0;
    for (let h = 0; h < keys.length; h += 1) {
      const frameCount = counts[h] ?? 0;
      const size = sizes[h] ?? 0;
      const spread = spreads[h] ?? 0;
      if (size >= frameCount) continue;
      const share = frameCount / frameSize;
      const gain = share * share * spread * spread * (1 / size - 1 / (size + 1));
      const room = frameCount - size;
      if (gain > bestGain || (gain === bestGain && room > bestRoom)) {
        best = h;
        bestGain = gain;
        bestRoom = room;
      }
    }
    if (best < 0) break;
    sizes[best] = (sizes[best] ?? 0) + 1;
    total += 1;
  }

  // The comparison a team would otherwise have to take on faith: the same
  // spend, spread evenly, and how much wider that interval would be.
  const proportional = counts.map((frameCount) =>
    Math.min(frameCount, Math.max(Math.min(minPerStratum, frameCount), Math.round((total * frameCount) / frameSize))),
  );

  const sampleSizes: Record<string, number> = {};
  const strata: PlannedStratum[] = [];
  for (let h = 0; h < keys.length; h += 1) {
    const key = keys[h];
    if (key === undefined) continue;
    sampleSizes[key] = sizes[h] ?? 0;
    strata.push({
      key,
      frameCount: counts[h] ?? 0,
      pilotCount: pilotCounts[h] ?? 0,
      residualSd: spreads[h] ?? 0,
      sampleSize: sizes[h] ?? 0,
    });
  }
  const expectedHalfWidth = halfWidthOf(sizes, quantile);
  return {
    design: { kind: 'stratified', sampleSizes },
    totalLabels: total,
    expectedStandardError: Math.sqrt(varianceOf(sizes)),
    expectedHalfWidth,
    proportionalHalfWidth: halfWidthOf(proportional, quantile),
    targetMet: targetHalfWidth !== undefined && expectedHalfWidth <= targetHalfWidth,
    lambda,
    level,
    strata,
  };
}
