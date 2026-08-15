/**
 * The estimator itself.
 *
 * The arithmetic is small. Writing it out makes clear where the
 * correctness actually lives:
 *
 *   theta = lambda * judgeMean + (1 / N) * sum over labeled of
 *           (gold_i - lambda * judge_i) / pi_i
 *
 * The first term is the judge's opinion of the whole population, which is
 * free because the judge ran everywhere. The second is the Horvitz
 * Thompson estimate of the average amount the judge is wrong by. Its
 * unbiasedness comes from one place and one place only: pi_i is the actual
 * probability that item i was chosen for human labeling, it is strictly
 * positive for every item in the frame, and it is known rather than
 * inferred. Everything in this module that looks like paranoia is in
 * service of that sentence.
 *
 * Note what is NOT required. The selection probability is allowed to
 * depend on the judge's output as heavily as you like. Sampling flagged
 * items at 50 percent and clean items at 2 percent is not merely
 * permitted, it is usually the better design, because it puts labels where
 * the judge error is. The sin is not looking at the judge when you choose
 * what to label. The sin is choosing deterministically and then dividing
 * as though you had not.
 */

import { PpiError } from './errors.js';
import {
  auditRealizedSample,
  resolveDesign,
  validateFrame,
  validateGold,
  type Design,
  type DesignAudit,
  type FrameItem,
  type GoldLabel,
  type ResolvedDesign,
} from './design.js';
import { criticalValue, meanOf, unbiasedCovariance, unbiasedVariance, type QuantileKind } from './stats.js';

export interface PpiRequest {
  /** Every item in the population, each carrying the judge's score. */
  readonly frame: readonly FrameItem[];
  /** The human labeled subset. */
  readonly gold: readonly GoldLabel[];
  /** How the gold subset was chosen. Not optional, and not inferred. */
  readonly design: Design;
  /** Two sided coverage level. Defaults to 0.95. */
  readonly level?: number;
  /**
   * `'none'` keeps the classic estimator, which is exactly unbiased for
   * any fixed design. `'optimal'` picks the variance minimising weight on
   * the judge, which is never worse asymptotically but trades exact
   * unbiasedness for the asymptotic kind. Defaults to `'none'`.
   */
  readonly tuning?: 'none' | 'optimal';
  /** Critical value family. Defaults to `'t'`. */
  readonly quantile?: QuantileKind;
  /**
   * How many standard errors the reweighted judge mean may sit from the
   * known population judge mean before the declared design is rejected.
   * Defaults to 4, which is a two sided p of about 6e-5.
   */
  readonly auditThreshold?: number;
  /** Natural range of the metric, for example [0, 1] for a rate. Validated, never used to clamp. */
  readonly range?: readonly [number, number];
}

export interface PpiDiagnostics {
  readonly designKind: ResolvedDesign['kind'];
  /** The rarest item in the frame. Small values make a few labels dominate the correction. */
  readonly minInclusionProbability: number;
  /**
   * Gold labels this interval is worth, compared with ignoring the judge
   * entirely. Below the actual label count means the judge made things
   * worse.
   */
  readonly effectiveGoldLabels: number;
  /** Variance of this estimate divided by the variance of the gold only estimate. */
  readonly varianceRatioVsGoldOnly: number;
  /** False when the caller could not show that every sampled item came back labeled. */
  readonly nonresponseChecked: boolean;
  readonly audit: DesignAudit;
}

export interface PpiEstimate {
  readonly estimate: number;
  readonly standardError: number;
  readonly lower: number;
  readonly upper: number;
  readonly level: number;
  /** The weight placed on the judge. 1 is the classic estimator. */
  readonly lambda: number;
  /** Mean judge score over the whole frame, known exactly. */
  readonly judgeMean: number;
  /** Estimated average amount the judge is wrong by, which is the whole correction. */
  readonly rectifier: number;
  readonly frameSize: number;
  readonly goldCount: number;
  readonly degreesOfFreedom: number;
  readonly criticalValue: number;
  /** True when the point estimate falls outside the declared `range`. */
  readonly outOfRange: boolean;
  readonly diagnostics: PpiDiagnostics;
}

interface LabeledUnit {
  readonly id: string;
  readonly judge: number;
  readonly gold: number;
  readonly pi: number;
}

export function estimateMetric(request: PpiRequest): PpiEstimate {
  if (request === null || typeof request !== 'object') {
    throw new PpiError(
      'estimateMetric takes a single request object with "frame", "gold", and "design".',
      'badOptions',
    );
  }

  const level = request.level ?? 0.95;
  const tuning = request.tuning ?? 'none';
  const quantile = request.quantile ?? 't';
  const auditThreshold = request.auditThreshold ?? 4;
  validateOptions(level, tuning, quantile, auditThreshold, request.range);

  const frameById = validateFrame(request.frame);
  const goldById = validateGold(request.gold, frameById);
  if (request.range !== undefined) validateRange(request.frame, request.gold, request.range);

  const goldIds = [...goldById.keys()];
  const resolved = resolveDesign(request.frame, frameById, goldIds, request.design);

  const units: LabeledUnit[] = [];
  let minInclusion = 1;
  for (const id of goldIds) {
    const item = frameById.get(id);
    const value = goldById.get(id);
    const pi = resolved.inclusion.get(id);
    if (item === undefined || value === undefined || pi === undefined) continue;
    units.push({ id, judge: item.judge, gold: value, pi });
    if (pi < minInclusion) minInclusion = pi;
  }

  // A single labeled item can only support a number when there was no
  // sampling at all. Otherwise there is nothing to compute a spread from,
  // and reporting a point with a zero width interval is the exact failure
  // this module exists to prevent.
  if (units.length < 2) {
    const everythingCertain = [...resolved.inclusion.values()].every((pi) => pi === 1);
    if (!everythingCertain) {
      throw new PpiError(
        `Only ${units.length} item carries a gold label, and the design did not select items ` +
          'with certainty, so the sampling variability of the correction term cannot be ' +
          'estimated from the data. Any interval reported here would be a point dressed as a ' +
          'range. Label at least two items, or, if you really did label the entire frame, say so ' +
          'by giving every item inclusion probability 1.',
        'badGold',
      );
    }
  }

  const audit = auditRealizedSample(request.frame, resolved, goldIds, auditThreshold);
  const judgeMean = audit.populationJudgeMean;

  const groups = groupByStratum(units, resolved);
  const lambda = tuning === 'optimal' ? optimalLambda(units, resolved, groups) : 1;

  const rectifier = horvitzThompsonMean(units, resolved.frameSize, lambda);
  const estimate = lambda * judgeMean + rectifier;

  const variance = varianceAt(lambda, units, resolved, groups);
  const goldOnlyVariance = varianceAt(0, units, resolved, groups);
  const standardError = Math.sqrt(Math.max(0, variance));

  const degreesOfFreedom = degreesOfFreedomFor(units.length, resolved);
  if (standardError > 0 && degreesOfFreedom < 1) {
    throw new PpiError(
      'The design leaves no degrees of freedom to estimate the sampling variance with, yet the ' +
        'variance is not zero. This happens when every stratum contributes a single observation ' +
        'without being a census of itself. Sample at least two items from each stratum that is ' +
        'not fully labeled, or collapse the strata.',
      'badDesign',
    );
  }

  const critical = standardError === 0 ? 0 : criticalValue(level, quantile, degreesOfFreedom);
  const halfWidth = critical * standardError;

  const varianceRatio = goldOnlyVariance === 0 ? 1 : variance / goldOnlyVariance;
  const outOfRange =
    request.range !== undefined && (estimate < request.range[0] || estimate > request.range[1]);

  return {
    estimate,
    standardError,
    lower: estimate - halfWidth,
    upper: estimate + halfWidth,
    level,
    lambda,
    judgeMean,
    rectifier,
    frameSize: resolved.frameSize,
    goldCount: units.length,
    degreesOfFreedom,
    criticalValue: critical,
    outOfRange,
    diagnostics: {
      designKind: resolved.kind,
      minInclusionProbability: minInclusion,
      effectiveGoldLabels: varianceRatio === 0 ? units.length : units.length / varianceRatio,
      varianceRatioVsGoldOnly: varianceRatio,
      nonresponseChecked: resolved.nonresponseChecked,
      audit,
    },
  };
}

function validateOptions(
  level: number,
  tuning: string,
  quantile: string,
  auditThreshold: number,
  range: readonly [number, number] | undefined,
): void {
  if (typeof level !== 'number' || !(level > 0 && level < 1)) {
    throw new PpiError(
      `The coverage level must be strictly between 0 and 1, and it was ${String(level)}. Pass ` +
        '0.95 for a 95 percent interval, not 95.',
      'badOptions',
    );
  }
  if (tuning !== 'none' && tuning !== 'optimal') {
    throw new PpiError(
      `The tuning option must be "none" or "optimal", and it was ${JSON.stringify(tuning)}.`,
      'badOptions',
    );
  }
  if (quantile !== 't' && quantile !== 'normal') {
    throw new PpiError(
      `The quantile option must be "t" or "normal", and it was ${JSON.stringify(quantile)}.`,
      'badOptions',
    );
  }
  if (typeof auditThreshold !== 'number' || Number.isNaN(auditThreshold) || auditThreshold <= 0) {
    throw new PpiError(
      `auditThreshold must be a positive number of standard errors, and it was ` +
        `${String(auditThreshold)}. Pass Infinity to switch the design audit off entirely; the ` +
        'value you pass is echoed in the result so that the choice is visible to whoever reads ' +
        'the output.',
      'badOptions',
    );
  }
  if (range !== undefined) {
    const low = range[0];
    const high = range[1];
    if (
      !Array.isArray(range) ||
      range.length !== 2 ||
      typeof low !== 'number' ||
      typeof high !== 'number' ||
      !Number.isFinite(low) ||
      !Number.isFinite(high) ||
      !(low < high)
    ) {
      throw new PpiError(
        'The range option must be a pair of finite numbers [low, high] with low below high, for ' +
          'example [0, 1] for a rate.',
        'badOptions',
      );
    }
  }
}

function validateRange(
  frame: readonly FrameItem[],
  gold: readonly GoldLabel[],
  range: readonly [number, number],
): void {
  const low = range[0];
  const high = range[1];
  for (const item of frame) {
    if (item.judge < low || item.judge > high) {
      throw new PpiError(
        `Frame item ${JSON.stringify(item.id)} has judge value ${item.judge}, outside the ` +
          `declared range [${low}, ${high}]. Either the range is wrong or the judge is emitting ` +
          'something other than the metric it is supposed to predict, such as a logit where a ' +
          'probability was expected.',
        'badFrame',
      );
    }
  }
  for (const label of gold) {
    if (label.value < low || label.value > high) {
      throw new PpiError(
        `Gold label ${JSON.stringify(label.id)} has value ${label.value}, outside the declared ` +
          `range [${low}, ${high}].`,
        'badGold',
      );
    }
  }
}

function groupByStratum(
  units: readonly LabeledUnit[],
  resolved: ResolvedDesign,
): Map<string, LabeledUnit[]> {
  const groups = new Map<string, LabeledUnit[]>();
  if (resolved.kind !== 'stratified') return groups;
  for (const unit of units) {
    const key = resolved.stratumOf.get(unit.id);
    if (key === undefined) continue;
    const bucket = groups.get(key);
    if (bucket === undefined) groups.set(key, [unit]);
    else bucket.push(unit);
  }
  return groups;
}

/** (1 / N) * sum of (gold - lambda * judge) / pi over the labeled items. */
function horvitzThompsonMean(
  units: readonly LabeledUnit[],
  frameSize: number,
  lambda: number,
): number {
  let total = 0;
  for (const unit of units) total += (unit.gold - lambda * unit.judge) / unit.pi;
  return total / frameSize;
}

/**
 * Variance of the estimate at a given lambda.
 *
 * Three formulas rather than one because the designs genuinely differ. A
 * fixed size sample without replacement is negatively correlated across
 * items and gets a finite population correction; Poisson sampling is
 * independent across items and does not. Using the Poisson formula on a
 * without replacement design overstates the variance, and using the
 * without replacement formula on a Poisson design understates it, which is
 * the direction that matters.
 */
function varianceAt(
  lambda: number,
  units: readonly LabeledUnit[],
  resolved: ResolvedDesign,
  groups: ReadonlyMap<string, LabeledUnit[]>,
): number {
  const frameSize = resolved.frameSize;
  const residual = (unit: LabeledUnit): number => unit.gold - lambda * unit.judge;

  if (resolved.kind === 'poisson') {
    let total = 0;
    for (const unit of units) {
      const r = residual(unit);
      total += (r * r * (1 - unit.pi)) / (unit.pi * unit.pi);
    }
    return total / (frameSize * frameSize);
  }

  if (resolved.kind === 'srswor') {
    const n = units.length;
    if (n < 2) return 0;
    // Under a simple random sample every pi is n / N, so the first one is
    // the sample fraction that the finite population correction needs.
    const sampleFraction = units[0]?.pi ?? 0;
    const residuals = units.map(residual);
    return ((1 - sampleFraction) * unbiasedVariance(residuals)) / n;
  }

  let total = 0;
  for (const stratum of resolved.strata) {
    if (stratum.sampleSize === stratum.frameCount) continue;
    const bucket = groups.get(stratum.key) ?? [];
    const residuals = bucket.map(residual);
    const share = stratum.frameCount / frameSize;
    const fpc = 1 - stratum.sampleSize / stratum.frameCount;
    total += share * share * fpc * (unbiasedVariance(residuals) / stratum.sampleSize);
  }
  return total;
}

/**
 * The lambda that minimises the variance above.
 *
 * Worth having because lambda = 1, the textbook estimator, is not safe. If
 * the judge is uncorrelated with the truth, putting full weight on it adds
 * its noise to the correction term and produces an interval WIDER than
 * ignoring the judge altogether. Teams reach for a judge to get a tighter
 * number and can end up with a looser one without any signal that it
 * happened, which is why `varianceRatioVsGoldOnly` is reported whether or
 * not tuning is switched on.
 */
function optimalLambda(
  units: readonly LabeledUnit[],
  resolved: ResolvedDesign,
  groups: ReadonlyMap<string, LabeledUnit[]>,
): number {
  if (resolved.kind === 'poisson') {
    let numerator = 0;
    let denominator = 0;
    for (const unit of units) {
      const weight = (1 - unit.pi) / (unit.pi * unit.pi);
      numerator += weight * unit.judge * unit.gold;
      denominator += weight * unit.judge * unit.judge;
    }
    return denominator === 0 ? 1 : numerator / denominator;
  }

  if (resolved.kind === 'srswor') {
    if (units.length < 2) return 1;
    const judges = units.map((unit) => unit.judge);
    const golds = units.map((unit) => unit.gold);
    const spread = unbiasedVariance(judges);
    // A constant judge carries no information about which items are
    // harder, so every lambda gives the same variance. Return the classic
    // estimator rather than a division by zero.
    return spread === 0 ? 1 : unbiasedCovariance(judges, golds) / spread;
  }

  let numerator = 0;
  let denominator = 0;
  for (const stratum of resolved.strata) {
    if (stratum.sampleSize === stratum.frameCount) continue;
    const bucket = groups.get(stratum.key) ?? [];
    if (bucket.length < 2) continue;
    const share = stratum.frameCount / resolved.frameSize;
    const fpc = 1 - stratum.sampleSize / stratum.frameCount;
    const weight = (share * share * fpc) / stratum.sampleSize;
    const judges = bucket.map((unit) => unit.judge);
    const golds = bucket.map((unit) => unit.gold);
    numerator += weight * unbiasedCovariance(judges, golds);
    denominator += weight * unbiasedVariance(judges);
  }
  return denominator === 0 ? 1 : numerator / denominator;
}

function degreesOfFreedomFor(goldCount: number, resolved: ResolvedDesign): number {
  if (resolved.kind !== 'stratified') return goldCount - 1;
  let total = 0;
  for (const stratum of resolved.strata) {
    // A censused stratum contributes no uncertainty, so it also
    // contributes no degrees of freedom to spend on estimating it.
    if (stratum.sampleSize === stratum.frameCount) continue;
    total += stratum.sampleSize - 1;
  }
  return total;
}

/** Exported for callers who want the population judge mean without running the estimator. */
export function judgeMeanOf(frame: readonly FrameItem[]): number {
  validateFrame(frame);
  return meanOf(frame.map((item) => item.judge));
}
