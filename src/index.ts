/**
 * ppi-metric-estimator: an unbiased population metric from a judge that
 * labeled everything plus a few humans who labeled a little.
 *
 * The setup is the one every evaluation team ends up in. An LLM judge
 * scores all fifty thousand production traces. Humans can afford two
 * hundred. You want the real pass rate over all fifty thousand, with an
 * interval you can put in a document, and you want the judge's cheap
 * labels to buy you something.
 *
 * Prediction powered inference does exactly that:
 *
 *   theta = judgeMean + (average amount the judge is wrong by)
 *
 * with the second term estimated from the human labeled subset. It is
 * unbiased, and it gets tighter than the humans alone whenever the judge
 * is any good.
 *
 * ALL OF THAT depends on one condition, and the condition is not about the
 * judge. It is about how the human labeled subset was chosen. Every item
 * in the population must have had a known, strictly positive probability
 * of ending up in it, and the estimator has to divide by that probability.
 *
 * The efficient-feeling thing every team does instead is send the judge's
 * flagged failures to the annotators. Why label items the judge is
 * confident about? The answer is that the correction term then measures
 * the judge's error on flagged items and applies it to a population that
 * is mostly unflagged, while the interval keeps shrinking with every label
 * added. Narrower reads as more confident. The interval stops covering the
 * truth precisely as it starts looking authoritative, and nothing in the
 * output says so.
 *
 * So this module does two things that a four line implementation does not.
 * It takes the sampling design as an argument and refuses outright when
 * that design is not a probability sample, rather than computing a number
 * over it. And it carries an inclusion probability per labeled item
 * instead of assuming everyone was equally likely to be picked, which is
 * what makes deliberately oversampling the flagged items both legal and
 * efficient, as long as the oversampling was randomized and recorded.
 *
 * There is also a check that structural validation cannot do. Because the
 * judge ran on the whole frame, the population judge mean is known
 * exactly. Reweight the labeled items by their declared probabilities and
 * that known number has to come back, within a spread the design also
 * pins down exactly. A gold set that was quietly steered toward the
 * flagged failures while being recorded as uniform misses by tens of
 * standard errors, and gets rejected.
 */

export { PpiError, type PpiErrorCode } from './errors.js';

export {
  type ConvenienceDesign,
  type Design,
  type DesignAudit,
  type FrameItem,
  type GoldLabel,
  type JudgeFlaggedDesign,
  type PoissonDesign,
  type ProbabilityDesign,
  type ResolvedDesign,
  type SrsworDesign,
  type Stratum,
  type StratifiedDesign,
  type UnknownDesign,
} from './design.js';

export { estimateMetric, judgeMeanOf, type PpiDiagnostics, type PpiEstimate, type PpiRequest } from './estimate.js';

export {
  drawSample,
  planLabels,
  type DrawRequest,
  type DrawnSample,
  type LabelPlan,
  type PlanRequest,
  type PlannedStratum,
} from './plan.js';

export {
  criticalValue,
  inverseNormalCdf,
  studentTCdf,
  studentTQuantile,
  type QuantileKind,
} from './stats.js';
