/**
 * The numerical pieces the interval depends on.
 *
 * There is one judgement call in this file worth stating up front: the
 * default critical value comes from Student's t, not the normal. Gold
 * label budgets in evaluation work are small, often twenty to two hundred
 * items, and a normal quantile at n = 20 is 1.960 where the honest one is
 * 2.093. That is a seven percent understatement of the interval width, in
 * the direction that makes a result look more settled than it is. Since
 * the entire purpose of this module is to stop intervals from being
 * narrower than the evidence supports, borrowing a wide tail when the
 * label count is small is the consistent choice.
 */

export function sumOf(values: readonly number[]): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

export function meanOf(values: readonly number[]): number {
  return sumOf(values) / values.length;
}

/**
 * Variance with the (n - 1) denominator, computed in two passes.
 *
 * The one pass "sum of squares minus square of sum" form is faster and
 * catastrophically cancels when the values are large and close together,
 * which is exactly the shape of a judge score that is 0.97 on every item.
 * It can return a small negative number there, and a negative variance
 * turns into a NaN standard error two lines later.
 */
export function unbiasedVariance(values: readonly number[]): number {
  if (values.length < 2) return 0;
  const centre = meanOf(values);
  let squares = 0;
  for (const value of values) {
    const deviation = value - centre;
    squares += deviation * deviation;
  }
  return squares / (values.length - 1);
}

export function unbiasedCovariance(xs: readonly number[], ys: readonly number[]): number {
  if (xs.length < 2) return 0;
  const xBar = meanOf(xs);
  const yBar = meanOf(ys);
  let products = 0;
  for (let i = 0; i < xs.length; i += 1) {
    const x = xs[i];
    const y = ys[i];
    if (x === undefined || y === undefined) continue;
    products += (x - xBar) * (y - yBar);
  }
  return products / (xs.length - 1);
}

const CENTRAL_LOW = 0.02425;

/**
 * Inverse of the standard normal CDF (Acklam's rational approximation).
 * Relative error stays under about 1.15e-9 across the open unit interval,
 * which is several orders of magnitude finer than any sampling error this
 * module reports.
 */
export function inverseNormalCdf(p: number): number {
  if (!(p > 0 && p < 1)) {
    throw new RangeError(
      `inverseNormalCdf requires a probability strictly between 0 and 1, and it received ${p}. ` +
        'A confidence level of exactly 1 has no finite critical value, so ask for a level below 1.',
    );
  }
  if (p < CENTRAL_LOW) return lowerTailNormal(p);
  if (p > 1 - CENTRAL_LOW) return -lowerTailNormal(1 - p);

  const q = p - 0.5;
  const r = q * q;
  const numerator =
    ((((-3.969683028665376e1 * r + 2.209460984245205e2) * r - 2.759285104469687e2) * r +
      1.38357751867269e2) *
      r -
      3.066479806614716e1) *
      r +
    2.506628277459239;
  const denominator =
    ((((-5.447609879822406e1 * r + 1.615858368580409e2) * r - 1.556989798598866e2) * r +
      6.680131188771972e1) *
      r -
      1.328068155288572e1) *
      r +
    1;
  return (numerator * q) / denominator;
}

function lowerTailNormal(p: number): number {
  const q = Math.sqrt(-2 * Math.log(p));
  const numerator =
    ((((-7.784894002430293e-3 * q - 3.223964580411365e-1) * q - 2.400758277161838) * q -
      2.549732539343734) *
      q +
      4.374664141464968) *
      q +
    2.938163982698783;
  const denominator =
    (((7.784695709041462e-3 * q + 3.224671290700398e-1) * q + 2.445134137142996) * q +
      3.754408661907416) *
      q +
    1;
  return numerator / denominator;
}

const LANCZOS_G = 7;
const LANCZOS_TAIL = [
  676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

export function logGamma(x: number): number {
  // Reflection for the left half plane. Without it the series below
  // diverges, and the t distribution needs gamma at 0.5 for every odd
  // degrees of freedom.
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  const z = x - 1;
  let series = 0.99999999999980993;
  let index = 1;
  for (const coefficient of LANCZOS_TAIL) {
    series += coefficient / (z + index);
    index += 1;
  }
  const t = z + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(series);
}

/** Regularized incomplete beta, evaluated by the modified Lentz continued fraction. */
export function regularizedIncompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const logBeta = logGamma(a + b) - logGamma(a) - logGamma(b);
  const front = Math.exp(a * Math.log(x) + b * Math.log1p(-x) + logBeta);
  // The continued fraction converges quickly only on one side of the
  // distribution's centre of mass, so reflect when x sits on the far side.
  if (x < (a + 1) / (a + b + 2)) return (front * betaContinuedFraction(a, b, x)) / a;
  return 1 - (front * betaContinuedFraction(b, a, 1 - x)) / b;
}

function betaContinuedFraction(a: number, b: number, x: number): number {
  const tiny = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < tiny) d = tiny;
  d = 1 / d;
  let result = d;
  for (let m = 1; m <= 300; m += 1) {
    const m2 = 2 * m;
    let numerator = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + numerator * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + numerator / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    result *= d * c;
    numerator = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + numerator * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + numerator / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const delta = d * c;
    result *= delta;
    if (Math.abs(delta - 1) < 3e-16) break;
  }
  return result;
}

export function studentTCdf(t: number, degreesOfFreedom: number): number {
  const x = degreesOfFreedom / (degreesOfFreedom + t * t);
  const tail = 0.5 * regularizedIncompleteBeta(degreesOfFreedom / 2, 0.5, x);
  return t > 0 ? 1 - tail : tail;
}

/**
 * Student's t quantile by bisection on the CDF.
 *
 * Bisection rather than a closed form because the closed forms in
 * circulation are series expansions that are accurate only for large
 * degrees of freedom, and small degrees of freedom is the case that
 * matters here: it is the case where the t quantile differs from the
 * normal one enough to change a decision.
 */
export function studentTQuantile(p: number, degreesOfFreedom: number): number {
  if (!(p > 0 && p < 1)) {
    throw new RangeError(
      `studentTQuantile requires a probability strictly between 0 and 1, and it received ${p}.`,
    );
  }
  if (!(degreesOfFreedom >= 1)) {
    throw new RangeError(
      `studentTQuantile requires at least one degree of freedom, and it received ${degreesOfFreedom}.`,
    );
  }
  if (p === 0.5) return 0;
  if (p < 0.5) return -studentTQuantile(1 - p, degreesOfFreedom);

  let high = 1;
  while (studentTCdf(high, degreesOfFreedom) < p && high < 1e12) high *= 2;
  let low = 0;
  for (let step = 0; step < 200; step += 1) {
    const middle = (low + high) / 2;
    if (studentTCdf(middle, degreesOfFreedom) < p) low = middle;
    else high = middle;
    if (high - low < 1e-13 * Math.max(1, high)) break;
  }
  return (low + high) / 2;
}

export type QuantileKind = 't' | 'normal';

/** Two sided critical value for the requested coverage level. */
export function criticalValue(
  level: number,
  kind: QuantileKind,
  degreesOfFreedom: number,
): number {
  const upper = 1 - (1 - level) / 2;
  return kind === 'normal' ? inverseNormalCdf(upper) : studentTQuantile(upper, degreesOfFreedom);
}
