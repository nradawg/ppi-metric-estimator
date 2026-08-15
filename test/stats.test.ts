import { describe, expect, it } from 'vitest';
import {
  criticalValue,
  inverseNormalCdf,
  studentTCdf,
  studentTQuantile,
} from '../src/index.js';

describe('normal quantile', () => {
  it('matches the textbook 95 percent value', () => {
    expect(inverseNormalCdf(0.975)).toBeCloseTo(1.9599639845, 8);
  });

  it('stays inside the relative error bound the implementation claims', () => {
    // Acklam's approximation is documented at about 1.15e-9 relative
    // error, which is the number the comment in stats.ts promises.
    const exact = 1.959963984540054;
    expect(Math.abs(inverseNormalCdf(0.975) - exact) / exact).toBeLessThan(1.15e-9);
  });

  it('matches the textbook 99 percent value', () => {
    expect(inverseNormalCdf(0.995)).toBeCloseTo(2.5758293035, 8);
  });

  it('is zero at the median', () => {
    expect(inverseNormalCdf(0.5)).toBe(0);
  });

  it('is symmetric across the far tails, where the approximation switches branch', () => {
    expect(inverseNormalCdf(0.001)).toBeCloseTo(-inverseNormalCdf(0.999), 9);
    expect(inverseNormalCdf(1e-8)).toBeCloseTo(-inverseNormalCdf(1 - 1e-8), 6);
  });

  it('refuses probabilities at or outside the unit interval', () => {
    expect(() => inverseNormalCdf(0)).toThrow(RangeError);
    expect(() => inverseNormalCdf(1)).toThrow(RangeError);
    expect(() => inverseNormalCdf(1.5)).toThrow(RangeError);
  });
});

describe('student t quantile', () => {
  it('matches the one degree of freedom value', () => {
    expect(studentTQuantile(0.975, 1)).toBeCloseTo(12.7062047, 6);
  });

  it('matches the ten degree of freedom value', () => {
    expect(studentTQuantile(0.975, 10)).toBeCloseTo(2.22813885, 7);
  });

  it('matches a one sided value', () => {
    expect(studentTQuantile(0.95, 5)).toBeCloseTo(2.01504837, 7);
  });

  it('is symmetric about zero', () => {
    expect(studentTQuantile(0.1, 7)).toBeCloseTo(-studentTQuantile(0.9, 7), 10);
    expect(studentTQuantile(0.5, 7)).toBe(0);
  });

  it('converges to the normal quantile as the degrees of freedom grow', () => {
    expect(studentTQuantile(0.975, 100000)).toBeCloseTo(inverseNormalCdf(0.975), 4);
  });

  it('is strictly wider than the normal quantile at small samples, which is why it is the default', () => {
    // A 20 label gold set with a normal quantile understates the interval
    // by about seven percent, always in the direction of looking more
    // certain than the evidence allows.
    const t = studentTQuantile(0.975, 19);
    const z = inverseNormalCdf(0.975);
    expect(t).toBeGreaterThan(z);
    expect(t / z).toBeGreaterThan(1.06);
  });

  it('round trips against its own CDF', () => {
    for (const df of [1, 3, 12, 47, 500]) {
      const q = studentTQuantile(0.975, df);
      expect(studentTCdf(q, df)).toBeCloseTo(0.975, 9);
    }
  });

  it('has a CDF that is one half at zero and monotone', () => {
    expect(studentTCdf(0, 5)).toBeCloseTo(0.5, 12);
    expect(studentTCdf(-1, 5)).toBeLessThan(studentTCdf(0, 5));
    expect(studentTCdf(1, 5)).toBeGreaterThan(studentTCdf(0, 5));
  });

  it('refuses fewer than one degree of freedom', () => {
    expect(() => studentTQuantile(0.975, 0)).toThrow(RangeError);
  });
});

describe('criticalValue', () => {
  it('selects between the two families', () => {
    expect(criticalValue(0.95, 'normal', 4)).toBeCloseTo(1.9599639845, 8);
    expect(criticalValue(0.95, 't', 4)).toBeCloseTo(2.7764451, 6);
  });

  it('widens as the level rises', () => {
    expect(criticalValue(0.99, 't', 30)).toBeGreaterThan(criticalValue(0.9, 't', 30));
  });
});
