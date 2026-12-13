// The whole loop on synthetic data: pilot, plan, draw, label, estimate.
//
//   npm run build && node examples/plan-draw-estimate.mjs
//
// 5000 traces. The judge emits a pass/fail verdict plus a confidence, and
// the strata are the verdict crossed with whether the judge was confident.
// The judge is wrong far more often when it is unsure, which is the usual
// shape and the reason an even spread of labels is a poor use of them.
import { drawSample, estimateMetric, planLabels } from '../dist/index.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const random = mulberry32(2024);
const frame = [];
const truth = new Map();
for (let k = 0; k < 5000; k += 1) {
  const judge = random() < 0.72 ? 1 : 0;
  const unsure = random() < 0.2;
  const errorRate = unsure ? 0.35 : 0.03;
  const human = random() < errorRate ? 1 - judge : judge;
  const id = `trace-${k}`;
  frame.push({ id, judge, stratum: `${judge === 1 ? 'pass' : 'fail'}-${unsure ? 'unsure' : 'sure'}` });
  truth.set(id, human);
}
// Stands in for the annotators: in real use these come back from a labeling queue.
const label = (ids) => ids.map((id) => ({ id, value: truth.get(id) }));
const truePassRate = [...truth.values()].reduce((a, b) => a + b, 0) / frame.length;

// 1. A small uniform pilot, drawn rather than picked.
const pilot = drawSample({ frame, design: { kind: 'srswor', sampleSize: 200 }, seed: 1 });
const pilotGold = label(pilot.ids);

// 2. How many labels does a pass rate within two points either way take, and where do they go?
const plan = planLabels({ frame, pilot: { gold: pilotGold, design: pilot.design }, targetHalfWidth: 0.02 });
console.log(`plan: ${plan.totalLabels} labels for an expected half width of ${plan.expectedHalfWidth.toFixed(4)}`);
console.log(`      the same labels spread proportionally would give ${plan.proportionalHalfWidth.toFixed(4)}`);
console.table(
  plan.strata.map((s) => ({
    stratum: s.key,
    items: s.frameCount,
    residualSd: Number(s.residualSd.toFixed(3)),
    labels: s.sampleSize,
    rate: Number((s.sampleSize / s.frameCount).toFixed(3)),
  })),
);

// 3. Draw that design, send the ids out, and estimate from what comes back.
const sample = drawSample({ frame, design: plan.design, seed: 2 });
const result = estimateMetric({ frame, gold: label(sample.ids), design: sample.design, range: [0, 1] });

console.log(`judge pass rate   ${result.judgeMean.toFixed(4)}`);
console.log(`estimate          ${result.estimate.toFixed(4)}  [${result.lower.toFixed(4)}, ${result.upper.toFixed(4)}]`);
console.log(`true pass rate    ${truePassRate.toFixed(4)}  (known here only because the data is synthetic)`);
console.log(`half width        ${((result.upper - result.lower) / 2).toFixed(4)} from ${result.goldCount} labels, planned ${plan.expectedHalfWidth.toFixed(4)}`);
