import { describe, expect, it } from 'vitest';
import { PpiError, estimateMetric, type Design, type FrameItem, type GoldLabel } from '../src/index.js';
import { buildFrame, honestSampleIds, labelsFor, poissonProbabilities } from './helpers.js';

const SMALL_FRAME: FrameItem[] = [
  { id: 'a', judge: 1, stratum: 'x' },
  { id: 'b', judge: 0, stratum: 'x' },
  { id: 'c', judge: 1, stratum: 'y' },
  { id: 'd', judge: 0, stratum: 'y' },
];
const SMALL_GOLD: GoldLabel[] = [
  { id: 'a', value: 1 },
  { id: 'c', value: 0 },
];

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof PpiError) return error.code;
    throw error;
  }
  throw new Error('expected estimateMetric to refuse, but it returned a number');
}

function messageOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof PpiError) return error.message;
    throw error;
  }
  throw new Error('expected estimateMetric to refuse, but it returned a number');
}

describe('non-probability designs are refused rather than computed over', () => {
  it('refuses a gold set built from the judge flagged items', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    expect(codeOf(() => estimateMetric({ frame, gold, design: { kind: 'judgeFlagged' } }))).toBe(
      'nonProbabilityDesign',
    );
  });

  it('explains the narrower-and-wronger failure and points at the two legal alternatives', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const message = messageOf(() =>
      estimateMetric({ frame, gold, design: { kind: 'judgeFlagged' } }),
    );
    expect(message).toContain('stratified');
    expect(message).toContain('poisson');
    expect(message).toContain('inclusion probability zero');
    expect(message).toMatch(/narrower/);
  });

  it('refuses a convenience sample', () => {
    expect(
      codeOf(() =>
        estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design: { kind: 'convenience' } }),
      ),
    ).toBe('nonProbabilityDesign');
  });

  it('refuses a design nobody recorded', () => {
    expect(
      codeOf(() =>
        estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design: { kind: 'unknown' } }),
      ),
    ).toBe('nonProbabilityDesign');
  });

  it('refuses a design object with no kind at all', () => {
    const design = {} as unknown as Design;
    expect(codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design }))).toBe(
      'badDesign',
    );
  });

  it('refuses an invented kind rather than falling through to a default', () => {
    const design = { kind: 'quotaSample' } as unknown as Design;
    expect(codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design }))).toBe(
      'badDesign',
    );
  });
});

describe('positivity', () => {
  it('refuses a stratum the design never samples, which is the flagged-only plan in disguise', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds().filter((id) => id.startsWith('f')));
    const message = messageOf(() =>
      estimateMetric({
        frame,
        gold,
        design: { kind: 'stratified', sampleSizes: { flagged: 300, clean: 0 } },
      }),
    );
    expect(message).toContain('inclusion probability zero');
    expect(
      codeOf(() =>
        estimateMetric({
          frame,
          gold,
          design: { kind: 'stratified', sampleSizes: { flagged: 300, clean: 0 } },
        }),
      ),
    ).toBe('positivityViolation');
  });

  it('refuses a Poisson probability of exactly zero', () => {
    const probabilities = poissonProbabilities();
    probabilities['u3'] = 0;
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold: labelsFor(honestSampleIds()),
          design: { kind: 'poisson', inclusionProbabilities: probabilities },
        }),
      ),
    ).toBe('positivityViolation');
  });

  it('refuses a Poisson probability above one, which would shrink the item instead of expanding it', () => {
    const probabilities = poissonProbabilities();
    probabilities['u3'] = 1.4;
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold: labelsFor(honestSampleIds()),
          design: { kind: 'poisson', inclusionProbabilities: probabilities },
        }),
      ),
    ).toBe('badDesign');
  });

  it('refuses when any frame item has no probability supplied at all', () => {
    const probabilities = poissonProbabilities();
    delete probabilities['u3'];
    const message = messageOf(() =>
      estimateMetric({
        frame: buildFrame(),
        gold: labelsFor(honestSampleIds()),
        design: { kind: 'poisson', inclusionProbabilities: probabilities },
      }),
    );
    expect(message).toContain('"u3"');
  });

  it('refuses probabilities for ids the frame has never heard of', () => {
    const probabilities = poissonProbabilities();
    probabilities['ghost'] = 0.2;
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold: labelsFor(honestSampleIds()),
          design: { kind: 'poisson', inclusionProbabilities: probabilities },
        }),
      ),
    ).toBe('badDesign');
  });
});

describe('the declared design has to match the sample that arrived', () => {
  it('rejects a cherry picked subset declared as a simple random sample', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    expect(
      codeOf(() => estimateMetric({ frame, gold, design: { kind: 'srswor', sampleSize: 500 } })),
    ).toBe('designMismatch');
  });

  it('names both judge means and the standard error it compared them with', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    const message = messageOf(() =>
      estimateMetric({ frame, gold, design: { kind: 'srswor', sampleSize: 500 } }),
    );
    expect(message).toContain('0.7');
    expect(message).toContain('standard error');
    expect(message).toContain('auditThreshold');
  });

  it('rejects a stratified sample whose per stratum counts do not match the declaration', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds());
    expect(
      codeOf(() =>
        estimateMetric({
          frame,
          gold,
          design: { kind: 'stratified', sampleSizes: { flagged: 250, clean: 200 } },
        }),
      ),
    ).toBe('designMismatch');
  });

  it('treats a short simple random sample as nonresponse rather than a smaller sample', () => {
    const frame = buildFrame();
    const gold = labelsFor(honestSampleIds().slice(0, 480));
    const message = messageOf(() =>
      estimateMetric({ frame, gold, design: { kind: 'srswor', sampleSize: 500 } }),
    );
    expect(message).toContain('nonresponse');
  });

  it('rejects drawn items that never came back labeled', () => {
    const ids = honestSampleIds();
    const gold = labelsFor(ids.slice(0, ids.length - 3));
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold,
          design: {
            kind: 'poisson',
            inclusionProbabilities: poissonProbabilities(),
            drawn: ids,
          },
        }),
      ),
    ).toBe('designMismatch');
  });

  it('rejects labels that were added outside the sample', () => {
    const ids = honestSampleIds();
    const gold = labelsFor([...ids, 'u1']);
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold,
          design: {
            kind: 'poisson',
            inclusionProbabilities: poissonProbabilities(),
            drawn: ids,
          },
        }),
      ),
    ).toBe('designMismatch');
  });

  it('rejects a drawn list that repeats an id', () => {
    const ids = honestSampleIds();
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold: labelsFor(ids),
          design: {
            kind: 'poisson',
            inclusionProbabilities: poissonProbabilities(),
            drawn: [...ids, 'f0'],
          },
        }),
      ),
    ).toBe('badDesign');
  });

  it('rejects a drawn list naming items outside the frame', () => {
    const ids = honestSampleIds();
    expect(
      codeOf(() =>
        estimateMetric({
          frame: buildFrame(),
          gold: labelsFor(ids),
          design: {
            kind: 'poisson',
            inclusionProbabilities: poissonProbabilities(),
            drawn: [...ids, 'ghost'],
          },
        }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a sample declared certain that does not reproduce the judge mean exactly', () => {
    // Every item was supposedly certain to be labeled, yet only half of
    // them were. Reweighting cannot then reproduce the known judge mean,
    // and that gap is arithmetically impossible rather than merely unlucky.
    const probabilities: Record<string, number> = { a: 1, b: 1, c: 1, d: 1 };
    expect(
      codeOf(() =>
        estimateMetric({
          frame: SMALL_FRAME,
          gold: [
            { id: 'a', value: 1 },
            { id: 'b', value: 0 },
          ],
          design: { kind: 'poisson', inclusionProbabilities: probabilities },
        }),
      ),
    ).toBe('designMismatch');
  });
});

describe('frame and label validation', () => {
  it('refuses an empty frame', () => {
    expect(codeOf(() => estimateMetric({ frame: [], gold: SMALL_GOLD, design: { kind: 'unknown' } }))).toBe(
      'badFrame',
    );
  });

  it('refuses duplicate frame ids', () => {
    const frame = [...SMALL_FRAME, { id: 'a', judge: 0, stratum: 'x' }];
    expect(
      codeOf(() => estimateMetric({ frame, gold: SMALL_GOLD, design: { kind: 'srswor', sampleSize: 2 } })),
    ).toBe('badFrame');
  });

  it('refuses a NaN judge value instead of returning a NaN interval', () => {
    const frame = [...SMALL_FRAME, { id: 'e', judge: Number.NaN, stratum: 'x' }];
    expect(
      codeOf(() => estimateMetric({ frame, gold: SMALL_GOLD, design: { kind: 'srswor', sampleSize: 2 } })),
    ).toBe('badFrame');
  });

  it('refuses an empty frame id', () => {
    const frame = [...SMALL_FRAME, { id: '', judge: 1, stratum: 'x' }];
    expect(
      codeOf(() => estimateMetric({ frame, gold: SMALL_GOLD, design: { kind: 'srswor', sampleSize: 2 } })),
    ).toBe('badFrame');
  });

  it('refuses an empty gold set', () => {
    expect(
      codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold: [], design: { kind: 'srswor', sampleSize: 2 } })),
    ).toBe('badGold');
  });

  it('refuses a gold label for an item outside the frame', () => {
    const gold = [...SMALL_GOLD, { id: 'zzz', value: 1 }];
    expect(
      codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold, design: { kind: 'srswor', sampleSize: 3 } })),
    ).toBe('badGold');
  });

  it('refuses the same item labeled twice', () => {
    const gold = [...SMALL_GOLD, { id: 'a', value: 0 }];
    expect(
      codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold, design: { kind: 'srswor', sampleSize: 3 } })),
    ).toBe('badGold');
  });

  it('refuses a NaN gold value, which is what an annotator skip usually looks like', () => {
    const gold = [{ id: 'a', value: Number.NaN }, { id: 'c', value: 0 }];
    expect(
      codeOf(() => estimateMetric({ frame: SMALL_FRAME, gold, design: { kind: 'srswor', sampleSize: 2 } })),
    ).toBe('badGold');
  });

  it('refuses a single gold label when the design actually sampled', () => {
    expect(
      codeOf(() =>
        estimateMetric({
          frame: SMALL_FRAME,
          gold: [{ id: 'a', value: 1 }],
          design: { kind: 'poisson', inclusionProbabilities: { a: 0.5, b: 0.5, c: 0.5, d: 0.5 } },
        }),
      ),
    ).toBe('badGold');
  });
});

describe('design parameters', () => {
  it('refuses a fractional sample size', () => {
    expect(
      codeOf(() =>
        estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design: { kind: 'srswor', sampleSize: 2.5 } }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a sample larger than the frame', () => {
    expect(
      codeOf(() =>
        estimateMetric({ frame: SMALL_FRAME, gold: SMALL_GOLD, design: { kind: 'srswor', sampleSize: 9 } }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a stratified design when frame items carry no stratum', () => {
    const frame: FrameItem[] = [
      { id: 'a', judge: 1 },
      { id: 'b', judge: 0 },
      { id: 'c', judge: 1 },
      { id: 'd', judge: 0 },
    ];
    expect(
      codeOf(() =>
        estimateMetric({ frame, gold: SMALL_GOLD, design: { kind: 'stratified', sampleSizes: { x: 2 } } }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a stratum name that appears in the design but not the frame', () => {
    const message = messageOf(() =>
      estimateMetric({
        frame: SMALL_FRAME,
        gold: SMALL_GOLD,
        design: { kind: 'stratified', sampleSizes: { x: 1, y: 1, flaged: 1 } },
      }),
    );
    expect(message).toContain('"flaged"');
  });

  it('refuses a stratum sampled at size one, which would report zero uncertainty for it', () => {
    const frame: FrameItem[] = [
      { id: 'a', judge: 1, stratum: 'x' },
      { id: 'b', judge: 0, stratum: 'x' },
      { id: 'c', judge: 1, stratum: 'y' },
      { id: 'd', judge: 0, stratum: 'y' },
      { id: 'e', judge: 1, stratum: 'y' },
    ];
    expect(
      codeOf(() =>
        estimateMetric({
          frame,
          gold: SMALL_GOLD,
          design: { kind: 'stratified', sampleSizes: { x: 2, y: 1 } },
        }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a stratum sample larger than the stratum', () => {
    expect(
      codeOf(() =>
        estimateMetric({
          frame: SMALL_FRAME,
          gold: SMALL_GOLD,
          design: { kind: 'stratified', sampleSizes: { x: 3, y: 2 } },
        }),
      ),
    ).toBe('badDesign');
  });

  it('refuses a stratum the design forgot to mention', () => {
    const message = messageOf(() =>
      estimateMetric({
        frame: SMALL_FRAME,
        gold: SMALL_GOLD,
        design: { kind: 'stratified', sampleSizes: { x: 2 } },
      }),
    );
    expect(message).toContain('"y"');
  });
});

describe('caller options', () => {
  const frame = buildFrame();
  const gold = labelsFor(honestSampleIds());
  const design: Design = { kind: 'poisson', inclusionProbabilities: poissonProbabilities() };

  it('refuses a level expressed as a percentage', () => {
    expect(codeOf(() => estimateMetric({ frame, gold, design, level: 95 }))).toBe('badOptions');
  });

  it('refuses a level of exactly one, which has no finite critical value', () => {
    expect(codeOf(() => estimateMetric({ frame, gold, design, level: 1 }))).toBe('badOptions');
  });

  it('refuses an unknown tuning mode', () => {
    const bad = { frame, gold, design, tuning: 'auto' } as unknown as Parameters<typeof estimateMetric>[0];
    expect(codeOf(() => estimateMetric(bad))).toBe('badOptions');
  });

  it('refuses an unknown quantile family', () => {
    const bad = { frame, gold, design, quantile: 'bootstrap' } as unknown as Parameters<
      typeof estimateMetric
    >[0];
    expect(codeOf(() => estimateMetric(bad))).toBe('badOptions');
  });

  it('refuses a non-positive audit threshold', () => {
    expect(codeOf(() => estimateMetric({ frame, gold, design, auditThreshold: 0 }))).toBe('badOptions');
    expect(codeOf(() => estimateMetric({ frame, gold, design, auditThreshold: -2 }))).toBe('badOptions');
  });

  it('refuses a backwards range', () => {
    expect(codeOf(() => estimateMetric({ frame, gold, design, range: [1, 0] }))).toBe('badOptions');
  });

  it('refuses judge values outside the declared range', () => {
    const wide = [...buildFrame(), { id: 'x1', judge: 4, stratum: 'clean' }];
    expect(codeOf(() => estimateMetric({ frame: wide, gold, design, range: [0, 1] }))).toBe('badFrame');
  });

  it('refuses gold values outside the declared range', () => {
    const badGold = [...gold, { id: 'u1', value: 7 }];
    expect(codeOf(() => estimateMetric({ frame, gold: badGold, design, range: [0, 1] }))).toBe('badGold');
  });
});
