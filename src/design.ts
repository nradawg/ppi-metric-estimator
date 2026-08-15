/**
 * The sampling design, validated and turned into an inclusion probability
 * for every item in the frame.
 *
 * This file exists because the design is the part everyone leaves
 * implicit. The estimator itself is four lines of arithmetic; the reason
 * it is unbiased lives entirely in how the gold subset was chosen, and
 * that fact is not recoverable from the numbers. So the design arrives as
 * an argument, gets checked, and produces a probability per item. If it
 * cannot produce one, nothing downstream runs.
 */

import { PpiError, formatIdList } from './errors.js';
import { unbiasedVariance } from './stats.js';

export interface FrameItem {
  /** Unique within the frame. */
  readonly id: string;
  /**
   * The judge's contribution to the metric for this item: 1 and 0 for a
   * pass/fail verdict, or any real number for a graded score. Required on
   * every item, because the whole method rests on the judge having run on
   * the entire population and not just the labeled part.
   */
  readonly judge: number;
  /** Required when, and only when, the design is stratified. */
  readonly stratum?: string;
}

export interface GoldLabel {
  /** Must name an item in the frame. */
  readonly id: string;
  /** The human verdict on the same scale as `judge`. */
  readonly value: number;
}

/**
 * Independent Bernoulli selection with a per item probability.
 *
 * This is the design to reach for when you want to concentrate labeling
 * effort on the items the judge flagged. Give the flagged items a high
 * probability and the rest a low but strictly positive one, record both,
 * and the estimate stays unbiased.
 */
export interface PoissonDesign {
  readonly kind: 'poisson';
  /** Keyed by frame item id. Every frame item needs an entry in (0, 1]. */
  readonly inclusionProbabilities: Readonly<Record<string, number>>;
  /** The ids the sampler actually drew, if you recorded them. See `drawn` below. */
  readonly drawn?: readonly string[];
}

/** Simple random sample without replacement, fixed size, uniform probability. */
export interface SrsworDesign {
  readonly kind: 'srswor';
  readonly sampleSize: number;
  readonly drawn?: readonly string[];
}

/** Independent simple random samples of fixed size inside each stratum. */
export interface StratifiedDesign {
  readonly kind: 'stratified';
  /** Keyed by stratum label. Every stratum present in the frame needs an entry. */
  readonly sampleSizes: Readonly<Record<string, number>>;
  readonly drawn?: readonly string[];
}

/** "We human labeled every item the judge flagged." Refused. */
export interface JudgeFlaggedDesign {
  readonly kind: 'judgeFlagged';
}

/** "We labeled whatever the annotators got through." Refused. */
export interface ConvenienceDesign {
  readonly kind: 'convenience';
}

/** "We are not sure how these got picked." Refused. */
export interface UnknownDesign {
  readonly kind: 'unknown';
}

export type ProbabilityDesign = PoissonDesign | SrsworDesign | StratifiedDesign;
export type Design = ProbabilityDesign | JudgeFlaggedDesign | ConvenienceDesign | UnknownDesign;

export interface Stratum {
  readonly key: string;
  /** Items in this stratum across the whole frame. */
  readonly frameCount: number;
  /** Items the design says were drawn from this stratum. */
  readonly sampleSize: number;
}

export interface ResolvedDesign {
  readonly kind: ProbabilityDesign['kind'];
  readonly frameSize: number;
  /** One entry per frame item, every value strictly positive. */
  readonly inclusion: ReadonlyMap<string, number>;
  /** Empty unless the design is stratified. */
  readonly strata: readonly Stratum[];
  /** Empty unless the design is stratified. */
  readonly stratumOf: ReadonlyMap<string, string>;
  /**
   * True only when the caller supplied `drawn`, so that items sampled but
   * never labeled could be detected. False means missing labels are
   * invisible to this module, and missing labels are rarely missing at
   * random.
   */
  readonly nonresponseChecked: boolean;
}

const REFUSAL_TAIL =
  'Both let you concentrate labeling effort wherever you like, and both stay unbiased, ' +
  'because the selection probability is known and strictly positive for every item.';

/**
 * The headline refusal.
 *
 * The three kinds handled here are not badly formatted inputs, they are
 * accurate descriptions of how most gold sets actually get built. There is
 * no weighting that repairs them, so the only honest response is to refuse
 * before any arithmetic happens.
 */
function refuseNonProbabilityDesign(design: Design): asserts design is ProbabilityDesign {
  if (design.kind === 'judgeFlagged') {
    throw new PpiError(
      'The gold subset was declared with design kind "judgeFlagged", which means the human ' +
        'labels went to items the judge itself picked out. That is not a probability sample. ' +
        'The items the judge did not flag had inclusion probability zero, so nothing in the ' +
        'labeled data says anything about how the judge behaves on them, and the correction ' +
        'term would quietly extrapolate. The failure is specifically nasty because the interval ' +
        'keeps getting narrower as you label more flagged items while the point estimate drifts ' +
        'further from the population value, so the output reads as more confident exactly as it ' +
        'becomes more wrong. To spend the labeling budget on flagged items and keep the ' +
        'guarantee, randomize: put flagged and unflagged items in separate strata and sample ' +
        'both at known rates (design kind "stratified"), or give every item its own selection ' +
        `probability (design kind "poisson"). ${REFUSAL_TAIL}`,
      'nonProbabilityDesign',
    );
  }
  if (design.kind === 'convenience') {
    throw new PpiError(
      'The gold subset was declared with design kind "convenience", so the labeled items were ' +
        'whatever the annotators happened to reach. Prediction powered inference is unbiased ' +
        'only when each item had a known, strictly positive chance of selection, and a ' +
        'convenience sample supplies neither the chance nor the knowledge of it. Whatever ' +
        'determined which items got reached first (queue order, item length, the annotator who ' +
        'was on shift) is free to correlate with the judge error, and the correction term has no ' +
        'way to undo that. Draw a fresh probability sample from the frame and pass the design ' +
        `that produced it: "srswor", "stratified", or "poisson". ${REFUSAL_TAIL}`,
      'nonProbabilityDesign',
    );
  }
  if (design.kind === 'unknown') {
    throw new PpiError(
      'The gold subset was declared with design kind "unknown", so how these items came to be ' +
        'labeled is not recorded. That is not a technicality this module can work around: the ' +
        'inclusion probabilities are the only thing that makes the correction term unbiased, and ' +
        'they cannot be recovered from the labels afterwards. Returning a number here would ' +
        'produce an interval whose width is computed from the label count alone, which is to say ' +
        'an interval that looks tighter the more you label and has no stated relationship to the ' +
        'truth. If the selection really was randomized and the probabilities can be reconstructed ' +
        'from the sampling code, pass them with design kind "poisson". Otherwise draw a fresh ' +
        `probability sample. ${REFUSAL_TAIL}`,
      'nonProbabilityDesign',
    );
  }
}

export function validateFrame(frame: readonly FrameItem[]): Map<string, FrameItem> {
  if (!Array.isArray(frame)) {
    throw new PpiError(
      'The frame must be an array of items. The frame is the complete population the metric is ' +
        'about, with the judge value attached to every one of its items.',
      'badFrame',
    );
  }
  if (frame.length === 0) {
    throw new PpiError(
      'The frame is empty, so there is no population to estimate a metric over. Pass every item ' +
        'the judge scored, not only the items that also received a human label: the judge scores ' +
        'on the unlabeled items are what buys the variance reduction, and the frame size is what ' +
        'the inclusion probabilities are relative to.',
      'badFrame',
    );
  }

  const byId = new Map<string, FrameItem>();
  const duplicates: string[] = [];
  for (let index = 0; index < frame.length; index += 1) {
    const item = frame[index];
    if (item === undefined || typeof item !== 'object') {
      throw new PpiError(
        `Frame position ${index} is not an item object. Each entry needs an "id" string and a ` +
          'numeric "judge" value.',
        'badFrame',
      );
    }
    if (typeof item.id !== 'string' || item.id.length === 0) {
      throw new PpiError(
        `Frame position ${index} has a missing or empty "id". Ids identify items across the ` +
          'frame, the gold labels, and the drawn list, so an empty id would silently merge ' +
          'distinct items into one.',
        'badFrame',
      );
    }
    if (typeof item.judge !== 'number' || !Number.isFinite(item.judge)) {
      throw new PpiError(
        `Frame item ${JSON.stringify(item.id)} has judge value ${String(item.judge)}, which is ` +
          'not a finite number. A non-finite judge value propagates into the population judge ' +
          'mean and turns the whole estimate into NaN, which is a failure that reads as a ' +
          'rendering bug rather than a data problem. Give the item a real judge score, or drop ' +
          'it from the frame and say so.',
        'badFrame',
      );
    }
    if (item.stratum !== undefined && (typeof item.stratum !== 'string' || item.stratum.length === 0)) {
      throw new PpiError(
        `Frame item ${JSON.stringify(item.id)} has a stratum that is not a non-empty string. ` +
          'Stratum labels are matched by exact string equality against the keys of the design, ' +
          'so an empty label cannot be given a sample size.',
        'badFrame',
      );
    }
    if (byId.has(item.id)) duplicates.push(item.id);
    else byId.set(item.id, item);
  }

  if (duplicates.length > 0) {
    throw new PpiError(
      `The frame contains duplicate ids: ${formatIdList(duplicates)}. Duplicates change the ` +
        'population size the estimate divides by and make the inclusion probability of the ' +
        'repeated item ambiguous. Deduplicate the frame first, or give the copies distinct ids ' +
        'if they really are distinct items.',
      'badFrame',
    );
  }
  return byId;
}

export function validateGold(
  gold: readonly GoldLabel[],
  frameById: ReadonlyMap<string, FrameItem>,
): Map<string, number> {
  if (!Array.isArray(gold)) {
    throw new PpiError(
      'The gold labels must be an array of { id, value } records naming items in the frame.',
      'badGold',
    );
  }
  if (gold.length === 0) {
    throw new PpiError(
      'No gold labels were supplied. Prediction powered inference corrects the judge using the ' +
        'human labeled subset, so with no human labels there is nothing to correct with and the ' +
        'only defensible output would be the judge mean with no interval at all.',
      'badGold',
    );
  }

  const byId = new Map<string, number>();
  const unknown: string[] = [];
  const duplicates: string[] = [];
  for (let index = 0; index < gold.length; index += 1) {
    const label = gold[index];
    if (label === undefined || typeof label !== 'object') {
      throw new PpiError(
        `Gold position ${index} is not a label object. Each entry needs an "id" string and a ` +
          'numeric "value".',
        'badGold',
      );
    }
    if (typeof label.id !== 'string' || label.id.length === 0) {
      throw new PpiError(
        `Gold position ${index} has a missing or empty "id", so it cannot be matched to a frame ` +
          'item or to an inclusion probability.',
        'badGold',
      );
    }
    if (typeof label.value !== 'number' || !Number.isFinite(label.value)) {
      throw new PpiError(
        `Gold label ${JSON.stringify(label.id)} has value ${String(label.value)}, which is not a ` +
          'finite number. An annotator skip or a parse failure often arrives here as NaN, and a ' +
          'single NaN makes every comparison against the budget false and returns a NaN interval ' +
          'that looks like a formatting problem. Drop the item from the gold set if it was never ' +
          'labeled, and be aware that dropping it is itself a form of nonresponse.',
        'badGold',
      );
    }
    if (!frameById.has(label.id)) unknown.push(label.id);
    if (byId.has(label.id)) duplicates.push(label.id);
    else byId.set(label.id, label.value);
  }

  if (unknown.length > 0) {
    throw new PpiError(
      `These gold labels name items that are not in the frame: ${formatIdList(unknown)}. The ` +
        'frame defines both the population the metric describes and the denominator of every ' +
        'inclusion probability, so a labeled item outside it has no probability and cannot be ' +
        'weighted. Either the frame is incomplete or the gold labels came from a different run.',
      'badGold',
    );
  }
  if (duplicates.length > 0) {
    throw new PpiError(
      `These items were labeled more than once: ${formatIdList(duplicates)}. Counting one item ` +
        'twice inflates its weight in the correction term and shrinks the reported interval. If ' +
        'you have multiple annotations per item, resolve them into one value first and record ' +
        'the disagreement separately.',
      'badGold',
    );
  }
  return byId;
}

export function resolveDesign(
  frame: readonly FrameItem[],
  frameById: ReadonlyMap<string, FrameItem>,
  goldIds: readonly string[],
  design: Design,
): ResolvedDesign {
  if (design === null || typeof design !== 'object' || typeof design.kind !== 'string') {
    throw new PpiError(
      'The design is missing or has no "kind". Name the sampling design that produced the gold ' +
        'subset: "srswor", "stratified", or "poisson" for probability samples, or one of ' +
        '"judgeFlagged", "convenience", "unknown" if it was not one, in which case this module ' +
        'will tell you why it cannot help.',
      'badDesign',
    );
  }
  refuseNonProbabilityDesign(design);

  switch (design.kind) {
    case 'srswor':
      return resolveSrswor(frame, frameById, goldIds, design);
    case 'stratified':
      return resolveStratified(frame, frameById, goldIds, design);
    case 'poisson':
      return resolvePoisson(frame, frameById, goldIds, design);
    default: {
      const kind: never = design;
      throw new PpiError(
        `Unrecognised design kind ${JSON.stringify((kind as { kind: string }).kind)}. The ` +
          'supported probability designs are "srswor", "stratified", and "poisson".',
        'badDesign',
      );
    }
  }
}

function resolveSrswor(
  frame: readonly FrameItem[],
  frameById: ReadonlyMap<string, FrameItem>,
  goldIds: readonly string[],
  design: SrsworDesign,
): ResolvedDesign {
  const frameSize = frame.length;
  const n = design.sampleSize;
  if (typeof n !== 'number' || !Number.isInteger(n) || n < 1) {
    throw new PpiError(
      `A simple random sample needs an integer sampleSize of at least 1, and the design gives ` +
        `${String(n)}. This is the number of items the sampler drew, not the number that came ` +
        'back labeled, and the difference between those two is what makes nonresponse visible.',
      'badDesign',
    );
  }
  if (n > frameSize) {
    throw new PpiError(
      `The design draws ${n} items without replacement from a frame of ${frameSize}, which is ` +
        'impossible. Either the frame is missing items that were eligible for sampling, or the ' +
        'sample size is the number of annotations rather than the number of distinct items.',
      'badDesign',
    );
  }

  const inclusion = new Map<string, number>();
  for (const item of frame) inclusion.set(item.id, n / frameSize);

  const selected = checkSelection(frameById, goldIds, design.drawn, 'srswor');
  if (selected.length !== n) {
    throw new PpiError(
      `The design declares a simple random sample of ${n} items but ${selected.length} were ` +
        'actually labeled. A shortfall here is nonresponse, and nonresponse is almost never ' +
        'random: the items that never came back are disproportionately the long, the ambiguous, ' +
        'and the ones two annotators argued about, which are exactly the items where the judge is ' +
        'wrong. Treating the returned subset as a sample of its own size hides that. Supply the ' +
        'missing labels, or state the realized design honestly with kind "poisson" and the ' +
        'probabilities you can defend.',
      'designMismatch',
    );
  }

  return {
    kind: 'srswor',
    frameSize,
    inclusion,
    strata: [],
    stratumOf: new Map(),
    nonresponseChecked: design.drawn !== undefined,
  };
}

function resolveStratified(
  frame: readonly FrameItem[],
  frameById: ReadonlyMap<string, FrameItem>,
  goldIds: readonly string[],
  design: StratifiedDesign,
): ResolvedDesign {
  const frameSize = frame.length;
  const sizes = design.sampleSizes;
  if (sizes === null || typeof sizes !== 'object') {
    throw new PpiError(
      'A stratified design needs a sampleSizes record mapping each stratum label to the number ' +
        'of items drawn from that stratum.',
      'badDesign',
    );
  }

  const members = new Map<string, string[]>();
  const stratumOf = new Map<string, string>();
  const missingStratum: string[] = [];
  for (const item of frame) {
    if (item.stratum === undefined) {
      missingStratum.push(item.id);
      continue;
    }
    stratumOf.set(item.id, item.stratum);
    const bucket = members.get(item.stratum);
    if (bucket === undefined) members.set(item.stratum, [item.id]);
    else bucket.push(item.id);
  }
  if (missingStratum.length > 0) {
    throw new PpiError(
      `A stratified design was declared but these frame items carry no stratum: ` +
        `${formatIdList(missingStratum)}. An item with no stratum has no sampling rate, and ` +
        'quietly pooling it into a default stratum would give it the wrong weight. Label every ' +
        'item with the stratum it was eligible to be sampled from.',
      'badDesign',
    );
  }

  const declared = Object.keys(sizes);
  const unknownStrata = declared.filter((key) => !members.has(key));
  if (unknownStrata.length > 0) {
    throw new PpiError(
      `The design gives sample sizes for strata that do not appear in the frame: ` +
        `${formatIdList(unknownStrata)}. This is usually a spelling difference between the ` +
        'sampler and the frame, and the damage it does is silent: the real stratum ends up with ' +
        'no declared size while the estimate looks fully specified.',
      'badDesign',
    );
  }

  const strata: Stratum[] = [];
  const inclusion = new Map<string, number>();
  for (const [key, ids] of members) {
    const frameCount = ids.length;
    const size = sizes[key];
    if (size === undefined) {
      throw new PpiError(
        `Stratum ${JSON.stringify(key)} holds ${frameCount} frame items but the design gives it ` +
          'no sample size. Every stratum needs an explicit size, including the ones you chose ' +
          'not to sample, because a stratum left out of the record is indistinguishable from a ' +
          'stratum sampled at an unknown rate.',
        'badDesign',
      );
    }
    if (!Number.isInteger(size) || size < 0) {
      throw new PpiError(
        `Stratum ${JSON.stringify(key)} has sample size ${String(size)}, which must be a ` +
          'non-negative integer.',
        'badDesign',
      );
    }
    if (size > frameCount) {
      throw new PpiError(
        `Stratum ${JSON.stringify(key)} has ${frameCount} frame items but the design draws ` +
          `${size} of them without replacement, which is impossible.`,
        'badDesign',
      );
    }
    if (size === 0) {
      throw new PpiError(
        `Stratum ${JSON.stringify(key)} contains ${frameCount} frame items and the design ` +
          'samples none of them, so every item in it has inclusion probability zero. Prediction ' +
          'powered inference cannot correct the judge on a part of the population it never ' +
          'looked at: the gap between the judge and the human is simply unmeasured there, and ' +
          'the estimator would report a number as though that gap were zero. This is the shape ' +
          'the "label the flagged ones" mistake takes once it is written down as a design. Give ' +
          'the stratum a sample size of at least 2 and label that many items from it, or remove ' +
          'those items from the frame and say plainly that the estimate covers only the rest.',
        'positivityViolation',
      );
    }
    if (size === 1 && size < frameCount) {
      throw new PpiError(
        `Stratum ${JSON.stringify(key)} is sampled at size 1 out of ${frameCount}. One ` +
          'observation gives an unbiased point estimate for the stratum but no within-stratum ' +
          'variance, so the interval would be computed as though that stratum contributed no ' +
          'uncertainty at all. Sample at least 2 items from it, or merge it with a neighbouring ' +
          'stratum before sampling.',
        'badDesign',
      );
    }
    for (const id of ids) inclusion.set(id, size / frameCount);
    strata.push({ key, frameCount, sampleSize: size });
  }

  const selected = checkSelection(frameById, goldIds, design.drawn, 'stratified');
  const perStratum = new Map<string, number>();
  for (const id of selected) {
    const key = stratumOf.get(id);
    if (key === undefined) continue;
    perStratum.set(key, (perStratum.get(key) ?? 0) + 1);
  }
  for (const stratum of strata) {
    const actual = perStratum.get(stratum.key) ?? 0;
    if (actual !== stratum.sampleSize) {
      throw new PpiError(
        `Stratum ${JSON.stringify(stratum.key)} was declared with sample size ` +
          `${stratum.sampleSize} but ${actual} of its items carry a gold label. The weight every ` +
          'labeled item in this stratum receives is the declared rate, so a mismatch means the ' +
          'weights are wrong in a way no later check can see. If labels went missing, that is ' +
          'nonresponse and it needs to be handled rather than absorbed. If the sampler actually ' +
          `drew ${actual}, correct the declared size.`,
        'designMismatch',
      );
    }
  }

  return {
    kind: 'stratified',
    frameSize,
    inclusion,
    strata,
    stratumOf,
    nonresponseChecked: design.drawn !== undefined,
  };
}

function resolvePoisson(
  frame: readonly FrameItem[],
  frameById: ReadonlyMap<string, FrameItem>,
  goldIds: readonly string[],
  design: PoissonDesign,
): ResolvedDesign {
  const probabilities = design.inclusionProbabilities;
  if (probabilities === null || typeof probabilities !== 'object') {
    throw new PpiError(
      'A Poisson design needs an inclusionProbabilities record mapping every frame item id to ' +
        'the probability that item had of being selected for human labeling.',
      'badDesign',
    );
  }

  const inclusion = new Map<string, number>();
  const missing: string[] = [];
  const zero: string[] = [];
  for (const item of frame) {
    const probability = probabilities[item.id];
    if (probability === undefined) {
      missing.push(item.id);
      continue;
    }
    if (typeof probability !== 'number' || !Number.isFinite(probability)) {
      throw new PpiError(
        `Item ${JSON.stringify(item.id)} has inclusion probability ${String(probability)}, ` +
          'which is not a finite number.',
        'badDesign',
      );
    }
    if (probability < 0 || probability > 1) {
      throw new PpiError(
        `Item ${JSON.stringify(item.id)} has inclusion probability ${probability}, which is ` +
          'outside [0, 1]. A common cause is passing a sampling weight or an expected count ' +
          'instead of a probability; the estimator divides by this number, so a value above 1 ' +
          'shrinks the item rather than expanding it.',
        'badDesign',
      );
    }
    if (probability === 0) {
      zero.push(item.id);
      continue;
    }
    inclusion.set(item.id, probability);
  }

  if (missing.length > 0) {
    throw new PpiError(
      `No inclusion probability was supplied for these frame items: ${formatIdList(missing)}. ` +
        'Every item in the population needs one, not just the labeled items. The unlabeled items ' +
        'are what the correction is being extrapolated to, and defaulting them to anything would ' +
        'be inventing the design rather than reading it.',
      'badDesign',
    );
  }
  if (zero.length > 0) {
    throw new PpiError(
      `These frame items have inclusion probability 0: ${formatIdList(zero)}. A probability of ` +
        'zero means the item could never have been labeled, so the judge error on it is ' +
        'unmeasurable and no reweighting of the labeled items recovers it. The resulting estimate ' +
        'would describe only the reachable part of the frame while being reported over all of it. ' +
        'Give every item a small but strictly positive probability, or drop these items from the ' +
        'frame and state that the metric excludes them.',
      'positivityViolation',
    );
  }

  const extra = Object.keys(probabilities).filter((id) => !frameById.has(id));
  if (extra.length > 0) {
    throw new PpiError(
      `The inclusion probabilities cover ids that are not in the frame: ${formatIdList(extra)}. ` +
        'That normally means the frame and the sampler disagree about the population, and since ' +
        'the frame size is the denominator of the estimate, the disagreement changes the answer.',
      'badDesign',
    );
  }

  checkSelection(frameById, goldIds, design.drawn, 'poisson');

  return {
    kind: 'poisson',
    frameSize: frame.length,
    inclusion,
    strata: [],
    stratumOf: new Map(),
    nonresponseChecked: design.drawn !== undefined,
  };
}

/**
 * `drawn` is optional but load bearing.
 *
 * Without it, an item that was sampled and never labeled is invisible:
 * this module sees a smaller labeled set and no reason to suspect one. A
 * fixed size design at least reveals the shortfall through the count. A
 * Poisson design does not, because its realized size is random, which is
 * why the result carries `nonresponseChecked` rather than pretending.
 */
function checkSelection(
  frameById: ReadonlyMap<string, FrameItem>,
  goldIds: readonly string[],
  drawn: readonly string[] | undefined,
  kind: ProbabilityDesign['kind'],
): readonly string[] {
  if (drawn === undefined) return goldIds;
  if (!Array.isArray(drawn) || drawn.length === 0) {
    throw new PpiError(
      'The design supplies a "drawn" list that is empty or not an array. Omit it entirely if you ' +
        'did not record which items the sampler selected.',
      'badDesign',
    );
  }

  const drawnSet = new Set<string>();
  const duplicates: string[] = [];
  const outsideFrame: string[] = [];
  for (const id of drawn) {
    if (typeof id !== 'string' || id.length === 0) {
      throw new PpiError(
        'The "drawn" list contains an entry that is not a non-empty id string.',
        'badDesign',
      );
    }
    if (drawnSet.has(id)) duplicates.push(id);
    drawnSet.add(id);
    if (!frameById.has(id)) outsideFrame.push(id);
  }
  if (duplicates.length > 0) {
    throw new PpiError(
      `The "drawn" list repeats these ids: ${formatIdList(duplicates)}. A ${kind} design selects ` +
        'each item at most once, so a repeat means the list is a log of annotation attempts ' +
        'rather than a record of the sample.',
      'badDesign',
    );
  }
  if (outsideFrame.length > 0) {
    throw new PpiError(
      `The "drawn" list names items that are not in the frame: ${formatIdList(outsideFrame)}.`,
      'badDesign',
    );
  }

  const goldSet = new Set(goldIds);
  const unlabeled = [...drawnSet].filter((id) => !goldSet.has(id));
  const unsampled = goldIds.filter((id) => !drawnSet.has(id));
  if (unlabeled.length > 0) {
    throw new PpiError(
      `${unlabeled.length} of the ${drawnSet.size} drawn items never received a gold label: ` +
        `${formatIdList(unlabeled)}. This is nonresponse, and it breaks the design in the same ` +
        'way a non-probability sample does: the realized inclusion probability of an item is now ' +
        'the sampling probability times an unknown probability that a human finished it, and the ' +
        'second factor tends to be lowest on the hardest items. Label them, or decide explicitly ' +
        'how you are modelling the nonresponse and encode that in the probabilities you pass.',
      'designMismatch',
    );
  }
  if (unsampled.length > 0) {
    throw new PpiError(
      `These items carry gold labels but are not in the "drawn" list: ` +
        `${formatIdList(unsampled)}. Labels added outside the sample, however well intentioned, ` +
        'are selected by something other than the design, and mixing them in reintroduces exactly ' +
        'the bias the design was there to prevent. Keep them for error analysis and leave them ' +
        'out of the estimate.',
      'designMismatch',
    );
  }
  return drawn;
}

export interface DesignAudit {
  /** The judge mean over the whole frame, known exactly. */
  readonly populationJudgeMean: number;
  /** The same quantity estimated from the labeled subset using the declared probabilities. */
  readonly sampledJudgeMean: number;
  /** Exact standard error of that estimate under the declared design. */
  readonly standardError: number;
  readonly z: number;
  readonly threshold: number;
}

/**
 * Checks the declared design against the sample that actually arrived.
 *
 * This works because of an asymmetry unique to this setting: the judge ran
 * on every item, so the population judge mean is known exactly rather than
 * estimated. Take the labeled subset, reweight it by the declared
 * inclusion probabilities, and it should reproduce that known mean, with a
 * spread the design also pins down exactly. Nothing here is estimated, so
 * there is no circularity.
 *
 * A team that declared a uniform random sample and then handed the
 * annotators the judge's flagged failures fails this by an enormous
 * margin: their reweighted judge mean is near the flag rate while the
 * population mean is near zero. That is the one design lie that no
 * structural check can catch, because the shape of the data is perfectly
 * valid; only its content gives it away.
 */
export function auditRealizedSample(
  frame: readonly FrameItem[],
  resolved: ResolvedDesign,
  goldIds: readonly string[],
  threshold: number,
): DesignAudit {
  const frameSize = resolved.frameSize;
  let judgeTotal = 0;
  for (const item of frame) judgeTotal += item.judge;
  const populationJudgeMean = judgeTotal / frameSize;

  const judgeById = new Map<string, number>();
  for (const item of frame) judgeById.set(item.id, item.judge);

  let weighted = 0;
  for (const id of goldIds) {
    const judge = judgeById.get(id);
    const probability = resolved.inclusion.get(id);
    if (judge === undefined || probability === undefined) continue;
    weighted += judge / probability;
  }
  const sampledJudgeMean = weighted / frameSize;

  const variance = auditVariance(frame, resolved);
  const standardError = Math.sqrt(Math.max(0, variance));
  const gap = sampledJudgeMean - populationJudgeMean;

  if (standardError === 0) {
    // Every item was certain to be selected, so the reweighted judge mean
    // is an identity rather than an estimate. A gap here is not unlikely,
    // it is arithmetically impossible, which means the declared design is
    // not the design that ran.
    const tolerance = 1e-9 * Math.max(1, Math.abs(populationJudgeMean));
    if (Math.abs(gap) > tolerance) {
      throw new PpiError(
        'The declared design selects every item with certainty, so reweighting the labeled items ' +
          `must reproduce the population judge mean exactly. It does not: the frame gives ` +
          `${populationJudgeMean} and the labeled subset gives ${sampledJudgeMean}. The labeled ` +
          'subset is therefore not the sample this design describes.',
        'designMismatch',
      );
    }
    return { populationJudgeMean, sampledJudgeMean, standardError, z: 0, threshold };
  }

  const z = gap / standardError;
  if (Math.abs(z) > threshold) {
    throw new PpiError(
      'The labeled subset is not consistent with the sampling design it was declared under. ' +
        'Reweighting the judge scores of the labeled items by their declared inclusion ' +
        `probabilities estimates the population judge mean at ${sampledJudgeMean}, while the ` +
        `judge itself ran on the whole frame and gives ${populationJudgeMean}. Under the declared ` +
        `design that estimate has standard error ${standardError}, so the gap is ${z} standard ` +
        `errors, past the threshold of ${threshold}. Both of those numbers are exact rather than ` +
        'estimated, because the judge scored every item, so this is not a small sample artefact. ' +
        'The usual cause is that the gold labels were steered toward items the judge scored ' +
        'unusually, most often the flagged failures, while the design was recorded as uniform. ' +
        'Whatever the estimate would have been, it would have been biased with an interval too ' +
        'narrow to notice. Record the design that actually ran (use "stratified" or "poisson" ' +
        'with the real rates), or draw a fresh sample. If you are certain the declaration is ' +
        'right and this is the rare unlucky draw, raise auditThreshold explicitly; the value you ' +
        'used is reported in the result so the choice stays visible.',
      'designMismatch',
    );
  }

  return { populationJudgeMean, sampledJudgeMean, standardError, z, threshold };
}

function auditVariance(frame: readonly FrameItem[], resolved: ResolvedDesign): number {
  const frameSize = resolved.frameSize;
  if (resolved.kind === 'poisson') {
    let total = 0;
    for (const item of frame) {
      const probability = resolved.inclusion.get(item.id);
      if (probability === undefined) continue;
      total += (item.judge * item.judge * (1 - probability)) / probability;
    }
    return total / (frameSize * frameSize);
  }

  if (resolved.kind === 'srswor') {
    const first = frame[0];
    if (first === undefined) return 0;
    const probability = resolved.inclusion.get(first.id) ?? 0;
    const n = probability * frameSize;
    if (n === 0) return 0;
    const judges = frame.map((item) => item.judge);
    return ((1 - n / frameSize) * unbiasedVariance(judges)) / n;
  }

  const byStratum = new Map<string, number[]>();
  for (const item of frame) {
    const key = resolved.stratumOf.get(item.id);
    if (key === undefined) continue;
    const bucket = byStratum.get(key);
    if (bucket === undefined) byStratum.set(key, [item.judge]);
    else bucket.push(item.judge);
  }
  let total = 0;
  for (const stratum of resolved.strata) {
    // A censused stratum contributes no sampling variance at all, and its
    // within-stratum variance would be divided by a zero finite population
    // correction anyway.
    if (stratum.sampleSize === stratum.frameCount) continue;
    const judges = byStratum.get(stratum.key) ?? [];
    const share = stratum.frameCount / frameSize;
    const fpc = 1 - stratum.sampleSize / stratum.frameCount;
    total += share * share * fpc * (unbiasedVariance(judges) / stratum.sampleSize);
  }
  return total;
}
