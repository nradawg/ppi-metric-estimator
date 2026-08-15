/**
 * Every refusal in this module is a thrown `PpiError` carrying a machine
 * readable `code` alongside the prose.
 *
 * The codes are separated the way they are because the caller's remedy
 * differs completely between them. A `badFrame` is a data bug you fix in
 * your pipeline. A `nonProbabilityDesign` is not a bug at all: the data is
 * exactly what the team meant to collect, and the remedy is to collect it
 * differently next time. Collapsing those two into one "invalid input"
 * code would push people toward catching and ignoring both.
 */
export type PpiErrorCode =
  /** The population frame is empty, malformed, or has duplicate ids. */
  | 'badFrame'
  /** The gold labels are malformed, duplicated, or refer outside the frame. */
  | 'badGold'
  /** The design object is structurally wrong (bad sizes, unknown strata, out of range probabilities). */
  | 'badDesign'
  /** The design is not a probability sample at all, so no weighting rescues it. */
  | 'nonProbabilityDesign'
  /** Some part of the population had inclusion probability zero. */
  | 'positivityViolation'
  /** The labeled set that arrived is not the labeled set the declared design would produce. */
  | 'designMismatch'
  /** A caller supplied option is out of range. */
  | 'badOptions';

export class PpiError extends Error {
  readonly code: PpiErrorCode;

  constructor(message: string, code: PpiErrorCode) {
    super(message);
    this.name = 'PpiError';
    this.code = code;
  }
}

/**
 * Ids are quoted rather than bare because empty strings and ids with
 * leading spaces are a real failure mode, and an unquoted list hides them
 * at exactly the moment the reader needs to see them.
 */
export function formatIdList(ids: readonly string[], limit = 5): string {
  const shown = ids.slice(0, limit).map((id) => JSON.stringify(id));
  if (ids.length <= limit) return shown.join(', ');
  return `${shown.join(', ')}, and ${ids.length - limit} more`;
}
