import type { CharVocabulary } from './types';

export const MAX_CUSTOM_BYTES = 51_200; // 50 KiB UTF-8 byte cap
export const MIN_CORPUS_CHARS = 64; // Minimum Unicode code points for meaningful training
export const MIN_UNIQUE_CHARS = 2;

const utf8Encoder = new TextEncoder();

/**
 * Splits a string into Unicode code points so multi-byte characters,
 * Bengali script, and surrogate pairs are never split or corrupted.
 */
export function splitCodePoints(text: string): string[] {
  return Array.from(text);
}

/**
 * Counts exact UTF-8 byte length of a string.
 */
export function getUtf8ByteLength(text: string): number {
  return utf8Encoder.encode(text).length;
}

export interface CorpusValidationResult {
  valid: boolean;
  byteCount: number;
  charCount: number;
  uniqueCharCount: number;
  errors: string[];
  warnings: string[];
}

/**
 * Validates corpus text before training.
 * Checks empty input, UTF-8 byte cap (51,200 bytes), minimum length against context window,
 * and minimum vocabulary variety.
 */
export function validateCorpus(
  text: string,
  requiredContextLength: number,
  enforceByteCap = true
): CorpusValidationResult {
  const byteCount = getUtf8ByteLength(text);
  const codePoints = splitCodePoints(text);
  const charCount = codePoints.length;
  const uniqueChars = new Set(codePoints);
  const uniqueCharCount = uniqueChars.size;

  const errors: string[] = [];
  const warnings: string[] = [];

  if (text.trim().length === 0) {
    errors.push('Training text is empty. Paste or type some text before starting training.');
  } else {
    const minRequiredChars = Math.max(MIN_CORPUS_CHARS, requiredContextLength + 2);
    if (charCount < minRequiredChars) {
      errors.push(
        `Text is too short (${charCount} characters). Add at least ${minRequiredChars} characters so the model has enough context windows to learn from.`
      );
    }
    if (uniqueCharCount < MIN_UNIQUE_CHARS) {
      errors.push(
        'Text needs at least 2 different characters so the model has something to predict.'
      );
    }
  }

  if (enforceByteCap && byteCount > MAX_CUSTOM_BYTES) {
    const excess = byteCount - MAX_CUSTOM_BYTES;
    errors.push(
      `Text exceeds the 51,200 UTF-8 byte limit by ${excess.toLocaleString()} bytes. Shorten the text to fit within 50 KB.`
    );
  }

  if (errors.length === 0 && charCount < 250) {
    warnings.push(
      'Short text (< 250 characters): the model will memorize these lines quickly and may repeat them verbatim.'
    );
  }

  return {
    valid: errors.length === 0,
    byteCount,
    charCount,
    uniqueCharCount,
    errors,
    warnings,
  };
}

/**
 * Builds a deterministic character vocabulary from Unicode code points.
 */
export function buildVocabulary(text: string): {
  vocab: CharVocabulary;
  encodedCorpus: Int32Array;
} {
  const codePoints = splitCodePoints(text);
  const uniqueSet = new Set<string>(codePoints);
  // Sort deterministically by Unicode code point order
  const chars = Array.from(uniqueSet).sort((a, b) => (a.codePointAt(0) ?? 0) - (b.codePointAt(0) ?? 0));

  const charToId = new Map<string, number>();
  chars.forEach((ch, idx) => {
    charToId.set(ch, idx);
  });

  const encodedCorpus = new Int32Array(codePoints.length);
  for (let i = 0; i < codePoints.length; i++) {
    encodedCorpus[i] = charToId.get(codePoints[i]) ?? 0;
  }

  return {
    vocab: {
      chars,
      charToId,
      idToChar: chars,
      size: chars.length,
    },
    encodedCorpus,
  };
}

export interface VocabularyCheck {
  unknownChars: string[];
  cleanedText: string;
  validTokenIds: number[];
  hasUnknown: boolean;
}

/**
 * Inspects a prompt or seed string against a trained model's vocabulary.
 * Returns any out-of-vocabulary characters plus a clean recovered version.
 */
export function inspectTextAgainstVocab(text: string, vocab: CharVocabulary): VocabularyCheck {
  const codePoints = splitCodePoints(text);
  const unknownSet = new Set<string>();
  const validChars: string[] = [];
  const validTokenIds: number[] = [];

  for (const ch of codePoints) {
    const id = vocab.charToId.get(ch);
    if (id === undefined) {
      unknownSet.add(ch);
    } else {
      validChars.push(ch);
      validTokenIds.push(id);
    }
  }

  return {
    unknownChars: Array.from(unknownSet),
    cleanedText: validChars.join(''),
    validTokenIds,
    hasUnknown: unknownSet.size > 0,
  };
}

/**
 * Formats a character for human-readable display (e.g. showing spaces and newlines visibly).
 */
export function formatCharForDisplay(ch: string): string {
  if (ch === ' ') return '␣ (space)';
  if (ch === '\n') return '↵ (newline)';
  if (ch === '\t') return '⇥ (tab)';
  return ch;
}

/**
 * Picks a clean starting seed from a custom corpus (e.g. first non-empty snippet).
 */
export function extractDefaultSeed(text: string): string {
  const trimmed = text.trimStart();
  const codePoints = splitCodePoints(trimmed);
  const snippet = codePoints.slice(0, Math.min(12, codePoints.length)).join('');
  return snippet || splitCodePoints(text).slice(0, 6).join('');
}
