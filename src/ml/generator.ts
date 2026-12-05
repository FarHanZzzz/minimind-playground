import * as tf from '@tensorflow/tfjs';
import { inspectTextAgainstVocab } from './tokenizer';
import type { TrainedModelBundle } from './types';

export interface GenerateOptions {
  bundle: TrainedModelBundle;
  conditioningText: string;
  temperature: number;
  maxLength: number;
  signal?: AbortSignal;
  onChar?: (char: string, fullGenerated: string, count: number) => void;
}

export interface GenerateResult {
  generatedText: string;
  generatedCount: number;
  stoppedEarly: boolean;
}

/**
 * Samples one character index from raw logits using temperature scaling
 * and numerically stable softmax.
 */
function sampleFromLogits(logits: Float32Array | Int32Array | Uint8Array, temperature: number): number {
  const safeTemp = Math.max(0.05, Math.min(2.5, temperature));
  const vocabSize = logits.length;

  let maxScaled = -Infinity;
  const scaled = new Float64Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    const val = logits[i] / safeTemp;
    scaled[i] = val;
    if (val > maxScaled) {
      maxScaled = val;
    }
  }

  let sumExp = 0;
  const probs = new Float64Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    const e = Math.exp(scaled[i] - maxScaled);
    probs[i] = e;
    sumExp += e;
  }

  if (!Number.isFinite(sumExp) || sumExp <= 0) {
    // Fallback to argmax if probabilities ever underflowed
    let bestIdx = 0;
    for (let i = 1; i < vocabSize; i++) {
      if (logits[i] > logits[bestIdx]) bestIdx = i;
    }
    return bestIdx;
  }

  const r = Math.random() * sumExp;
  let cumulative = 0;
  for (let i = 0; i < vocabSize; i++) {
    cumulative += probs[i];
    if (r <= cumulative) {
      return i;
    }
  }
  return vocabSize - 1;
}

function yieldStreamingFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 14);
  });
}

/**
 * Autoregressively generates ONE character at a time directly from the trained
 * model's real next-character logit distribution with temperature scaling.
 * Shared by both Chat Playground and Sample Outputs.
 */
export async function generateTextStream(options: GenerateOptions): Promise<GenerateResult> {
  const { bundle, conditioningText, temperature, maxLength, signal, onChar } = options;
  const { model, vocab } = bundle;
  const contextLength = model.spec.contextLength;
  const safeMaxLength = Math.max(1, Math.min(300, Math.round(maxLength)));

  const check = inspectTextAgainstVocab(conditioningText, vocab);
  const contextIds = [...check.validTokenIds];

  // If conditioning text had zero in-vocabulary tokens, prime with a valid seed token from the vocabulary
  if (contextIds.length === 0) {
    const fallbackCheck = inspectTextAgainstVocab(bundle.suggestedSeed, vocab);
    if (fallbackCheck.validTokenIds.length > 0) {
      contextIds.push(...fallbackCheck.validTokenIds);
    } else {
      contextIds.push(0);
    }
  }

  let generatedText = '';
  let generatedCount = 0;

  for (let step = 0; step < safeMaxLength; step++) {
    if (signal?.aborted) {
      return { generatedText, generatedCount, stoppedEarly: true };
    }

    const windowSlice = contextIds.slice(-contextLength);
    const seqLen = windowSlice.length;

    const lastLogits = tf.tidy(() => {
      const inputTensor = tf.tensor2d(windowSlice, [1, seqLen], 'int32');
      const logits3d = model.forward(inputTensor); // [1, seqLen, vocabSize]
      return logits3d
        .slice([0, seqLen - 1, 0], [1, 1, vocab.size])
        .reshape([vocab.size]) as tf.Tensor1D;
    });

    let logitsData: Float32Array | Int32Array | Uint8Array;
    try {
      logitsData = await lastLogits.data();
    } finally {
      lastLogits.dispose();
    }

    if (signal?.aborted) {
      return { generatedText, generatedCount, stoppedEarly: true };
    }

    const nextId = sampleFromLogits(logitsData, temperature);
    const nextChar = vocab.idToChar[nextId] ?? '';

    contextIds.push(nextId);
    generatedText += nextChar;
    generatedCount += 1;

    onChar?.(nextChar, generatedText, generatedCount);

    // Yield so each character visibly streams and Stop Generation stays immediate
    await yieldStreamingFrame();
  }

  return {
    generatedText,
    generatedCount,
    stoppedEarly: false,
  };
}
