import * as tf from '@tensorflow/tfjs';
import { createLanguageModel, getArchitectureSpec } from './models';
import { buildVocabulary, extractDefaultSeed, validateCorpus } from './tokenizer';
import type {
  DatasetId,
  LossPoint,
  ModelArchitecture,
  ModelSize,
  TrainedModelBundle,
} from './types';

export class TrainingCancelledError extends Error {
  constructor() {
    super('Training was cancelled by the user.');
    this.name = 'TrainingCancelledError';
  }
}

export class TrainingValidationError extends Error {
  readonly issues: string[];
  constructor(issues: string[]) {
    super(issues[0] ?? 'Invalid training text.');
    this.name = 'TrainingValidationError';
    this.issues = issues;
  }
}

export interface TrainingProgressUpdate {
  epoch: number;
  totalEpochs: number;
  step: number;
  totalSteps: number;
  rawLoss: number;
  smoothedLoss: number;
  playfulMessage: string;
  point: LossPoint;
}

export interface TrainModelParams {
  corpusText: string;
  datasetId: DatasetId;
  datasetLabel: string;
  suggestedSeed?: string;
  architecture: ModelArchitecture;
  size: ModelSize;
  signal: AbortSignal;
  onStatusChange: (phase: 'validating' | 'training', message: string) => void;
  onProgress: (update: TrainingProgressUpdate) => void;
}

let backendReadyPromise: Promise<string> | null = null;

/**
 * Ensures TensorFlow.js is initialized on WebGL if supported, falling back cleanly to CPU.
 */
export async function ensureTfBackend(): Promise<string> {
  if (backendReadyPromise) {
    return backendReadyPromise;
  }
  backendReadyPromise = (async () => {
    try {
      await tf.setBackend('webgl');
      await tf.ready();
      return tf.getBackend() || 'webgl';
    } catch {
      await tf.setBackend('cpu');
      await tf.ready();
      return tf.getBackend() || 'cpu';
    }
  })();
  return backendReadyPromise;
}

/**
 * Generates a playful, grounded status line tied directly to actual training progress and loss.
 */
function getPlayfulTrainingMessage(
  step: number,
  totalSteps: number,
  initialLoss: number,
  smoothedLoss: number,
  architecture: ModelArchitecture
): string {
  const progress = step / totalSteps;
  const dropRatio = initialLoss > 0 ? (initialLoss - smoothedLoss) / initialLoss : 0;

  if (step <= 3) {
    return architecture === 'transformer'
      ? 'Initializing attention heads — every character looks equally random right now.'
      : 'Waking up recurrent gates — every character looks equally random right now.';
  }
  if (progress < 0.25) {
    return 'Learning which characters appear most often and where spaces belong...';
  }
  if (progress < 0.55) {
    if (dropRatio > 0.2) {
      return 'Loss is dropping! Starting to connect common character pairs and syllables...';
    }
    return 'Nudging weights through gradient descent to spot short letter pairs...';
  }
  if (progress < 0.85) {
    return 'Picking up word shapes, line breaks, and punctuation habits across the corpus...';
  }
  return 'Fine-tuning its tiny character intuition for the final stretch...';
}

/**
 * Samples window starting positions across the entire corpus so every region
 * is represented even for near-limit 50 KB custom corpora.
 */
function buildEpochStartIndices(
  corpusLength: number,
  contextLength: number,
  totalSamplesNeeded: number
): number[] {
  const maxStart = corpusLength - contextLength - 1;
  if (maxStart <= 0) {
    return new Array(totalSamplesNeeded).fill(0);
  }

  const indices: number[] = [];
  // Stratified uniform sampling across the entire corpus length, then Fisher-Yates shuffle
  for (let i = 0; i < totalSamplesNeeded; i++) {
    const bucketStart = Math.floor((i / totalSamplesNeeded) * (maxStart + 1));
    const bucketEnd = Math.min(
      maxStart,
      Math.max(bucketStart, Math.floor(((i + 1) / totalSamplesNeeded) * (maxStart + 1)) - 1)
    );
    const span = bucketEnd - bucketStart + 1;
    const picked = bucketStart + Math.floor(Math.random() * span);
    indices.push(picked);
  }

  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }

  return indices;
}

function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Trains a genuine character-level language model (Transformer or RNN) entirely in-browser
 * using TensorFlow.js automatic differentiation, Adam, and categorical cross-entropy.
 */
export async function trainLanguageModel(
  params: TrainModelParams
): Promise<TrainedModelBundle> {
  const {
    corpusText,
    datasetId,
    datasetLabel,
    suggestedSeed,
    architecture,
    size,
    signal,
    onStatusChange,
    onProgress,
  } = params;

  const spec = getArchitectureSpec(architecture, size);
  onStatusChange('validating', 'Counting Unicode code points and building character vocabulary...');

  const validation = validateCorpus(corpusText, spec.contextLength, datasetId === 'custom');
  if (!validation.valid) {
    throw new TrainingValidationError(validation.errors);
  }

  await yieldToBrowser();
  if (signal.aborted) {
    throw new TrainingCancelledError();
  }

  const backendName = await ensureTfBackend();
  if (signal.aborted) {
    throw new TrainingCancelledError();
  }

  const { vocab, encodedCorpus } = buildVocabulary(corpusText);
  const model = createLanguageModel(architecture, size, vocab.size);
  const trainableVars = model.getTrainableVariables();

  const totalSteps = spec.epochs * spec.stepsPerEpoch;
  const B = spec.batchSize;
  const T = spec.contextLength;

  // Use Adam with a clean learning rate; dispose optimizer in finally block.
  const optimizer = tf.train.adam(spec.learningRate, 0.9, 0.999, 1e-7);

  onStatusChange(
    'training',
    `Model built (${model.getParameterCount().toLocaleString()} weights on ${backendName.toUpperCase()}). Starting training...`
  );

  let smoothedLoss = 0;
  let initialLoss = 0;
  let latestLoss = 0;
  let globalStep = 0;
  let trainingSucceeded = false;

  const xBuffer = new Int32Array(B * T);
  const yBuffer = new Int32Array(B * T);

  try {
    for (let epoch = 1; epoch <= spec.epochs; epoch++) {
      const epochStarts = buildEpochStartIndices(
        encodedCorpus.length,
        T,
        spec.stepsPerEpoch * B
      );

      for (let stepInEpoch = 0; stepInEpoch < spec.stepsPerEpoch; stepInEpoch++) {
        if (signal.aborted) {
          throw new TrainingCancelledError();
        }

        // Fill minibatch input windows (x) and shifted next-character targets (y)
        for (let b = 0; b < B; b++) {
          const startPos = epochStarts[stepInEpoch * B + b];
          const rowOffset = b * T;
          for (let t = 0; t < T; t++) {
            xBuffer[rowOffset + t] = encodedCorpus[startPos + t];
            yBuffer[rowOffset + t] = encodedCorpus[startPos + t + 1];
          }
        }

        const lossTensor = tf.tidy(() => {
          const xTensor = tf.tensor2d(xBuffer, [B, T], 'int32');
          const yFlat = tf.tensor1d(yBuffer, 'int32');

          const stepLoss = optimizer.minimize(
            () => {
              const logits3d = model.forward(xTensor); // [B, T, V]
              const logitsFlat = logits3d.reshape([B * T, vocab.size]);
              const targetsOneHot = tf.oneHot(yFlat, vocab.size);
              return tf.losses.softmaxCrossEntropy(targetsOneHot, logitsFlat) as tf.Scalar;
            },
            true,
            trainableVars
          );

          if (!stepLoss) {
            throw new Error('Optimizer did not return a loss value during training.');
          }
          return stepLoss;
        });

        const lossData = await lossTensor.data();
        lossTensor.dispose();

        const rawLoss = lossData[0];
        if (!Number.isFinite(rawLoss)) {
          throw new Error(
            'Training produced an unstable numeric value (NaN/Infinity). Try resetting or using Small size.'
          );
        }

        globalStep += 1;
        if (globalStep === 1) {
          initialLoss = rawLoss;
          smoothedLoss = rawLoss;
        } else {
          // Exponential moving average over genuine step losses
          smoothedLoss = 0.25 * rawLoss + 0.75 * smoothedLoss;
        }
        latestLoss = rawLoss;

        const point: LossPoint = {
          step: globalStep,
          epoch,
          rawLoss,
          smoothedLoss,
        };

        const playfulMessage = getPlayfulTrainingMessage(
          globalStep,
          totalSteps,
          initialLoss,
          smoothedLoss,
          architecture
        );

        onProgress({
          epoch,
          totalEpochs: spec.epochs,
          step: globalStep,
          totalSteps,
          rawLoss,
          smoothedLoss,
          playfulMessage,
          point,
        });

        // Yield cleanly to keep UI, live chart, and Cancel button responsive
        await tf.nextFrame();
        await yieldToBrowser();
      }
    }

    if (signal.aborted) {
      throw new TrainingCancelledError();
    }

    trainingSucceeded = true;

    const finalSeed = suggestedSeed ?? extractDefaultSeed(corpusText);
    const snippet = Array.from(corpusText.trim()).slice(0, 140).join('');

    return {
      id: `model-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      model,
      vocab,
      datasetId,
      datasetLabel,
      suggestedSeed: finalSeed,
      corpusSampleSnippet: snippet,
      corpusCharCount: validation.charCount,
      corpusByteCount: validation.byteCount,
      finalLoss: smoothedLoss || latestLoss,
      initialLoss,
      totalSteps,
      totalEpochs: spec.epochs,
      parameterCount: model.getParameterCount(),
      backendName,
      trainedAt: new Date(),
    };
  } finally {
    optimizer.dispose();
    if (!trainingSucceeded) {
      // Never retain or leak a partial/failed model
      model.dispose();
    }
  }
}
