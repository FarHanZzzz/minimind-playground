import type * as tf from '@tensorflow/tfjs';

export type DatasetId = 'shakespeare' | 'simple-english' | 'bangla-english' | 'custom';

export type ModelArchitecture = 'transformer' | 'rnn';

export type ModelSize = 'small' | 'medium';

export type TrainingStatus =
  | 'not-trained'
  | 'validating'
  | 'training'
  | 'completed'
  | 'cancelled'
  | 'failed'
  | 'invalid-input';

export interface ArchitectureSpec {
  architecture: ModelArchitecture;
  size: ModelSize;
  embeddingDim: number;
  numLayers: number;
  numHeads: number; // Only used by Transformer (0 for RNN)
  ffnDim: number; // Only used by Transformer (0 for RNN)
  contextLength: number;
  batchSize: number;
  epochs: number;
  stepsPerEpoch: number;
  learningRate: number;
  summary: string;
}

export interface LossPoint {
  step: number;
  epoch: number;
  rawLoss: number;
  smoothedLoss: number;
}

export interface CharVocabulary {
  chars: string[];
  charToId: Map<string, number>;
  idToChar: string[];
  size: number;
}

export interface CharLanguageModel {
  readonly architecture: ModelArchitecture;
  readonly size: ModelSize;
  readonly spec: ArchitectureSpec;
  readonly vocabSize: number;
  forward(tokenIds: tf.Tensor2D): tf.Tensor3D;
  getTrainableVariables(): tf.Variable[];
  getParameterCount(): number;
  dispose(): void;
}

export interface TrainedModelBundle {
  id: string;
  model: CharLanguageModel;
  vocab: CharVocabulary;
  datasetId: DatasetId;
  datasetLabel: string;
  suggestedSeed: string;
  corpusSampleSnippet: string;
  corpusCharCount: number;
  corpusByteCount: number;
  finalLoss: number;
  initialLoss: number;
  totalSteps: number;
  totalEpochs: number;
  parameterCount: number;
  backendName: string;
  trainedAt: Date;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'model';
  text: string;
  seedUsed?: string;
  temperature?: number;
  generatedChars?: number;
  stoppedEarly?: boolean;
  isStreaming?: boolean;
}

export interface SampleSlotState {
  id: 'low' | 'balanced' | 'high';
  label: string;
  temperature: number;
  description: string;
  output: string;
  seedUsed: string;
  maxLengthUsed: number;
  isGenerating: boolean;
  error: string | null;
  generatedCount: number;
}
