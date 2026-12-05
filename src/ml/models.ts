import * as tf from '@tensorflow/tfjs';
import type {
  ArchitectureSpec,
  CharLanguageModel,
  ModelArchitecture,
  ModelSize,
} from './types';

export function getArchitectureSpec(
  architecture: ModelArchitecture,
  size: ModelSize
): ArchitectureSpec {
  if (architecture === 'transformer') {
    if (size === 'small') {
      return {
        architecture: 'transformer',
        size: 'small',
        embeddingDim: 32,
        numLayers: 1,
        numHeads: 2,
        ffnDim: 64,
        contextLength: 24,
        batchSize: 16,
        epochs: 10,
        stepsPerEpoch: 16,
        learningRate: 0.012,
        summary: '32-dim · 1 block · 2 attention heads · 24-char context',
      };
    }
    return {
      architecture: 'transformer',
      size: 'medium',
      embeddingDim: 64,
      numLayers: 2,
      numHeads: 4,
      ffnDim: 128,
      contextLength: 32,
      batchSize: 16,
      epochs: 10,
      stepsPerEpoch: 16,
      learningRate: 0.008,
      summary: '64-dim · 2 blocks · 4 attention heads · 32-char context',
    };
  }

  // Character-level RNN (GRU)
  if (size === 'small') {
    return {
      architecture: 'rnn',
      size: 'small',
      embeddingDim: 32,
      numLayers: 1,
      numHeads: 0,
      ffnDim: 0,
      contextLength: 24,
      batchSize: 16,
      epochs: 10,
      stepsPerEpoch: 16,
      learningRate: 0.015,
      summary: '32-dim · 1 GRU layer · 24-char context',
    };
  }
  return {
    architecture: 'rnn',
    size: 'medium',
    embeddingDim: 64,
    numLayers: 2,
    numHeads: 0,
    ffnDim: 0,
    contextLength: 32,
    batchSize: 16,
    epochs: 10,
    stepsPerEpoch: 16,
    learningRate: 0.01,
    summary: '64-dim · 2 stacked GRU layers · 32-char context',
  };
}

/**
 * Computes the exact parameter count for a given architecture spec and vocabulary size.
 */
export function estimateParameterCount(spec: ArchitectureSpec, vocabSize: number): number {
  const D = spec.embeddingDim;
  const V = Math.max(2, vocabSize);
  if (spec.architecture === 'transformer') {
    const embParams = V * D + spec.contextLength * D;
    const blockParams =
      // ln1 + ln2 (gamma + beta each)
      4 * D +
      // wqkv + bqkv
      D * (3 * D) +
      3 * D +
      // wo + bo
      D * D +
      D +
      // ffn w1, b1, w2, b2
      D * spec.ffnDim +
      spec.ffnDim +
      spec.ffnDim * D +
      D;
    const finalLn = 2 * D;
    const headParams = D * V + V;
    return embParams + spec.numLayers * blockParams + finalLn + headParams;
  }

  // Stacked GRU RNN
  const embParams = V * D;
  const gruLayerParams = D * (3 * D) + D * (3 * D) + 3 * D;
  const headParams = D * V + V;
  return embParams + spec.numLayers * gruLayerParams + headParams;
}

function makeWeight(shape: number[], std: number, name: string): tf.Variable {
  const initial = tf.randomNormal(shape, 0, std, 'float32');
  const variable = tf.variable(initial, true, name);
  initial.dispose();
  return variable;
}

function makeZeros(shape: number[], name: string): tf.Variable {
  const initial = tf.zeros(shape, 'float32');
  const variable = tf.variable(initial, true, name);
  initial.dispose();
  return variable;
}

function makeOnes(shape: number[], name: string): tf.Variable {
  const initial = tf.ones(shape, 'float32');
  const variable = tf.variable(initial, true, name);
  initial.dispose();
  return variable;
}

/**
 * Projects a 3D tensor [B, T, inDim] through a linear layer [inDim, outDim] + [outDim].
 */
function linear3D(
  x: tf.Tensor3D,
  weight: tf.Variable,
  bias: tf.Variable
): tf.Tensor3D {
  const [batchSize, seqLen, inDim] = x.shape;
  const outDim = weight.shape[1] ?? inDim;
  const flat = x.reshape([batchSize * seqLen, inDim]);
  const projected = tf.matMul(flat, weight).add(bias);
  return projected.reshape([batchSize, seqLen, outDim]) as tf.Tensor3D;
}

/**
 * Layer normalization over the last dimension of a 3D tensor [B, T, D].
 */
function layerNorm3D(
  x: tf.Tensor3D,
  gamma: tf.Variable,
  beta: tf.Variable
): tf.Tensor3D {
  const { mean, variance } = tf.moments(x, -1, true);
  const normalized = x.sub(mean).div(tf.sqrt(variance.add(1e-5)));
  return normalized.mul(gamma).add(beta) as tf.Tensor3D;
}

interface TransformerBlockWeights {
  ln1Gamma: tf.Variable;
  ln1Beta: tf.Variable;
  wqkv: tf.Variable;
  bqkv: tf.Variable;
  wo: tf.Variable;
  bo: tf.Variable;
  ln2Gamma: tf.Variable;
  ln2Beta: tf.Variable;
  w1: tf.Variable;
  b1: tf.Variable;
  w2: tf.Variable;
  b2: tf.Variable;
}

/**
 * Genuine client-side Character-Level Causal Transformer built with TensorFlow.js.
 * Uses token embeddings, learned positional embeddings, pre-norm causal multi-head
 * self-attention, residual QuickGELU feed-forward blocks, and a vocabulary output head.
 */
export class CharTransformerModel implements CharLanguageModel {
  readonly architecture: ModelArchitecture = 'transformer';
  readonly size: ModelSize;
  readonly spec: ArchitectureSpec;
  readonly vocabSize: number;

  private readonly wte: tf.Variable;
  private readonly wpe: tf.Variable;
  private readonly blocks: TransformerBlockWeights[];
  private readonly lnFGamma: tf.Variable;
  private readonly lnFBeta: tf.Variable;
  private readonly lmHead: tf.Variable;
  private readonly lmBias: tf.Variable;
  private readonly variables: tf.Variable[];
  private disposed = false;

  constructor(spec: ArchitectureSpec, vocabSize: number) {
    this.spec = spec;
    this.size = spec.size;
    this.vocabSize = vocabSize;

    const D = spec.embeddingDim;
    const initStd = 0.08;
    const projStd = Math.sqrt(1 / D) * 0.7;

    this.wte = makeWeight([vocabSize, D], initStd, 'tf_wte');
    this.wpe = makeWeight([spec.contextLength, D], initStd, 'tf_wpe');

    this.blocks = [];
    for (let i = 0; i < spec.numLayers; i++) {
      this.blocks.push({
        ln1Gamma: makeOnes([D], `tf_b${i}_ln1_g`),
        ln1Beta: makeZeros([D], `tf_b${i}_ln1_b`),
        wqkv: makeWeight([D, 3 * D], projStd, `tf_b${i}_wqkv`),
        bqkv: makeZeros([3 * D], `tf_b${i}_bqkv`),
        wo: makeWeight([D, D], projStd / Math.sqrt(spec.numLayers), `tf_b${i}_wo`),
        bo: makeZeros([D], `tf_b${i}_bo`),
        ln2Gamma: makeOnes([D], `tf_b${i}_ln2_g`),
        ln2Beta: makeZeros([D], `tf_b${i}_ln2_b`),
        w1: makeWeight([D, spec.ffnDim], projStd, `tf_b${i}_w1`),
        b1: makeZeros([spec.ffnDim], `tf_b${i}_b1`),
        w2: makeWeight([spec.ffnDim, D], projStd / Math.sqrt(spec.numLayers), `tf_b${i}_w2`),
        b2: makeZeros([D], `tf_b${i}_b2`),
      });
    }

    this.lnFGamma = makeOnes([D], 'tf_lnf_g');
    this.lnFBeta = makeZeros([D], 'tf_lnf_b');
    this.lmHead = makeWeight([D, vocabSize], projStd, 'tf_lm_head');
    this.lmBias = makeZeros([vocabSize], 'tf_lm_bias');

    this.variables = [
      this.wte,
      this.wpe,
      ...this.blocks.flatMap((b) => [
        b.ln1Gamma,
        b.ln1Beta,
        b.wqkv,
        b.bqkv,
        b.wo,
        b.bo,
        b.ln2Gamma,
        b.ln2Beta,
        b.w1,
        b.b1,
        b.w2,
        b.b2,
      ]),
      this.lnFGamma,
      this.lnFBeta,
      this.lmHead,
      this.lmBias,
    ];
  }

  forward(tokenIds: tf.Tensor2D): tf.Tensor3D {
    if (this.disposed) {
      throw new Error('Cannot run forward pass on a disposed Transformer model.');
    }

    return tf.tidy(() => {
      const [batchSize, seqLen] = tokenIds.shape;
      const D = this.spec.embeddingDim;
      const H = this.spec.numHeads;
      const headDim = D / H;
      const scale = 1 / Math.sqrt(headDim);

      const tokEmb = tf.gather(this.wte, tokenIds) as tf.Tensor3D;
      const posEmb = this.wpe.slice([0, 0], [seqLen, D]).expandDims(0);
      let h = tokEmb.add(posEmb) as tf.Tensor3D;

      // Build lower-triangular causal attention mask [1, 1, T, T]
      const maskVals = new Float32Array(seqLen * seqLen);
      for (let i = 0; i < seqLen; i++) {
        for (let j = 0; j < seqLen; j++) {
          maskVals[i * seqLen + j] = j > i ? -1e9 : 0;
        }
      }
      const causalMask = tf.tensor4d(maskVals, [1, 1, seqLen, seqLen], 'float32');

      for (const block of this.blocks) {
        // Pre-norm Causal Multi-Head Self-Attention
        const norm1 = layerNorm3D(h, block.ln1Gamma, block.ln1Beta);
        const qkv = linear3D(norm1, block.wqkv, block.bqkv);
        const [qRaw, kRaw, vRaw] = tf.split(qkv, 3, -1);

        const q = qRaw.reshape([batchSize, seqLen, H, headDim]).transpose([0, 2, 1, 3]);
        const k = kRaw.reshape([batchSize, seqLen, H, headDim]).transpose([0, 2, 1, 3]);
        const v = vRaw.reshape([batchSize, seqLen, H, headDim]).transpose([0, 2, 1, 3]);

        const scores = tf.matMul(q, k, false, true).mul(scale).add(causalMask);
        const attnWeights = tf.softmax(scores, -1);
        const attnContext = tf
          .matMul(attnWeights, v)
          .transpose([0, 2, 1, 3])
          .reshape([batchSize, seqLen, D]) as tf.Tensor3D;

        const attnOut = linear3D(attnContext, block.wo, block.bo);
        h = h.add(attnOut) as tf.Tensor3D;

        // Pre-norm Feed-Forward Network with QuickGELU activation
        const norm2 = layerNorm3D(h, block.ln2Gamma, block.ln2Beta);
        const ffnHidden = linear3D(norm2, block.w1, block.b1);
        const ffnActivated = ffnHidden.mul(tf.sigmoid(ffnHidden.mul(1.702))) as tf.Tensor3D;
        const ffnOut = linear3D(ffnActivated, block.w2, block.b2);
        h = h.add(ffnOut) as tf.Tensor3D;
      }

      const finalNorm = layerNorm3D(h, this.lnFGamma, this.lnFBeta);
      return linear3D(finalNorm, this.lmHead, this.lmBias);
    });
  }

  getTrainableVariables(): tf.Variable[] {
    return this.variables;
  }

  getParameterCount(): number {
    return this.variables.reduce((total, v) => total + v.size, 0);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const v of this.variables) {
      v.dispose();
    }
  }
}

interface GruLayerWeights {
  wx: tf.Variable;
  wh: tf.Variable;
  b: tf.Variable;
}

/**
 * Genuine client-side Character-Level RNN (Stacked GRU) built with TensorFlow.js.
 * Unrolls over the character sequence using update/reset gates and projects hidden
 * states to next-character logits.
 */
export class CharRNNModel implements CharLanguageModel {
  readonly architecture: ModelArchitecture = 'rnn';
  readonly size: ModelSize;
  readonly spec: ArchitectureSpec;
  readonly vocabSize: number;

  private readonly wte: tf.Variable;
  private readonly layers: GruLayerWeights[];
  private readonly lmHead: tf.Variable;
  private readonly lmBias: tf.Variable;
  private readonly variables: tf.Variable[];
  private disposed = false;

  constructor(spec: ArchitectureSpec, vocabSize: number) {
    this.spec = spec;
    this.size = spec.size;
    this.vocabSize = vocabSize;

    const D = spec.embeddingDim;
    const initStd = 0.08;
    const projStd = Math.sqrt(1 / D) * 0.7;

    this.wte = makeWeight([vocabSize, D], initStd, 'rnn_wte');
    this.layers = [];
    for (let i = 0; i < spec.numLayers; i++) {
      this.layers.push({
        wx: makeWeight([D, 3 * D], projStd, `rnn_l${i}_wx`),
        wh: makeWeight([D, 3 * D], projStd * 0.8, `rnn_l${i}_wh`),
        b: makeZeros([3 * D], `rnn_l${i}_b`),
      });
    }

    this.lmHead = makeWeight([D, vocabSize], projStd, 'rnn_lm_head');
    this.lmBias = makeZeros([vocabSize], 'rnn_lm_bias');

    this.variables = [
      this.wte,
      ...this.layers.flatMap((l) => [l.wx, l.wh, l.b]),
      this.lmHead,
      this.lmBias,
    ];
  }

  forward(tokenIds: tf.Tensor2D): tf.Tensor3D {
    if (this.disposed) {
      throw new Error('Cannot run forward pass on a disposed RNN model.');
    }

    return tf.tidy(() => {
      const [batchSize, seqLen] = tokenIds.shape;
      const D = this.spec.embeddingDim;
      let seq = tf.gather(this.wte, tokenIds) as tf.Tensor3D;

      for (let layerIdx = 0; layerIdx < this.layers.length; layerIdx++) {
        const layer = this.layers[layerIdx];
        // Precompute input projections across all timesteps in one batched matmul
        const xProjAll = linear3D(seq, layer.wx, layer.b); // [B, T, 3D]
        const xSteps = tf.unstack(xProjAll, 1); // T tensors of [B, 3D]

        let h: tf.Tensor2D = tf.zeros([batchSize, D], 'float32');
        const hOutputs: tf.Tensor2D[] = [];

        for (let t = 0; t < seqLen; t++) {
          const [xz, xr, xn] = tf.split(xSteps[t], 3, -1);
          const hProj = tf.matMul(h, layer.wh);
          const [hz, hr, hn] = tf.split(hProj, 3, -1);

          const z = tf.sigmoid(xz.add(hz));
          const r = tf.sigmoid(xr.add(hr));
          const candidate = tf.tanh(xn.add(r.mul(hn)));

          // h_t = (1 - z) * candidate + z * h_{t-1} = candidate + z * (h_{t-1} - candidate)
          h = candidate.add(z.mul(h.sub(candidate))) as tf.Tensor2D;
          hOutputs.push(h);
        }

        const layerSeq = tf.stack(hOutputs, 1) as tf.Tensor3D; // [B, T, D]
        // Residual skip connection on stacked layers aids gradient stability
        seq = layerIdx > 0 ? (seq.add(layerSeq) as tf.Tensor3D) : layerSeq;
      }

      return linear3D(seq, this.lmHead, this.lmBias);
    });
  }

  getTrainableVariables(): tf.Variable[] {
    return this.variables;
  }

  getParameterCount(): number {
    return this.variables.reduce((total, v) => total + v.size, 0);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const v of this.variables) {
      v.dispose();
    }
  }
}

export function createLanguageModel(
  architecture: ModelArchitecture,
  size: ModelSize,
  vocabSize: number
): CharLanguageModel {
  const spec = getArchitectureSpec(architecture, size);
  if (architecture === 'transformer') {
    return new CharTransformerModel(spec, vocabSize);
  }
  return new CharRNNModel(spec, vocabSize);
}
