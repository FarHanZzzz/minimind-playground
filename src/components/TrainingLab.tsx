import React, { useMemo } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Info,
  Loader2,
  Play,
  RotateCcw,
  Square,
  XCircle,
} from 'lucide-react';
import { BUNDLED_CORPORA, DATASET_OPTIONS } from '../data/corpora';
import { estimateParameterCount, getArchitectureSpec } from '../ml/models';
import { MAX_CUSTOM_BYTES, validateCorpus } from '../ml/tokenizer';
import type {
  DatasetId,
  LossPoint,
  ModelArchitecture,
  ModelSize,
  TrainedModelBundle,
  TrainingStatus,
} from '../ml/types';
import { LossChart } from './LossChart';

interface TrainingLabProps {
  datasetId: DatasetId;
  onDatasetChange: (id: DatasetId) => void;
  customText: string;
  onCustomTextChange: (text: string) => void;
  architecture: ModelArchitecture;
  onArchitectureChange: (arch: ModelArchitecture) => void;
  modelSize: ModelSize;
  onModelSizeChange: (size: ModelSize) => void;
  status: TrainingStatus;
  playfulMessage: string;
  errorMessage: string | null;
  currentEpoch: number;
  totalEpochs: number;
  currentStep: number;
  totalSteps: number;
  lossHistory: LossPoint[];
  activeModel: TrainedModelBundle | null;
  retainedPreviousModelNotice: string | null;
  onStartTraining: () => void;
  onCancelTraining: () => void;
  onReset: () => void;
}

const SAMPLE_CUSTOM_STARTER = `Stars shimmer over the quiet rooftop garden.
A small brass compass points north on the wooden bench.
Every letter we type teaches this tiny neural network a little pattern.
Try pasting your own lyrics, notes, or greetings — even in Bengali:
শুভ সন্ধ্যা! এই ছোট্ট মডেলটি অক্ষর দেখে দেখে শেখে।
`;

export const TrainingLab: React.FC<TrainingLabProps> = ({
  datasetId,
  onDatasetChange,
  customText,
  onCustomTextChange,
  architecture,
  onArchitectureChange,
  modelSize,
  onModelSizeChange,
  status,
  playfulMessage,
  errorMessage,
  currentEpoch,
  totalEpochs,
  currentStep,
  totalSteps,
  lossHistory,
  activeModel,
  retainedPreviousModelNotice,
  onStartTraining,
  onCancelTraining,
  onReset,
}) => {
  const isBusy = status === 'validating' || status === 'training';
  const spec = useMemo(
    () => getArchitectureSpec(architecture, modelSize),
    [architecture, modelSize]
  );

  const selectedText = useMemo(() => {
    if (datasetId === 'custom') return customText;
    return BUNDLED_CORPORA[datasetId].text;
  }, [datasetId, customText]);

  const validation = useMemo(
    () => validateCorpus(selectedText, spec.contextLength, datasetId === 'custom'),
    [selectedText, spec.contextLength, datasetId]
  );

  const estimatedParams = useMemo(() => {
    const vocabEst = Math.max(10, validation.uniqueCharCount);
    return estimateParameterCount(spec, vocabEst);
  }, [spec, validation.uniqueCharCount]);

  const latestPoint = lossHistory.length > 0 ? lossHistory[lossHistory.length - 1] : null;
  const progressPercent =
    totalSteps > 0 ? Math.min(100, Math.round((currentStep / totalSteps) * 100)) : 0;

  const statusMeta = useMemo(() => {
    switch (status) {
      case 'validating':
        return {
          label: 'Validating corpus',
          icon: <Loader2 className="h-4 w-4 animate-spin text-teal-400" aria-hidden="true" />,
          textClass: 'text-teal-300',
        };
      case 'training':
        return {
          label: 'Training in browser',
          icon: <Loader2 className="h-4 w-4 animate-spin text-teal-400" aria-hidden="true" />,
          textClass: 'text-teal-300',
        };
      case 'completed':
        return {
          label: 'Completed · Ready to chat',
          icon: <CheckCircle2 className="h-4 w-4 text-teal-400" aria-hidden="true" />,
          textClass: 'text-teal-300',
        };
      case 'cancelled':
        return {
          label: 'Cancelled',
          icon: <XCircle className="h-4 w-4 text-amber-400" aria-hidden="true" />,
          textClass: 'text-amber-300',
        };
      case 'failed':
        return {
          label: 'Training failed',
          icon: <AlertCircle className="h-4 w-4 text-rose-400" aria-hidden="true" />,
          textClass: 'text-rose-300',
        };
      case 'invalid-input':
        return {
          label: 'Invalid input',
          icon: <AlertCircle className="h-4 w-4 text-rose-400" aria-hidden="true" />,
          textClass: 'text-rose-300',
        };
      default:
        return {
          label: 'Not trained',
          icon: <Cpu className="h-4 w-4 text-slate-400" aria-hidden="true" />,
          textClass: 'text-slate-300',
        };
    }
  }, [status]);

  const bytePercentage = Math.min(100, Math.round((validation.byteCount / MAX_CUSTOM_BYTES) * 100));
  const isOverByteLimit = datasetId === 'custom' && validation.byteCount > MAX_CUSTOM_BYTES;

  return (
    <section
      id="training-lab"
      aria-labelledby="training-lab-heading"
      className="scroll-mt-20 py-10 sm:py-12"
    >
      <div className="mb-8 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium text-teal-400">Section 1 of 4</p>
          <h1
            id="training-lab-heading"
            className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-slate-50"
          >
            Training Lab
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm sm:text-base text-slate-400">
            Pick a text corpus, configure a real character-level neural network, and watch it learn
            next-character patterns directly inside your browser using TensorFlow.js.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* Left Column: Dataset & Architecture Controls */}
        <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6 flex flex-col gap-6">
          {/* Dataset Selection */}
          <fieldset disabled={isBusy} className="flex flex-col gap-3">
            <legend className="text-sm font-semibold text-slate-100">1. Choose training dataset</legend>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5" role="radiogroup" aria-label="Training dataset">
              {DATASET_OPTIONS.map((option) => {
                const selected = datasetId === option.id;
                return (
                  <button
                    key={option.id}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    disabled={isBusy}
                    onClick={() => onDatasetChange(option.id)}
                    className={`min-h-[44px] text-left rounded-lg border px-3.5 py-2.5 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827] disabled:opacity-50 disabled:cursor-not-allowed ${
                      selected
                        ? 'border-teal-400 bg-teal-400/10 text-slate-50'
                        : 'border-slate-800 bg-[#0D131F] text-slate-300 hover:border-slate-700 hover:text-slate-100'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium">{option.name}</span>
                      {selected && (
                        <span className="text-xs font-mono text-teal-300 shrink-0">Selected</span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Dataset Description / Preview or Custom Textarea */}
            {datasetId !== 'custom' ? (
              <div className="mt-1 space-y-2">
                <p className="text-xs text-slate-400 leading-relaxed">
                  {BUNDLED_CORPORA[datasetId].description}
                </p>
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs font-mono tabular-nums text-slate-400">
                  <span>{validation.charCount.toLocaleString()} chars</span>
                  <span aria-hidden="true" className="text-slate-600">·</span>
                  <span>{validation.byteCount.toLocaleString()} UTF-8 bytes</span>
                  <span aria-hidden="true" className="text-slate-600">·</span>
                  <span>{validation.uniqueCharCount} unique tokens</span>
                </div>
                <pre className="max-h-24 overflow-hidden rounded-lg border border-slate-800/80 bg-[#0B0F17] px-3 py-2 font-mono text-xs text-slate-300 whitespace-pre-wrap leading-relaxed">
                  {BUNDLED_CORPORA[datasetId].text.trim().slice(0, 220)}…
                </pre>
              </div>
            ) : (
              <div className="mt-1 flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor="custom-corpus-input" className="text-xs font-medium text-slate-300">
                    Custom training text (max 51,200 UTF-8 bytes)
                  </label>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onCustomTextChange(SAMPLE_CUSTOM_STARTER)}
                    className="text-xs font-medium text-teal-400 hover:text-teal-300 hover:underline underline-offset-2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 rounded-sm"
                  >
                    Insert starter text
                  </button>
                </div>

                <textarea
                  id="custom-corpus-input"
                  rows={6}
                  disabled={isBusy}
                  value={customText}
                  onChange={(e) => onCustomTextChange(e.target.value)}
                  placeholder="Paste prose, dialogue, poetry, code, or Bengali / multilingual Unicode text here..."
                  aria-invalid={!validation.valid}
                  aria-describedby="custom-corpus-counts custom-corpus-errors"
                  className={`w-full rounded-lg border bg-[#0B0F17] px-3 py-2.5 font-mono text-xs sm:text-sm text-slate-100 placeholder:text-slate-500 leading-relaxed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 disabled:opacity-50 ${
                    !validation.valid && customText.length > 0
                      ? 'border-rose-500/80'
                      : 'border-slate-700'
                  }`}
                />

                {/* Live UTF-8 Byte & Character Counter */}
                <div
                  id="custom-corpus-counts"
                  className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums"
                >
                  <span className={isOverByteLimit ? 'text-rose-300 font-medium' : 'text-slate-400'}>
                    {validation.byteCount.toLocaleString()} / {MAX_CUSTOM_BYTES.toLocaleString()} bytes ({bytePercentage}%)
                  </span>
                  <span className="text-slate-400">
                    {validation.charCount.toLocaleString()} chars · {validation.uniqueCharCount} unique
                  </span>
                </div>

                {/* Inline Validation Errors / Warnings */}
                <div id="custom-corpus-errors" aria-live="polite">
                  {validation.errors.length > 0 && (
                    <ul className="mt-1 space-y-1.5 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2.5 text-xs text-rose-200">
                      {validation.errors.map((err, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <AlertCircle className="h-3.5 w-3.5 text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
                          <span>{err}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {validation.errors.length === 0 && validation.warnings.length > 0 && (
                    <div className="mt-1 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-950/20 px-3 py-2 text-xs text-amber-200">
                      <Info className="h-3.5 w-3.5 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{validation.warnings[0]}</span>
                    </div>
                  )}
                </div>
              </div>
            )}
          </fieldset>

          <hr className="border-slate-800/80" />

          {/* Model Configuration */}
          <div className="flex flex-col gap-4">
            <fieldset disabled={isBusy} className="flex flex-col gap-2">
              <legend className="text-sm font-semibold text-slate-100">2. Architecture</legend>
              <div className="grid grid-cols-2 gap-2.5" role="radiogroup" aria-label="Model architecture">
                {(
                  [
                    {
                      id: 'transformer' as const,
                      title: 'Transformer',
                      sub: 'Causal multi-head attention',
                    },
                    {
                      id: 'rnn' as const,
                      title: 'RNN (GRU)',
                      sub: 'Recurrent gated memory',
                    },
                  ] as const
                ).map((item) => {
                  const selected = architecture === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      disabled={isBusy}
                      onClick={() => onArchitectureChange(item.id)}
                      className={`min-h-[44px] rounded-lg border px-3.5 py-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827] disabled:opacity-50 disabled:cursor-not-allowed ${
                        selected
                          ? 'border-teal-400 bg-teal-400/10 text-slate-50'
                          : 'border-slate-800 bg-[#0D131F] text-slate-300 hover:border-slate-700'
                      }`}
                    >
                      <div className="text-sm font-medium">{item.title}</div>
                      <div className="mt-0.5 text-xs text-slate-400">{item.sub}</div>
                    </button>
                  );
                })}
              </div>
            </fieldset>

            <fieldset disabled={isBusy} className="flex flex-col gap-2">
              <legend className="text-sm font-semibold text-slate-100">3. Model size</legend>
              <div className="grid grid-cols-2 gap-2.5" role="radiogroup" aria-label="Model size">
                {(
                  [
                    {
                      id: 'small' as const,
                      title: 'Small',
                      sub: '32-dim · 1 layer · 24 ctx',
                    },
                    {
                      id: 'medium' as const,
                      title: 'Medium',
                      sub: '64-dim · 2 layers · 32 ctx',
                    },
                  ] as const
                ).map((item) => {
                  const selected = modelSize === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      disabled={isBusy}
                      onClick={() => onModelSizeChange(item.id)}
                      className={`min-h-[44px] rounded-lg border px-3.5 py-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827] disabled:opacity-50 disabled:cursor-not-allowed ${
                        selected
                          ? 'border-teal-400 bg-teal-400/10 text-slate-50'
                          : 'border-slate-800 bg-[#0D131F] text-slate-300 hover:border-slate-700'
                      }`}
                    >
                      <div className="text-sm font-medium">{item.title}</div>
                      <div className="mt-0.5 font-mono text-xs text-slate-400">{item.sub}</div>
                    </button>
                  );
                })}
              </div>
            </fieldset>

            {/* Real Spec Readout (clean unboxed metadata) */}
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs font-mono tabular-nums text-slate-400">
              <span>{spec.summary}</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>~{estimatedParams.toLocaleString()} params</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>{spec.epochs * spec.stepsPerEpoch} capped steps</span>
            </div>
          </div>

          <hr className="border-slate-800/80" />

          {/* Primary Training Actions */}
          <div className="flex flex-wrap items-center gap-3">
            {!isBusy ? (
              <button
                type="button"
                onClick={onStartTraining}
                disabled={datasetId === 'custom' && !validation.valid}
                className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-lg bg-teal-400 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-teal-300 active:scale-[0.99] transition-all whitespace-nowrap disabled:opacity-45 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-300 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
              >
                <Play className="h-4 w-4 fill-current" aria-hidden="true" />
                <span>{status === 'failed' ? 'Retry Training' : activeModel ? 'Retrain Model' : 'Train Model'}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={onCancelTraining}
                className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-lg border border-amber-400/60 bg-amber-400/15 px-5 py-2.5 text-sm font-semibold text-amber-200 hover:bg-amber-400/25 transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
              >
                <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                <span>Cancel Training</span>
              </button>
            )}

            <button
              type="button"
              onClick={onReset}
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-transparent px-4 py-2.5 text-sm font-medium text-slate-300 hover:border-slate-500 hover:text-slate-100 transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {/* Right Column: Live Status, Counters, and Real Loss Chart */}
        <div className="lg:col-span-7 rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6 flex flex-col gap-5">
          {/* Status Row */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2" role="status" aria-live="polite">
              {statusMeta.icon}
              <span className={`text-sm font-semibold ${statusMeta.textClass}`}>
                {statusMeta.label}
              </span>
            </div>

            <div className="font-mono tabular-nums text-xs text-slate-400 flex items-center gap-2">
              <span>
                Epoch {currentEpoch}/{totalEpochs}
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>
                Step {currentStep}/{totalSteps}
              </span>
            </div>
          </div>

          {/* Progress Bar */}
          <div className="space-y-1.5">
            <div
              role="progressbar"
              aria-label="Training progress"
              aria-valuenow={progressPercent}
              aria-valuemin={0}
              aria-valuemax={100}
              className="h-2 w-full overflow-hidden rounded-full bg-slate-800"
            >
              <div
                className="h-full bg-teal-400 transition-[width] duration-150 ease-out"
                style={{ width: `${progressPercent}%` }}
              />
            </div>
            <p className="text-sm text-slate-300 min-h-[1.25rem]">{playfulMessage}</p>
          </div>

          {/* Error Banner with Retry */}
          {status === 'failed' && errorMessage && (
            <div
              role="alert"
              className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-sm text-rose-200"
            >
              <div className="flex items-start gap-2.5">
                <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{errorMessage}</span>
              </div>
              <button
                type="button"
                onClick={onStartTraining}
                className="inline-flex min-h-[36px] items-center justify-center rounded-md border border-rose-400/50 bg-rose-400/10 px-3 py-1.5 text-xs font-semibold text-rose-100 hover:bg-rose-400/20 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-400"
              >
                Retry
              </button>
            </div>
          )}

          {/* Retained Previous Model Notice (when retraining cancelled/failed) */}
          {retainedPreviousModelNotice && activeModel && (
            <div
              role="status"
              className="flex items-start gap-2.5 rounded-lg border border-amber-500/35 bg-amber-950/20 px-4 py-3 text-xs sm:text-sm text-amber-200"
            >
              <Info className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{retainedPreviousModelNotice}</span>
            </div>
          )}

          {/* Key Numeric Metrics Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-y border-slate-800/80 py-4">
            <div>
              <div className="text-xs text-slate-400">Latest loss</div>
              <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-slate-100">
                {latestPoint ? latestPoint.rawLoss.toFixed(3) : '—'}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-400">
                {status === 'completed' ? 'Final avg loss' : 'Moving avg'}
              </div>
              <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-teal-300">
                {latestPoint ? latestPoint.smoothedLoss.toFixed(3) : '—'}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-400">Vocabulary</div>
              <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-slate-100">
                {activeModel && status === 'completed'
                  ? `${activeModel.vocab.size} chars`
                  : `${validation.uniqueCharCount} chars`}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-400">Weights</div>
              <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-slate-100">
                {activeModel && status === 'completed'
                  ? activeModel.parameterCount.toLocaleString()
                  : `~${estimatedParams.toLocaleString()}`}
              </div>
            </div>
          </div>

          {/* Live Loss Chart */}
          <LossChart
            points={lossHistory}
            totalSteps={totalSteps}
            isTraining={status === 'training'}
          />

          {/* Completed quick jump to Chat */}
          {status === 'completed' && activeModel && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs sm:text-sm text-slate-300">
              <div className="font-mono text-xs text-slate-400">
                Trained {activeModel.datasetLabel} ·{' '}
                {activeModel.model.architecture === 'transformer' ? 'Transformer' : 'RNN (GRU)'} (
                {activeModel.model.size}) · Backend: {activeModel.backendName.toUpperCase()}
              </div>
              <a
                href="#chat-playground"
                className="font-medium text-teal-400 hover:text-teal-300 hover:underline underline-offset-4 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 rounded-sm"
              >
                Jump to Chat Playground →
              </a>
            </div>
          )}
        </div>
      </div>
    </section>
  );
};
