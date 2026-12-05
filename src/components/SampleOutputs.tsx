import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ArrowUp, Loader2, RefreshCw, Sparkles, Square } from 'lucide-react';
import { generateTextStream } from '../ml/generator';
import { formatCharForDisplay, inspectTextAgainstVocab } from '../ml/tokenizer';
import type { SampleSlotState, TrainedModelBundle } from '../ml/types';

interface SampleOutputsProps {
  activeModel: TrainedModelBundle | null;
  seedText: string;
  onSeedTextChange: (val: string) => void;
  maxLength: number;
}

const INITIAL_SLOTS: SampleSlotState[] = [
  {
    id: 'low',
    label: 'Low Temperature',
    temperature: 0.4,
    description: 'Cautious and repetitive — sticks closely to the highest-probability characters.',
    output: '',
    seedUsed: '',
    maxLengthUsed: 120,
    isGenerating: false,
    error: null,
    generatedCount: 0,
  },
  {
    id: 'balanced',
    label: 'Balanced',
    temperature: 0.8,
    description: 'Middle ground — mixes familiar patterns with natural variety.',
    output: '',
    seedUsed: '',
    maxLengthUsed: 120,
    isGenerating: false,
    error: null,
    generatedCount: 0,
  },
  {
    id: 'high',
    label: 'High Temperature',
    temperature: 1.2,
    description: 'Adventurous and noisy — gives unlikely characters a real chance to appear.',
    output: '',
    seedUsed: '',
    maxLengthUsed: 120,
    isGenerating: false,
    error: null,
    generatedCount: 0,
  },
];

export const SampleOutputs: React.FC<SampleOutputsProps> = ({
  activeModel,
  seedText,
  onSeedTextChange,
  maxLength,
}) => {
  const [slots, setSlots] = useState<SampleSlotState[]>(INITIAL_SLOTS);
  const activeAbortRef = useRef<AbortController | null>(null);
  const lastModelIdRef = useRef<string | null>(null);

  // Clear previous model's samples whenever the trained model changes or resets
  useEffect(() => {
    const currentId = activeModel?.id ?? null;
    if (lastModelIdRef.current !== currentId) {
      activeAbortRef.current?.abort();
      activeAbortRef.current = null;
      setSlots(INITIAL_SLOTS);
      lastModelIdRef.current = currentId;
    }
  }, [activeModel]);

  useEffect(() => {
    return () => {
      activeAbortRef.current?.abort();
    };
  }, []);

  const seedCheck = useMemo(() => {
    if (!activeModel || seedText.length === 0) return null;
    return inspectTextAgainstVocab(seedText, activeModel.vocab);
  }, [activeModel, seedText]);

  const anyGenerating = slots.some((s) => s.isGenerating);

  const handleStopActive = () => {
    activeAbortRef.current?.abort();
  };

  const generateForSlot = async (slotId: SampleSlotState['id']) => {
    if (!activeModel) return;

    // Cancel any existing sample generation loop to avoid duplicate concurrent loops
    activeAbortRef.current?.abort();
    const controller = new AbortController();
    activeAbortRef.current = controller;

    const targetSlot = slots.find((s) => s.id === slotId);
    if (!targetSlot) return;

    const effectiveSeed =
      seedText.length > 0
        ? seedCheck?.hasUnknown
          ? seedCheck.cleanedText || activeModel.suggestedSeed
          : seedText
        : activeModel.suggestedSeed;

    setSlots((prev) =>
      prev.map((slot) =>
        slot.id === slotId
          ? {
              ...slot,
              output: '',
              seedUsed: effectiveSeed,
              maxLengthUsed: maxLength,
              isGenerating: true,
              error: null,
              generatedCount: 0,
            }
          : { ...slot, isGenerating: false }
      )
    );

    try {
      const result = await generateTextStream({
        bundle: activeModel,
        conditioningText: effectiveSeed,
        temperature: targetSlot.temperature,
        maxLength,
        signal: controller.signal,
        onChar: (_ch, fullGenerated, count) => {
          setSlots((prev) =>
            prev.map((slot) =>
              slot.id === slotId
                ? { ...slot, output: fullGenerated, generatedCount: count, isGenerating: true }
                : slot
            )
          );
        },
      });

      setSlots((prev) =>
        prev.map((slot) =>
          slot.id === slotId
            ? {
                ...slot,
                output: result.generatedText,
                generatedCount: result.generatedCount,
                isGenerating: false,
              }
            : slot
        )
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to sample characters from the model.';
      setSlots((prev) =>
        prev.map((slot) =>
          slot.id === slotId ? { ...slot, isGenerating: false, error: message } : slot
        )
      );
    } finally {
      if (activeAbortRef.current === controller) {
        activeAbortRef.current = null;
      }
    }
  };

  return (
    <section
      id="sample-outputs"
      aria-labelledby="sample-outputs-heading"
      className="scroll-mt-20 border-t border-slate-800/80 py-10 sm:py-12"
    >
      <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium text-teal-400">Section 4 of 4</p>
          <h2
            id="sample-outputs-heading"
            className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-slate-50"
          >
            Sample Outputs
          </h2>
          <p className="mt-1.5 max-w-2xl text-sm sm:text-base text-slate-400">
            Compare how temperature changes randomness using the exact same model, seed, and max
            length from Chat Playground. Every click generates fresh characters live.
          </p>
        </div>

        {activeModel && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-slate-400 tabular-nums">
            <span>
              Seed:{' '}
              <span className="text-slate-200">
                {seedText ? JSON.stringify(seedText) : JSON.stringify(activeModel.suggestedSeed)}
              </span>
            </span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Max length: {maxLength} chars</span>
          </div>
        )}
      </div>

      {/* Out-of-vocabulary seed recovery notice if applicable */}
      {activeModel && seedCheck?.hasUnknown && (
        <div
          role="alert"
          className="mb-6 flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/25 px-4 py-3 text-xs sm:text-sm text-amber-100"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Your shared seed contains out-of-vocabulary characters (
              <span className="font-mono text-amber-200">
                {seedCheck.unknownChars.slice(0, 8).map(formatCharForDisplay).join(', ')}
              </span>
              ). Sampling will fall back to valid characters unless you clean or reset the seed.
            </span>
          </div>
          <button
            type="button"
            onClick={() => onSeedTextChange(activeModel.suggestedSeed)}
            className="min-h-[36px] rounded-md border border-amber-400/50 bg-amber-400/15 px-3 py-1.5 text-xs font-semibold text-amber-100 hover:bg-amber-400/25 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
          >
            Reset to dataset seed
          </button>
        </div>
      )}

      {!activeModel && (
        <div className="mb-6 flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827] px-5 py-4 text-sm text-slate-300">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-teal-400 shrink-0" aria-hidden="true" />
            <span>
              Train a model in the Training Lab first to generate fresh temperature comparisons here.
            </span>
          </div>
          <a
            href="#training-lab"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-teal-400 hover:text-teal-300 hover:underline underline-offset-4 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 rounded-sm"
          >
            <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Train a model</span>
          </a>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {slots.map((slot) => (
          <div
            key={slot.id}
            className="rounded-xl border border-slate-800 bg-[#111827] p-5 flex flex-col justify-between gap-4"
          >
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-slate-100">{slot.label}</h3>
                  <p className="mt-0.5 font-mono text-xs text-teal-300 tabular-nums">
                    Temperature {slot.temperature.toFixed(1)}
                  </p>
                </div>

                {slot.isGenerating ? (
                  <button
                    type="button"
                    onClick={handleStopActive}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-amber-400/60 bg-amber-400/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-400/25 transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                  >
                    <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!activeModel || anyGenerating}
                    onClick={() => void generateForSlot(slot.id)}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg bg-teal-400 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-teal-300 transition-colors whitespace-nowrap disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-300 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{slot.output ? 'Regenerate' : 'Generate'}</span>
                  </button>
                )}
              </div>

              <p className="text-xs text-slate-400 leading-relaxed">{slot.description}</p>
            </div>

            {/* Live Generated Monospace Output */}
            <div className="flex flex-col gap-2">
              <div className="min-h-[144px] rounded-lg border border-slate-800 bg-[#0B0F17] p-3.5 font-mono text-xs sm:text-sm text-slate-200 whitespace-pre-wrap break-words leading-relaxed">
                {slot.isGenerating && slot.output.length === 0 ? (
                  <span className="inline-flex items-center gap-2 text-teal-300 text-xs">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    <span>Sampling characters at T={slot.temperature.toFixed(1)}...</span>
                  </span>
                ) : slot.output ? (
                  <>
                    {slot.seedUsed && (
                      <span className="text-slate-500" title="Conditioning seed">
                        {slot.seedUsed}
                      </span>
                    )}
                    <span className="text-teal-100">{slot.output}</span>
                    {slot.isGenerating && (
                      <span
                        className="ml-0.5 inline-block h-3.5 w-1.5 align-middle bg-teal-400 animate-pulse"
                        aria-label="Generating"
                      />
                    )}
                  </>
                ) : (
                  <span className="text-slate-500 text-xs">
                    {activeModel
                      ? `Click Generate to sample ${maxLength} fresh characters at temperature ${slot.temperature.toFixed(1)}.`
                      : 'Disabled until a model is trained.'}
                  </span>
                )}
              </div>

              {slot.error && (
                <p role="alert" className="text-xs text-rose-300">
                  {slot.error}
                </p>
              )}

              <div className="flex items-center justify-between font-mono text-[11px] text-slate-500 tabular-nums">
                <span>
                  {slot.isGenerating
                    ? `Generating (${slot.generatedCount}/${slot.maxLengthUsed} chars)`
                    : slot.output
                      ? `${slot.generatedCount} new chars generated`
                      : 'No sample generated yet'}
                </span>
                <span>T = {slot.temperature.toFixed(1)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
};
