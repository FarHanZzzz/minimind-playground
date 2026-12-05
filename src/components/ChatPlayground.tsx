import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  Info,
  Loader2,
  MessageSquare,
  Send,
  Square,
  Trash2,
} from 'lucide-react';
import { generateTextStream } from '../ml/generator';
import { formatCharForDisplay, inspectTextAgainstVocab } from '../ml/tokenizer';
import type { ChatMessage, TrainedModelBundle } from '../ml/types';

interface ChatPlaygroundProps {
  activeModel: TrainedModelBundle | null;
  retainedPreviousModelNotice: string | null;
  temperature: number;
  onTemperatureChange: (val: number) => void;
  maxLength: number;
  onMaxLengthChange: (val: number) => void;
  seedText: string;
  onSeedTextChange: (val: string) => void;
}

export const ChatPlayground: React.FC<ChatPlaygroundProps> = ({
  activeModel,
  retainedPreviousModelNotice,
  temperature,
  onTemperatureChange,
  maxLength,
  onMaxLengthChange,
  seedText,
  onSeedTextChange,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputText, setInputText] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [pendingOovMessage, setPendingOovMessage] = useState<{
    original: string;
    cleaned: string;
    unknownChars: string[];
  } | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const lastModelIdRef = useRef<string | null>(null);

  // Stop any running generation if the active model is replaced or reset
  useEffect(() => {
    const currentId = activeModel?.id ?? null;
    if (lastModelIdRef.current !== currentId) {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      setIsGenerating(false);
      setPendingOovMessage(null);
      setGenerationError(null);
      if (currentId === null) {
        setMessages([]);
      }
      lastModelIdRef.current = currentId;
    }
  }, [activeModel]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (messages.length > 0) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [messages.length, isGenerating]);

  const seedCheck = useMemo(() => {
    if (!activeModel || seedText.length === 0) return null;
    return inspectTextAgainstVocab(seedText, activeModel.vocab);
  }, [activeModel, seedText]);

  const temperatureLabel = useMemo(() => {
    if (temperature <= 0.5) return 'Predictable';
    if (temperature <= 1.0) return 'Balanced';
    return 'Adventurous';
  }, [temperature]);

  const handleStopGeneration = () => {
    abortControllerRef.current?.abort();
  };

  const handleClearConversation = () => {
    abortControllerRef.current?.abort();
    setMessages([]);
    setPendingOovMessage(null);
    setGenerationError(null);
  };

  const runGeneration = async (promptForDisplay: string, promptForConditioning: string) => {
    if (!activeModel || isGenerating) return;

    setGenerationError(null);
    setPendingOovMessage(null);

    const effectiveSeed = seedCheck?.hasUnknown ? seedCheck.cleanedText : seedText;
    const conditioningParts: string[] = [];
    if (effectiveSeed.length > 0) conditioningParts.push(effectiveSeed);
    if (promptForConditioning.length > 0) conditioningParts.push(promptForConditioning);

    // Join seed and prompt naturally without inserting characters outside the model's vocab
    let conditioningText = '';
    if (conditioningParts.length === 2) {
      const endsWithWhitespace = /\s$/.test(effectiveSeed);
      const sep = endsWithWhitespace
        ? ''
        : activeModel.vocab.charToId.has(' ')
          ? ' '
          : activeModel.vocab.charToId.has('\n')
            ? '\n'
            : '';
      conditioningText = `${effectiveSeed}${sep}${promptForConditioning}`;
    } else {
      conditioningText = conditioningParts[0] ?? activeModel.suggestedSeed;
    }

    const userMsgId = `u-${Date.now()}`;
    const modelMsgId = `m-${Date.now() + 1}`;

    const userMsg: ChatMessage = {
      id: userMsgId,
      role: 'user',
      text: promptForDisplay,
      seedUsed: effectiveSeed || undefined,
    };

    const initialModelMsg: ChatMessage = {
      id: modelMsgId,
      role: 'model',
      text: '',
      seedUsed: effectiveSeed || undefined,
      temperature,
      generatedChars: 0,
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, initialModelMsg]);
    setInputText('');
    setIsGenerating(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const result = await generateTextStream({
        bundle: activeModel,
        conditioningText,
        temperature,
        maxLength,
        signal: controller.signal,
        onChar: (_ch, fullGenerated, count) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === modelMsgId
                ? { ...m, text: fullGenerated, generatedChars: count, isStreaming: true }
                : m
            )
          );
        },
      });

      setMessages((prev) =>
        prev.map((m) =>
          m.id === modelMsgId
            ? {
                ...m,
                text: result.generatedText,
                generatedChars: result.generatedCount,
                stoppedEarly: result.stoppedEarly,
                isStreaming: false,
              }
            : m
        )
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Something went wrong while generating characters.';
      setGenerationError(message);
      setMessages((prev) =>
        prev.map((m) => (m.id === modelMsgId ? { ...m, isStreaming: false } : m))
      );
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsGenerating(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeModel || isGenerating) return;

    const trimmed = inputText.trim();
    if (!trimmed) return;

    // Check if the user's message has characters outside the trained model's vocabulary
    const promptCheck = inspectTextAgainstVocab(trimmed, activeModel.vocab);
    if (promptCheck.hasUnknown) {
      setPendingOovMessage({
        original: trimmed,
        cleaned: promptCheck.cleanedText,
        unknownChars: promptCheck.unknownChars,
      });
      return;
    }

    // If the seed itself has unknown characters, warn before silently stripping unless user resolves
    if (seedCheck?.hasUnknown) {
      setGenerationError(
        'Your seed text contains characters outside this model’s vocabulary. Use one of the recovery buttons next to Seed text first.'
      );
      return;
    }

    void runGeneration(trimmed, trimmed);
  };

  return (
    <section
      id="chat-playground"
      aria-labelledby="chat-playground-heading"
      className="scroll-mt-20 border-t border-slate-800/80 py-10 sm:py-12"
    >
      <div className="mb-6 flex flex-col gap-2">
        <p className="text-xs font-medium text-teal-400">Section 2 of 4</p>
        <h2
          id="chat-playground-heading"
          className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50"
        >
          Chat Playground
        </h2>
        <p className="max-w-3xl text-sm sm:text-base text-slate-400">
          Condition your trained model with a seed and prompt, then watch it sample one character at
          a time from its real next-character probability distribution.
        </p>
      </div>

      {/* Visible playful disclaimer (exact copy required) */}
      <div className="mb-6 flex items-start gap-2.5 rounded-xl border border-slate-800 bg-[#111827] px-4 py-3 text-sm text-slate-300">
        <Info className="h-4 w-4 text-teal-400 shrink-0 mt-0.5" aria-hidden="true" />
        <p>
          This is a tiny language model. It may repeat itself, produce nonsense, or forget what it
          was saying. That&apos;s the fun of the experiment!
        </p>
      </div>

      {!activeModel ? (
        /* Empty state before training */
        <div className="rounded-xl border border-slate-800 bg-[#111827] px-6 py-12 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-slate-800 bg-[#0D131F] text-teal-400">
            <MessageSquare className="h-5 w-5" aria-hidden="true" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-slate-100">
            No trained model loaded yet
          </h3>
          <p className="mx-auto mt-2 max-w-md text-sm text-slate-400">
            Train a character-level Transformer or RNN in the Training Lab above to unlock live
            character-by-character chat.
          </p>
          <a
            href="#training-lab"
            className="mt-6 inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-teal-400 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-teal-300 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-300 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
          >
            <ArrowUp className="h-4 w-4" aria-hidden="true" />
            <span>Go to Training Lab</span>
          </a>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
          {/* Left Column: Generation Settings */}
          <div className="lg:col-span-4 rounded-xl border border-slate-800 bg-[#111827] p-5 flex flex-col gap-5">
            <div>
              <div className="text-xs font-medium text-slate-400">Loaded model</div>
              <div className="mt-1 text-sm font-semibold text-slate-100">
                {activeModel.datasetLabel}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-xs text-slate-400 tabular-nums">
                <span>
                  {activeModel.model.architecture === 'transformer' ? 'Transformer' : 'RNN (GRU)'}
                </span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="capitalize">{activeModel.model.size}</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span>Loss {activeModel.finalLoss.toFixed(3)}</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span>{activeModel.vocab.size} tokens</span>
              </div>
              {retainedPreviousModelNotice && (
                <p className="mt-2 text-xs text-amber-300">
                  Using previously completed model (latest retraining did not complete).
                </p>
              )}
            </div>

            <hr className="border-slate-800/80" />

            {/* Temperature Slider */}
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="chat-temperature" className="text-sm font-medium text-slate-200">
                  Temperature
                </label>
                <span className="font-mono tabular-nums text-xs text-teal-300">
                  {temperature.toFixed(2)} · {temperatureLabel}
                </span>
              </div>
              <input
                id="chat-temperature"
                type="range"
                min={0.2}
                max={1.5}
                step={0.05}
                value={temperature}
                disabled={isGenerating}
                onChange={(e) => onTemperatureChange(parseFloat(e.target.value))}
                className="lab-slider w-full"
              />
              <div className="flex justify-between font-mono text-[11px] text-slate-500 tabular-nums">
                <span>0.20 (safe)</span>
                <span>0.80</span>
                <span>1.50 (wild)</span>
              </div>
            </div>

            {/* Max Length Slider */}
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="chat-max-length" className="text-sm font-medium text-slate-200">
                  Max length
                </label>
                <span className="font-mono tabular-nums text-xs text-teal-300">
                  {maxLength} chars
                </span>
              </div>
              <input
                id="chat-max-length"
                type="range"
                min={20}
                max={300}
                step={10}
                value={maxLength}
                disabled={isGenerating}
                onChange={(e) => onMaxLengthChange(parseInt(e.target.value, 10))}
                className="lab-slider w-full"
              />
              <div className="flex justify-between font-mono text-[11px] text-slate-500 tabular-nums">
                <span>20</span>
                <span>120</span>
                <span>300 chars</span>
              </div>
            </div>

            {/* Seed Text Field */}
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="chat-seed-input" className="text-sm font-medium text-slate-200">
                  Seed text
                </label>
                <button
                  type="button"
                  disabled={isGenerating}
                  onClick={() => {
                    onSeedTextChange(activeModel.suggestedSeed);
                    setGenerationError(null);
                  }}
                  className="text-xs font-medium text-teal-400 hover:text-teal-300 hover:underline underline-offset-2 disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 rounded-sm"
                >
                  Use default seed
                </button>
              </div>
              <input
                id="chat-seed-input"
                type="text"
                value={seedText}
                disabled={isGenerating}
                onChange={(e) => {
                  onSeedTextChange(e.target.value);
                  setGenerationError(null);
                }}
                placeholder="Optional prefix to steer generation..."
                aria-invalid={Boolean(seedCheck?.hasUnknown)}
                aria-describedby="seed-help-text"
                className={`min-h-[42px] w-full rounded-lg border bg-[#0B0F17] px-3 py-2 font-mono text-xs sm:text-sm text-slate-100 placeholder:text-slate-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 disabled:opacity-50 ${
                  seedCheck?.hasUnknown ? 'border-amber-400/80' : 'border-slate-700'
                }`}
              />
              <p id="seed-help-text" className="text-xs text-slate-400">
                Shared with Sample Outputs below to condition how generation starts.
              </p>

              {/* Out-of-vocabulary seed warning & recovery buttons */}
              {seedCheck?.hasUnknown && (
                <div
                  role="alert"
                  className="mt-1 space-y-2.5 rounded-lg border border-amber-500/45 bg-amber-950/30 p-3 text-xs text-amber-100"
                >
                  <div className="flex items-start gap-2">
                    <AlertTriangle
                      className="h-4 w-4 text-amber-400 shrink-0 mt-0.5"
                      aria-hidden="true"
                    />
                    <div className="space-y-1">
                      <p className="font-medium text-amber-200">
                        Unknown characters in seed text
                      </p>
                      <p className="text-amber-100/90 leading-relaxed">
                        This model only learned {activeModel.vocab.size} characters from{' '}
                        <span className="font-medium">{activeModel.datasetLabel}</span> and has
                        never seen:{' '}
                        <span className="font-mono text-amber-200">
                          {seedCheck.unknownChars.slice(0, 10).map(formatCharForDisplay).join(', ')}
                          {seedCheck.unknownChars.length > 10 ? '…' : ''}
                        </span>
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        onSeedTextChange(seedCheck.cleanedText);
                        setGenerationError(null);
                      }}
                      className="min-h-[34px] rounded-md border border-amber-400/50 bg-amber-400/15 px-2.5 py-1 text-xs font-medium text-amber-100 hover:bg-amber-400/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                    >
                      Strip unknown chars
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onSeedTextChange(activeModel.suggestedSeed);
                        setGenerationError(null);
                      }}
                      className="min-h-[34px] rounded-md border border-slate-600 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
                    >
                      Use valid dataset seed
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Chat Transcript & Composer */}
          <div className="lg:col-span-8 rounded-xl border border-slate-800 bg-[#111827] flex flex-col overflow-hidden">
            {/* Transcript Header */}
            <div className="flex items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
              <div className="text-sm font-semibold text-slate-200">Conversation</div>
              <div className="flex items-center gap-2">
                {isGenerating && (
                  <button
                    type="button"
                    onClick={handleStopGeneration}
                    className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-amber-400/60 bg-amber-400/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-400/25 transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                  >
                    <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                    <span>Stop Generation</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleClearConversation}
                  disabled={messages.length === 0 && !isGenerating}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-slate-100 transition-colors whitespace-nowrap disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Clear conversation</span>
                </button>
              </div>
            </div>

            {/* Chat History */}
            <div
              className="flex-1 min-h-[300px] max-h-[460px] overflow-y-auto px-5 py-4 space-y-4 bg-[#0D131F]/60"
              aria-live="polite"
            >
              {messages.length === 0 ? (
                <div className="flex h-full min-h-[240px] flex-col items-center justify-center text-center px-4">
                  <p className="text-sm text-slate-300">
                    Type a short phrase below to see how your model continues it.
                  </p>
                  <p className="mt-1.5 text-xs text-slate-400 max-w-md">
                    Tip: Try words or greetings from{' '}
                    <span className="font-medium text-slate-200">{activeModel.datasetLabel}</span>,
                    such as{' '}
                    <button
                      type="button"
                      onClick={() => setInputText(activeModel.suggestedSeed.trim())}
                      className="font-mono text-teal-300 hover:underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 rounded-sm"
                    >
                      {activeModel.suggestedSeed.trim() || 'Hello'}
                    </button>
                    .
                  </p>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
                  >
                    <div className="mb-1 flex items-center gap-2 text-[11px] text-slate-400">
                      <span>{msg.role === 'user' ? 'You' : 'MiniMind'}</span>
                      {msg.role === 'model' && (
                        <>
                          <span aria-hidden="true" className="text-slate-600">·</span>
                          <span className="font-mono tabular-nums">
                            T={msg.temperature?.toFixed(2)}
                          </span>
                          <span aria-hidden="true" className="text-slate-600">·</span>
                          <span className="font-mono tabular-nums">
                            {msg.generatedChars ?? 0} chars
                          </span>
                          {msg.stoppedEarly && (
                            <>
                              <span aria-hidden="true" className="text-slate-600">·</span>
                              <span className="text-amber-300">Stopped</span>
                            </>
                          )}
                        </>
                      )}
                    </div>

                    {msg.role === 'user' ? (
                      <div className="max-w-[85%] rounded-xl border border-slate-700 bg-slate-800/80 px-4 py-2.5 text-sm text-slate-100 whitespace-pre-wrap break-words">
                        {msg.text}
                      </div>
                    ) : (
                      <div className="max-w-[92%] rounded-xl border border-slate-800 bg-[#0B0F17] px-4 py-3 font-mono text-xs sm:text-sm text-teal-100 whitespace-pre-wrap break-words leading-relaxed">
                        {msg.text}
                        {msg.isStreaming && (
                          <span
                            className="ml-0.5 inline-block h-4 w-2 align-middle bg-teal-400 animate-pulse"
                            aria-label="Generating next character"
                          />
                        )}
                        {!msg.isStreaming && msg.text.length === 0 && (
                          <span className="text-slate-500 italic">(Stopped before first character)</span>
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Inline Prompt OOV Recovery Banner */}
            {pendingOovMessage && (
              <div
                role="alert"
                className="border-t border-amber-500/40 bg-amber-950/30 px-5 py-3 text-xs text-amber-100 flex flex-col gap-2"
              >
                <div className="flex items-start gap-2">
                  <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" aria-hidden="true" />
                  <p className="leading-relaxed">
                    Your message includes characters not seen during training:{' '}
                    <span className="font-mono text-amber-200">
                      {pendingOovMessage.unknownChars.slice(0, 10).map(formatCharForDisplay).join(', ')}
                    </span>
                    . Remove them to continue, or switch to characters from {activeModel.datasetLabel}.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      const clean = pendingOovMessage.cleaned;
                      if (clean.trim().length > 0) {
                        void runGeneration(clean, clean);
                      } else {
                        void runGeneration(
                          pendingOovMessage.original,
                          activeModel.suggestedSeed
                        );
                      }
                    }}
                    className="min-h-[34px] rounded-md border border-amber-400/50 bg-amber-400/15 px-3 py-1 text-xs font-medium text-amber-100 hover:bg-amber-400/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                  >
                    {pendingOovMessage.cleaned.trim().length > 0
                      ? 'Strip unknown characters & send'
                      : 'Generate using default seed instead'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setPendingOovMessage(null)}
                    className="min-h-[34px] rounded-md border border-slate-600 px-3 py-1 text-xs font-medium text-slate-300 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400"
                  >
                    Edit message
                  </button>
                </div>
              </div>
            )}

            {/* Inline Generation Error */}
            {generationError && (
              <div
                role="alert"
                className="border-t border-rose-500/40 bg-rose-950/30 px-5 py-2.5 text-xs text-rose-200"
              >
                {generationError}
              </div>
            )}

            {/* Chat Input Bar */}
            <form
              onSubmit={handleSubmit}
              className="flex items-center gap-2.5 border-t border-slate-800 bg-[#111827] p-3.5 sm:px-5"
            >
              <label htmlFor="chat-prompt-input" className="sr-only">
                Type a prompt for MiniMind
              </label>
              <input
                id="chat-prompt-input"
                type="text"
                value={inputText}
                disabled={isGenerating}
                onChange={(e) => {
                  setInputText(e.target.value);
                  if (pendingOovMessage) setPendingOovMessage(null);
                  if (generationError) setGenerationError(null);
                }}
                placeholder="Type a prompt and press Enter..."
                className="min-h-[44px] flex-1 rounded-lg border border-slate-700 bg-[#0B0F17] px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={isGenerating || inputText.trim().length === 0}
                className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg bg-teal-400 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-teal-300 transition-colors whitespace-nowrap disabled:opacity-45 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-300 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111827]"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Streaming</span>
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" aria-hidden="true" />
                    <span>Send</span>
                  </>
                )}
              </button>
            </form>
          </div>
        </div>
      )}
    </section>
  );
};
