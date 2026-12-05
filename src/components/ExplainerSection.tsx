import React, { useState } from 'react';
import { splitCodePoints } from '../ml/tokenizer';

const TOKEN_EXAMPLES = [
  { label: 'English', word: 'hello' },
  { label: 'Bangla Unicode', word: 'নমস্কার' },
];

export const ExplainerSection: React.FC = () => {
  const [selectedExample, setSelectedExample] = useState(0);
  const activeWord = TOKEN_EXAMPLES[selectedExample].word;
  const tokens = splitCodePoints(activeWord);

  return (
    <section
      id="explainer"
      aria-labelledby="explainer-heading"
      className="scroll-mt-20 border-t border-slate-800/80 py-10 sm:py-12"
    >
      <div className="mb-8 flex flex-col gap-2">
        <p className="text-xs font-medium text-teal-400">Section 3 of 4</p>
        <h2
          id="explainer-heading"
          className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50"
        >
          What Just Happened?
        </h2>
        <p className="max-w-2xl text-sm sm:text-base text-slate-400">
          Three plain-language ideas behind the tiny language model you just trained in your browser
          — no heavy equations required.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Card A: Characters Are Tokens */}
        <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6 flex flex-col justify-between gap-5">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-lg font-semibold text-slate-100">
                A. Characters Are Tokens
              </h3>
              <div className="flex items-center gap-1 rounded-md border border-slate-800 bg-[#0D131F] p-0.5">
                {TOKEN_EXAMPLES.map((ex, idx) => (
                  <button
                    key={ex.label}
                    type="button"
                    onClick={() => setSelectedExample(idx)}
                    className={`rounded px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400 ${
                      selectedExample === idx
                        ? 'bg-teal-400/15 text-teal-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
            </div>

            <p className="text-sm text-slate-300 leading-relaxed">
              Big AI models chop text into word pieces. MiniMind works one Unicode character at a
              time, giving each unique symbol its own ID number — including spaces, punctuation, and
              Bengali letters.
            </p>
          </div>

          {/* Inline Visual: hello -> h · e · l · l · o */}
          <div className="rounded-lg border border-slate-800 bg-[#0B0F17] p-4 space-y-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Input text</span>
              <span className="font-mono text-slate-200">{activeWord}</span>
            </div>

            <div className="flex justify-center" aria-hidden="true">
              <svg width="24" height="18" viewBox="0 0 24 18" fill="none">
                <path
                  d="M12 1V15M12 15L7 10M12 15L17 10"
                  stroke="#2DD4BF"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>

            <div
              className="flex flex-wrap items-center justify-center gap-1.5 font-mono text-sm"
              aria-label={`${activeWord} split into ${tokens.length} character tokens`}
            >
              {tokens.map((ch, idx) => (
                <React.Fragment key={`${ch}-${idx}`}>
                  <span className="inline-flex min-w-[2rem] flex-col items-center rounded-md border border-teal-400/35 bg-teal-400/10 px-2 py-1.5 text-teal-200">
                    <span className="font-semibold">{ch}</span>
                    <span className="text-[10px] text-slate-400 tabular-nums">#{idx + 1}</span>
                  </span>
                  {idx < tokens.length - 1 && (
                    <span className="text-slate-500 font-bold" aria-hidden="true">
                      ·
                    </span>
                  )}
                </React.Fragment>
              ))}
            </div>
          </div>
        </article>

        {/* Card B: Training Loss */}
        <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6 flex flex-col justify-between gap-5">
          <div className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-100">B. Training Loss</h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              At each step, the model reads a short window of text and guesses the very next
              character. <strong className="font-semibold text-slate-100">Loss</strong> scores how
              surprised it was by the real answer. Lower loss means sharper guesses on the training
              text — not a guarantee of smart conversation.
            </p>
          </div>

          {/* Inline SVG Diagram: Input characters -> Model -> Prediction -> Loss */}
          <div className="rounded-lg border border-slate-800 bg-[#0B0F17] p-4">
            <svg
              viewBox="0 0 340 128"
              className="w-full h-auto"
              role="img"
              aria-label="Diagram: Input characters flow into Model, which produces a Prediction, compared against the true character to compute Loss."
            >
              {/* Node 1: Input chars */}
              <rect
                x="4"
                y="18"
                width="74"
                height="48"
                rx="8"
                fill="#111827"
                stroke="#334155"
                strokeWidth="1.25"
              />
              <text x="41" y="38" textAnchor="middle" fill="#94A3B8" fontSize="9.5">
                Input chars
              </text>
              <text
                x="41"
                y="54"
                textAnchor="middle"
                fill="#F1F5F9"
                fontSize="11"
                fontFamily="JetBrains Mono, monospace"
              >
                &quot;hell&quot;
              </text>

              {/* Arrow 1 */}
              <path
                d="M80 42H94M91 38L95 42L91 46"
                stroke="#64748B"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                fill="none"
              />

              {/* Node 2: Model */}
              <rect
                x="98"
                y="18"
                width="68"
                height="48"
                rx="8"
                fill="#111827"
                stroke="#2DD4BF"
                strokeWidth="1.4"
              />
              <text x="132" y="39" textAnchor="middle" fill="#2DD4BF" fontSize="10.5" fontWeight="600">
                Model
              </text>
              <text x="132" y="54" textAnchor="middle" fill="#94A3B8" fontSize="9">
                Tiny weights
              </text>

              {/* Arrow 2 */}
              <path
                d="M168 42H182M179 38L183 42L179 46"
                stroke="#64748B"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                fill="none"
              />

              {/* Node 3: Prediction */}
              <rect
                x="186"
                y="18"
                width="74"
                height="48"
                rx="8"
                fill="#111827"
                stroke="#334155"
                strokeWidth="1.25"
              />
              <text x="223" y="38" textAnchor="middle" fill="#94A3B8" fontSize="9.5">
                Prediction
              </text>
              <text
                x="223"
                y="54"
                textAnchor="middle"
                fill="#5EEAD4"
                fontSize="10.5"
                fontFamily="JetBrains Mono, monospace"
              >
                o:72% a:9%
              </text>

              {/* Arrow 3 */}
              <path
                d="M262 42H276M273 38L277 42L273 46"
                stroke="#64748B"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                fill="none"
              />

              {/* Node 4: Loss */}
              <rect
                x="280"
                y="18"
                width="56"
                height="48"
                rx="8"
                fill="#111827"
                stroke="#2DD4BF"
                strokeOpacity="0.6"
                strokeWidth="1.25"
              />
              <text x="308" y="39" textAnchor="middle" fill="#F1F5F9" fontSize="10.5" fontWeight="600">
                Loss
              </text>
              <text
                x="308"
                y="54"
                textAnchor="middle"
                fill="#2DD4BF"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                ↓ error
              </text>

              {/* Feedback loop back to Model */}
              <path
                d="M308 68V102H132V71M128 75L132 70L136 75"
                stroke="#2DD4BF"
                strokeOpacity="0.65"
                strokeDasharray="3 3"
                strokeWidth="1.35"
                strokeLinecap="round"
                strokeLinejoin="round"
                fill="none"
              />
              <text x="220" y="96" textAnchor="middle" fill="#94A3B8" fontSize="9.5">
                Nudge weights to shrink next-step mistake
              </text>
            </svg>
          </div>
        </article>

        {/* Card C: Overfitting */}
        <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6 flex flex-col justify-between gap-5">
          <div className="space-y-3">
            <h3 className="text-lg font-semibold text-slate-100">C. Overfitting</h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              When a model trains repeatedly on a short text, it can start{' '}
              <strong className="font-semibold text-slate-100">memorising exact lines</strong>{' '}
              instead of learning flexible patterns. That makes training loss look tiny, but the
              model echoes passages verbatim or stumbles on unfamiliar prompts.
            </p>
          </div>

          {/* Side-by-side comparison visual */}
          <div className="grid grid-cols-2 gap-2.5">
            <div className="rounded-lg border border-slate-800 bg-[#0B0F17] p-3 flex flex-col gap-2">
              <div className="text-xs font-semibold text-amber-300">Memorising</div>
              <svg viewBox="0 0 120 56" className="w-full h-auto" aria-hidden="true">
                <path
                  d="M8 46 L26 16 L46 42 L68 12 L90 40 L112 18"
                  fill="none"
                  stroke="#FBBF24"
                  strokeWidth="1.75"
                  strokeLinejoin="round"
                />
                {[
                  [8, 46],
                  [26, 16],
                  [46, 42],
                  [68, 12],
                  [90, 40],
                  [112, 18],
                ].map(([cx, cy], idx) => (
                  <circle key={idx} cx={cx} cy={cy} r="2.5" fill="#FDE68A" />
                ))}
              </svg>
              <p className="text-[11px] text-slate-400 leading-snug">
                Copies training lines verbatim; confused by new seeds.
              </p>
            </div>

            <div className="rounded-lg border border-teal-400/30 bg-[#0B0F17] p-3 flex flex-col gap-2">
              <div className="text-xs font-semibold text-teal-300">Learning patterns</div>
              <svg viewBox="0 0 120 56" className="w-full h-auto" aria-hidden="true">
                <path
                  d="M8 42 Q 40 24, 64 26 T 112 20"
                  fill="none"
                  stroke="#2DD4BF"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                {[
                  [8, 46],
                  [26, 22],
                  [46, 36],
                  [68, 18],
                  [90, 30],
                  [112, 18],
                ].map(([cx, cy], idx) => (
                  <circle key={idx} cx={cx} cy={cy} r="2.5" fill="#94A3B8" />
                ))}
              </svg>
              <p className="text-[11px] text-slate-400 leading-snug">
                Picks up spaces, spelling, and cadence that recombine.
              </p>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
};
