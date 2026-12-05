import React, { useMemo, useState } from 'react';
import type { LossPoint } from '../ml/types';

interface LossChartProps {
  points: LossPoint[];
  totalSteps: number;
  isTraining: boolean;
}

const CHART_WIDTH = 640;
const CHART_HEIGHT = 240;
const PAD = { top: 20, right: 20, bottom: 38, left: 52 };
const PLOT_W = CHART_WIDTH - PAD.left - PAD.right;
const PLOT_H = CHART_HEIGHT - PAD.top - PAD.bottom;

export const LossChart: React.FC<LossChartProps> = ({ points, totalSteps, isTraining }) => {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const metrics = useMemo(() => {
    if (points.length === 0) {
      return {
        yMin: 0,
        yMax: 4.5,
        xMax: Math.max(16, totalSteps),
        yTicks: [0, 1.5, 3.0, 4.5],
        xTicks: [0, Math.round(totalSteps / 2), totalSteps],
      };
    }

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (const p of points) {
      if (p.rawLoss < minVal) minVal = p.rawLoss;
      if (p.rawLoss > maxVal) maxVal = p.rawLoss;
      if (p.smoothedLoss < minVal) minVal = p.smoothedLoss;
      if (p.smoothedLoss > maxVal) maxVal = p.smoothedLoss;
    }

    const span = Math.max(0.25, maxVal - minVal);
    const yMin = Math.max(0, Math.floor((minVal - span * 0.12) * 10) / 10);
    const yMax = Math.ceil((maxVal + span * 0.12) * 10) / 10;
    const xMax = Math.max(totalSteps, points[points.length - 1].step, 10);

    const yTicks = [0, 0.333, 0.666, 1].map((t) => yMin + (yMax - yMin) * t);
    const xTicks = [0, Math.round(xMax * 0.25), Math.round(xMax * 0.5), Math.round(xMax * 0.75), xMax];

    return { yMin, yMax, xMax, yTicks, xTicks };
  }, [points, totalSteps]);

  const scaleX = (step: number) => PAD.left + (step / metrics.xMax) * PLOT_W;
  const scaleY = (loss: number) => {
    const ratio = (loss - metrics.yMin) / Math.max(1e-6, metrics.yMax - metrics.yMin);
    return PAD.top + PLOT_H - Math.max(0, Math.min(1, ratio)) * PLOT_H;
  };

  const rawPath = useMemo(() => {
    if (points.length === 0) return '';
    return points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${scaleX(p.step).toFixed(1)} ${scaleY(p.rawLoss).toFixed(1)}`)
      .join(' ');
  }, [points, metrics]);

  const smoothPath = useMemo(() => {
    if (points.length === 0) return '';
    return points
      .map(
        (p, idx) =>
          `${idx === 0 ? 'M' : 'L'} ${scaleX(p.step).toFixed(1)} ${scaleY(p.smoothedLoss).toFixed(1)}`
      )
      .join(' ');
  }, [points, metrics]);

  const areaPath = useMemo(() => {
    if (points.length < 2) return '';
    const firstX = scaleX(points[0].step).toFixed(1);
    const lastX = scaleX(points[points.length - 1].step).toFixed(1);
    const baselineY = (PAD.top + PLOT_H).toFixed(1);
    return `${smoothPath} L ${lastX} ${baselineY} L ${firstX} ${baselineY} Z`;
  }, [points, smoothPath, metrics]);

  const activePoint =
    hoveredIndex !== null && points[hoveredIndex]
      ? points[hoveredIndex]
      : points.length > 0
        ? points[points.length - 1]
        : null;

  const handlePointerMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * CHART_WIDTH;
    const clampedX = Math.max(PAD.left, Math.min(PAD.left + PLOT_W, relX));
    const approxStep = ((clampedX - PAD.left) / PLOT_W) * metrics.xMax;

    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < points.length; i++) {
      const dist = Math.abs(points[i].step - approxStep);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    setHoveredIndex(bestIdx);
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-4 text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-teal-400 inline-block" aria-hidden="true" />
            <span>Moving average</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-slate-500/70 inline-block" aria-hidden="true" />
            <span>Step loss</span>
          </span>
        </div>

        {activePoint ? (
          <div className="font-mono tabular-nums text-slate-300 flex items-center gap-2">
            <span>Step {activePoint.step}</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Ep {activePoint.epoch}</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span className="text-teal-300">Avg {activePoint.smoothedLoss.toFixed(3)}</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span className="text-slate-400">Raw {activePoint.rawLoss.toFixed(3)}</span>
          </div>
        ) : (
          <span className="font-mono text-slate-500">No training steps yet</span>
        )}
      </div>

      <div className="relative rounded-lg border border-slate-800 bg-[#0D131F] p-2">
        <svg
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          className="h-auto w-full select-none cursor-crosshair"
          role="img"
          aria-label={
            points.length > 0
              ? `Live training loss chart showing ${points.length} steps, latest moving average loss ${points[points.length - 1].smoothedLoss.toFixed(3)}`
              : 'Empty training loss chart awaiting training start'
          }
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoveredIndex(null)}
        >
          <defs>
            <linearGradient id="lossAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#2DD4BF" stopOpacity="0.18" />
              <stop offset="100%" stopColor="#2DD4BF" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Horizontal Gridlines + Y-axis labels */}
          {metrics.yTicks.map((val, i) => {
            const y = scaleY(val);
            return (
              <g key={i}>
                <line
                  x1={PAD.left}
                  y1={y}
                  x2={PAD.left + PLOT_W}
                  y2={y}
                  stroke="#1E293B"
                  strokeDasharray={i === 0 ? undefined : '3 3'}
                  strokeWidth="1"
                />
                <text
                  x={PAD.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  fill="#94A3B8"
                  fontSize="11"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {val.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* X-axis baseline & tick labels */}
          <line
            x1={PAD.left}
            y1={PAD.top + PLOT_H}
            x2={PAD.left + PLOT_W}
            y2={PAD.top + PLOT_H}
            stroke="#334155"
            strokeWidth="1"
          />
          <line
            x1={PAD.left}
            y1={PAD.top}
            x2={PAD.left}
            y2={PAD.top + PLOT_H}
            stroke="#334155"
            strokeWidth="1"
          />

          {metrics.xTicks.map((tick, idx) => {
            const x = scaleX(tick);
            return (
              <g key={`${tick}-${idx}`}>
                <line
                  x1={x}
                  y1={PAD.top + PLOT_H}
                  x2={x}
                  y2={PAD.top + PLOT_H + 5}
                  stroke="#475569"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={PAD.top + PLOT_H + 18}
                  textAnchor="middle"
                  fill="#94A3B8"
                  fontSize="11"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={PAD.left + PLOT_W / 2}
            y={CHART_HEIGHT - 4}
            textAnchor="middle"
            fill="#64748B"
            fontSize="11"
          >
            Training step
          </text>
          <text
            x={14}
            y={PAD.top + PLOT_H / 2}
            textAnchor="middle"
            fill="#64748B"
            fontSize="11"
            transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}
          >
            Cross-entropy loss
          </text>

          {/* Subtle gradient under moving average */}
          {areaPath && <path d={areaPath} fill="url(#lossAreaGrad)" />}

          {/* Raw minibatch loss line */}
          {rawPath && (
            <path
              d={rawPath}
              fill="none"
              stroke="#64748B"
              strokeOpacity="0.55"
              strokeWidth="1.25"
              strokeLinejoin="round"
            />
          )}

          {/* Moving average loss line */}
          {smoothPath && (
            <path
              d={smoothPath}
              fill="none"
              stroke="#2DD4BF"
              strokeWidth="2.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Single-point marker when only 1 step has completed */}
          {points.length === 1 && (
            <circle
              cx={scaleX(points[0].step)}
              cy={scaleY(points[0].smoothedLoss)}
              r="3.5"
              fill="#2DD4BF"
            />
          )}

          {/* Crosshair & inspected point */}
          {activePoint && points.length > 0 && (
            <g>
              <line
                x1={scaleX(activePoint.step)}
                y1={PAD.top}
                x2={scaleX(activePoint.step)}
                y2={PAD.top + PLOT_H}
                stroke="#2DD4BF"
                strokeOpacity="0.35"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <circle
                cx={scaleX(activePoint.step)}
                cy={scaleY(activePoint.smoothedLoss)}
                r="4"
                fill="#0B0F17"
                stroke="#2DD4BF"
                strokeWidth="2"
              />
            </g>
          )}
        </svg>

        {points.length === 0 && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-6 text-center">
            <p className="text-sm text-slate-400 max-w-sm">
              {isTraining
                ? 'Computing first minibatch loss...'
                : 'Real cross-entropy loss values will stream here live as your model trains.'}
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
