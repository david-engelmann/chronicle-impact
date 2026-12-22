import type { LadderReport, ToxicityCurve, TwinPathStep } from "../types";

const MODEL_COLORS: Record<string, string> = {
  qr_hawkes_ssm: "#22d3ee",
  short_context_ssm: "#f97316",
  static_replay: "#94a3b8",
};

const MODEL_LABELS: Record<string, string> = {
  qr_hawkes_ssm: "QR-Hawkes-SSM (ours)",
  short_context_ssm: "Short-Context SSM",
  static_replay: "Static Replay",
};

export function ImpactLawChart({ reports }: { reports: LadderReport[] }) {
  const width = 560;
  const height = 270;
  const pad = { top: 20, right: 24, bottom: 42, left: 66 };
  const iw = width - pad.left - pad.right;
  const ih = height - pad.top - pad.bottom;

  const fAll = reports[0]?.f_grid ?? [1e-3, 1e-1];
  const minLx = Math.log10(Math.min(...fAll));
  const maxLx = Math.log10(Math.max(...fAll));

  const yVals = reports.flatMap((r) => [...r.visible_curve, ...r.blind_curve]).filter((v) => v > 1e-5);
  const minLy = Math.log10(Math.max(1e-4, Math.min(...yVals, 1e-4) * 0.7));
  const maxLy = Math.log10(Math.max(...yVals, 0.5) * 1.3);

  const sx = (f: number) => pad.left + ((Math.log10(Math.max(f, 1e-6)) - minLx) / (maxLx - minLx)) * iw;
  const sy = (y: number) =>
    pad.top + (1 - (Math.log10(Math.max(y, 1e-6)) - minLy) / (maxLy - minLy)) * ih;

  const buildPath = (fs: number[], ys: number[]) =>
    fs
      .map((f, i) => `${i === 0 ? "M" : "L"}${sx(f).toFixed(1)},${sy(Math.max(ys[i], 1e-4)).toFixed(1)}`)
      .join(" ");

  const sqrtRefYs = fAll.map((f) => 0.68 * Math.sqrt(f));
  const qr = reports.find((r) => r.model === "qr_hawkes_ssm");

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Log-log market impact curve">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = pad.top + t * ih;
        const val = Math.pow(10, maxLy - t * (maxLy - minLy));
        return (
          <g key={t}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" className="axis-tick">
              {val.toFixed(val < 0.01 ? 4 : 2)}
            </text>
          </g>
        );
      })}
      {[-3, -2, -1].map((exp) => {
        const f = Math.pow(10, exp);
        if (f < Math.min(...fAll) * 0.9 || f > Math.max(...fAll) * 1.1) return null;
        const x = sx(f);
        return (
          <g key={exp}>
            <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} className="grid-line" />
            <text x={x} y={height - pad.bottom + 16} textAnchor="middle" className="axis-tick">
              10^{exp}
            </text>
          </g>
        );
      })}
      <path d={buildPath(fAll, sqrtRefYs)} fill="none" stroke="#e2e8f0" strokeDasharray="4 4" strokeWidth={1.3} />
      {qr && (
        <path
          d={buildPath(qr.f_grid, qr.blind_curve)}
          fill="none"
          stroke="#64748b"
          strokeDasharray="2 3"
          strokeWidth={1.5}
        />
      )}
      {reports.map((r) => (
        <g key={r.model}>
          <path
            d={buildPath(r.f_grid, r.visible_curve)}
            fill="none"
            stroke={MODEL_COLORS[r.model] ?? "#38bdf8"}
            strokeWidth={r.model === "qr_hawkes_ssm" ? 2.6 : 1.9}
          />
          {r.f_grid.map((f, i) => (
            <circle
              key={i}
              cx={sx(f)}
              cy={sy(Math.max(r.visible_curve[i], 1e-4))}
              r={r.model === "qr_hawkes_ssm" ? 3.2 : 2.3}
              fill={MODEL_COLORS[r.model] ?? "#38bdf8"}
            />
          ))}
        </g>
      ))}
      <text x={pad.left + iw / 2} y={height - 6} textAnchor="middle" className="axis-label">
        Participation rate f = Q / (T * ADV) (log scale)
      </text>
      <text
        x={14}
        y={pad.top + ih / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${pad.top + ih / 2})`}
        className="axis-label"
      >
        Normalized Impact I / sigma_d
      </text>
      <g transform={`translate(${pad.left + 8}, ${pad.top + 8})`}>
        {reports.map((r, i) => (
          <g key={r.model} transform={`translate(0, ${i * 15})`}>
            <line x1={0} y1={-3} x2={14} y2={-3} stroke={MODEL_COLORS[r.model]} strokeWidth={2.2} />
            <text x={20} y={1} className="legend-text">
              {MODEL_LABELS[r.model] ?? r.model} (delta={r.criteria.C4.delta?.toFixed(2)})
            </text>
          </g>
        ))}
        <g transform={`translate(0, ${reports.length * 15})`}>
          <line x1={0} y1={-3} x2={14} y2={-3} stroke="#e2e8f0" strokeDasharray="4 4" strokeWidth={1.3} />
          <text x={20} y={1} className="legend-text">
            Ref f^0.50 law / Blind floor (dotted)
          </text>
        </g>
      </g>
    </svg>
  );
}

export function TwinPathChart({ steps }: { steps: TwinPathStep[] }) {
  const width = 560;
  const height = 270;
  const pad = { top: 20, right: 20, bottom: 42, left: 56 };
  const iw = width - pad.left - pad.right;
  const ih = height - pad.top - pad.bottom;

  if (steps.length === 0) return null;
  const p0 = steps[0].arms.free.mid_px;
  const vals = steps.flatMap((s) => [
    s.arms.free.mid_px - p0,
    s.arms.visible.mid_px - p0,
    s.arms.blind.mid_px - p0,
    s.arms.visible.efficient_px - p0,
  ]);
  const minV = Math.min(...vals, -0.02);
  const maxV = Math.max(...vals, 0.02);
  const maxT = Math.max(...steps.map((s) => s.t_ms), 1);

  const sx = (t: number) => pad.left + (t / maxT) * iw;
  const sy = (v: number) => pad.top + (1 - (v - minV) / (maxV - minV)) * ih;
  const pathFor = (fn: (s: TwinPathStep) => number) =>
    steps.map((s, i) => `${i === 0 ? "M" : "L"}${sx(s.t_ms).toFixed(1)},${sy(fn(s) - p0).toFixed(1)}`).join(" ");

  const maxFill = Math.max(...steps.map((s) => s.arms.visible.child_fill_qty), 1);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Coupled 3-arm twin order book midprice paths">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = pad.top + t * ih;
        const val = (maxV - t * (maxV - minV)) * 100;
        return (
          <g key={t}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" className="axis-tick">
              {val >= 0 ? "+" : ""}
              {val.toFixed(1)}t
            </text>
          </g>
        );
      })}
      {steps.map((s) => {
        const q = s.arms.visible.child_fill_qty;
        if (q <= 0) return null;
        const barH = (q / maxFill) * 26;
        return (
          <rect
            key={s.step}
            x={sx(s.t_ms) - 1.8}
            y={height - pad.bottom - barH}
            width={3.6}
            height={barH}
            fill="rgba(34, 211, 238, 0.28)"
          />
        );
      })}
      <path d={pathFor((s) => s.arms.free.mid_px)} fill="none" stroke="#94a3b8" strokeWidth={1.5} />
      <path d={pathFor((s) => s.arms.blind.mid_px)} fill="none" stroke="#a78bfa" strokeWidth={1.8} strokeDasharray="4 3" />
      <path d={pathFor((s) => s.arms.visible.efficient_px)} fill="none" stroke="#34d399" strokeWidth={1.6} strokeDasharray="2 3" />
      <path d={pathFor((s) => s.arms.visible.mid_px)} fill="none" stroke="#22d3ee" strokeWidth={2.4} />
      <text x={pad.left + iw / 2} y={height - 6} textAnchor="middle" className="axis-label">
        Elapsed event time (ms) — shaded bars mark child fills arriving after wire latency
      </text>
      <text
        x={14}
        y={pad.top + ih / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${pad.top + ih / 2})`}
        className="axis-label"
      >
        Delta Mid (ticks)
      </text>
      <g transform={`translate(${pad.left + 8}, ${pad.top + 10})`}>
        {[
          { label: "Visible arm", color: "#22d3ee", dash: "" },
          { label: "Efficient anchor S_tilde", color: "#34d399", dash: "2 3" },
          { label: "Blind control", color: "#a78bfa", dash: "4 3" },
          { label: "Free arm", color: "#94a3b8", dash: "" },
        ].map((item, i) => (
          <g key={item.label} transform={`translate(${(i % 2) * 185}, ${Math.floor(i / 2) * 15})`}>
            <line x1={0} y1={-3} x2={14} y2={-3} stroke={item.color} strokeWidth={2} strokeDasharray={item.dash} />
            <text x={20} y={1} className="legend-text">
              {item.label}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}

export function ToxicitySurvivalChart({
  timeGridMs,
  curve,
}: {
  timeGridMs: number[];
  curve: ToxicityCurve;
}) {
  const width = 560;
  const height = 260;
  const pad = { top: 20, right: 20, bottom: 42, left: 50 };
  const iw = width - pad.left - pad.right;
  const ih = height - pad.top - pad.bottom;

  const maxT = Math.max(...timeGridMs, 1);
  const sx = (t: number) => pad.left + (t / maxT) * iw;
  const sy = (p: number) => pad.top + (1 - Math.max(0, Math.min(1, p))) * ih;
  const pathFor = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"}${sx(timeGridMs[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Competing risks cumulative incidence curves">
      {[0, 0.25, 0.5, 0.75, 1].map((p) => (
        <g key={p}>
          <line x1={pad.left} y1={sy(p)} x2={width - pad.right} y2={sy(p)} className="grid-line" />
          <text x={pad.left - 8} y={sy(p) + 4} textAnchor="end" className="axis-tick">
            {(p * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      <path d={pathFor(curve.survival)} fill="none" stroke="#94a3b8" strokeWidth={1.7} strokeDasharray="4 3" />
      <path d={pathFor(curve.cif_favorable)} fill="none" stroke="#34d399" strokeWidth={2.3} />
      <path d={pathFor(curve.cif_toxic)} fill="none" stroke="#f43f5e" strokeWidth={2.4} />
      <path d={pathFor(curve.cif_cancel)} fill="none" stroke="#facc15" strokeWidth={1.9} />
      <text x={pad.left + iw / 2} y={height - 6} textAnchor="middle" className="axis-label">
        Resting order horizon (ms) at wire latency delta_lat = {curve.delta_lat_us.toFixed(0)} us
      </text>
      <text
        x={14}
        y={pad.top + ih / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${pad.top + ih / 2})`}
        className="axis-label"
      >
        Cumulative Incidence / S(t)
      </text>
      <g transform={`translate(${pad.left + 8}, ${pad.top + 8})`}>
        {[
          { label: `Favorable fill (${(curve.summary.favorable_prob * 100).toFixed(1)}%)`, color: "#34d399", dash: "" },
          { label: `Toxic sweep (${(curve.summary.toxic_prob * 100).toFixed(1)}%)`, color: "#f43f5e", dash: "" },
          { label: `Cancel/expiry (${(curve.summary.cancel_prob * 100).toFixed(1)}%)`, color: "#facc15", dash: "" },
          { label: `Surviving S(t) (${(curve.summary.censored_prob * 100).toFixed(1)}%)`, color: "#94a3b8", dash: "4 3" },
        ].map((item, i) => (
          <g key={item.label} transform={`translate(${(i % 2) * 200}, ${Math.floor(i / 2) * 15})`}>
            <line x1={0} y1={-3} x2={14} y2={-3} stroke={item.color} strokeWidth={2} strokeDasharray={item.dash} />
            <text x={20} y={1} className="legend-text">
              {item.label}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}

const SCHEDULE_SERIES = [
  { key: "qr_hawkes_ssm", label: "QR-Hawkes-SSM", color: "#22d3ee" },
  { key: "short_context_ssm", label: "Short-Context SSM", color: "#f97316" },
  { key: "static_replay", label: "Static Replay", color: "#94a3b8" },
] as const;

export function ScheduleProfileChart({
  policy,
  schedules,
}: {
  policy: string;
  schedules: Record<string, number[]>;
}) {
  const width = 560;
  const height = 148;
  const pad = { top: 20, right: 16, bottom: 32, left: 46 };
  const iw = width - pad.left - pad.right;
  const ih = height - pad.top - pad.bottom;

  const series = SCHEDULE_SERIES.map((meta) => ({
    ...meta,
    weights: schedules[`${meta.key}:${policy}`] ?? [],
  }));
  const nSlices = Math.max(...series.map((s) => s.weights.length), 1);
  const maxW = Math.max(...series.flatMap((s) => s.weights), 0.1) * 1.12;

  const groupW = iw / nSlices;
  const barW = Math.max(1.8, (groupW - 3) / series.length);
  const sy = (w: number) => pad.top + (1 - Math.max(0, w) / maxW) * ih;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart-svg schedule-svg"
      role="img"
      aria-label={`Child-order slice weights for ${policy}`}
    >
      {[0, 0.5, 1].map((t) => {
        const val = maxW * (1 - t);
        const y = pad.top + t * ih;
        return (
          <g key={t}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
            <text x={pad.left - 6} y={y + 3} textAnchor="end" className="axis-tick">
              {(val * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
      {Array.from({ length: nSlices }, (_, idx) => {
        const xBase = pad.left + idx * groupW + 1.5;
        return (
          <g key={idx}>
            {series.map((s, sIdx) => {
              const w = s.weights[idx] ?? 0;
              const y = sy(w);
              const h = Math.max(0, pad.top + ih - y);
              return (
                <rect
                  key={s.key}
                  x={xBase + sIdx * barW}
                  y={y}
                  width={barW - 0.4}
                  height={h}
                  fill={s.color}
                  opacity={s.key === "qr_hawkes_ssm" ? 0.92 : 0.72}
                  rx={0.6}
                />
              );
            })}
            {(idx === 0 || idx === 4 || idx === 9 || idx === 14 || idx === nSlices - 1) && (
              <text
                x={xBase + (groupW - 3) / 2}
                y={height - pad.bottom + 13}
                textAnchor="middle"
                className="axis-tick"
              >
                {idx + 1}
              </text>
            )}
          </g>
        );
      })}
      <text x={pad.left + iw / 2} y={height - 5} textAnchor="middle" className="axis-label">
        Execution slice (1..{nSlices}) — normalized child-order weight w_i
      </text>
      <g transform={`translate(${pad.left + 6}, 12)`}>
        {series.map((s, idx) => (
          <g key={s.key} transform={`translate(${idx * 138}, 0)`}>
            <rect x={0} y={-7} width={9} height={6} fill={s.color} rx={1} />
            <text x={13} y={-1} className="legend-text">
              {s.label}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}

