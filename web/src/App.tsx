import { useEffect, useState } from "react";
import {
  ImpactLawChart,
  ScheduleProfileChart,
  ToxicitySurvivalChart,
  TwinPathChart,
} from "./components/Charts";
import type { ChronicleReport, RegretEntry } from "./types";

const SIM_LABELS: Record<string, string> = {
  static_replay: "Static Replay",
  short_context_ssm: "Short-Context SSM",
  qr_hawkes_ssm: "QR-Hawkes-SSM",
};

const POLICY_LABELS: Record<string, string> = {
  twap: "TWAP",
  almgren_chriss: "Almgren-Chriss",
  obizhaeva_wang: "Obizhaeva-Wang",
  adaptive_qr: "Adaptive QR",
};

function regretColor(regretBps: number, maxRegret: number): string {
  const ratio = Math.min(1, Math.max(0, regretBps / Math.max(maxRegret, 1e-6)));
  if (ratio < 0.05) return "rgba(52, 211, 153, 0.20)";
  if (ratio < 0.35) return "rgba(250, 204, 21, 0.22)";
  if (ratio < 0.7) return "rgba(249, 115, 22, 0.28)";
  return "rgba(244, 63, 94, 0.35)";
}

export default function App() {
  const [report, setReport] = useState<ChronicleReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedPolicy, setSelectedPolicy] = useState<string>("adaptive_qr");
  const [latencyIdx, setLatencyIdx] = useState<number>(1);

  useEffect(() => {
    fetch("./data/report.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading ./data/report.json`);
        return res.json() as Promise<ChronicleReport>;
      })
      .then(setReport)
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  if (error) {
    return (
      <main className="page">
        <div className="error-box">
          <h2>Failed to load benchmark fixture</h2>
          <p>{error}</p>
        </div>
      </main>
    );
  }

  if (!report) {
    return (
      <main className="page">
        <p className="loading">Loading chronicle-impact diagnostics...</p>
      </main>
    );
  }

  const qr = report.icaif26_comparison.find((r) => r.model === "qr_hawkes_ssm");
  const regretEntries = report.regret_matrix.entries.filter((e) => e.policy === selectedPolicy);
  const maxRegret = Math.max(...report.regret_matrix.entries.map((e) => e.regret_bps), 1);
  const lookup = (trainSim: string, evalSim: string): RegretEntry | undefined =>
    regretEntries.find((e) => e.train_sim === trainSim && e.eval_sim === evalSim);

  const curve = report.toxicity_survival.curves[latencyIdx] ?? report.toxicity_survival.curves[0];

  return (
    <main className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">Apache-2.0 · v{report.package_version} · {report.arrow_schema}</p>
          <h1>chronicle-impact</h1>
          <p className="subtitle">
            Bilateral reflection-equivariant <strong>QR-Hawkes-SSM</strong> world model for
            counterfactual L3 order-book market impact, Sim-to-Truth execution policy regret, and
            latency-conditioned adverse-selection survival.
          </p>
        </div>
        <div className="badge-stack">
          <span className="pill ok">Local Synthetic Fixture</span>
          <span className="pill pending">H100 / A10: pending Databricks validation</span>
        </div>
      </header>

      <section className="notice">{report.hardware_note}</section>

      <section className="kpi-grid">
        {(["C1", "C2", "C3", "C4", "C5"] as const).map((cid) => {
          const c = qr?.criteria[cid];
          let metric = "-";
          if (cid === "C1" && c?.drift_ticks !== undefined) {
            metric = `drift ${c.drift_ticks.toFixed(2)} ticks`;
          } else if (cid === "C2" && c?.r2 !== undefined) {
            metric = `R^2 ${c.r2.toFixed(3)}`;
          } else if (cid === "C3" && c?.visible_over_blind !== undefined) {
            metric = `Vis/Blind ${c.visible_over_blind.toFixed(1)}x`;
          } else if (cid === "C4" && c?.delta !== undefined) {
            metric = `delta ${c.delta.toFixed(3)}`;
          } else if (cid === "C5" && c?.decay_ratio_2t !== undefined) {
            metric = `I(2T)/I(T) ${c.decay_ratio_2t.toFixed(3)}`;
          }
          return (
            <div key={cid} className="kpi-card">
              <div className="kpi-head">
                <span className="kpi-id">{cid}</span>
                <span className={`status-dot ${c?.passed ? "pass" : "fail"}`}>
                  {c?.passed ? "PASS" : "FAIL"}
                </span>
              </div>
              <div className="kpi-val">{metric}</div>
              <div className="kpi-sub">QR-Hawkes-SSM ({report.eval_days} days)</div>
            </div>
          );
        })}
      </section>

      <section className="panel-grid">
        <article className="panel">
          <h2>ICAIF '26 Claim Ladder: Square-Root Law (C2–C4)</h2>
          <p className="panel-desc">
            Antisymmetrized peak impact normalized by trailing 20-day volatility (INV-05, INV-06)
            across participation rates <code>f = Q / (T * ADV)</code>.
          </p>
          <ImpactLawChart reports={report.icaif26_comparison} />
        </article>

        <article className="panel">
          <h2>Coupled 3-Arm Twin Book Rollout (INV-04)</h2>
          <p className="panel-desc">
            Simultaneous <code>Free</code>, <code>Visible</code>, and <code>Blind</code> paths
            sharing SplitMix64 CRN draws and wire-to-matching-engine latency.
          </p>
          <TwinPathChart steps={report.twin_path_sample} />
        </article>
      </section>

      <section className="panel-grid">
        <article className="panel">
          <div className="panel-header-row">
            <div>
              <h2>Sim-to-Truth Policy Regret Matrix (bps)</h2>
              <p className="panel-desc">
                Implementation Shortfall regret vs. oracle policy inside each evaluation world
                (day-clustered block bootstrap across {report.regret_matrix.eval_days} days).
              </p>
            </div>
            <div className="tab-row" role="tablist" aria-label="Execution policy filter">
              {report.regret_matrix.policies.map((pol) => (
                <button
                  key={pol}
                  type="button"
                  role="tab"
                  aria-selected={selectedPolicy === pol}
                  className={selectedPolicy === pol ? "tab active" : "tab"}
                  onClick={() => setSelectedPolicy(pol)}
                >
                  {POLICY_LABELS[pol] ?? pol}
                </button>
              ))}
            </div>
          </div>
          <div className="table-wrap">
            <table className="matrix-table">
              <thead>
                <tr>
                  <th>Train Simulator \ Eval World</th>
                  {report.regret_matrix.simulators.map((s) => (
                    <th key={s}>{SIM_LABELS[s] ?? s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {report.regret_matrix.simulators.map((trainSim) => (
                  <tr key={trainSim}>
                    <td className="row-label">{SIM_LABELS[trainSim] ?? trainSim}</td>
                    {report.regret_matrix.simulators.map((evalSim) => {
                      const entry = lookup(trainSim, evalSim);
                      if (!entry) return <td key={evalSim}>-</td>;
                      return (
                        <td
                          key={evalSim}
                          style={{ background: regretColor(entry.regret_bps, maxRegret) }}
                        >
                          <div className="cell-main">+{entry.regret_bps.toFixed(2)} bps</div>
                          <div className="cell-sub">
                            IS {entry.is_bps.toFixed(2)} [{entry.regret_bps_ci[0].toFixed(2)},{" "}
                            {entry.regret_bps_ci[1].toFixed(2)}]
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="schedule-section">
            <div className="schedule-title">
              Calibrated {POLICY_LABELS[selectedPolicy] ?? selectedPolicy} Schedule Profile
            </div>
            <ScheduleProfileChart
              policy={selectedPolicy}
              schedules={report.regret_matrix.schedules}
            />
          </div>
        </article>

        <article className="panel">
          <div className="panel-header-row">
            <div>
              <h2>Competing-Risks Toxicity Survival</h2>
              <p className="panel-desc">
                Aalen-Johansen Cumulative Incidence Functions parameterized by wire latency{" "}
                <code>ts_in_delta</code>.
              </p>
            </div>
            <div className="tab-row" role="tablist" aria-label="Wire latency selector">
              {report.toxicity_survival.curves.map((c, idx) => (
                <button
                  key={c.delta_lat_ns}
                  type="button"
                  role="tab"
                  aria-selected={latencyIdx === idx}
                  className={latencyIdx === idx ? "tab active" : "tab"}
                  onClick={() => setLatencyIdx(idx)}
                >
                  {c.delta_lat_us >= 1000
                    ? `${(c.delta_lat_us / 1000).toFixed(0)}ms`
                    : `${c.delta_lat_us.toFixed(0)}us`}
                </button>
              ))}
            </div>
          </div>
          <ToxicitySurvivalChart timeGridMs={report.toxicity_survival.time_grid_ms} curve={curve} />
          <div className="tox-strip">
            <span>
              Toxic share of fills:{" "}
              <strong>{(curve.summary.toxic_share_of_fills * 100).toFixed(1)}%</strong>
            </span>
            <span>
              Total mass conserved:{" "}
              <strong>
                {(
                  (curve.summary.favorable_prob +
                    curve.summary.toxic_prob +
                    curve.summary.cancel_prob +
                    curve.summary.censored_prob) *
                  100
                ).toFixed(1)}
                %
              </strong>
            </span>
          </div>
        </article>
      </section>

      <section className="panel">
        <h2>ICAIF '26 Side-by-Side Comparison Matrix</h2>
        <div className="table-wrap">
          <table className="matrix-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>C1 Flow &amp; Drift</th>
                <th>C2 Power-Law R^2</th>
                <th>C3 Vis/Blind</th>
                <th>C4 Exponent delta</th>
                <th>C5 Decay I(2T)/I(T)</th>
              </tr>
            </thead>
            <tbody>
              {report.icaif26_comparison.map((r) => (
                <tr key={r.model}>
                  <td className="row-label">{SIM_LABELS[r.model] ?? r.model}</td>
                  <td className={r.criteria.C1.passed ? "cell-pass" : "cell-fail"}>
                    {r.criteria.C1.passed ? "PASS" : "FAIL"} (drift{" "}
                    {r.criteria.C1.drift_ticks?.toFixed(2)})
                  </td>
                  <td className={r.criteria.C2.passed ? "cell-pass" : "cell-fail"}>
                    {r.criteria.C2.passed ? "PASS" : "FAIL"} ({r.criteria.C2.r2?.toFixed(3)})
                  </td>
                  <td className={r.criteria.C3.passed ? "cell-pass" : "cell-fail"}>
                    {r.criteria.C3.passed ? "PASS" : "FAIL"} (
                    {r.criteria.C3.visible_over_blind?.toFixed(2)}x)
                  </td>
                  <td className={r.criteria.C4.passed ? "cell-pass" : "cell-fail"}>
                    {r.criteria.C4.passed ? "PASS" : "FAIL"} ({r.criteria.C4.delta?.toFixed(3)})
                  </td>
                  <td className={r.criteria.C5.passed ? "cell-pass" : "cell-fail"}>
                    {r.criteria.C5.passed ? "PASS" : "FAIL"} (
                    {r.criteria.C5.decay_ratio_2t?.toFixed(3)})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <footer className="footer">
        <div className="footer-links">
          <a href="https://github.com/david-engelmann/chronicle-impact" target="_blank" rel="noreferrer">
            GitHub
          </a>
          <a
            href={`https://github.com/david-engelmann/chronicle-impact/releases/tag/v${report.package_version}`}
            target="_blank"
            rel="noreferrer"
          >
            Release v{report.package_version}
          </a>
          <a
            href="https://github.com/david-engelmann/chronicle-impact/blob/main/CONTRACT.md"
            target="_blank"
            rel="noreferrer"
          >
            CONTRACT.md
          </a>
          <a
            href="https://github.com/david-engelmann/chronicle-impact/blob/main/docs/THEORY.md"
            target="_blank"
            rel="noreferrer"
          >
            docs/THEORY.md
          </a>
          <a href="https://crates.io/crates/chronicle-twin-sim" target="_blank" rel="noreferrer">
            crates.io
          </a>
        </div>
        <div className="footer-meta">
          <code>cargo add chronicle-twin-sim</code> · <code>seed={report.seed}</code> · Apache-2.0
        </div>
      </footer>
    </main>
  );
}
