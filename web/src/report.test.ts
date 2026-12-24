import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { ChronicleReport } from "./types";

describe("web report fixture", () => {
  it("matches chronicle.report.v1 schema and C1..C5 expectations", () => {
    const raw = readFileSync(resolve(__dirname, "../public/data/report.json"), "utf8");
    const report = JSON.parse(raw) as ChronicleReport;
    expect(report.schema_version).toBe("chronicle.report.v1");
    expect(report.package_version).toBe("0.2.0");
    expect(report.arrow_schema).toBe("chronicle.twin_path.v1");
    expect(report.eval_days).toBeGreaterThanOrEqual(20);
    const qr = report.icaif26_comparison.find((r) => r.model === "qr_hawkes_ssm");
    expect(qr?.all_passed).toBe(true);
    expect(report.toxicity_survival.curves.length).toBeGreaterThanOrEqual(4);
    expect(report.twin_path_sample.length).toBeGreaterThan(20);
    const lastT = report.twin_path_sample[report.twin_path_sample.length - 1].t_ms;
    expect(lastT).toBeGreaterThan(50);
    expect(Object.keys(report.regret_matrix.schedules).length).toBe(12);
    for (const [key, weights] of Object.entries(report.regret_matrix.schedules)) {
      const sum = weights.reduce((a, b) => a + b, 0);
      expect(sum, `schedule ${key} sums to 1`).toBeCloseTo(1.0, 5);
    }
  });
});
