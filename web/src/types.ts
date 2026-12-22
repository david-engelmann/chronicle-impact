export interface CriterionResult {
  passed: boolean;
  gamma_flow_diff?: number;
  gamma_flow_diff_ci?: [number, number];
  h_diff?: number;
  h_diff_ci?: [number, number];
  drift_ticks?: number;
  drift_ticks_ci?: [number, number];
  r2?: number;
  unique_interior_minimum?: boolean;
  visible_over_blind?: number;
  visible_over_blind_ci?: [number, number];
  delta?: number;
  delta_fit_mean_curve?: number;
  delta_ci?: [number, number];
  Y?: number;
  Y_day_mean?: number;
  Y_ci?: [number, number];
  decay_ratio_2t?: number;
  decay_ratio_2t_ci?: [number, number];
}

export interface LadderReport {
  model: string;
  eval_days: number;
  warmup_days: number;
  f_grid: number[];
  visible_curve: number[];
  blind_curve: number[];
  criteria: Record<"C1" | "C2" | "C3" | "C4" | "C5", CriterionResult>;
  all_passed: boolean;
}

export interface RegretEntry {
  train_sim: string;
  policy: string;
  eval_sim: string;
  oracle_policy: string;
  is_bps: number;
  is_bps_ci: [number, number];
  regret_bps: number;
  regret_bps_ci: [number, number];
}

export interface RegretMatrix {
  eval_days: number;
  n_slices: number;
  participation: number;
  sigma_bps: number;
  risk_aversion: number;
  simulators: string[];
  policies: string[];
  oracle_by_world: Record<string, string>;
  entries: RegretEntry[];
  schedules: Record<string, number[]>;
}

export interface ToxicityCurve {
  delta_lat_ns: number;
  delta_lat_us: number;
  survival: number[];
  cif_favorable: number[];
  cif_toxic: number[];
  cif_cancel: number[];
  summary: {
    favorable_prob: number;
    toxic_prob: number;
    cancel_prob: number;
    censored_prob: number;
    toxic_share_of_fills: number;
  };
}

export interface ToxicityReport {
  horizon_ms: number;
  n_orders_per_bucket: number;
  time_grid_ms: number[];
  curves: ToxicityCurve[];
}

export interface TwinArmState {
  mid_px: number;
  efficient_px: number;
  bid_l1: number;
  ask_l1: number;
  bid_depth_total: number;
  ask_depth_total: number;
  child_fill_qty: number;
}

export interface TwinPathStep {
  step: number;
  t_ms: number;
  arms: {
    free: TwinArmState;
    visible: TwinArmState;
    blind: TwinArmState;
  };
}

export interface ChronicleReport {
  schema_version: string;
  package_version: string;
  arrow_schema: string;
  seed: number;
  eval_days: number;
  hardware_note: string;
  native_extension: { available: boolean; version?: string; reason?: string };
  icaif26_comparison: LadderReport[];
  regret_matrix: RegretMatrix;
  toxicity_survival: ToxicityReport;
  twin_path_sample: TwinPathStep[];
}
