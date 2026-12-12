"""
Real-Time End-to-End Inference Demo (Sensor Telemetry -> ML Degradation & Conformal Uncertainty ->
9-Step CPCR Recovery Engine -> Operator HMI Advisory JSON).

Demonstrates live inference on real unseen UCI AI4I 2020 test rows (TWF, HDF, PWF, Healthy)
using the persisted trained model bundle `results/models/cpcr_real_data_model.pkl`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cpcr.real_data_pipeline import ENGINEERED_FEATURES, load_ai4i_dataset, load_bundle
from cpcr.scenarios import build_worked_example_plant
from cpcr.propagator import HybridPropagator
from cpcr.deadlines import DeadlineCalculator
from cpcr.counterfactual import CounterfactualEvaluator
from cpcr.engine import RecoveryDecisionEngine


def run_live_inference() -> None:
    root = Path(__file__).resolve().parent
    df, _ = load_ai4i_dataset(root / "data" / "raw" / "ai4i2020.csv")
    bundle = load_bundle(root / "results" / "models" / "cpcr_real_data_model.pkl")

    # Recreate exact held-out test split (never seen during training/calibration)
    idx_all = df.index.values
    y_cls = df["Machine failure"].values
    _, idx_temp, _, y_temp = train_test_split(idx_all, y_cls, test_size=0.40, stratify=y_cls, random_state=2026)
    _, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=y_temp, random_state=2026)
    df_test = df.iloc[idx_test]

    # Pick 4 representative unseen real samples: TWF, HDF, PWF, and HEALTHY
    selected = []
    for mode in ("TWF", "HDF", "PWF", "HEALTHY"):
        sub = df_test[df_test["fault_mode"] == mode]
        if len(sub) > 0:
            selected.append((mode, sub.iloc[0]))

    prop = HybridPropagator(horizon_min=25.0, dt_min=0.1, n_samples=600, ignore_conveyor_lag=False, seed=2026)
    dc = DeadlineCalculator(default_eps=0.05, seed=2026)
    ev = CounterfactualEvaluator(prop, dc, hard_viol_prob_bound=0.05)
    eng = RecoveryDecisionEngine(propagator=prop, deadline_calc=dc, evaluator=ev, enable_compound_plans=False)

    inference_logs = []
    print("=" * 86)
    print("LIVE END-TO-END CPCR INFERENCE ON REAL UNSEEN UCI AI4I 2020 SENSOR TELEMETRY")
    print("=" * 86)

    for mode, row in selected:
        t0 = time.perf_counter()
        inf = bundle.infer_single(row[ENGINEERED_FEATURES].values, eps=0.05)
        ml_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"\n[SAMPLE UDI={int(row['UDI'])} | Product={row['Product ID']} | True Mode={mode}]\n"
            f"  Raw Sensors   : Air={row['Air temperature [K]']}K, Proc={row['Process temperature [K]']}K, "
            f"RPM={row['Rotational speed [rpm]']}, Torque={row['Torque [Nm]']}Nm, Wear={row['Tool wear [min]']}min\n"
            f"  ML Inference  : P(fault)={inf['fault_probability']:.3f} (Abnormal={inf['abnormal_detected']}), "
            f"Inferred Rate={inf['inferred_rate_mean_upm']:.2f} +/- {inf['inferred_rate_std_upm']:.2f} u/min "
            f"(95% Conformal Lower={inf['conformal_lower_bound_upm']:.2f} u/min) [{ml_ms:.1f} ms]"
        )

        record = {
            "udi": int(row["UDI"]),
            "product_id": str(row["Product ID"]),
            "true_fault_mode": mode,
            "ml_inference": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in inf.items()},
            "ml_latency_ms": round(ml_ms, 2),
        }

        if not inf["abnormal_detected"]:
            print("  CPCR Decision : NORMAL OPERATION — No containment action required.")
            record["cpcr_decision"] = "NORMAL_OPERATION"
            inference_logs.append(record)
            continue

        t1 = time.perf_counter()
        plant = build_worked_example_plant(
            stochastic_delays=True,
            m2_rate_mean=inf["inferred_rate_mean_upm"],
            m2_rate_std=inf["inferred_rate_std_upm"],
            b1_init_occ=8.5,
            air_init_util=83.0 if mode == "PWF" else 70.0,
        )
        rec = eng.run_decision_cycle(plant, initiating_node="M2", relevant_constraint_ids=["C_B1_OVERFLOW"])
        plan_ms = (time.perf_counter() - t1) * 1000.0

        top = rec.ranked_admissible[0] if rec.ranked_admissible else None
        rej = [(r.action_id, r.rejection_reasons) for r in rec.rejected_candidates]
        print(
            f"  CPCR Planning : T_cross(5%)={rec.t_cross_pessimistic_min:.2f} min | Cut={[(c.source_node, c.target_node) for c in rec.cut_elements]} [{plan_ms:.1f} ms]\n"
            f"  Recommended #1: {top.action_id if top else 'SAFE_STATE'} "
            + (f"(latest_start={top.window.latest_start_min:.2f} min, recoverable={top.recoverable})" if top else "")
        )
        for rid, rreasons in rej:
            print(f"  Rejected      : {rid} -> {'; '.join(rreasons)}")

        record["cpcr_latency_ms"] = round(plan_ms, 2)
        record["total_e2e_latency_ms"] = round(ml_ms + plan_ms, 2)
        record["t_cross_pessimistic_min"] = round(rec.t_cross_pessimistic_min, 2)
        record["recommended_top1"] = top.action_id if top else "SAFE_STATE"
        record["recommended_latest_start_min"] = round(top.window.latest_start_min, 2) if top else None
        record["rejected"] = [{"action_id": rid, "reasons": rreasons} for rid, rreasons in rej]
        inference_logs.append(record)

    out_path = root / "results" / "live_inference_demo.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(inference_logs, f, indent=2)
    print(f"\nSaved live inference trace to: {out_path}")


if __name__ == "__main__":
    run_live_inference()
