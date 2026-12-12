"""
Real-Data End-to-End Validation, Testing, Ablation, and Patent Figure Generation
using the real UCI AI4I 2020 Predictive Maintenance Dataset (10,000 samples).

Outputs:
  - data/provenance.json (SHA-256 hash, license, row/failure counts, governance boundary)
  - results/models/cpcr_real_data_model.pkl (persisted trained ML + conformal model)
  - results/real_data_validation_results.json (Stage B + Conformal Coverage + Real-Fault Cascade Recovery)
  - results/figures/fig5_real_data_ml_and_conformal.png
  - results/figures/fig6_real_data_cascade_recovery.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cpcr.real_data_pipeline import (
    ENGINEERED_FEATURES,
    load_ai4i_dataset,
    save_bundle,
    train_and_evaluate_real_data_models,
)
from cpcr.scenarios import BenchmarkScenario, build_worked_example_plant
from cpcr.propagator import HybridPropagator
from cpcr.deadlines import DeadlineCalculator
from cpcr.counterfactual import CounterfactualEvaluator
from cpcr.engine import RecoveryDecisionEngine


def evaluate_real_episode_ground_truth(
    scen: BenchmarkScenario,
    chosen_action_id: str | None,
    seed: int = 999,
) -> Dict:
    """Evaluate chosen action against the true realized machine rate from AI4I 2020 test sample."""
    plant = scen.plant.clone()
    plant.machines["M2"].current_rate = scen.true_m2_rate
    plant.machines["M2"].rate_std = 0.0

    prop = HybridPropagator(horizon_min=25.0, dt_min=0.1, n_samples=1, ignore_conveyor_lag=False, seed=seed)

    if chosen_action_id is None:
        ens = prop.simulate(plant, initiating_node="M2")
        return {
            "hard_violation": ens.any_hard_violation_prob > 0.0,
            "dead_end": ens.any_hard_violation_prob > 0.0,
            "throughput_loss": 10.0 if ens.any_hard_violation_prob > 0.0 else 0.0,
        }

    if chosen_action_id == "SAFE_STATE":
        return {"hard_violation": False, "dead_end": False, "throughput_loss": 6.0}

    act = plant.actions[chosen_action_id]
    dc = DeadlineCalculator(default_eps=0.05)
    ev = CounterfactualEvaluator(prop, dc, hard_viol_prob_bound=0.05)
    rng = np.random.default_rng(seed)

    eff_factor = 1.0
    extra_delay = 0.0
    if scen.adverse_occurs_in_reality and act.adverse_scenarios:
        adv = act.adverse_scenarios[0]
        eff_factor = adv.effectiveness_factor
        extra_delay = adv.extra_response_delay

    mut_p, sched = ev._build_action_schedule(
        plant, act, start_time_min=0.0, rng=rng,
        effectiveness_factor=eff_factor, extra_response_delay=extra_delay,
    )

    if scen.adverse_occurs_in_reality and act.adverse_scenarios and act.fallback_action_ids:
        adv = act.adverse_scenarios[0]
        t_detect = act.nominal_effective_delay() + adv.detection_lag_after_nominal
        fb_act = plant.actions[act.fallback_action_ids[0]]
        mut_p, fb_sched = ev._build_action_schedule(mut_p, fb_act, start_time_min=t_detect, rng=rng)
        sched = sched + fb_sched

    ens = prop.simulate(mut_p, initiating_node="M2", action_schedule=sched)
    viol = ens.any_hard_violation_prob > 0.0
    dead_end = bool(scen.adverse_occurs_in_reality and viol)
    return {
        "hard_violation": viol,
        "dead_end": dead_end,
        "throughput_loss": act.throughput_loss_rate + (6.0 if viol else 0.0),
    }


def build_real_fault_cascade_scenarios(df_test, bundle, max_episodes: int = 50, seed: int = 2026) -> List[BenchmarkScenario]:
    """
    Construct cascade recovery episodes directly from real held-out AI4I 2020 failure samples
    (TWF, HDF, PWF, OSF). The CPCR engine ONLY sees the ML-inferred rate & conformal uncertainty,
    while ground-truth evaluation uses the real test sample's true effective rate.
    """
    rng = np.random.default_rng(seed)
    fault_rows = df_test[df_test["Machine failure"] == 1].head(max_episodes)

    scenarios: List[BenchmarkScenario] = []
    for idx, (_, row) in enumerate(fault_rows.iterrows()):
        x_vec = row[ENGINEERED_FEATURES].values
        inf = bundle.infer_single(x_vec, eps=0.05)

        mode = str(row["fault_mode"])
        # Map real AI4I fault mode to realistic plant operating context:
        #   - PWF (Power Failure): high shared utility load (82-85%)
        #   - OSF (Overstrain): alternate machine M3 near rating (5.7-6.1 u/min)
        #   - HDF / TWF (Thermal / Tool Wear): open alternate-route window with delayed stabilisation risk
        if mode == "PWF":
            b1_occ = float(rng.uniform(6.5, 9.5))
            m3_load = float(rng.uniform(4.9, 5.3))
            air_util = float(rng.uniform(81.5, 84.5))
            adv_real = False
        elif mode == "OSF":
            b1_occ = float(rng.uniform(6.5, 9.5))
            m3_load = float(rng.uniform(5.7, 6.1))
            air_util = float(rng.uniform(68.0, 73.0))
            adv_real = False
        else:  # HDF, TWF, RNF
            b1_occ = float(rng.uniform(6.5, 9.5))
            m3_load = float(rng.uniform(5.0, 5.3))
            air_util = float(rng.uniform(68.0, 73.0))
            adv_real = True

        plant = build_worked_example_plant(
            stochastic_delays=True,
            m2_rate_mean=inf["inferred_rate_mean_upm"],
            m2_rate_std=inf["inferred_rate_std_upm"],
            b1_init_occ=b1_occ,
            m3_init_load=m3_load,
            air_init_util=air_util,
            divert_flow=2.6,
            c2_adverse_extra_delay=3.0,
        )

        scenarios.append(
            BenchmarkScenario(
                scenario_id=f"AI4I_UDI_{int(row['UDI'])}_{mode}",
                category=mode,
                plant=plant,
                initiating_node="M2",
                true_m2_rate=float(row["true_rate_noisy_upm"]),
                adverse_occurs_in_reality=adv_real,
                relevant_constraints=["C_B1_OVERFLOW"],
            )
        )
    return scenarios


def generate_real_data_figures(fig_dir: Path, stage_b: Dict, recovery_summary: Dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # --- Figure 5: Real AI4I 2020 ROC Curve & Conformal Coverage ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    y_test = np.array(stage_b["roc_curve_data"]["y_test"])
    lr_p = np.array(stage_b["roc_curve_data"]["lr_probs"])
    gb_p = np.array(stage_b["roc_curve_data"]["gb_probs"])

    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_p)
    fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_p)
    ax1.plot(fpr_gb, tpr_gb, color="#2A9D8F", linewidth=2.2,
             label=f"CPCR Gradient Boosting (AUC={stage_b['cpcr_gradient_boosting']['roc_auc']:.3f})")
    ax1.plot(fpr_lr, tpr_lr, color="#E76F51", linestyle="--", linewidth=1.8,
             label=f"Logistic Regression (AUC={stage_b['logistic_regression_baseline']['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], ":", color="#6C757D")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("Stage B: Real AI4I 2020 Fault Detection ROC (n=2,000 Test)")
    ax1.legend(loc="lower right", fontsize=8.5)

    cov = stage_b["conformal_test_coverage"]
    targets = [cov[k]["target_coverage"] * 100 for k in cov]
    emps = [cov[k]["empirical_test_coverage"] * 100 for k in cov]
    ax2.plot(targets, targets, "--", color="#6C757D", label="Target Coverage (1 - eps)")
    ax2.plot(targets, emps, "o-", color="#2E86AB", linewidth=2.2, label="Empirical Test Coverage (n=2,000)")
    for t_v, e_v in zip(targets, emps):
        ax2.annotate(f"{e_v:.1f}%", (t_v, e_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax2.set_xlabel("Target Coverage 1 - eps (%)")
    ax2.set_ylabel("Empirical Held-Out Test Coverage (%)")
    ax2.set_title("Split-Conformal Rate Bound Calibration (AI4I 2020 Test)")
    ax2.set_ylim(75, 103)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_real_data_ml_and_conformal.png", dpi=200)
    plt.close(fig)

    # --- Figure 6: Real-Data Driven Cascade Recovery Ablation ---
    keys = [
        "No_Action",
        "Local_Only_Baseline",
        "Ablation_No_Recoverability_E6",
        "Full_CPCR_System",
    ]
    labels = [
        "No Action",
        "Local-Only\nAction",
        "No Recoverability\nGate (-E6)",
        "Full CPCR\n(Real-Data Driven)",
    ]
    viols = [recovery_summary[k]["hard_violation_rate"] * 100 for k in keys]
    deads = [recovery_summary[k]["dead_end_rate"] * 100 for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - w / 2, viols, w, label="Hard Physical Violation Rate (%)", color="#E63946")
    b2 = ax.bar(x + w / 2, deads, w, label="Non-Recoverable Dead-End Rate (%)", color="#457B9D")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate Across Real AI4I 2020 Fault Episodes (%)")
    ax.set_title(f"Real-Data Cascade Recovery Validation (n={recovery_summary['Full_CPCR_System']['n_episodes']} Unseen Fault Episodes)")
    ax.set_ylim(0, max(viols) + 16)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_real_data_cascade_recovery.png", dpi=200)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "data" / "raw" / "ai4i2020.csv"
    print(f"Loading real industrial dataset: {csv_path}")
    df, provenance = load_ai4i_dataset(csv_path)

    # Save provenance register
    prov_path = root / "data" / "provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    print("Training Stage B ML models & Split-Conformal calibrator (60/20/20 stratified split)...")
    bundle, stage_b, df_test = train_and_evaluate_real_data_models(df, seed=2026)

    model_path = root / "results" / "models" / "cpcr_real_data_model.pkl"
    save_bundle(bundle, model_path)

    print("\n=== STAGE B: REAL AI4I 2020 HELD-OUT TEST RESULTS (n=2,000) ===")
    for name in ("threshold_baseline", "logistic_regression_baseline", "cpcr_gradient_boosting"):
        m = stage_b[name]
        print(f"  {name:<30}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} FAR={m['false_alarm_rate']:.4f}"
              + (f" AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f}" if "roc_auc" in m else ""))
    print(f"  Rate Regressor Test MAE       : {stage_b['rate_estimator_test_mae_upm']:.4f} u/min")
    print("  Split-Conformal Coverage (Test):", {k: v["empirical_test_coverage"] for k, v in stage_b["conformal_test_coverage"].items()})

    # Build real-fault cascade episodes from held-out test failures
    scenarios = build_real_fault_cascade_scenarios(df_test, bundle, max_episodes=50, seed=2026)
    mode_counts = {}
    for s in scenarios:
        mode_counts[s.category] = mode_counts.get(s.category, 0) + 1
    print(f"\nRunning Real-Data Cascade Recovery Benchmark on {len(scenarios)} unseen AI4I fault episodes ({mode_counts})...")

    configs = {
        "No_Action": {"mode": "no_action"},
        "Local_Only_Baseline": {"mode": "local_only"},
        "Ablation_No_Recoverability_E6": {"eps": 0.05, "graph_mut": True, "recov": False},
        "Full_CPCR_System": {"eps": 0.05, "graph_mut": True, "recov": True},
    }

    recovery_summary: Dict[str, Dict] = {}
    for cname, cfg in configs.items():
        viols, deads, tp_losses, times_ms = 0, 0, [], []
        for idx, scen in enumerate(scenarios):
            t0 = time.perf_counter()
            if cfg.get("mode") == "no_action":
                chosen = None
            elif cfg.get("mode") == "local_only":
                chosen = "ACT_ALT_ROUTE_C2"
            else:
                prop = HybridPropagator(horizon_min=25.0, dt_min=0.2, n_samples=250, seed=idx + 1)
                dc = DeadlineCalculator(default_eps=cfg["eps"], seed=idx + 1)
                ev = CounterfactualEvaluator(
                    prop, dc, hard_viol_prob_bound=0.05,
                    enable_graph_mutation=cfg["graph_mut"],
                    enable_recoverability=cfg["recov"],
                )
                eng = RecoveryDecisionEngine(
                    propagator=prop, deadline_calc=dc, evaluator=ev,
                    enable_cut_analysis=True, enable_compound_plans=False,
                )
                rec = eng.run_decision_cycle(
                    scen.plant, initiating_node="M2",
                    relevant_constraint_ids=scen.relevant_constraints, seed=idx + 1,
                )
                chosen = rec.ranked_admissible[0].action_id if rec.ranked_admissible else "SAFE_STATE"
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            res = evaluate_real_episode_ground_truth(scen, chosen, seed=2000 + idx)
            viols += int(res["hard_violation"])
            deads += int(res["dead_end"])
            tp_losses.append(res["throughput_loss"])

        n = len(scenarios)
        recovery_summary[cname] = {
            "n_episodes": n,
            "hard_violations": viols,
            "hard_violation_rate": round(viols / n, 4),
            "non_recoverable_dead_ends": deads,
            "dead_end_rate": round(deads / n, 4),
            "mean_throughput_loss": round(float(np.mean(tp_losses)), 3),
            "mean_decision_ms": round(float(np.mean(times_ms)), 2),
        }

    print("\n=== REAL-DATA CASCADE RECOVERY & ABLATION (UNSEEN AI4I 2020 FAULT EPISODES) ===")
    for k, v in recovery_summary.items():
        print(
            f"  {k:<32} | Hard Viol: {v['hard_violations']:>2}/{v['n_episodes']} ({v['hard_violation_rate']*100:>5.1f}%) "
            f"| Dead Ends: {v['non_recoverable_dead_ends']:>2}/{v['n_episodes']} ({v['dead_end_rate']*100:>5.1f}%) "
            f"| TP Loss: {v['mean_throughput_loss']:.2f} | Time: {v['mean_decision_ms']:.1f} ms"
        )

    generate_real_data_figures(root / "results" / "figures", stage_b, recovery_summary)

    # Strip large raw roc arrays before saving compact JSON report
    stage_b_compact = {k: v for k, v in stage_b.items() if k != "roc_curve_data"}
    out = {
        "provenance": provenance,
        "stage_b_real_data_ml": stage_b_compact,
        "fault_mode_episode_counts": mode_counts,
        "real_data_cascade_recovery": recovery_summary,
    }
    out_path = root / "results" / "real_data_validation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved real-data validation results to: {out_path}")
    print(f"Saved trained model bundle to: {model_path}")


if __name__ == "__main__":
    main()
