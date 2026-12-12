"""
Generates 4 Formal Black-and-White Patent Drawing Sheets (300 DPI) complying with
Indian Patent Rules (Rule 15), USPTO (37 CFR 1.84), and PCT (Rule 11.13):
  - FIG. 1 (Sheet 1 of 4): System Architecture (Ref. Numerals 100-122)
  - FIG. 2 (Sheet 2 of 4): 9-Step Decision Cycle & Recoverability Gate Flowchart (200-222)
  - FIG. 3 (Sheet 3 of 4): Action-Specific Windows & Adverse-Outcome Recoverability Trajectories (300-318)
  - FIG. 4 (Sheet 4 of 4): SOTA Technical Effect & Exponential Multi-Event Survival (400-412)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon


def _box(ax, x, y, w, h, text, numeral, lw=1.3, ls="-", fontsize=8.0):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor="white", edgecolor="black", linewidth=lw, linestyle=ls,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="black", family="sans-serif")
    ax.text(x + w - 0.008, y + h - 0.008, str(numeral), ha="right", va="top", fontsize=7.5, fontweight="bold", color="black")


def _diamond(ax, cx, cy, hw, hh, text, numeral, fontsize=7.8):
    pts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    poly = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.4)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="black")
    ax.text(cx + hw * 0.72, cy + hh * 0.65, str(numeral), ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="black")


def _arrow(ax, x1, y1, x2, y2, ls="-", label=None, lx=None, ly=None):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, ls=ls, mutation_scale=11),
    )
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2,
                label, ha="center", va="center", fontsize=7.2, color="black",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))


def draw_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 10.5))  # A4 portrait ratio
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "SHEET 1 OF 4", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.025, "FIG. 1", ha="center", va="bottom", fontsize=11, fontweight="bold")

    # Outer plant & decision-support boundary
    _box(ax, 0.06, 0.85, 0.38, 0.085, "INDUSTRIAL MACHINE NETWORK\n(Machines, Buffers, Conveyors, Utilities)", 100)
    _box(ax, 0.56, 0.85, 0.38, 0.085, "PLC / SCADA HISTORIAN &\nSENSOR TELEMETRY INTERFACE", 102)
    _arrow(ax, 0.44, 0.892, 0.56, 0.892)

    # Layer A & B
    _box(ax, 0.06, 0.71, 0.38, 0.09, "LAYER A: DATA ACQUISITION,\nTIME-ALIGNMENT & QUALITY CHECK\n(Missing / Stale / Skew / Conflict)", 104)
    _box(ax, 0.56, 0.71, 0.38, 0.09, "LAYER B: TYPED TIME-DEPENDENT\nDEPENDENCY GRAPH STORE\n(Capacity, Delay Dist., Activation)", 106)
    _arrow(ax, 0.75, 0.85, 0.75, 0.825)
    _arrow(ax, 0.75, 0.825, 0.25, 0.825)
    _arrow(ax, 0.25, 0.825, 0.25, 0.80)
    _arrow(ax, 0.44, 0.755, 0.56, 0.755)

    # Layer C
    _box(ax, 0.18, 0.57, 0.64, 0.09, "LAYER C: HYBRID CAUSAL-PHYSICAL PROPAGATION ESTIMATOR\n(ML Degradation / Conformal Rate Bounds + Conservation Ensembles -> T_cross Dist.)", 108)
    _arrow(ax, 0.25, 0.71, 0.35, 0.66)
    _arrow(ax, 0.75, 0.71, 0.65, 0.66)

    # Layer D & E side-by-side
    _box(ax, 0.06, 0.42, 0.40, 0.095, "LAYER D: CHANCE-CONSTRAINED\nINTERVENTION-WINDOW CALCULATOR\nlatest_start(a; eps) = Q_eps(T_cross - D(a) - m)", 110)
    _box(ax, 0.54, 0.42, 0.40, 0.095, "LAYER E: CANDIDATE ACTION &\nTIME-EXPANDED MIN-CUT GENERATOR\n(Catalogue + Cut-Derived + Compound Plans)", 112)
    _arrow(ax, 0.36, 0.57, 0.26, 0.515)
    _arrow(ax, 0.64, 0.57, 0.74, 0.515)
    _arrow(ax, 0.54, 0.468, 0.46, 0.468)

    # Layer F
    _box(ax, 0.14, 0.285, 0.72, 0.09, "LAYER F: GRAPH-MUTATING COUNTERFACTUAL EVALUATOR\n(do(action) Edge Activation/Deactivation + Nominal & Adverse-Outcome Scenarios)", 114)
    _arrow(ax, 0.26, 0.42, 0.36, 0.375)
    _arrow(ax, 0.74, 0.42, 0.64, 0.375)

    # Layer G
    _box(ax, 0.14, 0.165, 0.72, 0.085, "LAYER G: HARD-CONSTRAINT FEASIBILITY & RECOVERABILITY GATE\n(Trajectory P(viol) <= alpha  AND  t_detect(a,s) <= latest_start(f | a,s))", 116, lw=1.8)
    _arrow(ax, 0.50, 0.285, 0.50, 0.25)

    # Layer H + Modules I & J
    _box(ax, 0.33, 0.055, 0.34, 0.075, "LAYER H: SAFETY-FIRST RANKING\n& ADVISORY OPERATOR HMI\n(No Direct Control Actuation)", 118)
    _box(ax, 0.04, 0.055, 0.24, 0.075, "MODULE I:\nCHANGE-CONTROLLED\nDELAY LEARNER", 120, ls="--")
    _box(ax, 0.72, 0.055, 0.24, 0.075, "MODULE J:\nSHADOW-MODE\nCONFORMAL CALIBRATOR", 122, ls="--")

    _arrow(ax, 0.50, 0.165, 0.50, 0.13)
    _arrow(ax, 0.33, 0.092, 0.28, 0.092, ls="--")
    _arrow(ax, 0.16, 0.13, 0.16, 0.42, ls="--")
    _arrow(ax, 0.67, 0.092, 0.72, 0.092, ls="--")
    _arrow(ax, 0.84, 0.13, 0.84, 0.57, ls="--")

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def draw_fig2_flowchart(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 10.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "SHEET 2 OF 4", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.025, "FIG. 2", ha="center", va="bottom", fontsize=11, fontweight="bold")

    _box(ax, 0.22, 0.89, 0.56, 0.06, "INGEST TELEMETRY, CHECK DATA QUALITY\n& UPDATE ACTIVE DEPENDENCY GRAPH", 200)
    _diamond(ax, 0.50, 0.81, 0.22, 0.048, "CONFIDENCE\n>= THRESHOLD?", 202)
    _arrow(ax, 0.50, 0.89, 0.50, 0.858)

    _box(ax, 0.20, 0.68, 0.60, 0.06, "INFER ABNORMAL ASSET RATE & CONFORMAL BOUNDS;\nPROPAGATE ENSEMBLE FOR T_cross DISTRIBUTION", 204)
    _arrow(ax, 0.50, 0.762, 0.50, 0.74, label="YES", lx=0.47)

    _box(ax, 0.20, 0.585, 0.60, 0.06, "GENERATE CANDIDATES FROM CATALOGUE +\nTIME-EXPANDED MIN-CUT & COUPLED PLANS", 206)
    _arrow(ax, 0.50, 0.68, 0.50, 0.645)

    _box(ax, 0.20, 0.49, 0.60, 0.06, "COMPUTE CHANCE-CONSTRAINED DEADLINE\nlatest_start(a; eps) FOR EACH CANDIDATE", 208)
    _arrow(ax, 0.50, 0.585, 0.50, 0.55)

    _box(ax, 0.20, 0.395, 0.60, 0.06, "EXECUTE GRAPH-MUTATING COUNTERFACTUAL\n(NOMINAL + ADVERSE-OUTCOME TRAJECTORIES)", 210)
    _arrow(ax, 0.50, 0.49, 0.50, 0.455)

    _diamond(ax, 0.36, 0.305, 0.22, 0.052, "WINDOW OPEN &\nP(HARD VIOL) <= alpha?", 214)
    _arrow(ax, 0.36, 0.395, 0.36, 0.357)

    _diamond(ax, 0.36, 0.185, 0.25, 0.058, "FOR ALL ADVERSE s:\nt_detect(a,s) <= latest_start(f|a,s)\n& POST-FALLBACK SAFE?", 216, fontsize=7.0)
    _arrow(ax, 0.36, 0.253, 0.36, 0.243, label="YES", lx=0.33)

    # Rejection box on right
    _box(ax, 0.70, 0.22, 0.25, 0.10, "REJECT CANDIDATE &\nLOG EXPLICIT REASON\n(Hard Limit / Non-Recov.)", 218)
    _arrow(ax, 0.58, 0.305, 0.70, 0.29, label="NO", lx=0.635, ly=0.315)
    _arrow(ax, 0.61, 0.185, 0.70, 0.24, label="NO", lx=0.655, ly=0.195)

    # Abstention / Safe-state box on top-right
    _box(ax, 0.76, 0.77, 0.20, 0.08, "ABSTAIN / ESCALATE\nTO PRE-APPROVED\nSAFE-STATE", 220, ls="--")
    _arrow(ax, 0.72, 0.81, 0.76, 0.81, label="NO", lx=0.74, ly=0.83)

    # Final output
    _box(ax, 0.16, 0.06, 0.68, 0.065, "LEXICOGRAPHIC SAFETY-FIRST RANKING & OPERATOR HMI OUTPUT\n(Deadlines, Secondary Effects, Verified Fallback, Rejection Reasons)", 222, lw=1.6)
    _arrow(ax, 0.36, 0.127, 0.36, 0.125)
    _arrow(ax, 0.36, 0.127, 0.36, 0.125)
    ax.annotate("", xy=(0.36, 0.125), xytext=(0.36, 0.127), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1))
    _arrow(ax, 0.825, 0.22, 0.68, 0.125, ls="--")

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def draw_fig3_worked_example(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.27, 10.2))
    fig.suptitle("SHEET 3 OF 4", y=0.98, fontsize=9, fontweight="bold")

    # Panel A: Intervention Windows (300)
    actions = ["SLOWDOWN M1 (302)\n[ACCEPTED #1]", "HOLD M1 <= 2m (304)\n[FALLBACK #2]", "ALT ROUTE C2 (306)\n[REJECTED]"]
    ls_vals = [4.5, 7.3, 0.0]
    exec_vals = [4.5, 1.7, 9.0]
    m_vals = [2.0, 2.0, 2.0]
    y = np.arange(len(actions))

    ax1.barh(y, ls_vals, color="white", edgecolor="black", hatch="///", linewidth=1.2, label="Open Window (Latest Start)")
    ax1.barh(y, exec_vals, left=ls_vals, color="#D9D9D9", edgecolor="black", linewidth=1.2, label="Execution Delay (Dec + Act + Resp)")
    ax1.barh(y, m_vals, left=np.array(ls_vals) + np.array(exec_vals), color="white", edgecolor="black", hatch="...", linewidth=1.2, label="Safety Margin (2.0 min)")
    ax1.axvline(11.0, color="black", linestyle="--", linewidth=1.6, label="5th-Pct Limit Crossing (308): 11.0 min")
    ax1.axvline(14.0, color="black", linestyle=":", linewidth=1.3, label="Median Crossing: 14.0 min")
    for i, ls in enumerate(ls_vals):
        ax1.text(ls + 0.18, i, f"{ls:.1f} min", va="center", fontsize=8.5, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(actions, fontsize=8.5)
    ax1.set_xlabel("Time from Abnormal Detection (minutes)", fontsize=9)
    ax1.set_title("(A) Action-Specific Chance-Constrained Windows (300)", fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 15.8)
    ax1.grid(axis="x", linestyle=":", color="gray", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, edgecolor="black")

    # Panel B: Recoverability Trajectories (310-318)
    t = np.linspace(0, 16, 321)
    b1_no = 12.0 + 2.55 * t
    b1_slow_adv = np.where(t <= 4.5, 12.0 + 2.55 * t, 12.0 + 2.55 * 4.5 + 1.55 * (t - 4.5))
    idx_72 = np.argmin(np.abs(t - 7.2))
    b1_slow_fb = np.where(
        t <= 7.2, b1_slow_adv,
        np.where(t <= 9.2, b1_slow_adv[idx_72] - 7.45 * (t - 7.2),
                 b1_slow_adv[idx_72] - 7.45 * 2.0 + 0.55 * (t - 9.2)),
    )
    b1_alt_adv = np.where(t <= 11.7, 12.0 + 2.55 * t, 12.0 + 2.55 * 11.7 - 7.45 * (t - 11.7))

    ax2.plot(t, b1_no, ":", color="black", linewidth=1.2, label="No Action Baseline (312)")
    ax2.plot(t, b1_slow_fb, "-", color="black", linewidth=2.0, label="Slowdown Adverse + Hold Fallback (314) [RECOVERABLE]")
    ax2.plot(t, b1_alt_adv, "--", color="black", linewidth=2.0, label="Alt Route Delayed + Late Fallback (316) [NON-RECOVERABLE]")
    ax2.axhline(40.0, color="black", linestyle="-.", linewidth=1.6, label="Hard Buffer Capacity Limit (310): 40 units")

    ax2.scatter([5.5], [12.0 + 2.55 * 4.5 + 1.55 * 1.0], color="black", marker="o", s=45, zorder=5)
    ax2.annotate("t_detect = 5.5m <= 11.5m\n(314: Fallback in time)", xy=(5.5, 25.0), xytext=(0.8, 30.5),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=8.0)
    ax2.scatter([10.0], [12.0 + 2.55 * 10.0], color="black", marker="x", s=65, zorder=5)
    ax2.annotate("t_detect = 10.0m > 7.3m\n(318: Overflow Violation)", xy=(10.0, 37.5), xytext=(6.0, 42.2),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=8.0)

    ax2.set_xlabel("Time from Detection (minutes)", fontsize=9)
    ax2.set_ylabel("Buffer B1 Occupancy (units)", fontsize=9)
    ax2.set_title("(B) Adverse-Outcome Recoverability Trajectories (310-318)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 48)
    ax2.grid(True, linestyle=":", color="gray", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, edgecolor="black")

    fig.text(0.5, 0.015, "FIG. 3", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.95])
    plt.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def draw_fig4_experimental(out_path: Path, sota_json: Path) -> None:
    data = json.loads(sota_json.read_text(encoding="utf-8"))["sota_comparison"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.27, 10.2))
    fig.suptitle("SHEET 4 OF 4", y=0.98, fontsize=9, fontweight="bold")

    order = [
        ("S1_Reactive_SCADA", "S1\nSCADA"),
        ("S2_Static_Fault_Graph", "S2\nStatic"),
        ("S3_Cascade_Point_Est", "S3\nPoint-Est"),
        ("S4_Det_Digital_Twin", "S4\nDet. Twin"),
        ("S5_RTA_Shielding", "S5\nRTA Shield"),
        ("S6_Full_CPCR_Ours", "S6\nCPCR (406)"),
    ]
    x = np.arange(len(order))
    w = 0.36
    v_rates = [data[k]["hard_violation_rate"] * 100 for k, _ in order]
    d_rates = [data[k]["dead_end_rate"] * 100 for k, _ in order]
    v_lo = [(data[k]["hard_violation_rate"] - data[k]["viol_ci95"][0]) * 100 for k, _ in order]
    v_hi = [(data[k]["viol_ci95"][1] - data[k]["hard_violation_rate"]) * 100 for k, _ in order]

    b1 = ax1.bar(x - w / 2, v_rates, w, yerr=[v_lo, v_hi], capsize=3, color="white", edgecolor="black", hatch="///", linewidth=1.1, label="Hard Physical Violation Rate (402) [95% CI]")
    b2 = ax1.bar(x + w / 2, d_rates, w, color="#CFCFCF", edgecolor="black", linewidth=1.1, label="Non-Recoverable Dead-End Rate (404)")
    for bar, val in zip(b1, v_rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 4.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bar, val in zip(b2, d_rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax1.set_ylabel("Rate Across N=100 Real Episodes (%)")
    ax1.set_title("(A) 6-Way SOTA Head-to-Head Benchmark: AI4I 2020 + NASA C-MAPSS (400)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", linestyle=":", color="gray", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="black")

    # Panel B: Exponential Survival Curve (408-412)
    K = np.arange(1, 21)
    specs = [
        ("S6_Full_CPCR_Ours", "S6: Full CPCR (410, conservative bound)", "-", 2.2, "o", True),
        ("S5_RTA_Shielding", "S5: RTA Shielding (412)", "--", 1.6, "s", False),
        ("S4_Det_Digital_Twin", "S4: Det. Digital Twin / N-1", "-.", 1.6, "^", False),
        ("S3_Cascade_Point_Est", "S3: Cascade + Point-Est", ":", 1.5, "x", False),
    ]
    for sid, lbl, ls, lw, mk, use_lap in specs:
        p_f = data[sid]["hard_violation_rate"]
        p_eff = max(p_f, 0.5 / 101.0) if use_lap else p_f
        surv = ((1.0 - p_eff) ** K) * 100.0
        ax2.plot(K, surv, linestyle=ls, color="black", linewidth=lw, marker=mk, markevery=3, markersize=4.5, label=f"{lbl} (p={p_eff*100:.1f}%)")

    ax2.axvline(10, color="black", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("Number of Consecutive Industrial Fault Events (K)")
    ax2.set_ylabel("Zero-Cascade Survival S(K) (%)")
    ax2.set_title("(B) Multi-Event Shift Survival Curve: S(K) = (1 - p_fail)^K (408)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(1, 20)
    ax2.set_ylim(-2, 105)
    ax2.grid(True, linestyle=":", color="gray", alpha=0.5)
    ax2.legend(loc="center right", fontsize=8.0, frameon=True, edgecolor="black")

    fig.text(0.5, 0.015, "FIG. 4", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.95])
    plt.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "results" / "patent_drawings"
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_fig1_architecture(out_dir / "FIG1_System_Architecture.png")
    draw_fig2_flowchart(out_dir / "FIG2_Decision_Flowchart.png")
    draw_fig3_worked_example(out_dir / "FIG3_Worked_Example_Recoverability.png")
    draw_fig4_experimental(out_dir / "FIG4_Experimental_Technical_Effect.png", root / "results" / "sota_benchmark_100_real.json")
    print(f"Generated 4 formal 300-DPI B&W patent drawing sheets in: {out_dir}")


if __name__ == "__main__":
    main()
