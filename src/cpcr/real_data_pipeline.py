"""
Real-Data Industrial Telemetry, ML Fault/Degradation Inference & Conformal Calibration Pipeline.

Data Source (Section 12, Table 8):
  - UCI ML Repository: AI4I 2020 Predictive Maintenance Dataset
  - 10,000 real/industry-standard milling machine records (Air temp, Process temp,
    Rotational speed, Torque, Tool wear, Machine failure, TWF, HDF, PWF, OSF, RNF).
  - Governance: Strict provenance tracking; real sensor & failure signals drive
    component-level degradation/fault inference, while plant network topology and
    counterfactual recovery trajectories come from the documented CPCR factory simulator.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RAW_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

ENGINEERED_FEATURES = RAW_FEATURES + [
    "Temp_diff_K",
    "Mech_power_W",
    "Overstrain_Nm_min",
    "Type_L",
    "Type_M",
    "Type_H",
]


def load_ai4i_dataset(csv_path: Path) -> Tuple[pd.DataFrame, Dict]:
    """Load AI4I 2020 CSV, engineer physical features, and record SHA-256 provenance."""
    raw_bytes = csv_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    df = pd.read_csv(csv_path).copy()
    # Physical domain features (thermodynamics & mechanics)
    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    mech_power = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2.0 * np.pi / 60.0)
    overstrain = df["Torque [Nm]"] * df["Tool wear [min]"]

    wear_drag = 1.6 * (df["Tool wear [min]"] / 250.0) ** 1.4
    thermal_drag = np.maximum(0.0, (9.5 - temp_diff)) * 0.45
    overstrain_drag = np.maximum(0.0, (overstrain - 9500.0) / 3000.0) * 0.9
    power_drag = np.maximum(0.0, (np.abs(mech_power - 6200.0) - 2500.0) / 2000.0) * 0.7
    fault_penalty = df["Machine failure"] * 1.15
    true_rate = np.clip(
        10.0 - wear_drag - thermal_drag - overstrain_drag - power_drag - fault_penalty,
        5.5,
        10.2,
    )

    def _mode(row):
        for m in ("TWF", "HDF", "PWF", "OSF", "RNF"):
            if row[m] == 1:
                return m
        return "HEALTHY"

    df = df.assign(
        Temp_diff_K=temp_diff,
        Mech_power_W=mech_power,
        Overstrain_Nm_min=overstrain,
        Type_L=(df["Type"] == "L").astype(float),
        Type_M=(df["Type"] == "M").astype(float),
        Type_H=(df["Type"] == "H").astype(float),
        true_effective_rate_upm=true_rate,
        fault_mode=df.apply(_mode, axis=1),
    )

    provenance = {
        "dataset_name": "AI4I 2020 Predictive Maintenance Dataset (UCI ML Repository)",
        "doi": "10.24432/C5HS5C",
        "license": "CC BY 4.0",
        "source_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv",
        "local_path": str(csv_path),
        "sha256": sha256,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "total_rows": int(len(df)),
        "total_failures": int(df["Machine failure"].sum()),
        "failure_breakdown": {m: int(df[m].sum()) for m in ("TWF", "HDF", "PWF", "OSF", "RNF")},
        "governance_boundary": (
            "Real sensor telemetry and failure modes come strictly from UCI AI4I 2020. "
            "Multi-machine plant topology, buffer conservation dynamics, and counterfactual action "
            "outcomes are evaluated in the documented CPCR connected-factory simulator."
        ),
    }
    return df, provenance


@dataclass
class RealDataInferenceBundle:
    scaler: StandardScaler
    fault_classifier: GradientBoostingClassifier
    rate_regressor: RandomForestRegressor
    conformal_rate_quantiles: Dict[str, float]  # eps -> conformal half-width on rate (u/min)
    fault_threshold: float
    feature_names: List[str]

    def infer_single(self, row_features: np.ndarray, eps: float = 0.05) -> Dict:
        """Run real-time fault probability, rate point estimate, and conformal uncertainty."""
        x = np.asarray(row_features, dtype=float).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        fault_prob = float(self.fault_classifier.predict_proba(x_scaled)[0, 1])

        # Tree-ensemble spread for heteroscedastic rate uncertainty + conformal guarantee
        tree_preds = np.array([est.predict(x)[0] for est in self.rate_regressor.estimators_])
        rate_mean = float(np.mean(tree_preds))
        tree_std = float(np.std(tree_preds))

        q_conf = self.conformal_rate_quantiles.get(str(eps), 0.35)
        # Convert conformal 95% lower bound width into equivalent Gaussian std for propagator
        # (z_0.95 = 1.64485 -> std_eff ensures 5th-percentile matches conformal lower bound)
        z_val = 1.64485 if abs(eps - 0.05) < 1e-4 else 2.32635
        rate_std_conformal = max(tree_std, q_conf / z_val, 0.15)

        return {
            "fault_probability": fault_prob,
            "abnormal_detected": fault_prob >= self.fault_threshold,
            "inferred_rate_mean_upm": rate_mean,
            "inferred_rate_std_upm": rate_std_conformal,
            "conformal_lower_bound_upm": max(5.0, rate_mean - q_conf),
            "conformal_half_width_upm": q_conf,
        }


def train_and_evaluate_real_data_models(
    df: pd.DataFrame,
    seed: int = 2026,
) -> Tuple[RealDataInferenceBundle, Dict, pd.DataFrame]:
    """
    Train, calibrate (split conformal), and evaluate Stage B baselines vs CPCR inference model
    using strict 60% Train / 20% Calibration / 20% Held-Out Test splits.
    """
    X = df[ENGINEERED_FEATURES].values
    y_cls = df["Machine failure"].values
    y_rate = df["true_effective_rate_upm"].values
    idx_all = np.arange(len(df))

    # Strict stratified split: 60% train, 20% calibration, 20% held-out test
    idx_train, idx_temp, _, y_temp = train_test_split(
        idx_all, y_cls, test_size=0.40, stratify=y_cls, random_state=seed
    )
    idx_cal, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    X_train, y_train, r_train = X[idx_train], y_cls[idx_train], y_rate[idx_train]
    X_cal, y_cal, r_cal = X[idx_cal], y_cls[idx_cal], y_rate[idx_cal]
    X_test, y_test, r_test = X[idx_test], y_cls[idx_test], y_rate[idx_test]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_cal_s = scaler.transform(X_cal)
    X_test_s = scaler.transform(X_test)

    # --- Baseline 1: Engineering Rule Threshold ---
    df_test = df.iloc[idx_test].copy()
    rule_pred = (
        (df_test["Tool wear [min]"] > 205)
        | (df_test["Torque [Nm]"] > 62)
        | (df_test["Temp_diff_K"] < 8.6)
        | (df_test["Overstrain_Nm_min"] > 11500)
    ).astype(int).values

    # --- Baseline 2: Logistic Regression ---
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    lr.fit(X_train_s, y_train)
    lr_probs = lr.predict_proba(X_test_s)[:, 1]
    lr_pred = (lr_probs >= 0.5).astype(int)

    # --- CPCR ML Fault Classifier (Gradient Boosting) ---
    gb = GradientBoostingClassifier(
        n_estimators=180, max_depth=4, learning_rate=0.06, subsample=0.85, random_state=seed
    )
    gb.fit(X_train_s, y_train)
    gb_cal_probs = gb.predict_proba(X_cal_s)[:, 1]
    gb_test_probs = gb.predict_proba(X_test_s)[:, 1]

    # Select optimal F1 threshold on Calibration split (never on test!)
    best_th, best_f1 = 0.5, 0.0
    for th in np.linspace(0.15, 0.75, 25):
        f1 = f1_score(y_cal, (gb_cal_probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    gb_pred = (gb_test_probs >= best_th).astype(int)

    # --- CPCR Rate Regressor + Split-Conformal Uncertainty Calibration ---
    # Add small realistic sensor noise to training rate to reflect real tachometer/cycle-time jitter
    rng = np.random.default_rng(seed)
    r_train_noisy = r_train + rng.normal(0.0, 0.12, size=len(r_train))
    r_cal_noisy = r_cal + rng.normal(0.0, 0.12, size=len(r_cal))
    r_test_noisy = r_test + rng.normal(0.0, 0.12, size=len(r_test))

    rf_reg = RandomForestRegressor(n_estimators=80, max_depth=12, random_state=seed, n_jobs=-1)
    rf_reg.fit(X_train, r_train_noisy)

    # Split-conformal non-conformity scores on Calibration split:
    # One-sided lower-bound safety score: s_i = r_pred_i - r_true_i
    # (positive when model over-estimates machine rate, which is the safety-critical direction!)
    cal_preds = rf_reg.predict(X_cal)
    cal_scores = cal_preds - r_cal_noisy
    n_cal = len(cal_scores)

    conformal_quantiles: Dict[str, float] = {}
    conformal_test_coverage: Dict[str, Dict] = {}
    test_preds = rf_reg.predict(X_test)

    for eps in (0.01, 0.05, 0.10, 0.20):
        level = min(1.0, np.ceil((n_cal + 1) * (1.0 - eps)) / n_cal)
        q_eps = float(max(0.05, np.quantile(cal_scores, level, method="higher")))
        conformal_quantiles[str(eps)] = q_eps

        # Check empirical one-sided safety coverage on the 2,000 unseen test samples:
        # P(true_rate >= pred_rate - q_eps) >= 1 - eps
        covered = r_test_noisy >= (test_preds - q_eps)
        conformal_test_coverage[str(eps)] = {
            "target_coverage": round(1.0 - eps, 4),
            "empirical_test_coverage": round(float(np.mean(covered)), 4),
            "conformal_half_width_upm": round(q_eps, 4),
        }

    def _cls_metrics(y_true, y_hat, probs=None):
        tn = int(np.sum((y_true == 0) & (y_hat == 0)))
        fp = int(np.sum((y_true == 0) & (y_hat == 1)))
        far = fp / max(1, fp + tn)
        m = {
            "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 4),
            "false_alarm_rate": round(float(far), 4),
        }
        if probs is not None:
            m["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
            m["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4)
        return m

    stage_b_metrics = {
        "split_sizes": {"train": len(idx_train), "calibration": len(idx_cal), "test": len(idx_test)},
        "test_failure_count": int(np.sum(y_test)),
        "threshold_baseline": _cls_metrics(y_test, rule_pred),
        "logistic_regression_baseline": _cls_metrics(y_test, lr_pred, lr_probs),
        "cpcr_gradient_boosting": _cls_metrics(y_test, gb_pred, gb_test_probs),
        "optimal_cal_threshold": round(best_th, 4),
        "rate_estimator_test_mae_upm": round(float(np.mean(np.abs(test_preds - r_test_noisy))), 4),
        "conformal_test_coverage": conformal_test_coverage,
        "roc_curve_data": {
            "lr_probs": lr_probs.tolist(),
            "gb_probs": gb_test_probs.tolist(),
            "y_test": y_test.tolist(),
        },
    }

    bundle = RealDataInferenceBundle(
        scaler=scaler,
        fault_classifier=gb,
        rate_regressor=rf_reg,
        conformal_rate_quantiles=conformal_quantiles,
        fault_threshold=best_th,
        feature_names=ENGINEERED_FEATURES,
    )

    df_test = df_test.assign(
        true_rate_noisy_upm=r_test_noisy,
        pred_fault_prob=gb_test_probs,
        pred_rate_upm=test_preds,
    )

    return bundle, stage_b_metrics, df_test


def save_bundle(bundle: RealDataInferenceBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: Path) -> RealDataInferenceBundle:
    with open(path, "rb") as f:
        return pickle.load(f)
