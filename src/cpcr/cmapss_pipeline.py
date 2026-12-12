"""
NASA PCoE C-MAPSS FD001 Multivariate Run-to-Failure Time-Series Pipeline.
Trains an RUL & physical degradation-rate estimator with unit-level (engine-ID)
split-conformal calibration (zero leakage across engines) and evaluates on the
100 completely unseen official NASA test engines (`test_FD001.txt` + `RUL_FD001.txt`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
# Informative non-constant sensors in FD001
INFORMATIVE_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]


def _add_rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    df = df.copy()
    feats = {}
    for s in INFORMATIVE_SENSORS:
        grp = df.groupby("unit")[s]
        feats[f"{s}_rmean"] = grp.transform(lambda x: x.rolling(window, min_periods=1).mean())
        feats[f"{s}_rstd"] = grp.transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0.0))
    return pd.concat([df, pd.DataFrame(feats, index=df.index)], axis=1)


def rul_to_effective_rate(rul: np.ndarray) -> np.ndarray:
    """
    Map engine Remaining Useful Life (cycles, clipped at 125) to an equivalent
    industrial asset effective processing rate (units/min, nominal = 10.0 u/min).
    Healthy (RUL >= 100): ~9.8-10.0 u/min; severe degradation (RUL <= 25): ~6.8-7.8 u/min.
    """
    rul_c = np.clip(rul, 0.0, 125.0)
    # Smooth physical degradation curve as RUL drops below 100
    deg = np.maximum(0.0, (100.0 - rul_c) / 100.0) ** 1.25
    return np.clip(10.0 - 2.9 * deg, 6.5, 10.0)


def load_and_evaluate_cmapss(cmapss_dir: Path, seed: int = 2026) -> Tuple[pd.DataFrame, Dict]:
    """
    Load NASA C-MAPSS FD001, train on 80 train engines, split-conformal calibrate on
    20 held-out train engines, and evaluate on all 100 unseen official test engines.
    """
    train_p = cmapss_dir / "train_FD001.txt"
    test_p = cmapss_dir / "test_FD001.txt"
    rul_p = cmapss_dir / "RUL_FD001.txt"

    train_df = pd.read_csv(train_p, sep=r"\s+", header=None, names=COLS)
    test_df = pd.read_csv(test_p, sep=r"\s+", header=None, names=COLS)
    true_rul_test = pd.read_csv(rul_p, sep=r"\s+", header=None, names=["RUL"])["RUL"].values

    # Compute piecewise-linear RUL (standard C-MAPSS cap at 125 cycles) on train
    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df = train_df.assign(RUL=np.clip(max_cycles - train_df["cycle"], 0, 125))

    train_df = _add_rolling_features(train_df)
    test_df = _add_rolling_features(test_df)

    feat_cols = INFORMATIVE_SENSORS + [f"{s}_rmean" for s in INFORMATIVE_SENSORS] + [f"{s}_rstd" for s in INFORMATIVE_SENSORS]

    # Strict unit-level split: units 1..80 train, units 81..100 calibration (zero engine leakage)
    tr_mask = train_df["unit"] <= 80
    cal_mask = train_df["unit"] > 80

    X_tr, y_tr = train_df.loc[tr_mask, feat_cols].values, train_df.loc[tr_mask, "RUL"].values
    X_cal, y_cal = train_df.loc[cal_mask, feat_cols].values, train_df.loc[cal_mask, "RUL"].values

    # Last-cycle snapshot of each of the 100 unseen official test engines
    test_last = test_df.groupby("unit", as_index=False).last()
    X_te = test_last[feat_cols].values
    y_te = np.clip(true_rul_test, 0, 125)

    rf = RandomForestRegressor(n_estimators=100, max_depth=14, random_state=seed, n_jobs=-1)
    rf.fit(X_tr, y_tr)

    cal_pred_rul = rf.predict(X_cal)
    te_pred_rul = rf.predict(X_te)

    # Convert to effective processing rate & compute split-conformal one-sided safety quantiles
    cal_true_rate = rul_to_effective_rate(y_cal)
    cal_pred_rate = rul_to_effective_rate(cal_pred_rul)
    te_true_rate = rul_to_effective_rate(y_te)
    te_pred_rate = rul_to_effective_rate(te_pred_rul)

    # One-sided safety score: pred_rate - true_rate (positive = optimistic over-estimation)
    cal_scores = cal_pred_rate - cal_true_rate
    n_cal = len(cal_scores)

    conformal_cov = {}
    q_05 = 0.35
    for eps in (0.05, 0.10, 0.20):
        level = min(1.0, np.ceil((n_cal + 1) * (1.0 - eps)) / n_cal)
        q_eps = float(max(0.05, np.quantile(cal_scores, level, method="higher")))
        if abs(eps - 0.05) < 1e-4:
            q_05 = q_eps
        cov = float(np.mean(te_true_rate >= (te_pred_rate - q_eps)))
        conformal_cov[str(eps)] = {
            "target_coverage": round(1.0 - eps, 4),
            "empirical_test_coverage": round(cov, 4),
            "conformal_half_width_upm": round(q_eps, 4),
        }

    # Build per-engine test table
    z_95 = 1.64485
    rate_std_est = max(q_05 / z_95, 0.22)
    test_summary = pd.DataFrame({
        "unit": test_last["unit"].values,
        "true_rul": y_te,
        "pred_rul": te_pred_rul,
        "true_rate_upm": te_true_rate,
        "pred_rate_upm": te_pred_rate,
        "inferred_rate_std_upm": np.full(len(y_te), rate_std_est),
    })

    metrics = {
        "dataset_name": "NASA PCoE C-MAPSS FD001 Turbofan Run-to-Failure",
        "train_sha256": hashlib.sha256(train_p.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_p.read_bytes()).hexdigest(),
        "train_engines": 80,
        "calibration_engines": 20,
        "test_engines": 100,
        "test_rul_rmse_cycles": round(float(root_mean_squared_error(y_te, te_pred_rul)), 2),
        "test_rul_mae_cycles": round(float(mean_absolute_error(y_te, te_pred_rul)), 2),
        "test_rate_mae_upm": round(float(mean_absolute_error(te_true_rate, te_pred_rate)), 4),
        "conformal_test_coverage": conformal_cov,
    }
    return test_summary, metrics
