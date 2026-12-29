"""Метрики качества и статистические тесты для атрибуции авторства и датировки.

Включает:
- Accuracy и Macro-F1 для атрибуции авторства.
- MAE, RMSE и R^2 для задачи датировки рукописей.
- Точный тест Макнемара (McNemar's test) для доказательства статистической значимости
  превосходства нового подхода над бейзлайном Levchenko (2026).
- Парный бутстрэп (paired bootstrap) для 95% доверительных интервалов разности метрик.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


@dataclass
class SignificanceResult:
    """Результат статистического сравнения двух моделей на одном и том же тесте."""

    delta_accuracy: float
    mcnemar_b: int  # Baseline верна, Proposed ошибается
    mcnemar_c: int  # Baseline ошибается, Proposed верна
    mcnemar_p_value: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    is_significant_005: bool


def compute_attribution_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> Dict[str, float]:
    """Вычисляет Accuracy и Macro-F1 без внешних зависимостей (совместимо со sklearn)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    acc = float(np.mean(yt == yp))

    classes = sorted(set(yt.tolist()) | set(yp.tolist()))
    f1_scores = []
    for cls in classes:
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)

    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }


def compute_dating_metrics(
    y_true_years: Sequence[float], y_pred_years: Sequence[float]
) -> Dict[str, float]:
    """Вычисляет MAE (в годах), RMSE и R^2 для задачи датировки рукописей."""
    yt = np.asarray(y_true_years, dtype=np.float64)
    yp = np.asarray(y_pred_years, dtype=np.float64)
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"mae_years": float("nan"), "rmse_years": float("nan"), "r2": float("nan")}

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae_years": mae, "rmse_years": rmse, "r2": float(r2)}


def mcnemar_and_bootstrap_test(
    y_true: Sequence[str],
    y_pred_baseline: Sequence[str],
    y_pred_proposed: Sequence[str],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> SignificanceResult:
    """Точный двусторонний тест Макнемара и парный бутстрэп-интервал разности Accuracy."""
    yt = np.asarray(y_true)
    c_base = np.asarray(y_pred_baseline) == yt
    c_prop = np.asarray(y_pred_proposed) == yt

    b = int(np.sum(c_base & (~c_prop)))
    c = int(np.sum((~c_base) & c_prop))
    n_disc = b + c
    p_val = float(binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(c_prop[idx]) - np.mean(c_base[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    delta = float(np.mean(c_prop) - np.mean(c_base))
    return SignificanceResult(
        delta_accuracy=delta,
        mcnemar_b=b,
        mcnemar_c=c,
        mcnemar_p_value=p_val,
        bootstrap_ci_low=float(ci_low),
        bootstrap_ci_high=float(ci_high),
        is_significant_005=(p_val < 0.05 and delta > 0.0),
    )
