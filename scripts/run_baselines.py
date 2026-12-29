#!/usr/bin/env python3
"""Воспроизведение всех бейзлайнов на бенчмарке Levchenko (2026) со строгим выравниванием OOF-индексов."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.data.loaders import load_levchenko_dataset, make_cv_splits
from src.evaluation.metrics import compute_attribution_metrics
from src.features.delta_metrics import StylometricDeltaModel


def run_delta_cv(df, splits, metric: str, mfw: int, alpha: float) -> Dict[str, object]:
    oof_preds: List[str] = [""] * len(df)
    fold_accs: List[float] = []
    texts = df["text"].tolist()
    authors = df["author"].tolist()

    for tr_idx, va_idx in splits:
        tr_t = [texts[i] for i in tr_idx]
        tr_y = [authors[i] for i in tr_idx]
        va_t = [texts[i] for i in va_idx]
        va_y = [authors[i] for i in va_idx]

        model = StylometricDeltaModel(metric=metric, mfw=mfw, alpha=alpha).fit(tr_t, tr_y)
        preds = model.predict(va_t)
        for orig_i, pred in zip(va_idx, preds):
            oof_preds[orig_i] = pred
        fold_accs.append(compute_attribution_metrics(va_y, preds)["accuracy"])

    metrics = compute_attribution_metrics(authors, oof_preds)
    metrics["std_accuracy"] = float(np.std(fold_accs, ddof=1))
    return {"metrics": metrics, "oof_preds": oof_preds}


def run_char3_svm_cv(df, splits, seed: int) -> Dict[str, object]:
    oof_preds: List[str] = [""] * len(df)
    fold_accs: List[float] = []
    texts = df["text"].tolist()
    authors = df["author"].tolist()

    for tr_idx, va_idx in splits:
        tr_t = [texts[i] for i in tr_idx]
        tr_y = [authors[i] for i in tr_idx]
        va_t = [texts[i] for i in va_idx]
        va_y = [authors[i] for i in va_idx]

        vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 3), max_features=30000, sublinear_tf=True
        )
        X_tr = vec.fit_transform(tr_t)
        X_va = vec.transform(va_t)
        clf = LinearSVC(C=1.0, random_state=seed).fit(X_tr, tr_y)
        preds = clf.predict(X_va).tolist()
        for orig_i, pred in zip(va_idx, preds):
            oof_preds[orig_i] = pred
        fold_accs.append(compute_attribution_metrics(va_y, preds)["accuracy"])

    metrics = compute_attribution_metrics(authors, oof_preds)
    metrics["std_accuracy"] = float(np.std(fold_accs, ddof=1))
    return {"metrics": metrics, "oof_preds": oof_preds}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    df = load_levchenko_dataset(cfg["data"]["levchenko_dir"])
    splits = make_cv_splits(df, n_splits=cfg["cv"]["n_splits"], seed=cfg["seed"])

    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for metric in ["burrows", "cosine", "jensen_shannon", "rank_turbulence"]:
        out = run_delta_cv(df, splits, metric, cfg["features"]["delta_mfw"], cfg["features"]["rtd_alpha"])
        summary[f"delta_{metric}"] = out["metrics"]
        print(f"[BASELINE] delta_{metric}: {out['metrics']}")

    svm_out = run_char3_svm_cv(df, splits, cfg["seed"])
    summary["char3_linear_svm"] = svm_out["metrics"]
    print(f"[BASELINE] char3_linear_svm: {svm_out['metrics']}")

    (results_dir / "baselines_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.save(results_dir / "baseline_char3_svm_oof.npy", np.asarray(svm_out["oof_preds"]))


if __name__ == "__main__":
    main()
