"""Обучение и честная 5-fold OOF-оценка гибридного пайплайна, абляций и HTR-робастности."""

#$env:PYTHONPATH = "."
#python scripts/run_proposed.py --config configs/experiment_config.yaml --use-neural --backbone gemma-4-e2b --clean-only

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.special import log_softmax

from src.data.htr_noise import CyrillicHTRNoiseGenerator
from src.data.loaders import load_levchenko_dataset, load_precomputed_embeddings, make_cv_splits
from src.evaluation.metrics import compute_attribution_metrics, compute_dating_metrics, mcnemar_and_bootstrap_test
from src.models.neural_contrastive import  MultiTaskStylometryEncoder, NeuralConfig, resolve_backbone
from src.models.stacking_ensemble import HybridStylometryStacker, StackingConfig


class _TeeStdout:
    """Дублирует print() одновременно в консоль и в .log файл (без прогресс-баров tqdm)."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._terminal = sys.stdout
        self._file = log_path.open("a", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._terminal.write(msg)
        self._file.write(msg)
        self._file.flush()
        return len(msg)

    def flush(self) -> None:
        self._terminal.flush()
        self._file.flush()

    def isatty(self) -> bool:
        return self._terminal.isatty()

    def close(self) -> None:
        self._file.close()


def fit_loglinear_blend_lofo(
    p_stack: np.ndarray,
    p_neural: np.ndarray,
    y_true_int: np.ndarray,
    splits,
):
    """Подбирает (w_stack, w_neural) по Leave-One-Fold-Out минимизацией NLL (без утечки)."""
    log_s = np.log(np.clip(p_stack, 1e-7, 1.0))
    log_n = np.log(np.clip(p_neural, 1e-7, 1.0))

    oof_blended = np.zeros_like(p_stack)
    fold_weights = []

    for tr_idx, va_idx in splits:
        ls_tr, ln_tr, y_tr = log_s[tr_idx], log_n[tr_idx], y_true_int[tr_idx]

        def nll(w):
            logits = w[0] * ls_tr + w[1] * ln_tr
            lsm = log_softmax(logits, axis=1)
            return -float(np.mean(lsm[np.arange(len(y_tr)), y_tr]))

        res = minimize(nll, x0=[1.0, 1.0], method="L-BFGS-B", bounds=[(0.0, 10.0), (0.0, 10.0)])
        w_s, w_n = float(res.x[0]), float(res.x[1])
        fold_weights.append({"w_stack": round(w_s, 4), "w_neural": round(w_n, 4)})

        logits_va = w_s * log_s[va_idx] + w_n * log_n[va_idx]
        oof_blended[va_idx] = np.exp(log_softmax(logits_va, axis=1))

    return oof_blended, fold_weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--use-neural", action="store_true", help="Подключить LoRA энкодер (требуется GPU)")
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Переопределить модель из конфига: ruroberta | embeddinggemma-2 | gemma-4 | mmbert | <hf_repo_id>",
    )
    parser.add_argument(
        "--use-precomputed-embeddings",
        action="store_true",
        help="Подключить предвычисленные .npy эмбеддинги Levchenko (2026) в OOF-стекинг (быстро на CPU)",
    )
    parser.add_argument(
        "--embedding-models",
        type=str,
        default="gemini,openai,voyage,bge-m3,qwen8b,e5-large",
        help="Список моделей через запятую для --use-precomputed-embeddings",
    )
    parser.add_argument("--noise-augment", action="store_true", help="Добавить синтетический HTR-шум в train")
    parser.add_argument("--clean-only", action="store_true", help="Оценивать только CER=0% (быстрее для SotA)")
    parser.add_argument("--save-model", type=Path, default=None)
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Имя прогона для results/metrics_<run_name>.json (если не задано — генерируется автоматически)",
    )
    args = parser.parse_args()

    t_total = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    selected_backbone = resolve_backbone(args.backbone or cfg["neural"]["backbone"])

    cer_levels: List[float] = [0.0] if args.clean_only else cfg["htr_robustness"]["cer_levels"]
    if args.use_precomputed_embeddings and len(cer_levels) > 1:
        cer_levels = [0.0]

    models_req = [m.strip() for m in args.embedding_models.split(",") if m.strip()] if args.use_precomputed_embeddings else []

    if args.run_name:
        run_tag = args.run_name.strip().replace(" ", "_")
    else:
        parts: List[str] = []
        if args.use_neural:
            bb_slug = selected_backbone.split("/")[-1].lower()
            parts.append(f"neural_{bb_slug}")
        if args.use_precomputed_embeddings:
            parts.append(f"precomp_{len(models_req)}embs")
        if not parts:
            parts.append("stylometry_only")
        if args.noise_augment:
            parts.append("noiseaug")
        parts.append("clean" if len(cer_levels) == 1 else "htr")
        run_tag = "_".join(parts)

    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = results_dir / "logs" / f"run_{run_tag}_{ts}.log"

    tee = _TeeStdout(log_path)
    orig_stdout = sys.stdout
    sys.stdout = tee

    try:
        print(f"[START] {datetime.now().isoformat(timespec='seconds')} | run_tag={run_tag}", flush=True)
        print(f"[CMD] {' '.join(sys.argv)}", flush=True)
        print(f"[LOG] {log_path}", flush=True)

        df = load_levchenko_dataset(cfg["data"]["levchenko_dir"])
        splits = make_cv_splits(df, n_splits=cfg["cv"]["n_splits"], seed=cfg["seed"])

        precomp_all: Optional[Dict[str, np.ndarray]] = None
        if args.use_precomputed_embeddings:
            precomp_all = load_precomputed_embeddings(
                cfg["data"]["levchenko_dir"], expected_rows=len(df), models=models_req
            )
            print(f"[INFO] Загружены предвычисленные эмбеддинги: {list(precomp_all.keys())}", flush=True)

        texts = df["text"].tolist()
        authors = df["author"].tolist()
        pos_seqs = df["pos_sequence"].tolist() if "pos_sequence" in df.columns else None
        years = df["year"].to_numpy(dtype=np.float64) if "year" in df.columns else None

        classes = sorted(set(authors))
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        n_classes = len(classes)

        noise_gen = CyrillicHTRNoiseGenerator(
            seed=cfg["seed"],
            include_prereform=cfg["htr_robustness"]["include_prereform_orthography"],
        )

        oof_preds_by_cer: Dict[float, List[str]] = {c: [""] * len(df) for c in cer_levels}
        oof_probs_stack = {c: np.zeros((len(df), n_classes), dtype=np.float64) for c in cer_levels}
        oof_probs_neural = {c: np.zeros((len(df), n_classes), dtype=np.float64) for c in cer_levels}
        oof_years = np.full(len(df), np.nan, dtype=np.float64)

        stack_cfg = StackingConfig(
            svm_c=cfg["stacking"]["svm_c"],
            catboost_iterations=cfg["stacking"]["catboost_iterations"],
            catboost_depth=cfg["stacking"]["catboost_depth"],
            catboost_lr=cfg["stacking"]["catboost_lr"],
            meta_c=cfg["stacking"]["meta_c"],
            delta_mfw=cfg["features"]["delta_mfw"],
            rtd_alpha=cfg["features"]["rtd_alpha"],
            use_neural=args.use_neural,
            seed=cfg["seed"],
        )

        for fold_id, (tr_idx, va_idx) in enumerate(splits):
            t_fold = time.perf_counter()
            print(
                f"\n=== Fold {fold_id + 1}/{len(splits)} (train={len(tr_idx)}, val={len(va_idx)}) ===",
                flush=True,
            )
            tr_t = [texts[i] for i in tr_idx]
            tr_y = [authors[i] for i in tr_idx]
            tr_pos = [pos_seqs[i] for i in tr_idx] if pos_seqs is not None else None
            tr_yr = years[tr_idx] if years is not None else None

            tr_precomp = {k: v[tr_idx] for k, v in precomp_all.items()} if precomp_all else None
            va_precomp = {k: v[va_idx] for k, v in precomp_all.items()} if precomp_all else None

            if args.noise_augment and not args.use_precomputed_embeddings:
                aug_t, aug_y = list(tr_t), list(tr_y)
                aug_pos = list(tr_pos) if tr_pos is not None else None
                aug_yr = list(tr_yr) if tr_yr is not None else None
                for aug_cer in cfg["htr_robustness"]["noise_augment_train_cer"]:
                    if aug_cer <= 0:
                        continue
                    aug_t.extend(noise_gen.apply(t, aug_cer) for t in tr_t)
                    aug_y.extend(tr_y)
                    if aug_pos is not None and tr_pos is not None:
                        aug_pos.extend(tr_pos)
                    if aug_yr is not None and tr_yr is not None:
                        aug_yr.extend(tr_yr.tolist())
                tr_t, tr_y = aug_t, aug_y
                tr_pos = aug_pos
                tr_yr = np.asarray(aug_yr, dtype=np.float64) if aug_yr is not None else None

            neural_model = None
            if args.use_neural:
                t_n = time.perf_counter()
                ncfg = NeuralConfig(
                    backbone=selected_backbone,
                    use_lora=cfg["neural"]["use_lora"],
                    lora_r=cfg["neural"]["lora_r"],
                    lora_alpha=cfg["neural"]["lora_alpha"],
                    lora_dropout=cfg["neural"]["lora_dropout"],
                    max_length=cfg["neural"]["max_length"],
                    batch_size=cfg["neural"]["batch_size"],
                    learning_rate=cfg["neural"]["learning_rate"],
                    epochs=cfg["neural"]["epochs"],
                    supcon_temperature=cfg["neural"]["supcon_temperature"],
                    lambda_supcon=cfg["neural"]["lambda_supcon"],
                    lambda_dating=cfg["neural"]["lambda_dating"],
                    seed=cfg["seed"] + fold_id,
                )
                tr_y_int = np.array([cls_to_idx[a] for a in tr_y], dtype=np.int64)
                neural_model = MultiTaskStylometryEncoder(ncfg, n_classes=n_classes).fit(tr_t, tr_y_int, tr_yr)
                print(f"  [Neural] обучен за {time.perf_counter() - t_n:.1f}с", flush=True)

            stacker = HybridStylometryStacker(stack_cfg).fit(
                tr_t,
                tr_y,
                pos_sequences=tr_pos,
                years=tr_yr,
                precomputed_embeddings=tr_precomp,
                verbose=True,
            )

            va_pos = [pos_seqs[i] for i in va_idx] if pos_seqs is not None else None
            for cer in cer_levels:
                va_t = [noise_gen.apply(texts[i], cer) if cer > 0 else texts[i] for i in va_idx]
                p_stack = stacker.predict_proba(va_t, pos_sequences=va_pos, precomputed_embeddings=va_precomp)
                oof_probs_stack[cer][va_idx] = p_stack

                if neural_model is not None:
                    p_neural, pred_yr_n = neural_model.predict_proba_and_years(va_t)
                    oof_probs_neural[cer][va_idx] = p_neural
                    p_final = 0.55 * p_stack + 0.45 * p_neural  # предварительная оценка для лога фолда
                    if cer == 0.0:
                        oof_years[va_idx] = pred_yr_n
                else:
                    p_final = p_stack
                    if cer == 0.0:
                        pred_yr = stacker.predict_years(va_t, pos_sequences=va_pos)
                        if pred_yr is not None:
                            oof_years[va_idx] = pred_yr

                fold_preds = [stacker.classes_[int(k)] for k in np.argmax(p_final, axis=1)]
                for idx_pos, orig_i in enumerate(va_idx):
                    oof_preds_by_cer[cer][orig_i] = fold_preds[idx_pos]

            va_true = [authors[i] for i in va_idx]
            va_pred_0 = [oof_preds_by_cer[0.0][i] for i in va_idx]
            fm = compute_attribution_metrics(va_true, va_pred_0)
            print(
                f"  [Fold {fold_id + 1} DONE] CER=0% Acc={fm['accuracy']:.4f} | "
                f"Macro-F1={fm['macro_f1']:.4f} | Время фолда: {time.perf_counter() - t_fold:.1f}с",
                flush=True,
            )

        y_all_int = np.array([cls_to_idx[a] for a in authors], dtype=np.int64)
        blend_info = None

        if args.use_neural:
            for cer in cer_levels:
                blended_probs, fold_w = fit_loglinear_blend_lofo(
                    oof_probs_stack[cer], oof_probs_neural[cer], y_all_int, splits
                )
                oof_preds_by_cer[cer] = [classes[int(k)] for k in np.argmax(blended_probs, axis=1)]

                if cer == 0.0:
                    acc_s = float(np.mean(np.argmax(oof_probs_stack[0.0], axis=1) == y_all_int))
                    acc_n = float(np.mean(np.argmax(oof_probs_neural[0.0], axis=1) == y_all_int))
                    acc_b = float(np.mean(np.argmax(blended_probs, axis=1) == y_all_int))
                    mean_ws = float(np.mean([w["w_stack"] for w in fold_w]))
                    mean_wn = float(np.mean([w["w_neural"] for w in fold_w]))

                    blend_info = {
                        "method": "log_linear_lofo_nll",
                        "stack_only_accuracy": round(acc_s, 6),
                        "neural_only_accuracy": round(acc_n, 6),
                        "blended_accuracy": round(acc_b, 6),
                        "mean_w_stack": round(mean_ws, 4),
                        "mean_w_neural": round(mean_wn, 4),
                        "neural_weight_share": round(mean_wn / max(mean_ws + mean_wn, 1e-12), 4),
                        "fold_weights": fold_w,
                    }
                    print(
                        f"\n[BLEND LOFO] stack_only={acc_s:.4f} | neural_only={acc_n:.4f} | "
                        f"blended={acc_b:.4f} | w_stack={mean_ws:.3f}, w_neural={mean_wn:.3f} "
                        f"(доля neural={blend_info['neural_weight_share']:.1%})",
                        flush=True,
                    )
                    np.save(results_dir / f"oof_probs_stack_{run_tag}_cer0.npy", oof_probs_stack[0.0])
                    np.save(results_dir / f"oof_probs_neural_{run_tag}_cer0.npy", oof_probs_neural[0.0])

        report = {
            "run_tag": run_tag,
            "timestamp": ts,
            "log_file": str(log_path),
            "use_neural": args.use_neural,
            "backbone": selected_backbone if args.use_neural else None,
            "use_precomputed_embeddings": args.use_precomputed_embeddings,
            "embedding_models": list(precomp_all.keys()) if precomp_all else [],
            "noise_augment": args.noise_augment,
            "blend_lofo": blend_info,
            "hyperparameters": {
                "seed": cfg["seed"],
                "cv": cfg["cv"],
                "features": cfg["features"],
                "stacking": cfg["stacking"],
                "neural": {**cfg["neural"], "backbone": selected_backbone} if args.use_neural else None,
            },
            "elapsed_seconds": round(time.perf_counter() - t_total, 1),
            "cer_curve": {},
            "dating": compute_dating_metrics(years, oof_years) if years is not None else {},
        }

        print("\n================ ИТОГОВЫЕ 5-FOLD OOF МЕТРИКИ ================", flush=True)
        for cer in cer_levels:
            m = compute_attribution_metrics(authors, oof_preds_by_cer[cer])
            report["cer_curve"][f"cer_{int(round(cer * 100))}"] = m
            print(f"[PROPOSED] CER={cer:.0%}: Accuracy={m['accuracy']:.4f}, Macro-F1={m['macro_f1']:.4f}", flush=True)

        base_oof_path = results_dir / "baseline_char3_svm_oof.npy"
        if base_oof_path.exists():
            base_preds = np.load(base_oof_path, allow_pickle=True).tolist()
            sig = mcnemar_and_bootstrap_test(authors, base_preds, oof_preds_by_cer[0.0], seed=cfg["seed"])
            report["significance_vs_char3_svm"] = sig.__dict__
            print(
                f"[SIGNIFICANCE vs char3_svm] delta={sig.delta_accuracy:+.4f}, "
                f"McNemar p={sig.mcnemar_p_value:.2e}, 95% CI=[{sig.bootstrap_ci_low:+.4f}, {sig.bootstrap_ci_high:+.4f}]",
                flush=True,
            )

        out_json = results_dir / f"metrics_{run_tag}.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        np.save(results_dir / f"oof_{run_tag}_cer0.npy", np.asarray(oof_preds_by_cer[0.0]))
        print(
            f"[SAVED] Метрики: {out_json} | OOF: results/oof_{run_tag}_cer0.npy "
            f"(время: {report['elapsed_seconds']}с)",
            flush=True,
        )

        if args.save_model is not None:
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            full_stacker = HybridStylometryStacker(stack_cfg).fit(
                texts, authors, pos_sequences=pos_seqs, years=years, precomputed_embeddings=precomp_all, verbose=True
            )
            with args.save_model.open("wb") as f:
                pickle.dump(full_stacker, f)
            print(f"[SAVED] Полная модель сохранена в {args.save_model}", flush=True)

    finally:
        sys.stdout = orig_stdout
        tee.close()


if __name__ == "__main__":
    main()