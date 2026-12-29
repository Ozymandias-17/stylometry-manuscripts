"""Честный Out-of-Fold (OOF) ансамблевый стекинг для атрибуции авторства и датировки.

Объединяет разнородные ветви строго внутри обучающего фолда (без утечки данных):
1. Sparse Branch: Calibrated LinearSVC на символьных 3–5-граммах + словесных 1–2-граммах + UD POS.
2. Dense + Delta Branch: CatBoost (или HistGradientBoosting fallback) на ритмико-метрических,
   пунктуационных признаках и расстояниях Rank-Turbulence Delta + Cosine Delta.
3. Precomputed Embeddings Branch (опционально, --use-precomputed-embeddings):
   калиброванная LogisticRegression для каждой из загруженных матриц эмбеддингов
   (gemini, openai, voyage, bge-m3, qwen8b, e5-large).
4. Neural Branch (опционально на GPU): дообученный контрастивный энкодер ruRoberta/mmBERT/gemma.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.features.delta_metrics import StylometricDeltaModel
from src.features.stylometric import MultiViewSparseVectorizer, build_dense_feature_matrix


@dataclass
class StackingConfig:
    svm_c: float = 1.5
    catboost_iterations: int = 600
    catboost_depth: int = 6
    catboost_lr: float = 0.05
    meta_c: float = 1.0
    emb_c: float = 4.0
    delta_mfw: int = 500
    rtd_alpha: float = 1.0 / 3.0
    use_neural: bool = False
    seed: int = 42


class HybridStylometryStacker:
    """Гибридный OOF-стекинг для атрибуции авторства и датировки."""

    def __init__(self, config: StackingConfig) -> None:
        self.config = config
        self.classes_: List[str] = []
        self.class_to_idx_: Dict[str, int] = {}

        self.sparse_vec_: Optional[MultiViewSparseVectorizer] = None
        self.svm_clf_ = None
        self.rtd_model_: Optional[StylometricDeltaModel] = None
        self.cos_model_: Optional[StylometricDeltaModel] = None
        self.gbdt_clf_ = None
        self.emb_clfs_: Dict[str, object] = {}
        self.emb_names_: List[str] = []
        self.meta_clf_ = None
        self.dating_reg_ = None

    def _make_gbdt(self):
        try:
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                iterations=self.config.catboost_iterations,
                depth=self.config.catboost_depth,
                learning_rate=self.config.catboost_lr,
                loss_function="MultiClass",
                random_seed=self.config.seed,
                verbose=False,
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_depth=6,
                random_state=self.config.seed,
            )

    def _make_calibrated_svm(self):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import LinearSVC

        base_svm = LinearSVC(C=self.config.svm_c, random_state=self.config.seed)
        return CalibratedClassifierCV(base_svm, method="sigmoid", cv=3)

    def _make_emb_clf(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            C=self.config.emb_c,
            max_iter=1000,
            random_state=self.config.seed,
        )

    def _extract_dense_plus_delta(
        self, texts: Sequence[str], fit_delta: bool = False, authors: Optional[Sequence[str]] = None
    ) -> np.ndarray:
        dense, _ = build_dense_feature_matrix(texts)
        if fit_delta:
            assert authors is not None
            self.rtd_model_ = StylometricDeltaModel(
                metric="rank_turbulence", mfw=self.config.delta_mfw, alpha=self.config.rtd_alpha
            ).fit(texts, authors)
            self.cos_model_ = StylometricDeltaModel(
                metric="cosine", mfw=self.config.delta_mfw
            ).fit(texts, authors)

        assert self.rtd_model_ is not None and self.cos_model_ is not None
        rtd_dists = self.rtd_model_.transform_distances(texts)
        cos_dists = self.cos_model_.transform_distances(texts)
        return np.hstack([dense, rtd_dists, cos_dists])

    def fit(
        self,
        texts: Sequence[str],
        authors: Sequence[str],
        pos_sequences: Optional[Sequence[str]] = None,
        years: Optional[np.ndarray] = None,
        precomputed_embeddings: Optional[Dict[str, np.ndarray]] = None,
        external_neural_oof_probs: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "HybridStylometryStacker":
        """Обучает базовые модели и мета-классификатор строго через внутренний 3-fold OOF."""
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import StratifiedKFold
        from tqdm.auto import tqdm

        self.classes_ = sorted(set(authors))
        self.class_to_idx_ = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([self.class_to_idx_[a] for a in authors], dtype=np.int64)
        n_samples = len(texts)
        n_classes = len(self.classes_)

        self.emb_names_ = sorted(precomputed_embeddings.keys()) if precomputed_embeddings else []

        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.config.seed)
        oof_svm = np.zeros((n_samples, n_classes), dtype=np.float64)
        oof_gbdt = np.zeros((n_samples, n_classes), dtype=np.float64)
        oof_embs: Dict[str, np.ndarray] = {
            name: np.zeros((n_samples, n_classes), dtype=np.float64) for name in self.emb_names_
        }

        texts_arr = np.asarray(texts, dtype=object)
        pos_arr = np.asarray(pos_sequences, dtype=object) if pos_sequences is not None else None

        inner_splits = list(inner_cv.split(texts_arr, y))
        iterator = tqdm(inner_splits, desc="  Inner 3-fold OOF", leave=False) if verbose else inner_splits

        for tr_idx, va_idx in iterator:
            tr_texts = texts_arr[tr_idx].tolist()
            va_texts = texts_arr[va_idx].tolist()
            tr_authors = [authors[i] for i in tr_idx]
            tr_pos = pos_arr[tr_idx].tolist() if pos_arr is not None else None
            va_pos = pos_arr[va_idx].tolist() if pos_arr is not None else None

            vec = MultiViewSparseVectorizer()
            X_tr_sp = vec.fit_transform(tr_texts, tr_pos)
            X_va_sp = vec.transform(va_texts, va_pos)
            svm = self._make_calibrated_svm().fit(X_tr_sp, y[tr_idx])
            oof_svm[va_idx] = svm.predict_proba(X_va_sp)

            rtd = StylometricDeltaModel("rank_turbulence", self.config.delta_mfw, self.config.rtd_alpha).fit(
                tr_texts, tr_authors
            )
            cos = StylometricDeltaModel("cosine", self.config.delta_mfw).fit(tr_texts, tr_authors)
            X_tr_dn = np.hstack([build_dense_feature_matrix(tr_texts)[0], rtd.transform_distances(tr_texts), cos.transform_distances(tr_texts)])
            X_va_dn = np.hstack([build_dense_feature_matrix(va_texts)[0], rtd.transform_distances(va_texts), cos.transform_distances(va_texts)])
            gbdt = self._make_gbdt().fit(X_tr_dn, y[tr_idx])
            oof_gbdt[va_idx] = gbdt.predict_proba(X_va_dn)

            if precomputed_embeddings:
                for name in self.emb_names_:
                    E = precomputed_embeddings[name]
                    e_clf = self._make_emb_clf().fit(E[tr_idx], y[tr_idx])
                    oof_embs[name][va_idx] = e_clf.predict_proba(E[va_idx])

        meta_blocks = [oof_svm, oof_gbdt]
        for name in self.emb_names_:
            meta_blocks.append(oof_embs[name])
        if external_neural_oof_probs is not None:
            meta_blocks.append(external_neural_oof_probs)
        X_meta = np.hstack(meta_blocks)

        self.meta_clf_ = LogisticRegression(
            C=self.config.meta_c, max_iter=1000, random_state=self.config.seed
        ).fit(X_meta, y)

        if verbose:
            svm_acc = float(np.mean(np.argmax(oof_svm, axis=1) == y))
            gbdt_acc = float(np.mean(np.argmax(oof_gbdt, axis=1) == y))
            msg = f"  [Inner OOF] SVM={svm_acc:.4f} | CatBoost+RTD={gbdt_acc:.4f}"
            for name in self.emb_names_:
                e_acc = float(np.mean(np.argmax(oof_embs[name], axis=1) == y))
                msg += f" | {name}={e_acc:.4f}"
            print(msg, flush=True)

        # Финальное дообучение базовых моделей на полном train-фолде
        t0 = time.perf_counter()
        self.sparse_vec_ = MultiViewSparseVectorizer()
        X_full_sp = self.sparse_vec_.fit_transform(texts, pos_sequences)
        self.svm_clf_ = self._make_calibrated_svm().fit(X_full_sp, y)

        X_full_dn = self._extract_dense_plus_delta(texts, fit_delta=True, authors=authors)
        self.gbdt_clf_ = self._make_gbdt().fit(X_full_dn, y)

        self.emb_clfs_ = {}
        if precomputed_embeddings:
            for name in self.emb_names_:
                self.emb_clfs_[name] = self._make_emb_clf().fit(precomputed_embeddings[name], y)

        if years is not None and not np.all(np.isnan(years)):
            valid = ~np.isnan(years)
            if valid.sum() >= 10:
                self.dating_reg_ = Ridge(alpha=3.0).fit(X_full_sp[valid], years[valid])

        if verbose:
            print(f"  [Full Fold Refit] готово за {time.perf_counter() - t0:.1f}с", flush=True)

        return self

    def predict_proba(
        self,
        texts: Sequence[str],
        pos_sequences: Optional[Sequence[str]] = None,
        precomputed_embeddings: Optional[Dict[str, np.ndarray]] = None,
        external_neural_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.sparse_vec_ is not None and self.svm_clf_ is not None
        assert self.gbdt_clf_ is not None and self.meta_clf_ is not None

        X_sp = self.sparse_vec_.transform(texts, pos_sequences)
        p_svm = self.svm_clf_.predict_proba(X_sp)

        X_dn = self._extract_dense_plus_delta(texts, fit_delta=False)
        p_gbdt = self.gbdt_clf_.predict_proba(X_dn)

        blocks = [p_svm, p_gbdt]
        if self.emb_names_:
            assert precomputed_embeddings is not None, "Передайте precomputed_embeddings в predict_proba"
            for name in self.emb_names_:
                blocks.append(self.emb_clfs_[name].predict_proba(precomputed_embeddings[name]))
        if external_neural_probs is not None:
            blocks.append(external_neural_probs)
        return self.meta_clf_.predict_proba(np.hstack(blocks))

    def predict(
        self,
        texts: Sequence[str],
        pos_sequences: Optional[Sequence[str]] = None,
        precomputed_embeddings: Optional[Dict[str, np.ndarray]] = None,
        external_neural_probs: Optional[np.ndarray] = None,
    ) -> List[str]:
        probs = self.predict_proba(texts, pos_sequences, precomputed_embeddings, external_neural_probs)
        return [self.classes_[int(i)] for i in np.argmax(probs, axis=1)]

    def predict_years(
        self, texts: Sequence[str], pos_sequences: Optional[Sequence[str]] = None
    ) -> Optional[np.ndarray]:
        if self.dating_reg_ is None or self.sparse_vec_ is None:
            return None
        X_sp = self.sparse_vec_.transform(texts, pos_sequences)
        return self.dating_reg_.predict(X_sp)
