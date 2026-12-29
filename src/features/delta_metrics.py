"""Реализация классических и вероятностных стилометрических Delta-метрик.

Включает:
1. Burrows' Delta (Burrows, 2002) — L1-расстояние по z-оценкам MFW.
2. Cosine Delta / Wurzburg Delta (Evert et al., 2017) — косинусное расстояние по z-оценкам.
3. Jensen–Shannon Delta (Pronin & Kazartsev, DSH 2026) — JS-дивергенция по нецентрированным z-векторам.
4. Rank-Turbulence Delta (Pronin & Kazartsev, DSH 2026) — рангово-турбулентная метрика с параметром alpha
   и пословным разложением (token-level decomposition) для объяснимости.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

TOKEN_RE = re.compile(r"[а-яёА-ЯЁѣіѳѵѢІѲѴa-zA-Z]+", re.UNICODE)


def tokenize_words(text: str) -> List[str]:
    """Токенизация текста в нижнем регистре с поддержкой дореформенной кириллицы."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


@dataclass
class TokenContribution:
    """Вклад конкретного токена в расстояние между текстом и профилем автора."""

    token: str
    contribution: float
    direction: str  # "target_higher" или "author_higher"


class StylometricDeltaModel:
    """Единый класс для вычисления Delta-метрик, профилей авторов и пословной объяснимости."""

    def __init__(
        self,
        metric: str = "rank_turbulence",
        mfw: int = 500,
        alpha: float = 1.0 / 3.0,
        eps: float = 1e-12,
    ) -> None:
        if metric not in {"burrows", "cosine", "jensen_shannon", "rank_turbulence"}:
            raise ValueError(f"Неизвестная метрика: {metric}")
        self.metric = metric
        self.mfw = mfw
        self.alpha = alpha
        self.eps = eps

        self.vocab_: List[str] = []
        self.token_to_idx_: Dict[str, int] = {}
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self.authors_: List[str] = []
        self.author_profiles_: Dict[str, np.ndarray] = {}

    def _texts_to_rel_freq(self, texts: Sequence[str]) -> np.ndarray:
        """Преобразует тексты в матрицу относительных частот (N, MFW)."""
        mat = np.zeros((len(texts), len(self.vocab_)), dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = tokenize_words(text)
            if not tokens:
                continue
            counts = Counter(tokens)
            total = float(len(tokens))
            for tok, cnt in counts.items():
                idx = self.token_to_idx_.get(tok)
                if idx is not None:
                    mat[i, idx] = cnt / total
        return mat

    def _to_centered_z(self, rel_freq: np.ndarray) -> np.ndarray:
        return (rel_freq - self.mean_) / self.std_

    def _to_prob_distribution(self, rel_freq: np.ndarray) -> np.ndarray:
        """Нецентрированная стандартизация и L1-нормировка в вероятностное распределение (Pronin & Kazartsev, 2026)."""
        uncentered = rel_freq / self.std_
        denom = np.sum(uncentered, axis=-1, keepdims=True) + self.eps
        return uncentered / denom

    def fit(self, texts: Sequence[str], authors: Sequence[str]) -> "StylometricDeltaModel":
        """Строит словарь MFW, статистики корпуса и центроидные профили авторов строго на train-фолде."""
        global_counts: Counter[str] = Counter()
        for t in texts:
            global_counts.update(tokenize_words(t))

        self.vocab_ = [tok for tok, _ in global_counts.most_common(self.mfw)]
        self.token_to_idx_ = {tok: idx for idx, tok in enumerate(self.vocab_)}

        rel_freq = self._texts_to_rel_freq(texts)
        self.mean_ = rel_freq.mean(axis=0)
        self.std_ = rel_freq.std(axis=0, ddof=0)
        self.std_[self.std_ < self.eps] = 1.0

        self.authors_ = sorted(set(authors))
        author_arr = np.asarray(authors)
        self.author_profiles_ = {}
        for auth in self.authors_:
            mask = author_arr == auth
            self.author_profiles_[auth] = rel_freq[mask].mean(axis=0)
        return self

    def pairwise_distance(self, p1: np.ndarray, p2: np.ndarray) -> Tuple[float, np.ndarray]:
        """Возвращает (скалярное расстояние, вектор пословных вкладов длиной MFW)."""
        if self.metric == "burrows":
            z1 = self._to_centered_z(p1)
            z2 = self._to_centered_z(p2)
            contrib = np.abs(z1 - z2) / len(self.vocab_)
            return float(contrib.sum()), contrib

        if self.metric == "cosine":
            z1 = self._to_centered_z(p1)
            z2 = self._to_centered_z(p2)
            n1 = np.linalg.norm(z1) + self.eps
            n2 = np.linalg.norm(z2) + self.eps
            # Косинусное расстояние = 1 - cos(z1, z2) = 0.5 * ||u1 - u2||^2
            u1, u2 = z1 / n1, z2 / n2
            contrib = 0.5 * (u1 - u2) ** 2
            return float(1.0 - np.dot(u1, u2)), contrib

        rho1 = self._to_prob_distribution(p1)
        rho2 = self._to_prob_distribution(p2)

        if self.metric == "jensen_shannon":
            m = 0.5 * (rho1 + rho2) + self.eps
            kl1 = np.where(rho1 > 0, rho1 * np.log2((rho1 + self.eps) / m), 0.0)
            kl2 = np.where(rho2 > 0, rho2 * np.log2((rho2 + self.eps) / m), 0.0)
            contrib = 0.5 * (kl1 + kl2)
            return float(contrib.sum()), contrib

        # Rank-Turbulence Delta (Pronin & Kazartsev, 2026)
        # Ранги по убыванию вероятностного веса rho (ранг 1 = наиболее характерный токен)
        r1 = rankdata(-rho1, method="average")
        r2 = rankdata(-rho2, method="average")
        a = self.alpha
        if abs(a) < 1e-6:
            contrib = np.abs(np.log(r1) - np.log(r2))
        else:
            contrib = np.abs(np.power(r1, -a) - np.power(r2, -a)) ** (1.0 / (a + 1.0))
        norm = contrib.sum() + self.eps
        # Нормированная версия в [0, 1] + пропорциональный вклад каждого токена
        dist = float(np.mean(contrib))
        return dist, contrib / norm * dist

    def transform_distances(self, texts: Sequence[str]) -> np.ndarray:
        """Возвращает матрицу расстояний (N, n_authors) как мета-признаки для классификатора/CatBoost."""
        rel_freq = self._texts_to_rel_freq(texts)
        dists = np.zeros((len(texts), len(self.authors_)), dtype=np.float64)
        for i in range(len(texts)):
            for j, auth in enumerate(self.authors_):
                d, _ = self.pairwise_distance(rel_freq[i], self.author_profiles_[auth])
                dists[i, j] = d
        return dists

    def predict(self, texts: Sequence[str]) -> List[str]:
        """Атрибуция авторства по ближайшему авторскому профилю."""
        dists = self.transform_distances(texts)
        best_idx = np.argmin(dists, axis=1)
        return [self.authors_[idx] for idx in best_idx]

    def predict_proba(self, texts: Sequence[str], temperature: float = 0.1) -> np.ndarray:
        """Преобразует отрицательные расстояния в откалиброванные псевдовероятности (softmax)."""
        dists = self.transform_distances(texts)
        logits = -dists / max(temperature, 1e-6)
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def explain_prediction(
        self, text: str, author: str, top_k: int = 15
    ) -> Tuple[float, List[TokenContribution]]:
        """Возвращает расстояние и топ-K слов с наибольшим вкладом в отличие/сходство с автором."""
        rel = self._texts_to_rel_freq([text])[0]
        prof = self.author_profiles_[author]
        dist, contrib = self.pairwise_distance(rel, prof)
        rho_doc = self._to_prob_distribution(rel)
        rho_auth = self._to_prob_distribution(prof)

        top_indices = np.argsort(-contrib)[:top_k]
        explanations: List[TokenContribution] = []
        for idx in top_indices:
            direction = "target_higher" if rho_doc[idx] >= rho_auth[idx] else "author_higher"
            explanations.append(
                TokenContribution(
                    token=self.vocab_[idx],
                    contribution=float(contrib[idx]),
                    direction=direction,
                )
            )
        return dist, explanations
