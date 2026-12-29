"""Экстрактор расширенных стилометрических, ритмико-метрических и структурных признаков.

Извлекает:
1. Плотные (dense) интерпретируемые признаки для CatBoost/LightGBM:
   - профиль пунктуации (тире, многоточие, восклицательные, вопросительные, двоеточия, кавычки);
   - лексическое разнообразие (TTR, hapax legomena, средняя длина слова и разброс);
   - частота русских служебных слов (предлоги, союзы, частицы, местоимения);
   - ритмико-метрические и строфические признаки поэзии (число строк, строф, слогов в строке,
     дисперсия длины строк, доля женских/мужских окончаний, эвристика рифмовки ABAB/AABB).
2. Разреженные (sparse) TF-IDF матрицы символьных 3–5-грамм, словесных 1–2-грамм и POS 1–3-грамм.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RUSSIAN_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯѣі")

RUSSIAN_FUNCTION_WORDS: Tuple[str, ...] = (
    "и", "в", "не", "на", "я", "быть", "он", "с", "что", "а", "по", "это",
    "она", "этот", "к", "но", "они", "мы", "как", "из", "у", "который", "то",
    "за", "свой", "чтобы", "весь", "год", "от", "так", "о", "для", "ты", "же",
    "все", "тот", "мочь", "вы", "человек", "такой", "его", "сказать", "только",
    "или", "еще", "бы", "себя", "один", "если", "уже", "до", "при", "ни", "ли",
    "вот", "тут", "где", "когда", "там", "лишь", "вдруг", "между", "под", "над",
)

WORD_RE = re.compile(r"[а-яёА-ЯЁѣіѳѵѢІѲѴ]+", re.UNICODE)


def count_syllables(word: str) -> int:
    """Подсчитывает число слогов в русском слове по количеству гласных."""
    return sum(1 for ch in word if ch in RUSSIAN_VOWELS)


def extract_dense_stylometric_features(text: str) -> Dict[str, float]:
    """Извлекает вектор интерпретируемых стилометрических и метрических признаков."""
    chars = max(len(text), 1)
    words = [m.group(0).lower() for m in WORD_RE.finditer(text)]
    n_words = max(len(words), 1)
    word_counts = Counter(words)

    # 1. Пунктуационный профиль (на 1000 символов)
    scale = 1000.0 / chars
    feats: Dict[str, float] = {
        "punct_comma": text.count(",") * scale,
        "punct_period": text.count(".") * scale,
        "punct_ellipsis": (text.count("...") + text.count("…")) * scale,
        "punct_dash": (text.count("—") + text.count("–") + text.count(" - ")) * scale,
        "punct_excl": text.count("!") * scale,
        "punct_quest": text.count("?") * scale,
        "punct_colon": text.count(":") * scale,
        "punct_semicolon": text.count(";") * scale,
        "punct_quotes": (text.count("«") + text.count('"')) * scale,
        "upper_ratio": sum(1 for c in text if c.isupper()) / chars,
        "digit_ratio": sum(1 for c in text if c.isdigit()) / chars,
    }

    # 2. Лексические и морфометрические признаки
    word_lens = np.array([len(w) for w in words], dtype=np.float64) if words else np.array([0.0])
    sylls = np.array([count_syllables(w) for w in words], dtype=np.float64) if words else np.array([0.0])
    hapax = sum(1 for c in word_counts.values() if c == 1)

    feats.update(
        {
            "n_words": float(len(words)),
            "mean_word_len": float(word_lens.mean()),
            "std_word_len": float(word_lens.std()),
            "mean_syllables_word": float(sylls.mean()),
            "ttr": len(word_counts) / n_words,
            "hapax_ratio": hapax / n_words,
            "long_word_ratio": float(np.mean(word_lens >= 8)),
            "short_word_ratio": float(np.mean(word_lens <= 3)),
        }
    )

    # 3. Ритмико-метрические и строфические признаки (критичны для поэзии и датировки)
    raw_lines = [ln.strip() for ln in text.split("\n")]
    non_empty_lines = [ln for ln in raw_lines if ln]
    stanzas = [s for s in re.split(r"\n\s*\n", text.strip()) if s.strip()]

    line_syllables = [
        sum(count_syllables(m.group(0)) for m in WORD_RE.finditer(ln))
        for ln in non_empty_lines
    ]
    line_words = [len(WORD_RE.findall(ln)) for ln in non_empty_lines]

    # Эвристика рифмовки (совпадение 2 последних букв у соседних / через-строчных клаузул)
    endings = []
    for ln in non_empty_lines:
        ln_words = WORD_RE.findall(ln.lower())
        endings.append(ln_words[-1][-2:] if ln_words else "")

    aabb_matches = sum(
        1 for i in range(0, len(endings) - 1, 2) if endings[i] and endings[i] == endings[i + 1]
    )
    abab_matches = sum(
        1 for i in range(len(endings) - 2) if endings[i] and endings[i] == endings[i + 2]
    )
    n_lines = max(len(non_empty_lines), 1)

    feats.update(
        {
            "n_lines": float(len(non_empty_lines)),
            "n_stanzas": float(len(stanzas)),
            "lines_per_stanza": len(non_empty_lines) / max(len(stanzas), 1),
            "mean_line_syllables": float(np.mean(line_syllables)) if line_syllables else 0.0,
            "std_line_syllables": float(np.std(line_syllables)) if line_syllables else 0.0,
            "mean_line_words": float(np.mean(line_words)) if line_words else 0.0,
            "rhyme_aabb_rate": (2.0 * aabb_matches) / n_lines,
            "rhyme_abab_rate": abab_matches / max(n_lines - 2, 1),
            "prereform_char_rate": sum(text.lower().count(c) for c in "ѣіѳѵ") / chars,
        }
    )

    # 4. Служебные слова (функторы)
    for fw in RUSSIAN_FUNCTION_WORDS:
        feats[f"fw_{fw}"] = word_counts.get(fw, 0) / n_words

    return feats


def build_dense_feature_matrix(texts: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Строит плотную матрицу признаков (N, D) и список имён признаков."""
    rows = [extract_dense_stylometric_features(t) for t in texts]
    feature_names = list(rows[0].keys()) if rows else []
    matrix = np.array([[r[k] for k in feature_names] for r in rows], dtype=np.float32)
    return matrix, feature_names


class MultiViewSparseVectorizer:
    """Объединяет символьные 3–5-граммы, словесные 1–2-граммы и (опционально) UD POS 1–3-граммы."""

    def __init__(
        self,
        char_ngram_range: Tuple[int, int] = (3, 5),
        char_max_features: int = 50000,
        word_ngram_range: Tuple[int, int] = (1, 2),
        word_max_features: int = 15000,
        pos_ngram_range: Tuple[int, int] = (1, 3),
    ) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            max_features=char_max_features,
            sublinear_tf=True,
            lowercase=False,  # Регистр важен для начала стихотворных строк и имён
        )
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            max_features=word_max_features,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[а-яёА-ЯЁѣіѳѵѢІѲѴa-zA-Z]+\b",
        )
        self.pos_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=pos_ngram_range,
            max_features=5000,
            sublinear_tf=True,
        )
        self.has_pos_ = False

    def fit_transform(
        self, texts: Sequence[str], pos_sequences: Optional[Sequence[str]] = None
    ):
        from scipy.sparse import hstack

        blocks = [
            self.char_vec.fit_transform(texts),
            self.word_vec.fit_transform(texts),
        ]
        if pos_sequences is not None and any(bool(s) for s in pos_sequences):
            self.has_pos_ = True
            blocks.append(self.pos_vec.fit_transform([s or "" for s in pos_sequences]))
        return hstack(blocks).tocsr()

    def transform(
        self, texts: Sequence[str], pos_sequences: Optional[Sequence[str]] = None
    ):
        from scipy.sparse import hstack

        blocks = [
            self.char_vec.transform(texts),
            self.word_vec.transform(texts),
        ]
        if self.has_pos_:
            blocks.append(
                self.pos_vec.transform([s or "" for s in (pos_sequences or [""] * len(texts))])
            )
        return hstack(blocks).tocsr()
