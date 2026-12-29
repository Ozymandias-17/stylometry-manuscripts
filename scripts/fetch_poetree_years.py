"""Подтягивает годы создания/публикации стихов из PoeTree по api_id и джойнит в russian_poems.json."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, Optional

import poetree
from tqdm.auto import tqdm


YEAR_RE = re.compile(r"\b(1[6-9]\d{2}|20[0-2]\d)\b")


def parse_year(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, float)) and 1600 <= int(value) <= 2030:
        return int(value)
    matches = [int(y) for y in YEAR_RE.findall(str(value))]
    if not matches:
        return None
    return int(round(sum(matches) / len(matches)))


def extract_poem_year(poem, source_years: Dict[str, Optional[int]]) -> Optional[int]:
    y_from = parse_year(getattr(poem, "year_created_from", None))
    y_to = parse_year(getattr(poem, "year_created_to", None))
    if y_from is not None and y_to is not None:
        return int(round((y_from + y_to) / 2))
    if y_from is not None:
        return y_from
    if y_to is not None:
        return y_to

    src_id = getattr(poem, "id_source", None)
    if src_id is not None:
        return source_years.get(str(src_id))
    return None


def main() -> None:
    poems_path = Path("data/raw/levchenko_2026/russian_poems.json")
    backup_path = poems_path.with_suffix(".bak.json")
    if not backup_path.exists():
        shutil.copy2(poems_path, backup_path)

    poems = json.loads(poems_path.read_text(encoding="utf-8"))
    target_ids = {str(p["api_id"]) for p in poems if p.get("api_id") is not None}
    print(f"[INFO] Уникальных api_id в russian_poems.json: {len(target_ids)}")

    corpus = poetree.Corpus("ru")

    print("[INFO] Загрузка справочника источников (для фолбэка year_published)...")
    source_years: Dict[str, Optional[int]] = {}
    for src in corpus.get_sources():
        sid = getattr(src, "id_", None) or getattr(src, "id", None)
        if sid is not None:
            source_years[str(sid)] = parse_year(getattr(src, "year_published", None))

    authors = [a for a in corpus.get_authors() if (getattr(a, "n_poems", 0) or 0) >= 150]
    print(f"[INFO] Авторов в PoeTree.ru с >=150 стихами: {len(authors)}")

    id_to_year: Dict[str, int] = {}
    sample_printed = False

    for author in tqdm(authors, desc="Fetching authors from PoeTree.ru"):
        for p in author.get_poems():
            if not sample_printed:
                print(f"\n[DEBUG] Поля Poem: {list(vars(p).keys())}")
                sample_printed = True

            pid = getattr(p, "id_", None) or getattr(p, "id", None)
            if pid is None:
                continue
            pid_str = str(pid)
            if pid_str not in target_ids:
                continue

            yr = extract_poem_year(p, source_years)
            if yr is not None:
                id_to_year[pid_str] = yr

        if len(id_to_year) >= len(target_ids):
            break

    matched = 0
    for row in poems:
        yr = id_to_year.get(str(row.get("api_id")))
        row["year"] = yr
        if yr is not None:
            matched += 1

    poems_path.write_text(json.dumps(poems, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Сматчено дат: {matched} / {len(poems)} ({matched / len(poems):.1%}).")
    print(f"[SAVED] Обновлён {poems_path}")


if __name__ == "__main__":
    main()