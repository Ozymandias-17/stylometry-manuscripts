#!/usr/bin/env python3
"""Скачивание открытых корпусов: Levchenko (2026) на Zenodo и Imperius/ru-classic на Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path
import requests


ZENODO_RECORD_ID = "18260458"


def download_zenodo_record(record_id: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://zenodo.org/api/records/{record_id}"
    print(f"[INFO] Запрос метаданных Zenodo: {api_url}")
    resp = requests.get(api_url, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    for file_info in data.get("files", []):
        fname = file_info["key"]
        dl_url = file_info["links"]["self"]
        target = output_dir / fname
        if target.exists():
            print(f"[SKIP] Уже скачан: {target}")
            continue
        print(f"[DL] {fname} -> {target}")
        with requests.get(dl_url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with target.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)


def download_ru_classic(output_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Скачивание Imperius/ru-classic -> {output_dir}")
    snapshot_download(
        repo_id="Imperius/ru-classic",
        repo_type="dataset",
        local_dir=str(output_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--skip-prose", action="store_true")
    args = parser.parse_args()

    download_zenodo_record(ZENODO_RECORD_ID, args.output_dir / "levchenko_2026")
    if not args.skip_prose:
        download_ru_classic(args.output_dir / "ru_classic")
    print("[DONE] Загрузка датасетов завершена.")


if __name__ == "__main__":
    main()
