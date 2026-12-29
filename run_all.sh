#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Скачивание датасетов ==="
python3 scripts/download_data.py --output-dir data/raw

echo "=== 2. Воспроизведение бейзлайнов ==="
python3 scripts/run_baselines.py --config configs/experiment_config.yaml

echo "=== 3. Запуск гибридного пайплайна (GPU + LoRA) ==="
python3 scripts/run_proposed.py --config configs/experiment_config.yaml --use-neural --save-model checkpoints/hybrid_stacker.pkl

echo "Готово! Результаты сохранены в results/."