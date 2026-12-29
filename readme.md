# Stylometry: Authorship Attribution & Manuscript Dating

Исследовательский пайплайн для **атрибуции авторства** и **датировки русских литературных текстов и рукописей** на основе сырого текста (*raw-text-only*), с оценкой устойчивости к кириллическому HTR-шуму и независимой филологической верификацией по Rank-Turbulence Delta.

## Основные возможности

* **Воспроизведение и превосходство над SotA-бенчмарком** [Levchenko (JCLS, 2026)](https://jcls.io/article/id/4754/) на корпусе русской поэзии из PoeTree (5 800 стихотворений, 29 авторов, 1850–1930 гг., \~100 слов/текст).

* **Кросс-валидация (5-fold CV):** все векторизаторы, Delta-метрики, калибраторы, OOF-стекинг и веса финального ансамбля обучаются внутри обучающих фолдов; внешняя разметка `prosody` исключена из признаков.

* **Гибридная двухветвевая архитектура:**

  * *Классическая ветвь (OOF-стекинг):* калиброванный `LinearSVC` на символьных 3–5-граммах и словесных 1–2-граммах + `CatBoostClassifier` на 92 плотных стилометрико-ритмических признаках и расстояниях Rank-Turbulence Delta / Cosine Delta (+ опционально 6 предвычисленных LLM-эмбеддингов).

  * *Нейросетевая ветвь (Multi-Task + DoRA):* дообучение трансформера (`google/gemma-4-12B`, `ai-forever/ruRoberta-large`, `jhu-clsp/mmBERT-base`, `google/embeddinggemma-2`) с декомпозированной адаптацией **DoRA** ($r=32, \alpha=64$) и комбинированным лоссом `CrossEntropy + Supervised Contrastive Loss + HuberLoss` (регрессия года написания).

  * *Адаптивный блендинг без утечки:* лог-линейное смешивание с подбором весов `(w_stack, w_neural)` по схеме Leave-One-Fold-Out (LOFO) минимизацией кросс-энтропии (NLL).

* **Статистическая валидация:** выровненный тест Макнемара (*McNemar's test*) и парный бутстрэп 95% ДИ против бейзлайна `char3_linear_svm`.

* **Стресс-тест HTR-устойчивости:** генератор кириллического HTR-шума (CER 0%, 5%, 10%, 15%, 20% + дореформенная орфография) на валидационных фолдах.

* **Филологическая верификация:** пословное разложение расстояния по **Rank-Turbulence Delta** ([Pronin & Kazartsev, DSH 2026](https://arxiv.org/abs/2604.19499)) для независимого лексического анализа спорных текстов.

## Структура репозитория

```
stylometry-manuscripts/
├── configs/
│   └── experiment_config.yaml        # Гиперпараметры: CV, признаки, DoRA, стекинг, уровни CER
├── scripts/
│   ├── download_data.py              # Скачивание корпусов (Zenodo Levchenko 2026 + ru-classic)
│   ├── fetch_poetree_years.py        # Подгрузка реальных годов создания стихотворений из PoeTree
│   ├── run_baselines.py              # Запуск 5 классических бейзлайнов (Delta + Char3 SVM)
│   └── run_proposed.py               # Основной пайплайн: стекинг, GPU-нейросеть (DoRA), LOFO, HTR
├── src/
│   ├── data/
│   │   ├── loaders.py                # Загрузка JSON/эмбеддингов и стратифицированное разбиение CV
│   │   └── htr_noise.py              # Генератор кириллического HTR-шума (CER 5–20%)
│   ├── features/
│   │   ├── stylometric.py            # Char/word n-граммы и 92 плотных стилометрических признака
│   │   └── delta_metrics.py          # Burrows, Cosine, JSD, Rank-Turbulence Delta + пословный разбор
│   ├── models/
│   │   ├── neural_contrastive.py     # Multi-Task энкодер (DoRA + SupConLoss + HuberLoss)
│   │   └── stacking_ensemble.py      # Leak-free 3-fold inner OOF-стекинг и Ridge-датировка
│   └── evaluation/
│       └── metrics.py                # Accuracy, Macro-F1, MAE/RMSE/R², McNemar, Paired Bootstrap
├── results/                          # Создаётся автоматически: метрики JSON, OOF-матрицы и логи
│   └── logs/                         # Полные текстовые логи запусков
├── requirements.txt
└── run_all.sh

```

## Установка и настройка окружения

Рекомендуемая версия Python: **3.12**.

### Windows (PowerShell)

```
# 1. Создание и активация виртуального окружения
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Установка PyTorch с поддержкой CUDA
# Для видеокарт NVIDIA RTX 50-й серии (Blackwell, sm_120):
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
# Для RTX 30/40-й серии (CUDA 12.4):
# pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Установка остальных зависимостей
pip install -r requirements.txt
pip install poetree

```

### Linux / macOS

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install poetree

```

## Подготовка данных

Перед запуском из корня репозитория задайте `PYTHONPATH`, чтобы корректно работали импорты `from src...`:

* **Windows (PowerShell):**

  ```
  $env:PYTHONPATH = "."
  
  ```

* **Linux / macOS:**

  ```
  export PYTHONPATH=.
  
  ```

### 1. Скачивание основных корпусов

```
# Скачать бенчмарк Levchenko (2026) с Zenodo + корпус прозы Imperius/ru-classic
python scripts/download_data.py --output-dir data/raw

# Если нужна только поэзия (без 866 МБ прозы ru-classic):
python scripts/download_data.py --output-dir data/raw --skip-prose

```

Файлы сохранятся в `data/raw/levchenko_2026/` (`russian_poems.json`, `russian_linguistic_features.json` и 6 матриц эмбеддингов `.npy`).

### 2. Подгрузка реальных годов написания (для задачи датировки)

Скрипт подгружает точные годы создания/публикации из корпуса PoeTree по `api_id` (100% покрытие: 5 800 / 5 800 стихотворений):

```
python scripts/fetch_poetree_years.py

```

## Запуск экспериментов

### Шаг 1. Классические бейзлайны (обязательно перед тестом Макнемара)

Запускает Burrows' Delta, Cosine Delta, Jensen–Shannon Delta, Rank-Turbulence Delta и `char3_linear_svm`. Сохраняет `results/baselines_metrics.json` и выровненный `results/baseline_char3_svm_oof.npy`.

```
python scripts/run_baselines.py --config configs/experiment_config.yaml

```

### Шаг 2. Быстрый OOF-стекинг на CPU (6 замороженных LLM-эмбеддингов)

Не требует GPU (\~30 мин). Объединяет `LinearSVC`, `CatBoost + RTD` и 6 предвычисленных эмбеддинг-моделей (`gemini`, `openai`, `voyage`, `bge-m3`, `qwen8b`, `e5-large`):

```
python scripts/run_proposed.py --use-precomputed-embeddings --clean-only

```

### Шаг 3. Гибридный пайплайн с DoRA на GPU (чистые тексты + HTR CER 0–20%)

Без флага `--clean-only` скрипт обучает модель на чистых текстах (`CER = 0%`) и автоматически оценивает её на всех пяти уровнях HTR-шума (`CER = 0%, 5%, 10%, 15%, 20%`). Если нужна оценка только на чистых текстах, добавьте `--clean-only`.

```
# Для компактных энкодеров (270–355M) в experiment_config.yaml:
# batch_size: 32, learning_rate: 4.0e-4, epochs: 8
python scripts/run_proposed.py --use-neural --backbone ruroberta
python scripts/run_proposed.py --use-neural --backbone mmbert
python scripts/run_proposed.py --use-neural --backbone embeddinggemma-2

# Для Gemma 4 12B (в experiment_config.yaml: batch_size: 8, learning_rate: 5.0e-5, epochs: 5)
python scripts/run_proposed.py --use-neural --backbone gemma-4

```

### Справочник аргументов `scripts/run_proposed.py`

| Флаг | По умолчанию | Описание | 
| ----- | ----- | ----- | 
| `--config` | `configs/experiment_config.yaml` | Путь к YAML-конфигу эксперимента | 
| `--use-neural` | `False` | Включить дообучение нейросетевого бэкбона (DoRA) на GPU | 
| `--backbone` | из конфига | Псевдоним (`ruroberta`, `mmbert`, `embeddinggemma-2`, `gemma-4`) или HF repo ID | 
| `--use-precomputed-embeddings` | `False` | Подключить предвычисленные `.npy` эмбеддинги Levchenko (2026) | 
| `--embedding-models` | `gemini,openai,voyage,bge-m3,qwen8b,e5-large` | Список эмбеддинг-моделей через запятую | 
| `--clean-only` | `False` | Оценивать только чистые тексты (CER = 0%) без кривой HTR | 
| `--run-name` | автогенерация | Суффикс для файлов метрик, OOF-матриц и логов (чтобы не перезаписывать прошлые прогоны) | 
| `--save-model` | `None` | Путь `.pkl` для сохранения финального стекера на всём датасете | 

## Настройка гиперпараметров (`configs/experiment_config.yaml`)

```
neural:
  backbone: "embeddinggemma-2"
  use_lora: true          # в коде активирована DoRA (use_dora=True)
  lora_r: 32
  lora_alpha: 64
  lora_dropout: 0.1
  max_length: 384
  batch_size: 32          # для gemma-4-12B на 32 ГБ VRAM: 8
  learning_rate: 4.0e-4   # для gemma-4-12B: 5.0e-5
  epochs: 8               # для gemma-4-12B: 5
  supcon_temperature: 0.07
  lambda_supcon: 0.5
  lambda_dating: 0.25

```

## Литература и источники данных

* **Levchenko, M. (2026).** *Stylometry or Embeddings? Authorship Attribution for Russian and Italian Poetry.* Journal of Computational Literary Studies, 5(1). [DOI: 10.48694/jcls.4754](https://jcls.io/article/id/4754/) | [Zenodo (CC BY 4.0)](https://doi.org/10.5281/zenodo.18260458)

* **Pronin, D., & Kazartsev, E. (2026).** *Rank-Turbulence Delta and interpretable approaches to stylometric Delta measures.* Digital Scholarship in the Humanities, 41(3), 1616–1630. [arXiv:2604.19499](https://arxiv.org/abs/2604.19499)

* **Liu, S.-Y. et al. (2024).** *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. [arXiv:2402.09353](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2402.09353)

* **Yadav, S. et al. (2026).** *Consistent yet Contextual: Learning Author-Level Mixtures of Style for Authorship Attribution.* [arXiv:2611.07111](https://arxiv.org/pdf/2611.07111)

* **Plecháč, P. et al. (2024).** *PoeTree: Poetry Treebanks in Czech, English, French, German, Hungarian, Italian, Portuguese, Russian, Slovenian and Spanish.* [Zenodo](https://doi.org/10.5281/zenodo.10907309) | [Python API](https://www.google.com/search?q=https%3A%2F%2Fpoetree.org%2Fpoetree_python)

* **Rivera-Soto, R. A. et al. (2021).** *Learning Universal Authorship Representations (LUAR).* EMNLP 2021. [ACL Anthology](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.18653%2Fv1%2F2021.emnlp-main.70)