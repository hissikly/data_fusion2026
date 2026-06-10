<h1 align="center">🛡️ Data Fusion Contest 2026 — Task 1 «Страж»</h1>

<p align="center">
  <b>Антифрод-пайплайн для неподтверждённых банковских операций</b><br>
  <i>Каузальный feature engineering · временная валидация · псевдоразметка · ансамбль бустингов и нейросетей</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/private_score-0.1574-e53935?style=for-the-badge">
  <img src="https://img.shields.io/badge/место-Top_8-2ca5e0?style=for-the-badge">
  <img src="https://img.shields.io/badge/метрика-PR--AUC-6a5acd?style=for-the-badge">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/CatBoost-orange?logo=catboost&logoColor=white">
  <img src="https://img.shields.io/badge/LightGBM-brightgreen">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

---

## 📌 Коротко

«Страж» — это задача антифрода **в реальном времени**, где ошибка в допущениях обычно дороже ошибки модели. Положительный класс редкий, постановка строго временная (без права на утечки), а полный набор — это 200M+ операций.

Финальное решение — не одна «волшебная» модель, а аккуратный **ансамбль разных сигналов**: CatBoost-семейство, multitask-нейросети, NN OOF-стек, LightGBM-форк и осторожный блендинг. Итог — **private PR-AUC 0.1574, Top 8**.

> 🎤 Подробный разбор с графиками — в [`guardian_solution_presentation.pdf`](guardian_solution_presentation.pdf).

---

## 📈 Как рос score

Почти каждый сильный прирост приходил не от «ещё одной модели», а от **нового типа сигнала** или более честной схемы обучения.

```
0.10  →  baseline CatBoost (time-aware split, downsampling, risk tables)
0.08  →  чистый SeqFormer (слабее в одиночку)
0.116 →  blend SeqFormer + baseline (diversity, а не доминирование)
0.12  →  сильный CatBoost + pseudo-labeling на pretest
0.135 →  ranker + CatBoost blend
0.1379→  доработанная multitask NN (standalone)
0.1549→  blend CatBoost + NN (модели перестали дублировать друг друга)
0.1494→  NN OOF stacking (standalone stack)
0.1411→  LightGBM rewrite (sanity check: сигналы реальные, не CatBoost-specific)
0.1574→  финальный blend  ← FINAL, private
```

| Этап | Сигнал / приём | Score |
|------|----------------|------:|
| Baseline | CatBoost-скелет | 0.10 |
| Sequence | SeqFormer в бленде | 0.116 |
| Pseudo | CatBoost + pseudo-labeling | 0.12 |
| Ranker | ranker + CatBoost | 0.135 |
| Multitask NN | blend CatBoost + NN | **0.1549** |
| **Финал** | финальный blend | **0.1574** |

Лучший собственный стек без внешнего public meta-blend — **0.1549**, то есть и без чужого ансамбля результат остался бы на уровне Top 8.

---

## 🗓️ Постановка задачи

`test` оценивается **по операциям, а не по клиентам**. Public-лидерборд — недели 1, 3 и 5; private — остальные 7 недель.

| `dataset_id` | split | период | метки |
|---|---|---|---|
| 0 | pretrain | 2023-10-01 — 2024-09-30 | нет (история) |
| 1 | train | 2024-10-01 — 2025-05-31 | RED / YELLOW + много GREEN без фидбэка |
| 2 | pretest | 2025-06-01 — 2025-08-09 | нет (история тестовых клиентов) |
| 3 | test | 2025-06-01 — 2025-08-09 | нужен submit |

- **633 683** операций в test · **94 241** test-клиентов · **100k** train-клиентов
- Главная метрика — **PR-AUC**

### Что бросалось в глаза в данных

1. **Дикий дисбаланс.** Всё неразмеченное считается зелёным: из 85.7M событий train размечено лишь 87 514 (51 438 RED, 36 076 YELLOW). Положительный класс — иголка в стоге сена.
2. **Telemetry-поля почти пустые** (browser_language, battery, timezone — 90%+ пропусков). Использовать их приходится бережно: сама `missingness` становится признаком.
3. **История клиента важна.** 47.6% test-клиентов уже имели размеченные эпизоды в train — длинная история не роскошь, а база.

### Грязный split → осторожность

«Красивые» допущения заканчивались там же, где начинались дубли между pretest и test. Что делали вместо wishful thinking:

- **только каузальная история** — для каждого события используем лишь прошлое относительно `event_dttm`;
- **dedup с приоритетом TEST** — при пересечении `event_id` берём test-версию;
- **недельно-временная валидация** — смотрим не только общий score, но и разбивку по неделям;
- **никаких хрупких допущений** в духе «в test всегда ровно один день и всё чисто».

> Идея простая: лучше честный оффлайн-score, чем красивый фантом, который умирает на private.

---

## 🚀 Быстрый старт

```bash
pip install -r requirements.txt
# данные → guardian_data/ (см. guardian_data/README.md)
```

### Каноничный pipeline (CatBoost, production-like путь)

[`pipelines/final/guardian_full_pipeline_final_v2_fixpriors.py`](pipelines/final/guardian_full_pipeline_final_v2_fixpriors.py)

```bash
python pipelines/final/guardian_full_pipeline_final_v2_fixpriors.py \
  --data-dir guardian_data \
  --cache-dir cache \
  --out-dir runs/final_catboost \
  --use-gpu \
  --seed 42
```

Что внутри: финальная CatBoost-сборка с priors и стабилизацией блендинга, честный temporal split, causal feature engineering, осторожная pseudo-labeling-фаза на pretest, полный retrain перед экспортом `submission.csv`, плюс два экспертных хедда — `MAIN_HARD` (red vs hard negatives) и `YELLOW_SUPPRESSOR` (yellow vs hard greens).

### Сильная альтернативная ветка (multitask NN)

[`pipelines/nn/guardian_nn_tabular_pseudo_top30_v1.py`](pipelines/nn/guardian_nn_tabular_pseudo_top30_v1.py) — компактная нейросеть на top-30 каузальных признаках, multitask-хедды и bucket-wise inference. Памятка: [`pipelines/nn/README.md`](pipelines/nn/README.md).

```bash
python pipelines/nn/guardian_nn_tabular_pseudo_top30_v1.py \
  --input-path "guardian_data/*.parquet" \
  --output-dir runs/final_nn \
  --gpu \
  --max-epochs-honest 8 \
  --max-epochs-final 8
```

---

## 🧱 Архитектура решения

Один и тот же шаблон во всех сильных ветках: честная сборка признаков по истории → строгая временная валидация → ограниченная псевдоразметка → финальная дообучающая сборка.

```
┌─────────────────────────────────────────────────────────────┐
│  pretrain  │  honest train  │  validation  │  pretest │ test │
└─────┬──────────────┬──────────────┬──────────────┬──────────┘
      │              │              │              │
      ▼              ▼              ▼              ▼
 causal feat    priors +       pseudo-          inference
 build          temporal CV    labeling         + blend
      └──────────────┴──────────────┴──────────────┘
                          ▼
                final retrain + export
```

### Семейства моделей

| Ветка | Идея | Лучший вклад |
|---|---|---|
| **Baseline CatBoost** | скелет: time-aware split, downsampling зелёных + sample weights, risk tables, профили из pretrain | 0.10, якорь для всех блендов |
| **SeqFormer** | память клиента через attention поверх последовательности событий | 0.08 соло → 0.116 в бленде (diversity) |
| **Сильный CatBoost** | 4 задачи (MAIN / RECENT / SUSP / RG) + pseudo-labeling teacher на pretest | 0.12 → 0.135 с ranker |
| **Multitask NN** | разделение фич на stable / telemetry-группы, multitask heads | 0.1379 соло → **0.1549** в бленде |
| **NN OOF stacking** | NN OOF-предсказания (только out-of-fold) как фичи для CatBoost | 0.1494 standalone stack |
| **LightGBM fork** | переиспользование feature-логики на native categorical features | 0.1411, sanity check сигналов |

**Что пробовали, но не стало героем:** XGBoost, TabM, SHAP-прунинг, CoLES — либо без стабильного прироста, либо проигрывали по цене/пользе. Ranker сначала дал буст, дальше стал мешать.

---

## 📂 Структура репозитория

```
guardian-data-fusion-2026/
├── guardian_solution_presentation.pdf   # презентационный разбор решения
├── requirements.txt
├── guardian_data/                        # данные (не коммитятся) + формат сабмита
├── analysis/                             # SHAP/unions + поиск гиперпараметров CatBoost
└── pipelines/
    ├── final/         # каноничный финальный CatBoost pipeline и его предшественники
    ├── catboost/      # CatBoost-ветки, ансамбли, Kaggle-подобные и экспериментальные сборки
    ├── lgbm/          # baseline и pseudolabel LGBM-пайплайны
    ├── lightgbm/      # LightGBM from scratch и hybrid cat-features стек
    ├── hierarchical/  # иерархические и ranker-based эксперименты
    ├── nn/            # tabular NN, SAINT / Wide&Deep, TabM, inference-to-data ветки
    ├── xgboost/       # XGBoost-пайплайны
    └── reference/     # reference / meta-OOF и memory-optimized ветки
```

> В репозитории сознательно сохранена **вся история экспериментов** (110 уникальных пайплайнов), разложенная по семействам — чтобы было видно не только финал, но и путь к нему. Точные дубликаты удалены.

### Куда смотреть в первую очередь

1. [`pipelines/final/guardian_full_pipeline_final_v2_fixpriors.py`](pipelines/final/guardian_full_pipeline_final_v2_fixpriors.py) — основной production-like путь.
2. [`pipelines/nn/guardian_nn_tabular_pseudo_top30_v1.py`](pipelines/nn/guardian_nn_tabular_pseudo_top30_v1.py) — сильная альтернативная ветка.
3. [`pipelines/catboost/dfc_strazh_catboost_pipeline_pseudolabel_honest_v5_nnstack_oofsafe_0.1494.py`](pipelines/catboost/dfc_strazh_catboost_pipeline_pseudolabel_honest_v5_nnstack_oofsafe_0.1494.py) — CatBoost + NN OOF stacking.
4. [`pipelines/lightgbm/dfc_strazh_lightgbm_hybrid_cat_features_v1_fix1_0.1411.py`](pipelines/lightgbm/dfc_strazh_lightgbm_hybrid_cat_features_v1_fix1_0.1411.py) — LightGBM-форк.

---

## 🔑 Что по факту mattered

- честная time-aware валидация и недельные срезы;
- каузальные history-фичи и дедуп с приоритетом test;
- pseudo-labeling на pretest и OOF stacking без утечек;
- ансамбль **разных по смыслу** моделей вместо одной «идеальной».

**Вывод в одну строку:** Data Fusion «Страж» — задача по блендингу бустингов поверх честной временной постановки.

---

## 👥 Команда

Решение собрано в рамках Data Fusion Contest 2026.

## 📄 Лицензия

MIT — см. [`LICENSE`](LICENSE).
