# pipelines/final

Каноничный финальный CatBoost-pipeline и его предшественники.

**Главный вход:** `guardian_full_pipeline_final_v2_fixpriors.py` — финальная сборка
с priors, стабилизацией блендинга, экспертными хеддами `MAIN_HARD` и
`YELLOW_SUPPRESSOR`, осторожным pseudo-labeling на pretest и полным retrain перед
экспортом `submission.csv`.

Остальные файлы — более ранние версии того же пути (`_final`, `_final_v2`,
`_fixhash`, `_fixed_0.12`), оставлены для истории.
