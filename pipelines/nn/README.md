# guardian_nn_tabular_pseudo_top30_v1

Новый нейронный пайплайн для задачи "Страж":

- causal tabular feature builder поверх prepared parquet shards;
- 30 сильных признаков, выбранных по мотивам лучшего LGBM-стека;
- multitask heads: red / suspicious / red-vs-yellow;
- temporal honest holdout;
- self-training на pretest с жестким pseudolabeling;
- final retrain на train + pseudo;
- bucket-wise inference для pretest/test.

## Пример запуска

```bash
python -u guardian_nn_tabular_pseudo_top30_v1.py \
  --input-path cache/guardian_original_memsafe/*.parquet \
  --output-dir runs_guardian_nn_tabular_top30_pseudo_v1 \
  --threads 16 \
  --gpu \
  --val-start "2025-05-01 00:00:00" \
  --neg-sample-mod-recent 10 \
  --neg-sample-mod-old 30 \
  --max-epochs-honest 8 \
  --max-epochs-final 8
```

## Основные выходы

- `valid_predictions_honest.parquet`
- `pretest_predictions_honest.parquet`
- `pseudo_selected.parquet`
- `pretest_predictions_final.parquet`
- `test_predictions_final.parquet`
- `metrics.json`
- `selected_top30_features.json`

## Что я бы тюнил первым

- `multitask_inference_blend`
- `pseudo_*` thresholds
- `pseudo_max_red / pseudo_max_yellow / pseudo_max_green`
- `neg_sample_mod_recent / neg_sample_mod_old`
- `hidden_dim`, `dropout`, `max_epochs_final`
