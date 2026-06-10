# pipelines/catboost

CatBoost-семейство: 4-задачная схема (MAIN / RECENT / SUSP / RG), pseudo-labeling
teacher на pretest, NN OOF stacking, ансамбли и экспериментальные сборки.

**Сильнейшие:**
- `dfc_strazh_catboost_pipeline_pseudolabel_honest_v5_nnstack_oofsafe_0.1494.py` — CatBoost + NN OOF stacking (0.1494);
- `dfc_strazh_catboost_pipeline_pseudolabel_honest_v6_consensus_hardneg_0.1494.py` — consensus + hard negatives.
