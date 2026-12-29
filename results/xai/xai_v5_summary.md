# Multimodal XAI Summary — V5 (Unified Palette Suite | 100% | Seed 42)

## 1. Quantitative Patch-Blur Visual Faithfulness (All 110 DR Test Eyes)

- **Multi-Scale LayerCAM Deletion AUC (0–50%):** `0.4779 ± 0.3022` (vs Random: `+0.1988`, Wilcoxon $p = 1.633e-11$)
- **Grad-CAM++ Deletion AUC (0–50%):** `0.5000 ± 0.3127` (vs Random: `+0.1767`, Wilcoxon $p = 2.754e-10$)
- **Random Patch-Blur Deletion AUC (0–50%, 3 repeats):** `0.6767 ± 0.3002`

## 2. Global Mask-Aware Logit-Space SHAP Importance

| feature | n_obs_in_shap | mean_abs_logit_shap_normal | mean_abs_logit_shap_npdr | mean_abs_logit_shap_pdr | obs_only_mean_abs_npdr | obs_only_mean_abs_pdr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Age (years) | 153 | 0.0425 | 0.0399 | 0.0246 | 0.0602 | 0.0371 |
| Sex (Male) | 231 | 0.1974 | 0.0218 | 0.1597 | 0.0218 | 0.1597 |
| Diabetes History | 127 | 0.4303 | 0.214 | 0.1313 | 0.3893 | 0.2388 |
| Diabetes Duration (y) | 62 | 0.1505 | 0.0443 | 0.0717 | 0.1652 | 0.267 |
| Insulin Use | 60 | 0.0494 | 0.0098 | 0.0343 | 0.0378 | 0.1319 |
| Hypertension | 127 | 0.023 | 0.0073 | 0.0137 | 0.0132 | 0.0249 |
| Type 1 Diabetes | 127 | 0.0069 | 0.0083 | 0.0049 | 0.015 | 0.0089 |

## 3. Selected 4 Paper Cases

| tag | test_pos | image_id | patient_id | camera | true_class | vis_only_pred | multimodal_pred | confidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Case 1 (Normal) | 543 | img05973 | 3142 | Canon CR | Normal | Normal | Normal | 0.9998 |
| Case 2 (NPDR) | 700 | img07562 | 3974 | Canon CR | NPDR | NPDR | NPDR | 0.9964 |
| Case 3 (PDR) | 1560 | img15511 | 8133 | Canon CR | PDR | PDR | PDR | 1.0 |
| Case 4 (MM-Rescued) | 1331 | img13418 | 7062 | Canon CR | NPDR | Normal | NPDR | 0.7811 |