# B01 model
- Backbone: frozen LingBot-Vision ViT-S/16, exact checkpoint hash checked at load.
- Head: original ordinal + six-defect multitask architecture; freshly trained on B01 training fruits.
- Current head: `bayberry_app/data/best_heads.pt`, `scope=B01_only`.
- Configuration: `bayberry_app/data/calibration_config.json` (mirror in `configs/decision_thresholds.json`).
- Results: `results/B01_retrain/`; replay and metrics for the deployed head in `bayberry_app/data/`.
