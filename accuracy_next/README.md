# B01 accuracy experiment
Place this entire accuracy_next directory under your current Bayberry-LingBot project root. No original model files are replaced. Requires original B01 images, existing frozen LingBot backbone, and installed dependencies.

1. Smoke test (synthetic tensors only):
   `.\.venv\Scripts\python.exe accuracy_next/train_patch.py --smoke-test`
2. Train on original labels, keeping all 12735 B01 observations and the previous fruit-based split:
   `.\.venv\Scripts\python.exe accuracy_next/train_patch.py --images images --device cuda --feature-batch 4 --batch 64 --epochs 25 --out runs/patch_B01_original`
3. Calibration (fit only validation fruit, never the test labels):
   `.\.venv\Scripts\python.exe src/calibrate_b01.py --run runs/patch_B01_original --manifest data/fruit_timeseries.csv`
4. Send metrics.json, calibrated_metrics.json, history.csv, pred_internal_test.csv. The new best_patch_head.pt is incompatible with the old global-pooling head and must not replace it directly. Real image extraction and training have not been run here. Approx 480 MB for the float16 spatial feature file alone. If CUDA memory is insufficient, use --feature-batch 2 or 1.
5. After independent human review, repeat baseline and patch experiments using a new reviewed manifest and fresh output paths. Do not select a winner based solely on repeated evaluation on B6/B9. Preserve original labels and report any label or mask changes; use a new independent batch as final test. The supplied test errors file is diagnostic only, not a truth-correction list. No inferred severity labels or fake image data.
