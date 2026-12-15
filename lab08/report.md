# Lab 8: Quantization and Export

This repository contains the code, generated charts/tables/models, and documentation for **Lab 8: Quantization and Export**, along with the baseline data pipeline milestone from **Lab 4**[cite: 1, 2].

## Repository Contents

* `quantization_export.py` — End-to-end script covering manual quantization error analysis, dynamic and static quantization, ONNX export and numerical validation, pruning/distillation variant comparisons, chart generation, and the Lab 4 Adult dataset baseline pipeline[cite: 1, 2].
* `requirements.txt` — Pinned Python dependencies for the project[cite: 3].
* `report.md` — Summary report of the methodology, validation checks, and results[cite: 1, 2].
* `lab08_artifacts/` — Generated outputs from running `quantization_export.py`[cite: 1, 2]:
  * `task1_manual_quant_error.csv` and `chart_task1_manual_quant_mse.png` — Manual `int8`, `int4`, and `int2` symmetric quantization error (`per-tensor` vs. `per-channel`)[cite: 1].
  * `task5_variant_comparison.csv` and `chart_task5_variant_tradeoffs.png` — Comparison of `baseline`, `pruned`, `distilled`, `dynamic_quant`, `static_quant`, `pruned+quant`, and `distilled+quant` across accuracy, latency, and size[cite: 1].
  * `baseline_model.onnx` and `baseline_model.pt` — Exported ONNX model and PyTorch baseline weights[cite: 1].
  * `results/metrics.json` and `results/preprocessor.joblib` — Lab 8 evaluation metrics and the Lab 4 fitted preprocessing pipeline on the UCI Adult dataset[cite: 1, 2].

## Environment Setup and Execution

1. Activate the virtual environment in `cmd`:
   ```cmd
   .venv\Scripts\activate.bat
