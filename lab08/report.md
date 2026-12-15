# Lab 8: Quantization and Export

## Goals of the Project

The goal of this project is to explore practical model compression, numerical precision optimization, model export, and reproducible data pipeline practices so machine learning models can be deployed efficiently under real-world hardware and latency constraints[cite: 1, 2]. Specifically, this project focuses on:

* Quantizing tensor weights at multiple bit widths and measuring reconstruction error to understand precision vs. accuracy trade-offs
* Applying post-training dynamic and static quantization using a hardware-appropriate backend
* Exporting a PyTorch model to ONNX and verifying numerical agreement and runtime latency in ONNX Runtime
* Combining quantization with pruning and knowledge distillation, comparing all resulting variants across accuracy, latency, and model size, and matching each variant to target deployment environments (Cloud, Edge, Mobile, and TinyML)
* Preserving and committing a reproducible, leakage-free data pipeline baseline and evaluation metrics from Lab 4 on the UCI Adult dataset[cite: 1, 2]

## Approach and How It Works

The project is implemented in `quantization_export.py` as a single reproducible workflow that runs sequentially from tensor-level math up to end-to-end model evaluation and data pipeline artifact generation[cite: 1, 2]:

1. **Deterministic Setup & Artifact Organization:** Sets fixed random seeds for NumPy and PyTorch and creates the `lab08_artifacts/` directory (along with `lab08_artifacts/results/`) to store CSV tables, PNG charts, serialized models, the fitted preprocessor, and `metrics.json`[cite: 1, 2].
2. **Manual Quantization Simulation:** Generates a multi-channel weight tensor and simulates symmetric quantization and dequantization across `int8`, `int4`, and `int2` for both per-tensor and per-channel scaling, recording MSE, RMSE, and MAE[cite: 1].
3. **Model Training & Compression on CIFAR-10:** Trains a convolutional baseline (`SmallCNN`) on CIFAR-10, derives a pruned variant (unstructured L1 weight pruning with fine-tuning) and a distilled student model (`width_mult=0.5` trained using cross-entropy and KL-divergence temperature-scaled soft targets from the baseline teacher), and applies dynamic and static quantization—including combined `pruned+quant` and `distilled+quant` variants[cite: 1].
4. **ONNX Export & Runtime Validation:** Exports the baseline PyTorch model via `torch.onnx.export`, validates the ONNX graph with `onnx.checker`, compares PyTorch and ONNX Runtime outputs for maximum absolute difference (`<= 1e-4`), and benchmarks ONNX Runtime inference latency[cite: 1].
5. **Trade-off Analysis & Deployment Mapping:** Evaluates all seven model variants on test accuracy, CPU latency, and serialized file size, plots accuracy against latency and size, and maps variants to Cloud, Edge, Mobile, and TinyML targets[cite: 1].
6. **Lab 4 Baseline Pipeline Integration:** Loads the UCI Adult dataset (`version=2`, `48,842` rows, `15` columns), performs schema/range and duplicate-conflict checks, applies a leakage-free `70/30` stratified split and train-only cleaning/imputation/outlier clipping/deduplication, evaluates derived features (`capital_net` and `hours_per_age`) with `LogisticRegression`, computes a SHA-256 hash of the processed training features, and saves `preprocessor.joblib` and `metrics.json`[cite: 1, 2].

## Task-by-Task Breakdown

### Task 1: Manual Quantization Error Analysis (`int8`, `int4`, `int2`)
* Quantizes a weight tensor using symmetric scaling (`scale = max(abs(w)) / qmax`, zero-point `0`) across `int8`, `int4`, and `int2` bit widths and dequantizes back to floating-point values
* Compares **per-tensor** scaling against **per-channel** scaling (along output channels) by computing MSE, RMSE, and MAE
* Exports `task1_manual_quant_error.csv` and generates `chart_task1_manual_quant_mse.png`[cite: 1]

### Task 2: Post-Training Dynamic Quantization
* Selects the quantization backend automatically (`qnnpack` on Apple Silicon `arm64`/`aarch64` macOS, and `fbgemm` on Intel/AMD/other platforms) and records the backend used
* Applies `torch.ao.quantization.quantize_dynamic` (`torch.qint8` on `nn.Linear` layers) to the model and measures test accuracy, model size, and CPU latency[cite: 1]

### Task 3: Post-Training Static Quantization
* Calibrates observers on a **500-image** subset (`calib_subset`) using the selected backend's quantization configuration before converting weights and activations to quantized representations
* Uses a representative real-data calibration subset so activation min/max ranges reflect true feature distributions rather than synthetic or out-of-distribution values, avoiding clipped ranges or excessive quantization error
* Evaluates the statically quantized model's accuracy, size, and latency[cite: 1]

### Task 4: ONNX Export and Numerical Validation
* Exports the baseline PyTorch model to `baseline_model.onnx` using `torch.onnx.export` with constant folding and dynamic batch axes, and verifies structural validity with `onnx.checker.check_model`
* Runs inference on test batches in both PyTorch and ONNX Runtime (`CPUExecutionProvider`) to verify that outputs match within the `1e-4` maximum absolute difference threshold
* Measures ONNX Runtime inference latency and saves the exported ONNX artifact[cite: 1]

### Task 5: Pruning, Distillation, Variant Comparison & Deployment Selection
* Builds and evaluates a single comparison table (`task5_variant_comparison.csv`) covering all seven variants: `baseline`, `pruned`, `distilled`, `dynamic_quant`, `static_quant`, `pruned+quant`, and `distilled+quant`
* Generates `chart_task5_variant_tradeoffs.png` plotting accuracy vs. latency and accuracy vs. model size
* Provides deployment recommendations for **Cloud** (prioritizing accuracy/throughput), **Edge** (balancing low latency and compact memory), **Mobile** (prioritizing small footprint and fast execution), and **TinyML** (prioritizing minimal memory and compute footprint)[cite: 1]

### Task 6: Lab 4 Data Pipeline & Baseline Metrics Artifact
* Fetches UCI Adult (`fetch_openml(name='adult', version=2, as_frame=True)`), logs `48,842` rows and `15` columns, treats `'?'` as missing, checks schema ranges (`age` 17–90, `hours-per-week` 1–99, `capital-gain` 0–99999, `capital-loss` 0–4356) without silently dropping rows, and audits duplicate feature rows with conflicting income labels
* Performs a `70/30` stratified train/test split before cleaning, fits imputation/1st–99th percentile clipping/deduplication on training data only (keeping the test set untouched), evaluates `LogisticRegression` accuracy and F1 with and without `capital_net` and `hours_per_age`, computes the processed training data SHA-256 hash, and saves `results/preprocessor.joblib` and `results/metrics.json` for commit[cite: 1, 2]
