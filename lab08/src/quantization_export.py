import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import psutil
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from thop import profile
from torch.utils.data import DataLoader, Subset
from torchinfo import summary
from tqdm import tqdm

sns.set_theme(style="whitegrid")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# TASK 1: MANUAL QUANTIZATION ERROR ANALYSIS (INT8, INT4, INT2)
# ==============================================================================
def quantize_symmetric(tensor: np.ndarray, num_bits: int, per_channel: bool = False):
    qmax = (2 ** (num_bits - 1)) - 1
    qmin = -(2 ** (num_bits - 1))

    if not per_channel:
        max_abs = np.max(np.abs(tensor))
        scale = max_abs / qmax if max_abs > 0 else 1.0
        q = np.clip(np.round(tensor / scale), qmin, qmax).astype(np.int32)
        dequant = q.astype(np.float32) * scale
        return q, dequant, scale

    # Channel axis = 0 (out_channels for Conv/Linear weights)
    out_channels = tensor.shape[0]
    reshaped = tensor.reshape(out_channels, -1)
    max_abs_ch = np.max(np.abs(reshaped), axis=1, keepdims=True)
    scales_ch = np.where(max_abs_ch > 0, max_abs_ch / qmax, 1.0).astype(np.float32)

    q_ch = np.clip(np.round(reshaped / scales_ch), qmin, qmax).astype(np.int32)
    dequant_ch = (q_ch.astype(np.float32) * scales_ch).reshape(tensor.shape)
    return q_ch.reshape(tensor.shape), dequant_ch, scales_ch.squeeze()


def run_task1_manual_quantization(out_dir: Path) -> pd.DataFrame:
    print("\n--- Task 1: Manual Quantization Error Analysis ---")
    rng = np.random.default_rng(42)
    # Simulate a realistic weight tensor (64 output channels, 3*3*16) with channel-wise scale variation
    channel_stds = rng.uniform(0.02, 0.25, size=(64, 1, 1, 1)).astype(np.float32)
    w = (rng.standard_normal((64, 16, 3, 3)).astype(np.float32)) * channel_stds

    records = []
    for bits in [8, 4, 2]:
        for per_ch in [False, True]:
            _, w_hat, _ = quantize_symmetric(w, num_bits=bits, per_channel=per_ch)
            mse = float(np.mean((w - w_hat) ** 2))
            rmse = float(np.sqrt(mse))
            mae = float(np.mean(np.abs(w - w_hat)))
            records.append(
                {
                    "bit_width": f"int{bits}",
                    "granularity": "per-channel" if per_ch else "per-tensor",
                    "mse": mse,
                    "rmse": rmse,
                    "mae": mae,
                }
            )

    df_q = pd.DataFrame(records)
    print(df_q.to_string(index=False))
    df_q.to_csv(out_dir / "task1_manual_quant_error.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_q, x="bit_width", y="mse", hue="granularity", ax=ax)
    ax.set_yscale("log")
    ax.set_title("Manual Symmetric Quantization MSE: Per-Tensor vs. Per-Channel")
    ax.set_xlabel("Bit Width")
    ax.set_ylabel("Mean Squared Error (log scale)")
    plt.tight_layout()
    plt.savefig(out_dir / "chart_task1_manual_quant_mse.png", dpi=200)
    plt.close()

    return df_q


# ==============================================================================
# MODEL DEFINITIONS & HELPERS FOR CIFAR-10 (TASKS 2, 3, 4, 5)
# ==============================================================================
class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10, width_mult: float = 1.0):
        super().__init__()
        c1 = max(8, int(32 * width_mult))
        c2 = max(16, int(64 * width_mult))
        c3 = max(32, int(128 * width_mult))
        hidden = max(32, int(128 * width_mult))

        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_model_size_mb(model: nn.Module, temp_path: Path) -> float:
    torch.save(model.state_dict(), temp_path)
    size_mb = temp_path.stat().st_size / (1024 * 1024)
    if temp_path.exists():
        temp_path.unlink()
    return float(size_mb)


def evaluate_torch_model(model: nn.Module, loader: DataLoader, device: str = "cpu") -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return float(correct / max(total, 1))


def measure_torch_latency_ms(
    model: nn.Module, sample_input: torch.Tensor, runs: int = 100, warmup: int = 15
) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample_input)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(sample_input)
        elapsed = time.perf_counter() - start
    return float((elapsed / runs) * 1000.0)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    lr: float = 1e-3,
    teacher: nn.Module | None = None,
    alpha: float = 0.5,
    temp: float = 3.0,
) -> nn.Module:
    device = "cpu"
    model.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = ce_loss(logits, labels)

            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(images)
                kd = kl_loss(
                    torch.log_softmax(logits / temp, dim=1),
                    torch.softmax(t_logits / temp, dim=1),
                ) * (temp * temp)
                loss = (1.0 - alpha) * loss + alpha * kd

            loss.backward()
            optimizer.step()

        val_acc = evaluate_torch_model(model, val_loader, device=device)
        print(f"  Epoch {epoch + 1}/{epochs} - Val Acc: {val_acc:.4f}")

    return model


def select_quant_backend() -> str:
    machine = platform.machine().lower()
    system = platform.system().lower()
    if system == "darwin" and ("arm" in machine or "aarch64" in machine):
        backend = "qnnpack"
    else:
        backend = "fbgemm"
    torch.backends.quantized.engine = backend
    return backend


def apply_dynamic_quant(model: nn.Module) -> nn.Module:
    model_copy = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(
        model_copy, {nn.Linear}, dtype=torch.qint8
    )


def apply_static_quant(model: nn.Module, calib_loader: DataLoader) -> nn.Module:
    model_copy = copy.deepcopy(model).cpu().eval()
    model_copy.qconfig = torch.ao.quantization.get_default_qconfig(
        torch.backends.quantized.engine
    )
    prepared = torch.ao.quantization.prepare(model_copy)
    with torch.no_grad():
        for images, _ in calib_loader:
            prepared(images)
    return torch.ao.quantization.convert(prepared)


def apply_pruning(model: nn.Module, amount: float = 0.4) -> nn.Module:
    pruned = copy.deepcopy(model).cpu().eval()
    for _, module in pruned.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return pruned


# ==============================================================================
# TASK 4: ONNX EXPORT & VALIDATION
# ==============================================================================
def run_task4_onnx_export(
    model: nn.Module, test_loader: DataLoader, out_dir: Path
) -> dict:
    print("\n--- Task 4: ONNX Export & Numerical Validation ---")
    model.eval().cpu()
    onnx_path = out_dir / "baseline_model.onnx"
    dummy_input = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0

    with torch.no_grad():
        for i, (images, _) in enumerate(test_loader):
            if i >= 20:
                break
            pt_out = model(images).numpy()
            ort_out = ort_sess.run(None, {"input": images.numpy()})[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            if diff > max_abs_diff:
                max_abs_diff = diff

    # Latency benchmark in ONNX Runtime (batch size 1)
    single_np = dummy_input.numpy()
    for _ in range(15):
        _ = ort_sess.run(None, {"input": single_np})
    start = time.perf_counter()
    runs = 100
    for _ in range(runs):
        _ = ort_sess.run(None, {"input": single_np})
    ort_latency_ms = float(((time.perf_counter() - start) / runs) * 1000.0)
    onnx_size_mb = float(onnx_path.stat().st_size / (1024 * 1024))

    within_tol = bool(max_abs_diff <= 1e-4)
    print(f"ONNX max abs diff vs PyTorch: {max_abs_diff:.2e} (<= 1e-4: {within_tol})")
    print(f"ONNX Runtime latency: {ort_latency_ms:.3f} ms | Size: {onnx_size_mb:.3f} MB")

    return {
        "onnx_max_abs_diff": max_abs_diff,
        "within_1e4_tolerance": within_tol,
        "onnx_latency_ms": ort_latency_ms,
        "onnx_size_mb": onnx_size_mb,
    }


# ==============================================================================
# TASKS 2, 3, 5: CIFAR-10 VARIANTS & DEPLOYMENT COMPARISON
# ==============================================================================
def run_tasks_2_3_5_variants(out_dir: Path) -> tuple[pd.DataFrame, dict]:
    print("\n--- Tasks 2, 3, 5: Quantization, Pruning, Distillation & Variant Comparison ---")
    backend = select_quant_backend()
    print(f"Selected quantization backend: {backend}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    data_root = out_dir / "data_cifar10"
    full_train = torchvision.datasets.CIFAR10(
        root=str(data_root), train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=str(data_root), train=False, download=True, transform=transform
    )

    # Use bounded subsets so execution is fast and reproducible on CPU
    train_subset = Subset(full_train, list(range(0, 8000)))
    calib_subset = Subset(full_train, list(range(8000, 8500)))  # 500 calibration images
    test_subset = Subset(test_set, list(range(0, 2000)))

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    calib_loader = DataLoader(calib_subset, batch_size=50, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=64, shuffle=False)

    sample_input = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    # 1. Baseline model
    print("Training Baseline SmallCNN...")
    baseline = SmallCNN(num_classes=10, width_mult=1.0)
    baseline = train_model(baseline, train_loader, test_loader, epochs=2, lr=1e-3)
    torch.save(baseline.state_dict(), out_dir / "baseline_model.pt")

    # 2. Pruned model
    print("Creating Pruned model (40% unstructured L1 pruning)...")
    pruned = apply_pruning(baseline, amount=0.4)
    pruned = train_model(pruned, train_loader, test_loader, epochs=1, lr=5e-4)

    # 3. Distilled student model (smaller width_mult=0.5 trained from baseline teacher)
    print("Training Distilled student model...")
    student = SmallCNN(num_classes=10, width_mult=0.5)
    distilled = train_model(
        student,
        train_loader,
        test_loader,
        epochs=2,
        lr=1e-3,
        teacher=baseline,
        alpha=0.6,
        temp=3.0,
    )

    # 4. Dynamic & Static Quantization (Task 2 & Task 3)
    print("Applying Dynamic Quantization...")
    dyn_quant = apply_dynamic_quant(baseline)

    print("Applying Static Quantization (calibrated on 500 images)...")
    stat_quant = apply_static_quant(baseline, calib_loader)

    # 5. Combined variants (Task 5)
    print("Applying Quantization to Pruned and Distilled models...")
    pruned_quant = apply_dynamic_quant(pruned)
    distilled_quant = apply_static_quant(distilled, calib_loader)

    # Task 4: ONNX export & validation on baseline
    onnx_metrics = run_task4_onnx_export(baseline, test_loader, out_dir)

    variants = {
        "baseline": baseline,
        "pruned": pruned,
        "distilled": distilled,
        "dynamic_quant": dyn_quant,
        "static_quant": stat_quant,
        "pruned+quant": pruned_quant,
        "distilled+quant": distilled_quant,
    }

    rows = []
    temp_ckpt = out_dir / "_tmp_variant.pt"
    for name, mdl in variants.items():
        acc = evaluate_torch_model(mdl, test_loader, device="cpu")
        lat_ms = measure_torch_latency_ms(mdl, sample_input, runs=100, warmup=15)
        size_mb = get_model_size_mb(mdl, temp_ckpt)
        rows.append(
            {
                "variant": name,
                "accuracy": round(acc, 4),
                "latency_ms": round(lat_ms, 3),
                "size_mb": round(size_mb, 3),
                "backend": backend if "quant" in name else "fp32",
            }
        )

    df_variants = pd.DataFrame(rows)
    print("\nVariant Comparison Table:")
    print(df_variants.to_string(index=False))
    df_variants.to_csv(out_dir / "task5_variant_comparison.csv", index=False)

    # Plot Accuracy vs Latency and Size
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.scatterplot(
        data=df_variants,
        x="latency_ms",
        y="accuracy",
        hue="variant",
        s=140,
        ax=axes[0],
    )
    for _, r in df_variants.iterrows():
        axes[0].annotate(
            r["variant"],
            (r["latency_ms"], r["accuracy"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    axes[0].set_title("Accuracy vs. Latency (CPU)")
    axes[0].set_xlabel("Latency per Sample (ms)")
    axes[0].set_ylabel("Test Accuracy")

    sns.scatterplot(
        data=df_variants,
        x="size_mb",
        y="accuracy",
        hue="variant",
        s=140,
        legend=False,
        ax=axes[1],
    )
    for _, r in df_variants.iterrows():
        axes[1].annotate(
            r["variant"],
            (r["size_mb"], r["accuracy"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    axes[1].set_title("Accuracy vs. Model Size")
    axes[1].set_xlabel("Serialized Size (MB)")
    axes[1].set_ylabel("Test Accuracy")

    plt.tight_layout()
    plt.savefig(out_dir / "chart_task5_variant_tradeoffs.png", dpi=200)
    plt.close()

    return df_variants, {"backend": backend, "onnx": onnx_metrics}


# ==============================================================================
# TASK 6: LAB 4 BASELINE PIPELINE + METRICS.JSON COMMIT ARTIFACT
# ==============================================================================
def run_task6_lab4_baseline(out_dir: Path) -> dict:
    print("\n--- Task 6: Lab 4 Adult Data Pipeline & Baseline Metrics ---")
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    adult = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
    raw_df = adult.frame.copy()
    raw_rows, raw_cols = raw_df.shape
    print(f"Raw UCI Adult shape: rows={raw_rows}, cols={raw_cols}")

    # Normalize '?' to NaN for schema validation & imputation
    df = raw_df.copy()
    for col in df.select_dtypes(include=["object", "category"]).columns:
        df[col] = df[col].astype(str).str.strip().replace("?", np.nan)

    numeric_cols = [
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ]
    cat_cols = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]
    target_col = "class"

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Range checks (without silently dropping rows)
    range_violations = {
        "age_out_17_90": int(((df["age"] < 17) | (df["age"] > 90)).sum()),
        "hours_out_1_99": int(
            ((df["hours-per-week"] < 1) | (df["hours-per-week"] > 99)).sum()
        ),
        "cap_gain_out_0_99999": int(
            ((df["capital-gain"] < 0) | (df["capital-gain"] > 99999)).sum()
        ),
        "cap_loss_out_0_4356": int(
            ((df["capital-loss"] < 0) | (df["capital-loss"] > 4356)).sum()
        ),
    }

    # Duplicate-conflict audit on feature columns
    feature_cols = numeric_cols + cat_cols
    dup_conflicts = int(
        df.groupby(feature_cols, dropna=False)[target_col].nunique().gt(1).sum()
    )

    y = df[target_col].astype(str).str.contains(">50K").astype(int)
    X = df[feature_cols].copy()

    # 70/30 stratified split BEFORE cleaning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    # Clip outliers to 1st/99th percentile computed on train only, and drop train exact duplicates
    train_combined = X_train.copy()
    train_combined["__target__"] = y_train.values
    train_combined = train_combined.drop_duplicates().reset_index(drop=True)
    y_train_clean = train_combined.pop("__target__")
    X_train_clean = train_combined

    lower_bounds = {}
    upper_bounds = {}
    for col in numeric_cols:
        q01 = float(np.nanpercentile(X_train_clean[col], 1))
        q99 = float(np.nanpercentile(X_train_clean[col], 99))
        lower_bounds[col] = q01
        upper_bounds[col] = q99
        X_train_clean[col] = np.clip(X_train_clean[col], q01, q99)
        X_test[col] = np.clip(X_test[col], q01, q99)

    def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        out["capital_net"] = out["capital-gain"] - out["capital-loss"]
        denom = np.maximum(out["age"] - 16.0, 1.0)
        out["hours_per_age"] = out["hours-per-week"] / denom
        return out

    # Baseline without derived features
    num_pipe_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre_base = ColumnTransformer(
        [("num", num_pipe_base, numeric_cols), ("cat", cat_pipe, cat_cols)]
    )
    clf_base = Pipeline(
        [
            ("prep", pre_base),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    clf_base.fit(X_train_clean, y_train_clean)
    pred_base = clf_base.predict(X_test)
    acc_base = float(accuracy_score(y_test, pred_base))
    f1_base = float(f1_score(y_test, pred_base))

    # With derived features
    X_train_feat = add_derived_features(X_train_clean)
    X_test_feat = add_derived_features(X_test)
    feat_num_cols = numeric_cols + ["capital_net", "hours_per_age"]

    pre_feat = ColumnTransformer(
        [("num", num_pipe_base, feat_num_cols), ("cat", cat_pipe, cat_cols)]
    )
    clf_feat = Pipeline(
        [
            ("prep", pre_feat),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    clf_feat.fit(X_train_feat, y_train_clean)
    pred_feat = clf_feat.predict(X_test_feat)
    acc_feat = float(accuracy_score(y_test, pred_feat))
    f1_feat = float(f1_score(y_test, pred_feat))

    joblib.dump(clf_feat.named_steps["prep"], results_dir / "preprocessor.joblib")

    processed_bytes = X_train_feat.to_csv(index=False).encode("utf-8")
    processed_sha256 = hashlib.sha256(processed_bytes).hexdigest()

    lab4_summary = {
        "raw_shape": [int(raw_rows), int(raw_cols)],
        "range_violations": range_violations,
        "duplicate_label_conflicts": dup_conflicts,
        "logreg_without_derived": {"accuracy": round(acc_base, 4), "f1": round(f1_base, 4)},
        "logreg_with_derived": {"accuracy": round(acc_feat, 4), "f1": round(f1_feat, 4)},
        "processed_train_sha256": processed_sha256,
    }
    print(json.dumps(lab4_summary, indent=2))
    return lab4_summary


def main() -> None:
    set_seed(42)
    out_dir = Path("lab08_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    df_manual = run_task1_manual_quantization(out_dir)
    df_variants, meta = run_tasks_2_3_5_variants(out_dir)
    lab4_summary = run_task6_lab4_baseline(out_dir)

    deployment_targets = {
        "Cloud": "baseline or distilled (high accuracy, throughput-friendly)",
        "Edge": "pruned+quant or static_quant (low latency, compact memory)",
        "Mobile": "distilled+quant or static_quant (small footprint, fast CPU/NPU execution)",
        "TinyML": "distilled+quant or pruned+quant (minimal parameter and activation memory)",
    }

    metrics_payload = {
        "system_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "quant_backend": meta["backend"],
        "onnx_validation": meta["onnx"],
        "manual_quantization": df_manual.to_dict(orient="records"),
        "variant_comparison": df_variants.to_dict(orient="records"),
        "deployment_recommendations": deployment_targets,
        "lab4_baseline": lab4_summary,
    }

    with open(out_dir / "results" / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nAll Lab 8 artifacts and metrics saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()