"""
Lab 7 - Compression: pruning and distillation  (Fashion-MNIST)

Structure follows the lab sheet and Reddi, "Introduction to Machine Learning Systems":
  Task 1  baseline (oversized) CNN                       -> Ch.9 efficiency: model / compute
  Task 2  magnitude pruning: global, layer-wise, structured -> Ch.10 s10.4 Model Compression (pruning)
  Task 3  latency + dense vs sparse on-disk size
  Task 4  knowledge distillation                          -> Ch.10 s10.4 Model Compression (distillation)
  Task 5  summary table by Ch.9 pillars: data, model, compute, energy + conclusion

Run:  python lab7_compression.py        (set QUICK = True below for a fast smoke test)
Outputs (folder results_lab7/): PNG figures, results.csv/.parquet/.joblib, summary_table.csv, report.txt
"""
import copy
import gzip
import random
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits  # installed together with scikit-learn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from tqdm import tqdm

warnings.filterwarnings("ignore")
try:
    from torchinfo import summary as torchinfo_summary
except Exception:
    torchinfo_summary = None
try:
    from thop import profile as thop_profile
except Exception:
    thop_profile = None
try:
    from codecarbon import OfflineEmissionsTracker
except Exception:
    OfflineEmissionsTracker = None

# =============================================================================
# CONFIG
# =============================================================================
SEED = 42
QUICK = False                 # True = tiny run (1 epoch, 10k images) just to test that everything works
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # training device; latency is ALWAYS measured on CPU
OUT = Path("results_lab7")
DATA_DIR = Path("data")
BATCH = 128
BASELINE_EPOCHS = 8
FT_EPOCHS = 3                 # lab sheet: fine-tune 3 epochs with mask fixed
STUDENT_EPOCHS = 10
BASE_LR, FT_LR, STUDENT_LR = 1e-3, 5e-4, 1e-3
SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]   # lab sheet
FILTER_RATIOS = [0.10, 0.25, 0.50]             # lab sheet
T_KD, ALPHA = 4.0, 0.5                         # lab sheet
KL_LITERAL = False   # False: standard Hinton KL(teacher||student). True: literal KL(student||teacher) as written on the sheet
N_SEEDS = 3          # student plain vs distilled is repeated over seeds (gain is small, so one seed is not trustworthy)
LAT_THREADS = 1      # threads used when timing, for stable numbers
ENERGY_PASSES = 5    # passes over the 10k test set when measuring inference energy
TRAIN_SUBSET = None
SHOW_PLOTS = True

if QUICK:
    BASELINE_EPOCHS = FT_EPOCHS = STUDENT_EPOCHS = 1
    N_SEEDS, ENERGY_PASSES, TRAIN_SUBSET = 1, 1, 10000


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# =============================================================================
# DATA   (Ch.9 pillar: data)
# =============================================================================
def load_data():
    tr = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    te = datasets.FashionMNIST(DATA_DIR, train=False, download=True)

    def prep(ds):
        x = ds.data.float().div(255.0).sub(0.2860).div(0.3530).unsqueeze(1)
        return x, ds.targets.clone()

    x_tr, y_tr = prep(tr)
    x_te, y_te = prep(te)
    if TRAIN_SUBSET:
        x_tr, y_tr = x_tr[:TRAIN_SUBSET], y_tr[:TRAIN_SUBSET]
    return x_tr, y_tr, x_te, y_te


# =============================================================================
# MODELS
# =============================================================================
class CNN(nn.Module):
    """Oversized baseline / teacher. With widths (32,64,128) and hidden=144 -> 997,434 parameters (~1M)."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=144, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))   # 14 -> 7
        x = F.relu(self.conv3(x))              # 7x7
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


class StudentCNN(nn.Module):
    """Compact student: 99,550 parameters (~100k)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 60)
        self.fc2 = nn.Linear(60, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def make_baseline():
    return CNN(32, 64, 128, 144, 0.25)


def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    nonzero = sum(int((p != 0).sum()) for p in m.parameters())
    return total, nonzero


def weight_sparsity(m):
    w = [p for p in m.parameters() if p.dim() > 1]
    return sum(int((p == 0).sum()) for p in w) / sum(p.numel() for p in w)


def count_macs(model):
    """(dense MACs, MACs of non-zero weights only) per sample, via forward hooks on conv/linear layers."""
    m = copy.deepcopy(model).cpu().eval()
    stats, hooks = [], []

    def hook(mod, inp, out):
        pos = out.shape[2] * out.shape[3] if out.dim() == 4 else 1
        stats.append((mod.weight.numel() * pos, int((mod.weight != 0).sum()) * pos))

    for layer in m.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        m(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return sum(s[0] for s in stats), sum(s[1] for s in stats)


# =============================================================================
# ENERGY (Ch.9 pillar: energy) - CodeCarbon estimates; offline so no network lookup is needed
# =============================================================================
@contextmanager
def energy_tracker(name, store):
    tracker = None
    if OfflineEmissionsTracker is not None:
        try:
            tracker = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False,
                                              log_level="error", measure_power_secs=1, project_name=name)
            tracker.start()
        except Exception:
            tracker = None
    t0 = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - t0
        kwh = float("nan")
        if tracker is not None:
            try:
                tracker.stop()
                kwh = float(tracker.final_emissions_data.energy_consumed)
            except Exception:
                try:
                    kwh = float(tracker._total_energy.kWh)
                except Exception:
                    pass
        store[name] = {"seconds": seconds, "kwh": kwh}


# =============================================================================
# TRAIN / EVAL
# =============================================================================
def kd_loss(s_logits, y, t_logits, T=T_KD, alpha=ALPHA):
    """alpha*CE(student,labels) + (1-alpha)*T^2*KL(...)  (lab sheet formula)."""
    ce = F.cross_entropy(s_logits, y)
    s_logp = F.log_softmax(s_logits / T, dim=1)
    t_logp = F.log_softmax(t_logits / T, dim=1)
    if KL_LITERAL:   # KL(student || teacher)
        kl = F.kl_div(t_logp, s_logp.exp(), reduction="batchmean")
    else:            # KL(teacher || student): standard distillation (Hinton et al.)
        kl = F.kl_div(s_logp, t_logp.exp(), reduction="batchmean")
    return alpha * ce + (1 - alpha) * T * T * kl


@torch.no_grad()
def apply_masks(model, masks):
    params = dict(model.named_parameters())
    for n, m in masks.items():
        params[n].mul_(m)


def train_model(model, loader, epochs, lr, masks=None, desc="train", test_loader=None):
    """Adam training. Batches with 3 tensors (x, y, teacher_logits) use the distillation loss.
    If masks are given they are re-applied after every optimizer step, so pruned weights stay zero."""
    model.to(DEVICE)
    if masks is not None:
        masks = {n: m.to(DEVICE) for n, m in masks.items()}
        apply_masks(model, masks)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in tqdm(range(epochs), desc=desc, leave=False):
        model.train()
        for batch in loader:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            out = model(xb)
            loss = kd_loss(out, yb, batch[2].to(DEVICE)) if len(batch) == 3 else F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if masks is not None:
                apply_masks(model, masks)
        if test_loader is not None:
            history.append(evaluate(model, test_loader)[0])
    return history


@torch.no_grad()
def evaluate(model, loader, device=None):
    dev = device or DEVICE
    model.to(dev).eval()
    preds, ys = [], []
    for xb, yb in loader:
        preds.append(model(xb.to(dev)).argmax(1).cpu())
        ys.append(yb)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return 100 * accuracy_score(y, p), 100 * f1_score(y, p, average="macro")


@torch.no_grad()
def predict_logits(model, x, bs=2048):
    model.to(DEVICE).eval()
    return torch.cat([model(x[i:i + bs].to(DEVICE)).cpu() for i in range(0, len(x), bs)])


# =============================================================================
# PRUNING (Ch.10 s10.4)
# =============================================================================
def prunable(model):
    return {n: p for n, p in model.named_parameters() if p.dim() > 1}   # conv + linear weights (no biases)


def make_masks(model, sparsity, mode):
    """Rank weights by |w| and mask the smallest ones. mode='global' (one threshold for the whole net)
    or 'layerwise' (each layer pruned by the same fraction)."""
    params = prunable(model)
    if sparsity <= 0:
        return {n: torch.ones_like(p) for n, p in params.items()}
    masks = {}
    if mode == "global":
        flat = torch.cat([p.detach().abs().flatten() for p in params.values()]).cpu()
        k = max(1, int(round(sparsity * flat.numel())))
        thr = torch.kthvalue(flat, k).values.item()
        for n, p in params.items():
            masks[n] = (p.detach().abs() > thr).float()
    else:
        for n, p in params.items():
            a = p.detach().abs().flatten().cpu()
            k = max(1, int(round(sparsity * a.numel())))
            thr = torch.kthvalue(a, k).values.item()
            masks[n] = (p.detach().abs() > thr).float()
    return masks


def structured_prune(model, ratio):
    """Physically remove the `ratio` fraction of filters with the smallest L2 norm in every conv layer.
    The result is a genuinely smaller DENSE network (next layer's input channels are sliced too)."""
    model = copy.deepcopy(model).cpu()
    keep = {}
    for name in ("conv1", "conv2", "conv3"):
        w = getattr(model, name).weight.detach()
        norms = w.flatten(1).norm(p=2, dim=1)
        n_keep = max(1, int(round(w.shape[0] * (1 - ratio))))
        keep[name] = torch.sort(torch.topk(norms, n_keep).indices).values
    k1, k2, k3 = keep["conv1"], keep["conv2"], keep["conv3"]
    hidden, c3_old = model.fc1.out_features, model.conv3.out_channels
    new = CNN(len(k1), len(k2), len(k3), hidden, dropout=model.drop.p)
    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[k1]); new.conv1.bias.copy_(model.conv1.bias[k1])
        new.conv2.weight.copy_(model.conv2.weight[k2][:, k1]); new.conv2.bias.copy_(model.conv2.bias[k2])
        new.conv3.weight.copy_(model.conv3.weight[k3][:, k2]); new.conv3.bias.copy_(model.conv3.bias[k3])
        w = model.fc1.weight.view(hidden, c3_old, 7, 7)[:, k3].reshape(hidden, -1)
        new.fc1.weight.copy_(w); new.fc1.bias.copy_(model.fc1.bias)
        new.fc2.weight.copy_(model.fc2.weight); new.fc2.bias.copy_(model.fc2.bias)
    return new


# =============================================================================
# SIZE / LATENCY (Task 3)
# =============================================================================
def disk_sizes(model, tag):
    """Bytes on disk: dense state_dict (.pt), sparse CSR (.npz, uncompressed), gzip of the dense file."""
    d = OUT / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    pt = d / f"{tag}.pt"
    torch.save(model.state_dict(), pt)
    dense = pt.stat().st_size
    gz = len(gzip.compress(pt.read_bytes(), compresslevel=6))
    arrays = {}
    for n, t in model.state_dict().items():
        a = t.cpu().numpy()
        if a.ndim > 1:
            csr = sp.csr_matrix(a.reshape(a.shape[0], -1))
            arrays[n + ".data"] = csr.data.astype(np.float32)
            arrays[n + ".indices"] = csr.indices.astype(np.int32)
            arrays[n + ".indptr"] = csr.indptr.astype(np.int32)
            arrays[n + ".shape"] = np.array(a.shape, dtype=np.int32)
        else:
            arrays[n] = a
    npz = d / f"{tag}_csr.npz"
    np.savez(npz, **arrays)
    return dense, npz.stat().st_size, gz


@torch.no_grad()
def latency_ms(model, batch, runs=200, warmup=30):
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(batch, 1, 28, 28)
    prev = torch.get_num_threads()
    torch.set_num_threads(LAT_THREADS)
    for _ in range(warmup):
        m(x)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        m(x)
        ts.append((time.perf_counter() - t) * 1e3)
    torch.set_num_threads(prev)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def time_ms(fn, reps=200, warm=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def fc_kernel_benchmark(weights_by_target):
    """Dense GEMM vs scipy CSR sparse-dense product on the real pruned fc1 weight matrix (single thread)."""
    rows = []
    for target, W in weights_by_target.items():
        W = W.detach().cpu().numpy().astype(np.float32)
        Wcsr = sp.csr_matrix(W)
        for batch in (1, 64):
            X = np.random.randn(W.shape[1], batch).astype(np.float32)
            with threadpool_limits(limits=1):
                d = time_ms(lambda: W @ X)
                s = time_ms(lambda: Wcsr @ X)
            rows.append(dict(target=target, batch=batch, dense_ms=d, csr_ms=s, speedup=d / s))
    return pd.DataFrame(rows)


def inference_energy(model, x_test, store, name):
    m = copy.deepcopy(model).cpu().eval()
    with energy_tracker(name, store):
        with torch.no_grad():
            for _ in range(ENERGY_PASSES):
                for i in range(0, len(x_test), 500):
                    m(x_test[i:i + 500])
    n = ENERGY_PASSES * len(x_test)
    return store[name]["kwh"] * 1e6 / n * 1000   # mWh per 1000 inferences


def profile_variant(v, test_loader, x_test, E):
    cpu = copy.deepcopy(v["model"]).cpu()
    acc, f1 = evaluate(cpu, test_loader, device="cpu")
    total, nonzero = count_params(cpu)
    dense_b, csr_b, gz_b = disk_sizes(cpu, v["name"])
    macs, macs_eff = count_macs(cpu)
    l1, l1_p95 = latency_ms(cpu, 1, runs=300)
    l128, l128_p95 = latency_ms(cpu, 128, runs=60, warmup=10)
    e_inf = inference_energy(cpu, x_test, E, f"inf_{v['name']}")
    return dict(name=v["name"], family=v["family"], target=v["target"], acc=acc, f1=f1,
                acc_pre_ft=v.get("acc_pre_ft", acc), params_total=total, params_nonzero=nonzero,
                weight_sparsity=weight_sparsity(cpu), size_dense=dense_b, size_csr=csr_b, size_gz=gz_b,
                macs=macs, macs_eff=macs_eff, lat1=l1, lat1_p95=l1_p95, lat128=l128, lat128_p95=l128_p95,
                inf_mwh_1k=e_inf, train_kwh_total=v["train_kwh_total"], epochs_total=v["epochs_total"],
                supervision=v["supervision"])


# =============================================================================
# EXPERIMENT STAGES
# =============================================================================
def run_unstructured(base_state, mode, train_loader, test_loader, E, base_kwh, base_epochs):
    variants, layer_tbl = [], {}
    for s in tqdm(SPARSITIES[1:], desc=f"{mode} pruning"):
        model = make_baseline()
        model.load_state_dict(base_state)
        masks = make_masks(model, s, mode)
        apply_masks(model, masks)
        acc_pre, _ = evaluate(model, test_loader)
        name = f"{mode}_s{s}"
        with energy_tracker(name, E):
            train_model(model, train_loader, FT_EPOCHS, FT_LR, masks=masks, desc=name)
        model.cpu()
        layer_tbl[s] = {n: float((p == 0).float().mean()) for n, p in prunable(model).items()}
        variants.append(dict(name=name, family=mode, target=s, model=model, acc_pre_ft=acc_pre,
                             train_kwh_total=base_kwh + E[name]["kwh"], epochs_total=base_epochs + FT_EPOCHS,
                             supervision="hard labels (fine-tune, fixed mask)"))
    return variants, pd.DataFrame(layer_tbl)


def run_structured(base_model, train_loader, test_loader, E, base_kwh, base_epochs):
    variants = []
    for r in tqdm(FILTER_RATIOS, desc="structured pruning"):
        model = structured_prune(base_model, r)
        acc_pre, _ = evaluate(model, test_loader)
        name = f"structured_f{r}"
        with energy_tracker(name, E):
            train_model(model, train_loader, FT_EPOCHS, FT_LR, desc=name)
        model.cpu()
        variants.append(dict(name=name, family="structured", target=r, model=model, acc_pre_ft=acc_pre,
                             train_kwh_total=base_kwh + E[name]["kwh"], epochs_total=base_epochs + FT_EPOCHS,
                             supervision="hard labels (fine-tune)"))
    return variants


def run_distillation(teacher, data, test_loader, E, teacher_kwh):
    x_tr, y_tr, _, _ = data
    t_logits = predict_logits(teacher, x_tr)
    records, hist, models, kwh = [], {}, {}, {}
    for i in range(N_SEEDS):
        seed = SEED + i
        for kind in ("plain", "kd"):
            set_seed(seed)                      # same init for plain and KD student
            student = StudentCNN()
            g = torch.Generator().manual_seed(seed)   # same batch order for both
            ds = TensorDataset(x_tr, y_tr) if kind == "plain" else TensorDataset(x_tr, y_tr, t_logits)
            loader = DataLoader(ds, batch_size=BATCH, shuffle=True, generator=g)
            name = f"student_{kind}_seed{seed}"
            with energy_tracker(name, E):
                h = train_model(student, loader, STUDENT_EPOCHS, STUDENT_LR, desc=name, test_loader=test_loader)
            student.cpu()
            acc, f1 = evaluate(student, test_loader)
            records.append(dict(kind=kind, seed=seed, acc=acc, f1=f1))
            if i == 0:
                models[kind], hist[kind], kwh[kind] = student, h, E[name]["kwh"]
    variants = []
    for kind in ("plain", "kd"):
        extra = teacher_kwh if kind == "kd" else 0.0     # KD also needs the teacher to exist
        variants.append(dict(name=f"student_{kind}", family=f"student_{kind}", target=np.nan, model=models[kind],
                             train_kwh_total=kwh[kind] + extra, epochs_total=STUDENT_EPOCHS,
                             supervision="hard labels" if kind == "plain" else f"hard + teacher soft labels (T={T_KD:g})"))
    return variants, pd.DataFrame(records), hist


# =============================================================================
# PLOTS
# =============================================================================
def savefig(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")


def plot_sparsity_curves(df, layer_tbl):
    base = df[df.family == "baseline"].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    for fam, col, mk in [("global", "C0", "o"), ("layerwise", "C1", "s")]:
        d = df[df.family == fam].sort_values("target")
        xs = [0] + list(d.target * 100)
        a.plot(xs, [base.acc] + list(d.acc), marker=mk, color=col, label=f"{fam} magnitude (after 3-epoch fine-tune)")
        a.plot(xs, [base.acc] + list(d.acc_pre_ft), ls="--", marker=mk, mfc="none", color=col, alpha=0.7,
               label=f"{fam} magnitude (before fine-tune)")
    d = df[df.family == "structured"].sort_values("target")
    a.plot(d.eff_sparsity * 100, d.acc, marker="^", color="C2", label="structured filter pruning (fine-tuned)")
    for _, r in d.iterrows():
        a.annotate(f"{int(round(r.target * 100))}% filters", (r.eff_sparsity * 100, r.acc),
                   textcoords="offset points", xytext=(6, -14), fontsize=8)
    a.axhline(base.acc, color="gray", ls=":", label="dense baseline")
    a.set_xlabel("sparsity (% of weights zero; structured: % of parameters removed)")
    a.set_ylabel("test accuracy (%)")
    a.set_title("Accuracy vs sparsity")
    a.legend(fontsize=8, loc="lower left")
    lt = (layer_tbl * 100)
    lt.columns = [f"{int(c * 100)}%" for c in lt.columns]
    sns.heatmap(lt, annot=True, fmt=".0f", cmap="viridis", ax=ax[1], cbar_kws={"label": "% weights pruned"})
    ax[1].set_title("Global pruning: sparsity chosen per layer")
    ax[1].set_xlabel("global sparsity target")
    fig.tight_layout()
    savefig(fig, "fig1_accuracy_vs_sparsity.png")


def plot_latency_size(df, kernel_df, noise):
    base = df[df.family == "baseline"].iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    a = ax[0]
    for fam, col, mk in [("global", "C0", "o"), ("layerwise", "C1", "s")]:
        d = df[df.family == fam].sort_values("target")
        a.plot([0] + list(d.target * 100), [base.lat1] + list(d.lat1), marker=mk, color=col, label=fam + " (zeros kept in dense tensors)")
    d = df[df.family == "structured"].sort_values("target")
    a.plot(d.eff_sparsity * 100, d.lat1, marker="^", color="C2", label="structured (smaller dense net)")
    a.axhspan(base.lat1 * (1 - noise), base.lat1 * (1 + noise), color="gray", alpha=0.25, label="baseline noise band")
    a.set_xlabel("sparsity (%)"); a.set_ylabel("CPU latency, batch 1 (ms, median)")
    a.set_title("End-to-end latency (PyTorch dense kernels)"); a.legend(fontsize=8); a.set_ylim(bottom=0)
    b = ax[1]
    for batch, col in [(1, "C3"), (64, "C4")]:
        d = kernel_df[kernel_df.batch == batch].sort_values("target")
        b.plot(d.target * 100, d.speedup, marker="o", color=col, label=f"fc1 layer, batch {batch}")
    b.axhline(1.0, color="k", ls="--", lw=1)
    b.set_yscale("log")
    b.set_xlabel("sparsity of fc1 (%)"); b.set_ylabel("speed-up of CSR over dense GEMM (x)")
    b.set_title("Sparse (CSR) vs dense kernel: >1 means faster"); b.legend(fontsize=8)
    c = ax[2]
    g = df[df.family == "global"].sort_values("target")
    l = df[df.family == "layerwise"].sort_values("target")
    c.plot([0] + list(g.target * 100), [base.size_dense / 1e3] + list(g.size_dense / 1e3), "k-o", label="dense .pt (zeros stored)")
    c.plot([0] + list(g.target * 100), [base.size_csr / 1e3] + list(g.size_csr / 1e3), "C0-o", label="CSR .npz (global)")
    c.plot([0] + list(l.target * 100), [base.size_csr / 1e3] + list(l.size_csr / 1e3), "C1-s", label="CSR .npz (layer-wise)")
    c.plot([0] + list(g.target * 100), [base.size_gz / 1e3] + list(g.size_gz / 1e3), "C5--o", label="dense .pt + gzip (global)")
    d = df[df.family == "structured"]
    c.scatter(d.eff_sparsity * 100, d.size_dense / 1e3, marker="^", color="C2", s=70, label="structured (dense .pt)")
    c.set_xlabel("sparsity (%)"); c.set_ylabel("file size (KB)"); c.set_title("On-disk size: dense vs sparse format"); c.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig2_latency_and_size.png")


def plot_distillation(df, kd_df, hist):
    teacher = df[df.family == "baseline"].iloc[0]
    sp_ = df[df.family == "student_plain"].iloc[0]
    kd_ = df[df.family == "student_kd"].iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    a = ax[0]
    stats = kd_df.groupby("kind").acc.agg(["mean", "std"]).fillna(0)
    order = ["plain", "kd"]
    a.bar(["student\n(no teacher)", "student\n(distilled)"], [stats.loc[k, "mean"] for k in order],
          yerr=[stats.loc[k, "std"] for k in order], color=["C1", "C2"], capsize=6, alpha=0.8)
    for i, k in enumerate(order):
        a.scatter([i] * (kd_df.kind == k).sum(), kd_df[kd_df.kind == k].acc, color="k", zorder=3, s=18)
    a.axhline(teacher.acc, color="C0", ls="--", label=f"teacher ({teacher.acc:.2f}%)")
    lo = min(kd_df.acc.min(), teacher.acc) - 1.5
    a.set_ylim(lo, teacher.acc + 0.8)
    a.set_ylabel("test accuracy (%)"); a.set_title(f"Accuracy over {N_SEEDS} seed(s) (mean +/- std, dots = seeds)"); a.legend()
    b = ax[1]
    names = ["teacher", "student\nplain", "student\nKD"]
    b.bar(names, [teacher.lat1, sp_.lat1, kd_.lat1], color=["C0", "C1", "C2"], alpha=0.8)
    for i, r in enumerate([teacher, sp_, kd_]):
        b.text(i, r.lat1, f"{int(r.params_total):,} params\n{r.size_dense / 1e3:.0f} KB", ha="center", va="bottom", fontsize=8)
    b.set_ylabel("CPU latency, batch 1 (ms)"); b.set_title("Latency and size"); b.set_ylim(0, max(teacher.lat1, sp_.lat1, kd_.lat1) * 1.35)
    c = ax[2]
    ep = np.arange(1, len(hist["plain"]) + 1)
    c.plot(ep, hist["plain"], "C1-o", label="student, no teacher")
    c.plot(ep, hist["kd"], "C2-o", label=f"student, KD (T={T_KD:g}, alpha={ALPHA:g})")
    c.axhline(teacher.acc, color="C0", ls="--", label="teacher")
    c.set_xlabel("epoch"); c.set_ylabel("test accuracy (%)"); c.set_title("Training curves (first seed)"); c.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig3_distillation.png")


def plot_tradeoff(df):
    d = df.copy()
    d["deploy_kb"] = np.minimum(d.size_dense, d.size_csr) / 1e3
    colors = {"baseline": "k", "global": "C0", "layerwise": "C1", "structured": "C2", "student_plain": "C3", "student_kd": "C4"}
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for fam, g in d.groupby("family"):
        s = 30 + 250 * g.params_nonzero / g.params_nonzero.max()
        ax[0].scatter(g.lat1, g.acc, s=s, color=colors[fam], alpha=0.75, label=fam)
        ax[1].scatter(g.deploy_kb, g.acc, s=s, color=colors[fam], alpha=0.75, label=fam)
    ax[0].set_xlabel("CPU latency, batch 1 (ms)"); ax[0].set_ylabel("test accuracy (%)")
    ax[0].set_title("Accuracy vs latency (bubble = non-zero params)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("smallest on-disk size: min(dense, CSR) (KB, log)")
    ax[1].set_title("Accuracy vs storage"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig4_tradeoffs.png")


# =============================================================================
# SUMMARY TABLE BY EFFICIENCY PILLAR (Task 5)
# =============================================================================
def fmt(x, f):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, f)


def build_summary(df, n_train):
    picks = [("Baseline (teacher)", "baseline", None), ("Global 90%", "global", 0.9),
             ("Layer-wise 90%", "layerwise", 0.9), ("Structured 50%", "structured", 0.5),
             ("Student plain", "student_plain", None), ("Student KD", "student_kd", None)]
    cols = {}
    for label, fam, t in picks:
        d = df[df.family == fam]
        if t is not None:
            d = d[np.isclose(d.target, t)]
        if len(d):
            cols[label] = d.iloc[0]
    spec = [
        ("DATA", "Training images", lambda r: f"{n_train:,}"),
        ("DATA", "Epochs over training data (incl. fine-tune)", lambda r: f"{int(r.epochs_total)}"),
        ("DATA", "Supervision signal", lambda r: r.supervision),
        ("MODEL", "Test accuracy (%)", lambda r: fmt(r.acc, ".2f")),
        ("MODEL", "Macro-F1 (%)", lambda r: fmt(r.f1, ".2f")),
        ("MODEL", "Parameters (total)", lambda r: f"{int(r.params_total):,}"),
        ("MODEL", "Non-zero parameters", lambda r: f"{int(r.params_nonzero):,}"),
        ("MODEL", "Dense file size (KB)", lambda r: fmt(r.size_dense / 1e3, ".0f")),
        ("MODEL", "CSR file size (KB)", lambda r: fmt(r.size_csr / 1e3, ".0f")),
        ("COMPUTE", "MACs/image, dense (M)", lambda r: fmt(r.macs / 1e6, ".2f")),
        ("COMPUTE", "MACs/image, non-zero only (M)", lambda r: fmt(r.macs_eff / 1e6, ".2f")),
        ("COMPUTE", "Latency batch 1, median (ms)", lambda r: fmt(r.lat1, ".3f")),
        ("COMPUTE", "Latency batch 128 (ms/image)", lambda r: fmt(r.lat128 / 128, ".4f")),
        ("ENERGY", "Energy to obtain model (mWh)", lambda r: fmt(r.train_kwh_total * 1e6, ".1f")),
        ("ENERGY", "Inference energy (mWh / 1000 images)", lambda r: fmt(r.inf_mwh_1k, ".4f")),
    ]
    rows = [(p, m, *[f(c) for c in cols.values()]) for p, m, f in spec]
    return pd.DataFrame(rows, columns=["Pillar", "Metric", *cols.keys()])


def plot_table(tbl):
    fig, ax = plt.subplots(figsize=(18, 0.5 * len(tbl) + 1.5))
    ax.axis("off")
    t = ax.table(cellText=tbl.values, colLabels=tbl.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.5)
    t.auto_set_column_width(list(range(len(tbl.columns))))
    ax.set_title("Summary by Ch.9 efficiency pillars", fontsize=12)
    savefig(fig, "fig5_summary_table.png")


# =============================================================================
# TEXT: explanation (Task 3) and conclusion (Task 5)
# =============================================================================
EXPLANATION = """
WHY UNSTRUCTURED SPARSITY RARELY SPEEDS UP DENSE CPU KERNELS
1. Dense kernels (BLAS GEMM / convolution implementations) do the same number of multiply-adds whether a weight is 0 or not.
   Magnitude pruning only writes zeros into the same-shaped tensors, so the loop bounds, memory traffic and SIMD work are unchanged.
2. Exploiting the zeros needs a sparse format (CSR). That brings index arrays, indirect loads (gather), irregular memory access,
   poor cache/SIMD utilisation and no register blocking. A sparse kernel is far less efficient per MAC than a tuned dense GEMM,
   so it only wins when most of the weights are zero (see fig2, middle panel: the break-even point).
3. The sparse FORMAT also stores an index per non-zero. With float32 values and int32 indices, CSR is only smaller than dense
   once sparsity is above about 50%. Below that, 'sparse' storage is bigger than the dense file.
4. Storage reduction is not latency reduction: a smaller file (or a better gzip ratio) only helps download/flash size. To cut
   latency on ordinary hardware you must change the shape of the dense computation (structured pruning removes filters/channels,
   distillation uses a smaller architecture) or use hardware/libraries with explicit sparsity support (e.g. N:M patterns).
"""


def make_conclusion(df, kernel_df, kd_df, noise):
    b = df[df.family == "baseline"].iloc[0]

    def row(fam, t):
        return df[(df.family == fam) & np.isclose(df.target, t)].iloc[0]

    g90, l90, s50 = row("global", 0.9), row("layerwise", 0.9), row("structured", 0.5)
    sp_ = df[df.family == "student_plain"].iloc[0]
    kd_ = df[df.family == "student_kd"].iloc[0]
    k = kernel_df[np.isclose(kernel_df.target, 0.9)]
    k1, k64 = k[k.batch == 1].speedup.iloc[0], k[k.batch == 64].speedup.iloc[0]

    def lat_phrase(r):
        ratio = r.lat1 / b.lat1
        return f"{ratio:.2f}x the baseline latency" + (" (within measurement noise = no real speed-up)" if abs(ratio - 1) <= noise else "")

    st = kd_df.groupby("kind").acc.agg(["mean", "std"]).fillna(0)
    diff = st.loc["kd", "mean"] - st.loc["plain", "mean"]
    spread = max(st.loc["kd", "std"], st.loc["plain", "std"])
    kd_note = ("this is larger than the seed-to-seed spread" if abs(diff) > spread and N_SEEDS > 1
               else "this is NOT clearly larger than the seed-to-seed spread, so the evidence is weak")
    lines = [
        "CONCLUSION",
        f"- Baseline: {b.acc:.2f}% accuracy, {int(b.params_total):,} params, {b.size_dense / 1e3:.0f} KB, {b.lat1:.3f} ms (batch 1, CPU). "
        f"Repeated latency measurements of the same model vary by about +/-{noise * 100:.1f}%.",
        f"- Unstructured pruning at 90%: global {g90.acc:.2f}% / layer-wise {l90.acc:.2f}% (baseline {b.acc:.2f}%). Non-zero params drop to "
        f"{g90.params_nonzero / b.params_total * 100:.1f}% (global), but dense latency is {lat_phrase(g90)} for global and {lat_phrase(l90)} for layer-wise.",
        f"- Storage: the 90%-sparse global model is {g90.size_dense / g90.size_csr:.1f}x smaller as CSR than as a dense file. "
        f"Compute that skips zeros would need {g90.macs_eff / b.macs * 100:.1f}% of the MACs, but a CSR kernel on fc1 runs at {k1:.2f}x (batch 1) / {k64:.2f}x (batch 64) "
        f"the speed of the dense kernel (1.0 = equal).",
        f"- Structured pruning (50% filters): {s50.acc:.2f}% accuracy, {int(s50.params_total):,} params ({s50.params_total / b.params_total * 100:.0f}% of baseline), "
        f"latency {lat_phrase(s50)}. It is a real smaller dense network, so the saving shows up on ordinary hardware.",
        f"- Distillation (T={T_KD:g}, alpha={ALPHA:g}): student with teacher {st.loc['kd', 'mean']:.2f}% vs without {st.loc['plain', 'mean']:.2f}% "
        f"(difference {diff:+.2f} points over {N_SEEDS} seed(s); {kd_note}). Both have {int(sp_.params_total):,} params, {sp_.size_dense / 1e3:.0f} KB "
        f"and the same latency ({kd_.lat1:.3f} ms, {kd_.lat1 / b.lat1:.2f}x baseline), since the architecture is identical.",
        "- Pillars: DATA - distillation adds teacher soft labels as extra information per image without extra images. MODEL - pruning/distillation reduce "
        "parameters and file size. COMPUTE - only changes that shrink the dense computation (structured pruning, smaller student) reduce latency on CPU. "
        "ENERGY - pruning costs extra fine-tuning energy and distillation needs the teacher first; savings only pay off if the compressed model is "
        "deployed for many inferences. (Energy values are CodeCarbon estimates, use them as relative numbers.)",
        "- Overall: sparsity level is not an efficiency metric. Report accuracy together with measured latency, size and energy on the target hardware.",
    ]
    return "\n".join(lines)


# =============================================================================
# MAIN
# =============================================================================
def main():
    set_seed(SEED)
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    E = {}
    print(f"Python/torch device for training: {DEVICE} | CPU cores: {psutil.cpu_count(logical=True)} | "
          f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB | codecarbon: {'on' if OfflineEmissionsTracker else 'off'}")

    # ---------------- data ----------------
    x_tr, y_tr, x_te, y_te = load_data()
    n_train = len(x_tr)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH, shuffle=True, generator=g)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=1024)

    # ---------------- TASK 1: baseline ----------------
    print("\n=== TASK 1: oversized baseline CNN ===")
    baseline = make_baseline()
    with energy_tracker("baseline", E):
        train_model(baseline, train_loader, BASELINE_EPOCHS, BASE_LR, desc="baseline")
    baseline.cpu()
    base_kwh = E["baseline"]["kwh"]
    base_state = copy.deepcopy(baseline.state_dict())
    acc, f1 = evaluate(baseline, test_loader)
    print(f"baseline: acc={acc:.2f}%  params={count_params(baseline)[0]:,}")
    if torchinfo_summary:
        print(torchinfo_summary(baseline, input_size=(1, 1, 28, 28), verbose=0))
    if thop_profile:
        try:
            tmacs, _ = thop_profile(copy.deepcopy(baseline).cpu(), inputs=(torch.zeros(1, 1, 28, 28),), verbose=False)
            print(f"MACs/image: own counter={count_macs(baseline)[0]:,} | thop={int(tmacs):,} (small differences = bias/pool conventions)")
        except Exception as e:
            print("thop check skipped:", e)
    print(f"process memory (RSS): {psutil.Process().memory_info().rss / 1e6:.0f} MB")
    base_variant = dict(name="baseline", family="baseline", target=np.nan, model=baseline, train_kwh_total=base_kwh,
                        epochs_total=BASELINE_EPOCHS, supervision="hard labels")

    # ---------------- TASK 2: pruning ----------------
    print("\n=== TASK 2: magnitude pruning (global, layer-wise, structured) ===")
    v_glob, layer_tbl = run_unstructured(base_state, "global", train_loader, test_loader, E, base_kwh, BASELINE_EPOCHS)
    v_layer, _ = run_unstructured(base_state, "layerwise", train_loader, test_loader, E, base_kwh, BASELINE_EPOCHS)
    v_struct = run_structured(baseline, train_loader, test_loader, E, base_kwh, BASELINE_EPOCHS)

    # ---------------- TASK 4: distillation (run before profiling so everything is profiled together) ----------------
    print("\n=== TASK 4: knowledge distillation ===")
    v_students, kd_df, hist = run_distillation(baseline, (x_tr, y_tr, x_te, y_te), test_loader, E, base_kwh)
    print(kd_df.groupby("kind").acc.agg(["mean", "std"]))

    # ---------------- TASK 3: profile everything (accuracy, size, latency, MACs, energy) ----------------
    print("\n=== TASK 3: latency and on-disk size ===")
    variants = [base_variant] + v_glob + v_layer + v_struct + v_students
    records = [profile_variant(v, test_loader, x_te, E) for v in tqdm(variants, desc="profiling")]
    df = pd.DataFrame(records)
    base_total = df[df.family == "baseline"].params_total.iloc[0]
    df["eff_sparsity"] = 1 - df.params_nonzero / base_total

    noise_runs = [latency_ms(baseline, 1, runs=300)[0] for _ in range(5)]
    noise = (max(noise_runs) - min(noise_runs)) / np.median(noise_runs)
    print(f"latency noise of the SAME model over 5 repeats: +/-{noise * 100:.1f}% (range)")

    weights = {0.0: baseline.fc1.weight}
    for v in v_layer:
        weights[v["target"]] = v["model"].fc1.weight
    kernel_df = fc_kernel_benchmark(weights)
    print(kernel_df.round(4).to_string(index=False))
    print(EXPLANATION)

    cols = ["name", "acc", "acc_pre_ft", "eff_sparsity", "params_nonzero", "size_dense", "size_csr", "size_gz", "lat1", "lat128", "macs_eff", "inf_mwh_1k"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(df[cols].round(4).to_string(index=False))

    # ---------------- save raw results ----------------
    df.to_csv(OUT / "results.csv", index=False)
    kernel_df.to_csv(OUT / "kernel_benchmark.csv", index=False)
    kd_df.to_csv(OUT / "distillation_seeds.csv", index=False)
    try:
        df.to_parquet(OUT / "results.parquet")
    except Exception as e:
        print("parquet skipped:", e)
    joblib.dump(dict(df=df, kernel_df=kernel_df, kd_df=kd_df, hist=hist, energy=E), OUT / "results.joblib")

    # ---------------- plots ----------------
    plot_sparsity_curves(df, layer_tbl)
    plot_latency_size(df, kernel_df, noise)
    plot_distillation(df, kd_df, hist)
    plot_tradeoff(df)

    # ---------------- TASK 5: summary ----------------
    print("\n=== TASK 5: summary by efficiency pillar ===")
    tbl = build_summary(df, n_train)
    print(tbl.to_string(index=False))
    tbl.to_csv(OUT / "summary_table.csv", index=False)
    plot_table(tbl)
    conclusion = make_conclusion(df, kernel_df, kd_df, noise)
    print("\n" + conclusion)
    (OUT / "report.txt").write_text(EXPLANATION + "\n\n" + tbl.to_string(index=False) + "\n\n" + conclusion, encoding="utf-8")
    print(f"\nAll files saved in: {OUT.resolve()}")
    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()