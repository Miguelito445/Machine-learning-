"""
Lab 9 - Benchmarking and acceleration concepts (Reddi Ch.11 acceleration, Ch.12 benchmarking, Ch.18 sustainability)
  Task 1 written protocol (saved BEFORE any measurement)      Task 2 p50/p95/p99 + histogram + cold start
  Task 3 throughput vs batch size                            Task 4 thread scaling vs ideal linear
  Task 5 roofline experiment                                 Task 6 energy + carbon with CodeCarbon
  Task 7 PyTorch vs ONNX Runtime with run-to-run variation
Before running: close other apps, plug in the laptop, set the OS power mode to "best performance".
Run:  python lab9_benchmark.py
"""
import contextlib
import gc
import json
import os
import platform
import subprocess
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from scipy import stats

import common

warnings.filterwarnings("ignore")
try:
    from codecarbon import OfflineEmissionsTracker
except Exception:
    OfflineEmissionsTracker = None

# ============================================================================= CONFIG
QUICK = False                      # True = fast smoke test (fewer repeats, smaller sizes)
SEED = 42                          # lab sheet
WARMUP, REPS = 10, 100             # lab sheet
EXTRA_REPS = 2000                  # supplementary long run, only to get a less noisy p99
COLD_CALLS = 20
RUNS = 10                          # independent repeated runs (for run-to-run variation, Tasks 7)
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_N = 2 ** 24                    # 16.7M floats = 67 MB per array (far larger than any CPU cache)
MODEL_NAME = common.FINAL_MODEL    # same model that Lab 10 serves
ENERGY_TRAIN_EPOCHS = 3
ENERGY_INFER_SECONDS = 15
OUT = Path("results_lab9")

# ---- Task 5: PUBLISHED peaks of YOUR CPU. Look them up (Intel ARK / AMD / Apple spec + memory spec) and fill in.
#   peak GFLOP/s (fp32) = physical cores x clock GHz x FLOPs/cycle/core   (AVX2 FMA = 32, AVX-512 = 64, Apple M-series ~ 32)
#   peak GB/s = memory transfers per second x bus width, e.g. DDR4-3200 dual channel = 3200e6 x 16 B = 51.2 GB/s
PUBLISHED_PEAK_GFLOPS = None
PUBLISHED_PEAK_BW_GBS = None
PEAK_SOURCE = "e.g. 'Intel ARK i7-1165G7: 4 cores x 4.7 GHz x 32 FLOP/cycle; LPDDR4x-4266 dual channel = 68.3 GB/s'"
FLOPS_PER_CYCLE = 32               # only used for the fallback estimate when the two numbers above are None

if QUICK:
    RUNS, EXTRA_REPS, MATMUL_SIZES = 3, 300, [128, 256, 512]
    ENERGY_TRAIN_EPOCHS, ENERGY_INFER_SECONDS = 1, 3

DEFAULT_THREADS = torch.get_num_threads()
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ============================================================================= environment + Task 1 protocol
def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                           "(Get-CimInstance Win32_Processor).Name"], text=True, timeout=15)
            return out.strip().splitlines()[0]
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def env_info():
    vm, batt, freq = psutil.virtual_memory(), psutil.sensors_battery(), psutil.cpu_freq()
    return dict(cpu=cpu_name(), physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(logical=True),
                max_clock_mhz=round(freq.max or freq.current) if freq else None, ram_gb=round(vm.total / 1e9, 1),
                os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                onnxruntime=ort.__version__, torch_default_threads=DEFAULT_THREADS,
                plugged_in=None if batt is None else bool(batt.power_plugged),
                cpu_load_percent_before=psutil.cpu_percent(interval=1.0), model=MODEL_NAME, seed=SEED,
                timestamp=datetime.now().isoformat(timespec="seconds"))


def protocol_text(e):
    return f"""# Benchmark protocol (written BEFORE any measurement)
Generated: {e['timestamp']}

## 1. Problem definition / workload
Single-sample inference (batch size 1) of the Fashion-MNIST CNN `{MODEL_NAME}` (Lab 7/8 model), forward pass only
(no data loading, no pre/post-processing), CPU, FP32. Additional workloads: batch scaling, thread scaling, roofline
micro-benchmarks (matmul, element-wise add), one training run and one inference run for energy.

## 2. Input data
Fixed real input: Fashion-MNIST test image #0, normalised with mean 0.2860 / std 0.3530 (batches 2..128 = test images 0..127).
Accuracy is not the metric in this lab.

## 3. Metrics
- Latency per call in ms: p50, p95, p99 (plus mean/min/max). Throughput = batch size / median latency (images/s).
- Energy (kWh) and carbon (kg CO2e) estimated with CodeCarbon.

## 4. Run rules
- Seed {SEED}. Warm-up {WARMUP} calls (discarded), then {REPS} timed repetitions per measurement.
- Timer: time.perf_counter_ns around the call only; garbage collector disabled during timing.
- Latency/percentile runs use 1 intra-op thread (torch.set_num_threads(1); ONNX Runtime intra_op_num_threads=1).
- Cold start: the first {COLD_CALLS} calls of a freshly loaded model/session are recorded separately, with no warm-up.
- Run-to-run variation: the {REPS}-repetition measurement is repeated in {RUNS} independent runs; PyTorch and ONNX Runtime
  runs are interleaved (alternating order) so slow drifts (thermal, background load) hit both equally.
- Supplementary: one {EXTRA_REPS}-call run only to estimate p99 (p99 of {REPS} samples rests on 1-2 observations).

## 5. Controlled conditions (checklist)
[ ] other applications closed   [ ] laptop plugged in (recorded: {e['plugged_in']})   [ ] OS power mode = best performance
[ ] no downloads/updates/video calls   [ ] CPU load before start {e['cpu_load_percent_before']}% (want < 15%)
[ ] same Python process, same inputs, same model weights for every compared system   [ ] no other benchmark running

## 6. System specification (recorded automatically)
CPU: {e['cpu']} | physical cores {e['physical_cores']} / logical {e['logical_cores']} | max clock {e['max_clock_mhz']} MHz
RAM {e['ram_gb']} GB | OS {e['os']} | Python {e['python']} | torch {e['torch']} | onnxruntime {e['onnxruntime']}

## 7. Result interpretation rules (fixed in advance)
- A difference between two runtimes counts as REAL only if the per-run p50 ranges do not overlap AND Welch's t-test p < 0.01.
- Percentiles from {REPS} samples are coarse; tail statements (p99) are low confidence.
- Energy numbers are model-based estimates, used for relative comparison only.

## 8. Known limitations
Desktop OS scheduling noise, turbo boost / thermal throttling, only one machine, tiny model (microsecond-scale kernels).
"""


# ============================================================================= timing helpers
def time_calls(fn, reps, warmup):
    gc.collect()
    gc.disable()
    try:
        for _ in range(warmup):
            fn()
        t = np.empty(reps)
        for i in range(reps):
            s = time.perf_counter_ns()
            fn()
            t[i] = (time.perf_counter_ns() - s) / 1e6
    finally:
        gc.enable()
    return t


def cold_calls(fn, n=COLD_CALLS):
    out = np.empty(n)
    for i in range(n):
        s = time.perf_counter_ns()
        fn()
        out[i] = (time.perf_counter_ns() - s) / 1e6
    return out


def pct(t):
    return dict(p50=float(np.percentile(t, 50)), p95=float(np.percentile(t, 95)), p99=float(np.percentile(t, 99)),
                mean=float(t.mean()), std=float(t.std(ddof=1)), min=float(t.min()), max=float(t.max()))


def torch_fn(model, x):
    @torch.inference_mode()
    def f():
        return model(x)
    return f


def make_ort(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def ort_fn(sess, x):
    return lambda: sess.run(None, {"input": x})


def cold_summary(cold, steady):
    slow = next((i for i in range(len(cold)) if all(cold[i:] <= 1.5 * steady)), len(cold))
    return dict(first_ms=float(cold[0]), steady_p50_ms=float(steady), first_over_steady=float(cold[0] / steady),
                slow_calls=int(slow))


# ============================================================================= Task 3 / 4
def task3(model, x128):
    rows = []
    for thr in sorted({1, DEFAULT_THREADS}):
        torch.set_num_threads(thr)
        for b in BATCH_SIZES:
            t = time_calls(torch_fn(model, x128[:b]), REPS, WARMUP)
            p = pct(t)
            rows.append(dict(threads=thr, batch=b, p50_ms=p["p50"], p95_ms=p["p95"], throughput=b / (p["p50"] / 1e3)))
    torch.set_num_threads(1)
    return pd.DataFrame(rows)


def plateau(batches, thr, tol=0.10):
    """smallest batch after which no larger batch is >10% better"""
    for i in range(len(batches)):
        if all(thr[j] < thr[i] * (1 + tol) for j in range(i + 1, len(batches))):
            return batches[i]
    return batches[-1]


def task4(model, x1, x128):
    logical = psutil.cpu_count(logical=True) or 4
    threads = sorted({t for t in (1, 2, 4, 8) if t < logical} | {logical})
    A, B, C = torch.randn(1024, 1024), torch.randn(1024, 1024), torch.empty(1024, 1024)
    rows = []
    for n in threads:
        torch.set_num_threads(n)
        rows.append(dict(threads=n,
                         batch1_ms=float(np.median(time_calls(torch_fn(model, x1), REPS, WARMUP))),
                         batch128_ms=float(np.median(time_calls(torch_fn(model, x128), 30, WARMUP))),
                         matmul1024_ms=float(np.median(time_calls(lambda: torch.mm(A, B, out=C), 15, 3)))))
    torch.set_num_threads(1)
    df = pd.DataFrame(rows)
    for c in ("batch1", "batch128", "matmul1024"):
        df[f"speedup_{c}"] = df[f"{c}_ms"].iloc[0] / df[f"{c}_ms"]
    return df


# ============================================================================= Task 5
def peaks():
    if PUBLISHED_PEAK_GFLOPS and PUBLISHED_PEAK_BW_GBS:
        return PUBLISHED_PEAK_GFLOPS, PUBLISHED_PEAK_BW_GBS, PEAK_SOURCE
    f = psutil.cpu_freq()
    ghz = ((f.max or f.current) / 1000) if f else 3.0
    cores = psutil.cpu_count(logical=False) or 4
    return (cores * ghz * FLOPS_PER_CYCLE, 51.2,
            "ESTIMATE, NOT PUBLISHED: cores x GHz x assumed FLOPs/cycle and an assumed 51.2 GB/s (DDR4-3200 dual channel). "
            "Fill PUBLISHED_PEAK_* at the top of the file with your CPU's real specification!")


def task5():
    torch.set_num_threads(DEFAULT_THREADS)
    torch.manual_seed(SEED)
    rows = []
    for n in MATMUL_SIZES:
        A, B, C = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
        reps = int(min(200, max(5, 3e10 / (2 * n ** 3))))
        t = time_calls(lambda: torch.mm(A, B, out=C), reps, 3) / 1e3           # seconds
        flops = 2 * n ** 3                                                     # lab sheet: FLOP/s = 2*n^3 / time
        rows.append(dict(workload=f"matmul n={n}", gflops=flops / np.median(t) / 1e9, gflops_best=flops / t.min() / 1e9,
                         gbs=np.nan, gbs_best=np.nan, ai=flops / (3 * 4 * n * n)))   # AI = FLOPs / min bytes (read A,B, write C)
    N = ADD_N
    a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
    t = time_calls(lambda: torch.add(a, b, out=c), 30, 3) / 1e3
    rows.append(dict(workload=f"add N=2^{int(np.log2(N))}", gflops=N / np.median(t) / 1e9, gflops_best=N / t.min() / 1e9,
                     gbs=3 * 4 * N / np.median(t) / 1e9, gbs_best=3 * 4 * N / t.min() / 1e9, ai=N / (3 * 4 * N)))
    torch.set_num_threads(1)
    df = pd.DataFrame(rows)
    pk, bw, src = peaks()
    ridge = pk / bw
    meas_pk = df[df.workload.str.startswith("matmul")].gflops_best.max()
    meas_bw = df[df.workload.str.startswith("add")].gbs_best.max()
    df["bound_published"] = np.where(df.ai < ridge, "memory-bound", "compute-bound")
    df["attainable_gflops"] = np.minimum(pk, df.ai * bw)
    df["pct_of_attainable"] = 100 * df.gflops / df.attainable_gflops
    df["bound_measured"] = np.where(df.ai < meas_pk / meas_bw, "memory-bound", "compute-bound")
    return df, dict(peak_gflops=pk, peak_bw=bw, source=src, ridge=ridge, meas_gflops=meas_pk, meas_bw=meas_bw,
                    ridge_meas=meas_pk / meas_bw)


# ============================================================================= Task 6
def tracked(name, fn):
    tracker = None
    if OfflineEmissionsTracker is not None:
        try:
            tracker = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error",
                                              measure_power_secs=1, project_name=name)
            tracker.start()
        except Exception as ex:
            say(f"  (CodeCarbon could not start: {ex})")
            tracker = None
    t0 = time.perf_counter()
    result = fn()
    sec = time.perf_counter() - t0
    kwh = co2 = float("nan")
    if tracker is not None:
        try:
            co2 = float(tracker.stop())
            kwh = float(tracker.final_emissions_data.energy_consumed)
        except Exception as ex:
            say(f"  (CodeCarbon could not stop cleanly: {ex})")
    return result, dict(seconds=sec, kwh=kwh, kg_co2e=co2)


def train_once(model, x, y, epochs):
    common.set_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    g = torch.Generator().manual_seed(SEED)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def inference_run(model, x, seconds):
    model.eval()
    torch.set_num_threads(1)
    n, end = 0, time.perf_counter() + seconds
    with torch.inference_mode():
        while time.perf_counter() < end:
            for i in range(len(x)):
                model(x[i:i + 1])
                n += 1
    return n


# ============================================================================= Task 7
def task7(model, x1, onnx_path):
    xn = x1.numpy()
    torch.set_num_threads(1)
    sess = make_ort(onnx_path, 1)
    pt, ox = [], []
    for r in range(RUNS):                                  # alternate the order every run
        order = ("torch", "ort") if r % 2 == 0 else ("ort", "torch")
        for who in order:
            fn = torch_fn(model, x1) if who == "torch" else ort_fn(sess, xn)
            (pt if who == "torch" else ox).append(pct(time_calls(fn, REPS, WARMUP)))
    return pd.DataFrame(pt), pd.DataFrame(ox)


# ============================================================================= main
def main():
    OUT.mkdir(exist_ok=True)
    common.set_seed(SEED)
    sns_ok = True
    # ---------------- Task 1
    say("=== TASK 1: benchmark protocol ===")
    env = env_info()
    proto = protocol_text(env)
    (OUT / "benchmark_protocol.md").write_text(proto, encoding="utf-8")       # saved BEFORE measuring
    say(proto)
    warn = []
    if env["plugged_in"] is False:
        warn.append("laptop is on battery - plug it in")
    if env["cpu_load_percent_before"] > 15:
        warn.append(f"CPU load is {env['cpu_load_percent_before']}% - close other applications")
    if warn:
        say("CONTROLLED-CONDITION WARNINGS: " + "; ".join(warn))
        if not QUICK:
            input("Fix this and press Enter to start (Ctrl+C to abort)... ")

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    try:
        model = common.load_variant(MODEL_NAME)
        trained = True
    except SystemExit:
        say(f"WARNING: Lab 7 model '{MODEL_NAME}' not found - using random weights (latency does not depend on weights).")
        model, trained = common.new_model(MODEL_NAME).eval(), False
    say(f"model '{MODEL_NAME}' loaded in {(time.perf_counter() - t0) * 1e3:.1f} ms ({common.count_params(model):,} params)")
    x_te, y_te = common.load_fashion(False)
    x1, x128 = x_te[:1], x_te[:128]

    # ---------------- Task 2 (PyTorch cold start FIRST, before anything warmed up this model)
    say("\n=== TASK 2: single-sample latency (batch 1, 1 thread) ===")
    cold_t = cold_calls(torch_fn(model, x1))
    t100 = time_calls(torch_fn(model, x1), REPS, WARMUP)
    p_t = pct(t100)
    t_long = time_calls(torch_fn(model, x1), EXTRA_REPS, WARMUP)
    pl_t = pct(t_long)
    cs_t = cold_summary(cold_t, p_t["p50"])
    onnx_path = common.export_onnx(model, OUT / "model.onnx")
    t0 = time.perf_counter()
    sess = make_ort(onnx_path, 1)
    say(f"ONNX Runtime session created in {(time.perf_counter() - t0) * 1e3:.1f} ms")
    xn = x1.numpy()
    cold_o = cold_calls(ort_fn(sess, xn))
    o100 = time_calls(ort_fn(sess, xn), REPS, WARMUP)
    p_o = pct(o100)
    cs_o = cold_summary(cold_o, p_o["p50"])
    with torch.no_grad():
        agree = float(np.abs(model(x128).numpy() - sess.run(None, {"input": x128.numpy()})[0]).max())
    say(f"PyTorch vs ONNX max |logit diff| on 128 images: {agree:.2e}")
    for name, p, pl in (("PyTorch", p_t, pl_t), ("ONNX Runtime", p_o, None)):
        say(f"{name:13s} p50 {p['p50']:.4f} ms | p95 {p['p95']:.4f} ms | p99 {p['p99']:.4f} ms | mean {p['mean']:.4f} +/- {p['std']:.4f} "
            f"| min {p['min']:.4f} max {p['max']:.4f}   ({REPS} reps, {WARMUP} warm-up)")
    say(f"PyTorch supplementary {EXTRA_REPS}-call run: p50 {pl_t['p50']:.4f} | p95 {pl_t['p95']:.4f} | p99 {pl_t['p99']:.4f} ms "
        f"(p99 from {REPS} samples above is based on only 1-2 observations)")
    for name, cs in (("PyTorch", cs_t), ("ONNX Runtime", cs_o)):
        say(f"COLD START {name}: first call {cs['first_ms']:.3f} ms = {cs['first_over_steady']:.1f}x the steady p50 "
            f"({cs['steady_p50_ms']:.3f} ms); {cs['slow_calls']} call(s) were >1.5x steady before it settled.")
    say("Cold-start causes: lazy initialisation of kernels/primitives (oneDNN), memory allocation, page faults/cache misses "
        "on first touch of the weights, thread-pool start-up, graph optimisation (ONNX Runtime). That is why warm-up calls are discarded.")

    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    ax[0].hist(t100, bins=30, color="C0", alpha=0.8)
    for k, c in (("p50", "g"), ("p95", "orange"), ("p99", "r")):
        ax[0].axvline(p_t[k], color=c, ls="--", label=f"{k} = {p_t[k]:.3f} ms")
    ax[0].set_xlabel("latency (ms)"); ax[0].set_ylabel("count"); ax[0].set_title(f"PyTorch single-sample latency ({REPS} reps)"); ax[0].legend()
    ax[1].plot(range(1, COLD_CALLS + 1), cold_t, "o-", label="PyTorch"); ax[1].plot(range(1, COLD_CALLS + 1), cold_o, "s-", label="ONNX Runtime")
    ax[1].axhline(p_t["p50"], color="C0", ls=":"); ax[1].axhline(p_o["p50"], color="C1", ls=":")
    ax[1].set_yscale("log"); ax[1].set_xlabel("call number after loading (no warm-up)"); ax[1].set_ylabel("latency (ms, log)")
    ax[1].set_title("Cold-start effect (dotted = steady p50)"); ax[1].legend()
    ax[2].plot(t100, lw=0.8); ax[2].axhline(p_t["p50"], color="g", ls="--")
    ax[2].set_xlabel("repetition"); ax[2].set_ylabel("latency (ms)"); ax[2].set_title("Latency over time (PyTorch): outliers / drift")
    fig.tight_layout(); fig.savefig(OUT / "fig1_latency_histogram_cold_start.png", dpi=150, bbox_inches="tight")

    # ---------------- Task 3
    say("\n=== TASK 3: throughput vs batch size ===")
    t3 = task3(model, x128)
    say(t3.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for thr, g in t3.groupby("threads"):
        ax.plot(g.batch, g.throughput, "o-", label=f"{thr} thread(s)")
        pb = plateau(list(g.batch), list(g.throughput))
        ax.axvline(pb, ls=":", color=ax.lines[-1].get_color(), alpha=0.7)
        say(f"throughput stops improving (no larger batch is >10% better) at batch {pb} with {thr} thread(s); "
            f"max {g.throughput.max():,.0f} images/s")
    ax.set_xscale("log", base=2); ax.set_xlabel("batch size"); ax.set_ylabel("throughput (images/s)")
    ax.set_title("Throughput vs batch size (dotted = plateau)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig2_throughput_vs_batch.png", dpi=150, bbox_inches="tight")
    say("Why it plateaus: larger batches amortise fixed per-call overhead and make GEMMs more efficient until the compute units "
        "(or memory bandwidth) are saturated; beyond that, work per image is constant so throughput is flat.")

    # ---------------- Task 4
    say("\n=== TASK 4: CPU thread scaling ===")
    t4 = task4(model, x1, x128)
    say(t4.round(3).to_string(index=False))
    phys = psutil.cpu_count(logical=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(t4.threads, t4.threads, "k--", label="ideal linear speed-up")
    for c, lab in (("batch1", "model, batch 1"), ("batch128", "model, batch 128"), ("matmul1024", "matmul 1024 (compute-bound ref.)")):
        ax.plot(t4.threads, t4[f"speedup_{c}"], "o-", label=lab)
    if phys:
        ax.axvline(phys, color="gray", ls=":", label=f"{phys} physical cores")
    ax.set_xlabel("threads (last point = max logical cores)"); ax.set_ylabel("speed-up vs 1 thread")
    ax.set_title("Thread scaling vs ideal"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig3_thread_scaling.png", dpi=150, bbox_inches="tight")
    say("Reading: batch-1 inference of a tiny model is dominated by overhead and synchronisation, so extra threads help little "
        "(Amdahl's law); larger work scales better; beyond the physical core count (hyper-threads) gains flatten.")

    # ---------------- Task 5
    say("\n=== TASK 5: roofline-style experiment ===")
    t5, pk = task5()
    say(f"Peaks used: {pk['peak_gflops']:.1f} GFLOP/s, {pk['peak_bw']:.1f} GB/s  | source: {pk['source']}")
    say(f"Ridge point (published) = {pk['ridge']:.1f} FLOP/byte; measured ceilings: {pk['meas_gflops']:.1f} GFLOP/s, "
        f"{pk['meas_bw']:.1f} GB/s (ridge {pk['ridge_meas']:.1f})")
    say(t5[["workload", "ai", "gflops", "gbs", "pct_of_attainable", "bound_published", "bound_measured"]].round(3).to_string(index=False))
    say("AI = FLOPs / bytes moved (matmul: 2n^3 / (3*4*n^2) = n/6; add: 1 / 12). Workloads left of the ridge are memory-bound, "
        "right of it compute-bound. Caveat: AI assumes data comes from DRAM once; small matrices (n=128: ~196 KB) fit in cache.")
    xs = np.logspace(-2, 3.3, 200)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(xs, np.minimum(pk["peak_gflops"], xs * pk["peak_bw"]), "k-", lw=2, label="roofline, published peaks")
    ax.loglog(xs, np.minimum(pk["meas_gflops"], xs * pk["meas_bw"]), "r--", lw=1.5, label="roofline, measured ceilings")
    for _, r in t5.iterrows():
        ax.scatter(r.ai, r.gflops, s=70, zorder=3)
        ax.annotate(r.workload, (r.ai, r.gflops), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax.set_xlabel("arithmetic intensity (FLOP/byte)"); ax.set_ylabel("achieved GFLOP/s"); ax.set_title("Roofline (fp32, torch)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig4_roofline.png", dpi=150, bbox_inches="tight")

    # ---------------- Task 6
    say("\n=== TASK 6: energy and carbon (CodeCarbon, Poland grid) ===")
    x_tr, y_tr = common.load_fashion(True)
    if QUICK:
        x_tr, y_tr = x_tr[:10000], y_tr[:10000]
    torch.set_num_threads(DEFAULT_THREADS)
    fresh = common.new_model(MODEL_NAME)
    _, e_train = tracked("training_run", lambda: train_once(fresh, x_tr, y_tr, ENERGY_TRAIN_EPOCHS))
    n_inf, e_inf = tracked("inference_run", lambda: inference_run(model, x_te, ENERGY_INFER_SECONDS))
    per1000_kwh = e_inf["kwh"] / n_inf * 1000
    say(f"TRAINING run ({ENERGY_TRAIN_EPOCHS} epochs, {len(x_tr):,} images): {e_train['seconds']:.1f} s, "
        f"{e_train['kwh'] * 1000:.4f} Wh, {e_train['kg_co2e'] * 1000:.4f} g CO2e")
    say(f"INFERENCE run ({n_inf:,} single-image calls): {e_inf['seconds']:.1f} s, {e_inf['kwh'] * 1000:.4f} Wh, "
        f"{e_inf['kg_co2e'] * 1000:.4f} g CO2e  ->  {per1000_kwh * 1000:.5f} Wh per 1000 inferences")
    breakeven = e_train["kwh"] / (e_inf["kwh"] / n_inf) if e_inf["kwh"] > 0 else float("nan")
    say(f"Training energy equals the inference energy of about {breakeven:,.0f} inferences (Ch.18.3.4: training is a one-off cost, "
        f"inference cost scales with deployment volume).")
    say("WHY THESE ARE ESTIMATES: CodeCarbon usually cannot read wall power; it infers CPU power from utilisation and the CPU's "
        "TDP (or RAPL counters where available), adds a fixed RAM estimate, samples every 1 s (short runs are coarse), ignores PSU/"
        "cooling/idle-system power, and multiplies by an average grid carbon-intensity figure, not the real hourly mix. "
        "Use the numbers for relative comparison, not as absolute measurements.")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].bar(["training run", "inference run"], [e_train["kwh"] * 1000, e_inf["kwh"] * 1000], color=["C3", "C0"])
    ax[0].set_yscale("log"); ax[0].set_ylabel("energy (Wh, log)"); ax[0].set_title("Estimated energy")
    ax[1].bar(["training run", "inference run"], [e_train["kg_co2e"] * 1000, e_inf["kg_co2e"] * 1000], color=["C3", "C0"])
    ax[1].set_yscale("log"); ax[1].set_ylabel("g CO2e (log)"); ax[1].set_title("Estimated carbon")
    fig.tight_layout(); fig.savefig(OUT / "fig5_energy_carbon.png", dpi=150, bbox_inches="tight")

    # ---------------- Task 7
    say("\n=== TASK 7: PyTorch vs ONNX Runtime under the same protocol ===")
    torch.set_num_threads(1)
    ptdf, oxdf = task7(model, x1, onnx_path)
    a, b = ptdf.p50.values, oxdf.p50.values
    welch = stats.ttest_ind(a, b, equal_var=False)
    mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    overlap = not (max(a.max(), b.max()) < 0 or (max(a) < min(b)) or (max(b) < min(a)))
    exceeds = (not overlap) and welch.pvalue < 0.01
    say(f"{RUNS} runs each ({WARMUP} warm-up + {REPS} reps), interleaved. Per-run p50 (ms):")
    say(f"  PyTorch      mean {a.mean():.4f}  std {a.std(ddof=1):.4f}  range [{a.min():.4f}, {a.max():.4f}]")
    say(f"  ONNX Runtime mean {b.mean():.4f}  std {b.std(ddof=1):.4f}  range [{b.min():.4f}, {b.max():.4f}]")
    say(f"  per-run p95: PyTorch {ptdf.p95.mean():.4f} ms, ONNX Runtime {oxdf.p95.mean():.4f} ms")
    say(f"  difference of means {abs(a.mean() - b.mean()):.4f} ms ({abs(a.mean() - b.mean()) / max(a.mean(), b.mean()) * 100:.1f}%), "
        f"faster: {'ONNX Runtime' if b.mean() < a.mean() else 'PyTorch'}; Welch p = {welch.pvalue:.2e}, Mann-Whitney p = {mwu.pvalue:.2e}")
    say("  VERDICT: the difference " + ("EXCEEDS" if exceeds else "does NOT clearly exceed") +
        " run-to-run variation (rule fixed in the protocol: non-overlapping per-run ranges AND Welch p < 0.01). "
        "Valid only for this model, this machine, 1 thread, batch 1.")
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for k, (col, ttl) in enumerate((("p50", "per-run p50"), ("p95", "per-run p95"))):
        data = [ptdf[col].values, oxdf[col].values]
        ax[k].boxplot(data, labels=["PyTorch", "ONNX Runtime"], showmeans=True)
        for i, d in enumerate(data, 1):
            ax[k].scatter(np.full(len(d), i) + np.random.uniform(-0.08, 0.08, len(d)), d, color="k", s=14, zorder=3)
        ax[k].set_ylabel("latency (ms)"); ax[k].set_title(ttl + f" over {RUNS} runs")
    fig.tight_layout(); fig.savefig(OUT / "fig6_pytorch_vs_onnxruntime.png", dpi=150, bbox_inches="tight")

    summary = dict(model=MODEL_NAME, trained_weights=trained, environment=env,
                   torch_single_sample_ms=p_t, onnx_single_sample_ms=p_o, cold_start=dict(torch=cs_t, onnx=cs_o),
                   energy=dict(training=e_train, inference=e_inf, inferences=n_inf),
                   comparison=dict(welch_p=float(welch.pvalue), exceeds_run_to_run_variation=bool(exceeds)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))      # Lab 10 compares against this
    t3.to_csv(OUT / "throughput.csv", index=False); t4.to_csv(OUT / "thread_scaling.csv", index=False); t5.to_csv(OUT / "roofline.csv", index=False)
    (OUT / "report_lab9.txt").write_text("\n".join(LOG), encoding="utf-8")
    say(f"\nAll results in {OUT.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()