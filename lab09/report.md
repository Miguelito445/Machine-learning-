=== TASK 1: benchmark protocol ===
# Benchmark protocol (written BEFORE any measurement)
Generated: 2026-12-15T00:50:58

## 1. Problem definition / workload
Single-sample inference (batch size 1) of the Fashion-MNIST CNN `cnn` (Lab 7/8 model), forward pass only
(no data loading, no pre/post-processing), CPU, FP32. Additional workloads: batch scaling, thread scaling, roofline
micro-benchmarks (matmul, element-wise add), one training run and one inference run for energy.

## 2. Input data
Fixed real input: Fashion-MNIST test image #0, normalised with mean 0.2860 / std 0.3530 (batches 2..128 = test images 0..127).
Accuracy is not the metric in this lab.

## 3. Metrics
- Latency per call in ms: p50, p95, p99 (plus mean/min/max). Throughput = batch size / median latency (images/s).
- Energy (kWh) and carbon (kg CO2e) estimated with CodeCarbon.

## 4. Run rules
- Seed 42. Warm-up 10 calls (discarded), then 100 timed repetitions per measurement.
- Timer: time.perf_counter_ns around the call only; garbage collector disabled during timing.
- Latency/percentile runs use 1 intra-op thread (torch.set_num_threads(1); ONNX Runtime intra_op_num_threads=1).
- Cold start: the first 20 calls of a freshly loaded model/session are recorded separately, with no warm-up.
- Run-to-run variation: the 100-repetition measurement is repeated in 10 independent runs; PyTorch and ONNX Runtime
  runs are interleaved (alternating order) so slow drifts (thermal, background load) hit both equally.
- Supplementary: one 2000-call run only to estimate p99 (p99 of 100 samples rests on 1-2 observations).

## 5. Controlled conditions (checklist)
[ ] other applications closed   [ ] laptop plugged in (recorded: False)   [ ] OS power mode = best performance
[ ] no downloads/updates/video calls   [ ] CPU load before start 2.2% (want < 15%)
[ ] same Python process, same inputs, same model weights for every compared system   [ ] no other benchmark running

## 6. System specification (recorded automatically)
CPU: 13th Gen Intel(R) Core(TM) i7-1355U | physical cores 10 / logical 12 | max clock 1700 MHz
RAM 16.8 GB | OS Windows-10-10.0.26300-SP0 | Python 3.11.9 | torch 2.3.1+cpu | onnxruntime 1.18.0

## 7. Result interpretation rules (fixed in advance)
- A difference between two runtimes counts as REAL only if the per-run p50 ranges do not overlap AND Welch's t-test p < 0.01.
- Percentiles from 100 samples are coarse; tail statements (p99) are low confidence.
- Energy numbers are model-based estimates, used for relative comparison only.

## 8. Known limitations
Desktop OS scheduling noise, turbo boost / thermal throttling, only one machine, tiny model (microsecond-scale kernels).

CONTROLLED-CONDITION WARNINGS: laptop is on battery - plug it in
WARNING: Lab 7 model 'cnn' not found - using random weights (latency does not depend on weights).
model 'cnn' loaded in 8.9 ms (20,490 params)

=== TASK 2: single-sample latency (batch 1, 1 thread) ===
ONNX Runtime session created in 93.2 ms
PyTorch vs ONNX max |logit diff| on 128 images: 2.24e-07
PyTorch       p50 0.6650 ms | p95 1.0364 ms | p99 1.3392 ms | mean 0.6793 +/- 0.2295 | min 0.2935 max 1.8054   (100 reps, 10 warm-up)
ONNX Runtime  p50 0.1199 ms | p95 0.1521 ms | p99 0.3250 ms | mean 0.1234 +/- 0.0379 | min 0.0890 max 0.3847   (100 reps, 10 warm-up)
PyTorch supplementary 2000-call run: p50 0.2551 | p95 0.8069 | p99 1.2702 ms (p99 from 100 samples above is based on only 1-2 observations)
COLD START PyTorch: first call 77.194 ms = 116.1x the steady p50 (0.665 ms); 2 call(s) were >1.5x steady before it settled.
COLD START ONNX Runtime: first call 0.608 ms = 5.1x the steady p50 (0.120 ms); 1 call(s) were >1.5x steady before it settled.
Cold-start causes: lazy initialisation of kernels/primitives (oneDNN), memory allocation, page faults/cache misses on first touch of the weights, thread-pool start-up, graph optimisation (ONNX Runtime). That is why warm-up calls are discarded.

=== TASK 3: throughput vs batch size ===
 threads  batch  p50_ms  p95_ms  throughput
       1      1   0.668   1.107    1495.886
       1      2   1.338   2.368    1495.327
       1      4   1.385   3.448    2888.921
       1      8   1.671   5.986    4786.263
       1     16   3.795   7.972    4216.407
       1     32   3.882   6.458    8243.598
       1     64   8.033   8.619    7967.136
       1    128  16.428  17.551    7791.386
      10      1   0.377   0.454    2649.358
      10      2   0.966   1.113    2069.858
      10      4   1.018   1.224    3930.238
      10      8   1.131   1.285    7074.950
      10     16   1.257   1.346   12729.226
      10     32   1.655   1.803   19330.092
      10     64   2.621   2.920   24418.627
      10    128   4.868   5.630   26296.057
throughput stops improving (no larger batch is >10% better) at batch 32 with 1 thread(s); max 8,244 images/s
throughput stops improving (no larger batch is >10% better) at batch 64 with 10 thread(s); max 26,296 images/s
Why it plateaus: larger batches amortise fixed per-call overhead and make GEMMs more efficient until the compute units (or memory bandwidth) are saturated; beyond that, work per image is constant so throughput is flat.

=== TASK 4: CPU thread scaling ===
 threads  batch1_ms  batch128_ms  matmul1024_ms  speedup_batch1  speedup_batch128  speedup_matmul1024
       1      0.158       17.346         17.240           1.000             1.000               1.000
       2      0.270        9.300          8.821           0.584             1.865               1.954
       4      0.327        8.468          8.253           0.482             2.048               2.089
       8      0.315        5.248          5.898           0.501             3.305               2.923
      12      0.302        4.255          5.027           0.523             4.076               3.430
Reading: batch-1 inference of a tiny model is dominated by overhead and synchronisation, so extra threads help little (Amdahl's law); larger work scales better; beyond the physical core count (hyper-threads) gains flatten.

=== TASK 5: roofline-style experiment ===
Peaks used: 544.0 GFLOP/s, 51.2 GB/s  | source: ESTIMATE, NOT PUBLISHED: cores x GHz x assumed FLOPs/cycle and an assumed 51.2 GB/s (DDR4-3200 dual channel). Fill PUBLISHED_PEAK_* at the top of the file with your CPU's real specification!
Ridge point (published) = 10.6 FLOP/byte; measured ceilings: 446.1 GFLOP/s, 23.2 GB/s (ridge 19.2)
     workload      ai  gflops    gbs  pct_of_attainable bound_published bound_measured
 matmul n=128  21.333  38.199    NaN              7.022   compute-bound  compute-bound
 matmul n=256  42.667 184.517    NaN             33.919   compute-bound  compute-bound
 matmul n=512  85.333 355.355    NaN             65.323   compute-bound  compute-bound
matmul n=1024 170.667 388.811    NaN             71.473   compute-bound  compute-bound
matmul n=2048 341.333 396.090    NaN             72.811   compute-bound  compute-bound
   add N=2^24   0.083   1.814 21.763             42.506    memory-bound   memory-bound
AI = FLOPs / bytes moved (matmul: 2n^3 / (3*4*n^2) = n/6; add: 1 / 12). Workloads left of the ridge are memory-bound, right of it compute-bound. Caveat: AI assumes data comes from DRAM once; small matrices (n=128: ~196 KB) fit in cache.

=== TASK 6: energy and carbon (CodeCarbon, Poland grid) ===
TRAINING run (3 epochs, 60,000 images): 21.4 s, 0.2766 Wh, 0.1751 g CO2e
INFERENCE run (80,000 single-image calls): 15.2 s, 0.1995 Wh, 0.1263 g CO2e  ->  0.00249 Wh per 1000 inferences
Training energy equals the inference energy of about 110,910 inferences (Ch.18.3.4: training is a one-off cost, inference cost scales with deployment volume).
WHY THESE ARE ESTIMATES: CodeCarbon usually cannot read wall power; it infers CPU power from utilisation and the CPU's TDP (or RAPL counters where available), adds a fixed RAM estimate, samples every 1 s (short runs are coarse), ignores PSU/cooling/idle-system power, and multiplies by an average grid carbon-intensity figure, not the real hourly mix. Use the numbers for relative comparison, not as absolute measurements.

=== TASK 7: PyTorch vs ONNX Runtime under the same protocol ===
10 runs each (10 warm-up + 100 reps), interleaved. Per-run p50 (ms):
  PyTorch      mean 0.1614  std 0.0274  range [0.1429, 0.2276]
  ONNX Runtime mean 0.0493  std 0.0303  range [0.0270, 0.1010]
  per-run p95: PyTorch 0.3025 ms, ONNX Runtime 0.0637 ms
  difference of means 0.1121 ms (69.5%), faster: ONNX Runtime; Welch p = 8.10e-08, Mann-Whitney p = 1.79e-04
  VERDICT: the difference EXCEEDS run-to-run variation (rule fixed in the protocol: non-overlapping per-run ranges AND Welch p < 0.01). Valid only for this model, this machine, 1 thread, batch 1.
