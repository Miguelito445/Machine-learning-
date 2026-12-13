# Why Unstructured Sparsity Rarely Speeds Up Dense CPU Kernels

---

## 1. Why Unstructured Sparsity Rarely Improves CPU Performance

1. **Dense computation remains unchanged:** Dense kernels (BLAS GEMM / convolution implementations) perform the same number of multiply-add operations regardless of whether a weight is zero or non-zero. Magnitude pruning only replaces weights with zeros in tensors of the same shape. Therefore, loop bounds, memory traffic, and SIMD operations remain unchanged.

2. **Sparse computation introduces overhead:** Exploiting zero values requires a sparse storage format such as CSR (Compressed Sparse Row). This introduces index arrays, indirect memory loads (gather operations), irregular memory access, poorer cache and SIMD utilisation, and reduced register blocking. Sparse kernels are therefore less efficient per MAC than optimised dense GEMM kernels.

3. **Sparse storage is not always smaller:** Sparse formats must also store an index for every non-zero value. With float32 values and int32 indices, CSR storage becomes smaller than dense storage only when sparsity exceeds approximately 50%.

4. **Storage reduction does not guarantee latency reduction:** A smaller model file or improved gzip compression only reduces download or flash storage requirements. To reduce inference latency on ordinary hardware, the dense computation itself must become smaller. This can be achieved through structured pruning, knowledge distillation, or hardware and libraries with explicit sparsity support (e.g. N:M patterns).

---

## 2. Experimental Results

| Pillar | Metric | Baseline (Teacher) | Global 90% | Layer-wise 90% | Structured 50% | Student Plain | Student KD |
|---|---|---:|---:|---:|---:|---:|---:|
| DATA | Training images | 60,000 | 60,000 | 60,000 | 60,000 | 60,000 | 60,000 |
| DATA | Epochs | 8 | 11 | 11 | 11 | 10 | 10 |
| DATA | Supervision signal | Hard labels | Hard labels | Hard labels | Hard labels | Hard labels | Hard + teacher soft labels (T=4) |
| MODEL | Test accuracy (%) | 92.20 | 92.87 | 87.92 | 92.75 | 91.23 | 90.84 |
| MODEL | Macro-F1 (%) | 92.19 | 92.86 | 87.67 | 92.69 | 91.20 | 90.87 |
| MODEL | Total parameters | 997,434 | 997,434 | 997,434 | 476,474 | 99,550 | 99,550 |
| MODEL | Non-zero parameters | 997,434 | 100,084 | 100,084 | 476,474 | 99,550 | 99,550 |
| MODEL | Dense file size (KB) | 3,993 | 3,994 | 3,994 | 1,910 | 401 | 401 |
| MODEL | CSR file size (KB) | 7,986 | 807 | 807 | 3,818 | 802 | 802 |
| COMPUTE | Dense MACs/image (M) | 8.36 | 8.36 | 8.36 | 2.37 | 1.11 | 1.11 |
| COMPUTE | Non-zero MACs/image (M) | 8.36 | 2.23 | 0.84 | 2.37 | 1.11 | 1.11 |
| COMPUTE | Batch 1 latency (ms) | 0.589 | 0.622 | 0.579 | 0.401 | 0.286 | 0.353 |
| COMPUTE | Batch 128 latency (ms/image) | 0.4052 | 0.4103 | 0.3791 | 0.1820 | 0.1577 | 0.1581 |
| ENERGY | Energy to obtain model (mWh) | 3,326.0 | 4,454.9 | 4,465.4 | 3,870.6 | 1,546.6 | 4,898.2 |
| ENERGY | Inference energy (mWh / 1,000 images) | 2.1164 | 2.1208 | 2.0405 | 0.9106 | 0.7397 | 0.7534 |

---

## 3. Conclusion and Analysis

### 3.1 Baseline Model

The baseline model achieved:

- **Accuracy:** 92.20%
- **Parameters:** 997,434
- **Dense file size:** 3,993 KB
- **Batch 1 CPU latency:** 0.589 ms

Repeated latency measurements varied by approximately ±25.5%.

### 3.2 Unstructured Pruning (90%)

- **Global pruning:** Achieved 92.87% accuracy.
- **Layer-wise pruning:** Achieved 87.92% accuracy.
- Both approaches reduced non-zero parameters to approximately 10% of the original model.

However, neither approach demonstrated a meaningful CPU speed improvement:

- Global pruning latency was 1.06x the baseline.
- Layer-wise pruning latency was 0.98x the baseline.

Both differences are within measurement noise.

### 3.3 Storage Improvements

The globally pruned 90%-sparse model was approximately 4.9x smaller in CSR format compared with its dense representation.

Although skipping zero values could theoretically reduce computation to 26.7% of the original MACs, the CSR kernel for `fc1` ran at approximately:

- 3.98x the dense kernel speed (batch 1).
- 3.99x the dense kernel speed (batch 64).

A value of 1.0 represents equal speed.

### 3.4 Structured Pruning (50%)

Structured pruning produced more practical performance improvements:

- **Accuracy:** 92.75%
- **Parameters:** 476,474 (approximately 48% of baseline).
- **Batch 1 latency:** 0.401 ms.
- **Latency relative to baseline:** 0.68x.

Unlike unstructured pruning, structured pruning creates a genuinely smaller dense network, allowing ordinary CPU hardware to benefit from reduced computation.

### 3.5 Knowledge Distillation

Knowledge distillation was evaluated using a temperature of T=4 and an alpha value of 0.5.

Results:

- Student with teacher: 90.66% accuracy.
- Student without teacher: 91.00% accuracy.
- Difference: -0.34 percentage points across 3 seeds.

The difference was not clearly larger than the variation between random seeds, so the evidence of improvement from teacher supervision is weak.

Both student models had:

- 99,550 parameters.
- 401 KB dense file size.
- 0.353 ms latency (0.60x baseline).

### 3.6 The Four Evaluation Pillars

| Pillar | Findings |
|---|---|
| **DATA** | Distillation introduces teacher soft labels as additional information for each image without requiring additional training images. |
| **MODEL** | Pruning and distillation reduce the number of parameters and model file size. |
| **COMPUTE** | Only approaches that reduce dense computation, such as structured pruning and smaller student architectures, demonstrate meaningful CPU latency improvements. |
| **ENERGY** | Pruning requires additional fine-tuning energy, while distillation requires training the teacher first. Energy savings become worthwhile when the compressed model is deployed for many inference operations. |

> **Note:** Energy measurements are CodeCarbon estimates and should primarily be interpreted as relative comparisons.

---

## 4. Overall Findings

The experiment demonstrates that **sparsity level alone is not a reliable measure of model efficiency**.

Although unstructured pruning successfully removes a large proportion of model weights, it does not necessarily improve inference speed on ordinary CPUs because dense computation remains unchanged.

Structured pruning and smaller student architectures provide more practical improvements because they reduce the actual amount of computation required.

Therefore, model evaluation should consider multiple factors together:

- Model accuracy.
- Number of parameters.
- Model storage size.
- Measured inference latency.
- Energy consumption.

Ultimately, the most efficient model is not necessarily the one with the highest sparsity, but the one that provides a good balance between predictive performance, computational requirements, storage, and energy consumption on the target hardware.
