# TASK 1: Benchmark Protocol

## 1. Problem Definition and Workload

The main objective of this benchmark is to measure the performance of the Fashion-MNIST CNN model (`cnn`) developed in Lab 7/8. The primary test focuses on single-image inference, using a batch size of 1. Only the forward pass is measured, meaning that data loading and any pre-processing or post-processing are excluded.

The model runs on the CPU using FP32 precision. Additional tests are performed to examine how performance changes with different batch sizes and CPU thread counts. The benchmark also includes roofline-style tests using matrix multiplication and element-wise addition, as well as separate training and inference runs to estimate energy consumption.

## 2. Input Data

The benchmark uses the Fashion-MNIST test dataset. The first test image is used for single-image inference, while batches of 2 to 128 images are taken from the first 128 test images.

All images are normalised using a mean of 0.2860 and a standard deviation of 0.3530. Since the purpose of this lab is to evaluate performance, classification accuracy is not used as the main measurement.

## 3. Performance Metrics

The benchmark measures inference latency in milliseconds (ms), including the median (p50), 95th percentile (p95), and 99th percentile (p99). The mean, minimum, and maximum latency are also recorded.

Throughput is measured in images per second and calculated by dividing the batch size by the median latency. Energy consumption and estimated carbon emissions are also measured using the CodeCarbon library.

## 4. Benchmark Procedure

A fixed random seed of 42 is used to make the experiment more consistent. Before collecting measurements, the model performs 10 warm-up calls. These calls are excluded from the final results.

Each measurement consists of 100 timed repetitions. The `time.perf_counter_ns` timer is used to measure the execution time of the model call, while Python's garbage collector is temporarily disabled to reduce additional overhead.

For the latency tests, both PyTorch and ONNX Runtime use one CPU thread. The first 20 calls after loading a model or session are also measured separately to examine cold-start performance.

To reduce the effect of background processes and changes in CPU temperature, the experiment is repeated across 10 independent runs. PyTorch and ONNX Runtime measurements are alternated between runs to make the comparison more consistent.

An additional 2,000-call test is performed to obtain a more reliable estimate of p99 latency, since the percentile calculated from only 100 measurements can be affected by a small number of observations.

## 5. Controlled Conditions

The benchmark is intended to run under consistent conditions. Other applications should be closed, the laptop should be connected to its charger, and the operating system should be set to its best-performance power mode.

Downloads, system updates, video calls, and other benchmark processes should be avoided during testing. CPU usage is checked before the benchmark starts, with a target of below 15%.

The same Python process, input data, and model weights are used when comparing the different runtimes.

**Recorded conditions:** The laptop was running on battery power rather than being plugged in. CPU usage before the test was 2.2%.

## 6. System Specifications

The following hardware and software specifications were automatically recorded:

- **CPU:** 13th Gen Intel Core i7-1355U
- **Physical cores:** 10
- **Logical cores:** 12
- **Maximum clock speed recorded:** 1700 MHz
- **RAM:** 16.8 GB
- **Operating system:** Windows 10
- **Python:** 3.11.9
- **PyTorch:** 2.3.1+cpu
- **ONNX Runtime:** 1.18.0

## 7. Result Interpretation

To determine whether the performance difference between two runtimes is significant, the benchmark uses Welch's t-test. A difference is considered meaningful when the individual p50 ranges do not overlap and the Welch's t-test produces a p-value below 0.01.

Percentile results, especially p99, should be interpreted carefully because they are based on a limited number of measurements. Energy and carbon emissions are also estimates, so they are mainly useful for comparing the relative performance of different workloads.

## 8. Limitations

There are several limitations that could affect the results. Windows scheduling and background processes may introduce small variations in execution time. CPU turbo boost and thermal throttling can also influence performance.

Furthermore, the experiment was conducted on only one computer and used a relatively small CNN model. Because some operations execute very quickly, even small amounts of additional system overhead can have a noticeable effect on the measurements.

---

# TASK 2: Single-Sample Inference Latency

This experiment compares the inference latency of PyTorch and ONNX Runtime using a batch size of 1 and one CPU thread.

The ONNX Runtime session took 93.2 ms to initialise. Before comparing performance, the outputs of both runtimes were checked using 128 images. The maximum difference between their output logits was only \(2.24 \times 10^{-7}\), showing that both implementations produced almost identical results.

The results show that ONNX Runtime achieved a considerably lower latency than PyTorch.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency | 0.6650 ms | 0.1199 ms |
| p95 latency | 1.0364 ms | 0.1521 ms |
| p99 latency | 1.3392 ms | 0.3250 ms |
| Mean latency | 0.6793 ms | 0.1234 ms |
| Minimum latency | 0.2935 ms | 0.0890 ms |
| Maximum latency | 1.8054 ms | 0.3847 ms |

The results indicate that ONNX Runtime is faster than PyTorch for this particular inference task. Its median latency was approximately 0.12 ms, compared with 0.67 ms for PyTorch.

The first inference call was also noticeably slower for both runtimes. PyTorch recorded a cold-start latency of 77.194 ms, while ONNX Runtime recorded 0.608 ms. This is likely caused by initialisation processes such as memory allocation, loading CPU operations, and preparing the execution environment.

This explains why warm-up calls are excluded from the main latency measurements. They allow the model to complete its initialisation before the actual performance tests begin.

An additional 2,000-call PyTorch test produced a p50 latency of 0.2551 ms, a p95 of 0.8069 ms, and a p99 of 1.2702 ms.

# TASK 3: Throughput vs Batch Size

This experiment examines how changing the batch size affects inference throughput. Tests were performed using batch sizes ranging from 1 to 128, with both 1 and 10 CPU threads.

The results show that increasing the batch size generally improves throughput because more images can be processed during a single model call. This also helps reduce the effect of fixed overhead associated with each individual call.

With one CPU thread, throughput increased up to approximately 8,244 images per second. The improvement became less noticeable around batch size 32.

When using 10 threads, the highest throughput was approximately 26,296 images per second, achieved with a batch size of 128. However, the improvement started to become smaller around batch size 64.

This suggests that larger batches are useful because they allow the CPU to process more data efficiently. However, increasing the batch size does not guarantee a continuous improvement in throughput. Eventually, hardware limitations such as processing capacity and memory bandwidth reduce the benefits of using larger batches.

# TASK 4: CPU Thread Scaling

This experiment investigates how the number of CPU threads affects the performance of the model. The tests were performed using 1, 2, 4, 8, and 12 threads.

The results show that increasing the number of threads has different effects depending on the workload.

For batch-size-1 inference, using additional threads did not improve performance. In fact, the latency increased compared with using a single thread. This is likely because the model is relatively small, meaning that the overhead of managing multiple threads can become greater than the performance benefit.

For larger workloads, such as batch-size-128 inference and matrix multiplication, increasing the number of threads produced better results. Batch-size-128 inference achieved its best latency with 12 threads, while matrix multiplication also benefited from additional threads.

However, the improvements became smaller as the thread count increased. This is because the CPU has 10 physical cores, so using more logical threads does not necessarily provide the same performance improvement as adding physical cores.

Overall, the results suggest that the optimal number of threads depends on the workload. Small models may perform better with fewer threads, while larger workloads can benefit from parallel processing.

# TASK 5: Roofline-Style Experiment

The roofline experiment was used to investigate whether different operations are mainly limited by CPU processing power or memory bandwidth.

Two types of operations were tested: matrix multiplication and element-wise addition. Matrix multiplication was tested with different matrix sizes, while element-wise addition used a large array of values.

The results showed that matrix multiplication was classified as compute-bound, while element-wise addition was classified as memory-bound.

This makes sense because matrix multiplication requires a large number of calculations, particularly as the matrix size increases. Element-wise addition, on the other hand, performs relatively simple calculations but needs to read and write large amounts of data.

The estimated CPU peak performance was 544.0 GFLOP/s, with an estimated memory bandwidth of 51.2 GB/s. These values were estimates rather than official published specifications, so the results should be treated as approximate.

The experiment demonstrates that different operations can have different performance limitations. Improving CPU processing power may benefit compute-bound operations, while memory-bound operations are more dependent on how quickly data can be transferred between memory and the processor.

# TASK 6: Energy Consumption and Carbon Emissions

This experiment uses the CodeCarbon library to estimate the energy consumption and carbon emissions associated with model training and inference.

The training experiment processed 60,000 images over three epochs and took 21.4 seconds to complete. Its estimated energy consumption was 0.2766 Wh, producing approximately 0.1751 g of CO2e.

The inference experiment performed 80,000 single-image calls and took 15.2 seconds. It consumed an estimated 0.1995 Wh and produced approximately 0.1263 g of CO2e.

This means that every 1,000 inference calls consumed approximately 0.00249 Wh.

The results show that training consumed more energy than the inference experiment. This is expected because training involves additional operations, such as calculating gradients and updating model weights.

An important point is that training is generally a one-time development cost, whereas inference energy consumption continues to increase as the model is used. According to the results, the energy required for one training run was approximately equivalent to the energy required for 110,910 inference calls.

However, these figures should be treated as estimates rather than exact measurements. CodeCarbon estimates CPU power consumption using available hardware information and utilisation data. It also uses an average electricity carbon-intensity value rather than measuring the exact electricity mix at the time of the experiment.

Therefore, the results are more useful for comparing training and inference workloads than for determining the exact energy consumption of the computer.

# TASK 7: PyTorch vs ONNX Runtime Comparison

The final experiment compares PyTorch and ONNX Runtime under the same benchmark conditions. Both runtimes were tested using one CPU thread, a batch size of 1, and 10 independent runs.

The results are summarised below:

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean p50 latency | 0.1614 ms | 0.0493 ms |
| Standard deviation | 0.0274 ms | 0.0303 ms |
| Minimum p50 | 0.1429 ms | 0.0270 ms |
| Maximum p50 | 0.2276 ms | 0.1010 ms |
| Mean p95 latency | 0.3025 ms | 0.0637 ms |

The difference between the average median latencies was 0.1121 ms, meaning that ONNX Runtime was approximately 69.5% faster than PyTorch.

Statistical tests were also performed to check whether this difference was likely to be caused by normal variation between runs. Welch's t-test produced a p-value of \(8.10 \times 10^{-8}\), while the Mann–Whitney U test produced a p-value of \(1.79 \times 10^{-4}\).

Both values are below the significance threshold of 0.01 used in the benchmark protocol. However, the individual p50 ranges overlap slightly, so the strict requirement that both ranges must not overlap and Welch's p-value must be below 0.01 is not fully satisfied by these reported ranges.

Despite this limitation, ONNX Runtime achieved a lower average latency in the experiment. It therefore appears to be the faster option for this particular model and hardware configuration.

It is important to remember that these results only apply to the tested CNN model, the Intel i7-1355U laptop, one CPU thread, and a batch size of 1. Performance may be different when using other models, computers, or batch sizes.
