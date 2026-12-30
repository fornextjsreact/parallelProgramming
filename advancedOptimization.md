# Part 5 — Advanced GPU Optimization

## 5.1 GPU Memory Hierarchy

GPU performance depends heavily on how efficiently data moves through the memory hierarchy.

### Memory hierarchy

| Memory | Scope | Characteristics |
|---|---|---|
| Registers | Individual thread | Fastest, private storage |
| Shared Memory | Thread block | Fast, explicitly managed |
| L1 Cache | SM | Small, hardware-managed cache |
| L2 Cache | GPU-wide | Shared across SMs |
| Global Memory (HBM/GDDR) | GPU-wide | Large capacity, higher latency |

### Key concepts

- **Data reuse:** Load data once and reuse it multiple times.
- **Memory coalescing:** Adjacent threads access adjacent memory addresses, reducing memory transactions.
- **Tiling:** Divide large computations into smaller chunks that fit into faster on-chip memory.

### Main takeaway

Efficient data reuse reduces global-memory traffic and can significantly improve performance.

---

## 5.2 Occupancy and Resource Management

### What is occupancy?

Occupancy measures how many warps are active on an SM relative to its maximum supported number of warps.

$$
Occupancy =
\frac{Active\ Warps}{Maximum\ Supported\ Warps}
\times 100\%
$$

For example, if an SM supports 64 warps and has 32 active warps:

$$
Occupancy = \frac{32}{64} \times 100\% = 50\%
$$

### Why does occupancy matter?

- Multiple warps allow the SM to switch to other work when one warp stalls.
- This helps hide memory latency.
- Higher occupancy does not necessarily mean higher performance.

### Resource constraints

The number of resident blocks and warps is limited by:

- Register usage
- Shared-memory usage
- Maximum threads per SM
- Maximum blocks and warps per SM

### Register spilling

When register demand exceeds available register capacity, the compiler may place some values in local memory, which is backed by GPU memory.

This can introduce expensive memory accesses.

### Important distinctions

- **Resident warps:** Warps currently assigned to an SM.
- **Eligible warps:** Resident warps ready to execute their next instruction.
- **Issued warps:** Warps selected by the scheduler to execute instructions.

### Main takeaway

The objective is not maximum occupancy. It is efficient resource utilization and minimum execution time.

---

## 5.3 Matrix Multiplication Optimization

Matrix multiplication is a major workload in deep learning.

For:

$$
A_{M \times K} \times B_{K \times N} = C_{M \times N}
$$

The approximate number of floating-point operations is:

$$
FLOPs \approx 2MNK
$$

### Tiling

Tiling divides large matrices into smaller submatrices.

Instead of repeatedly loading data from global memory:

1. Load a tile into shared memory.
2. Reuse the tile for multiple calculations.
3. Compute part of the output matrix.
4. Load the next tile.

### Tile-size trade-offs

| Tile size | Benefit | Potential disadvantage |
|---|---|---|
| Small | Lower resource usage | Less data reuse |
| Large | More data reuse | More shared memory and register usage |

Large tiles can reduce occupancy if they consume too many GPU resources.

### Main takeaway

Good matrix multiplication optimization balances:

- Data reuse
- Memory traffic
- Tile size
- Shared-memory usage
- Occupancy
- Execution time

---

## 5.4 Tensor Cores and Mixed Precision

### Tensor Cores

Tensor Cores are specialized GPU hardware designed to accelerate matrix multiply-accumulate operations.

A typical operation is:

$$
D = A \times B + C
$$

They are particularly important for deep learning workloads.

### Mixed precision

Mixed precision uses different numerical formats for different operations.

Common formats include:

- FP32
- FP16
- BF16

FP16 and BF16 can improve performance and reduce memory requirements compared with FP32.

### Trade-offs

| Aspect | FP32 | FP16 / BF16 |
|---|---|---|
| Precision | Higher | Lower |
| Memory usage | Higher | Lower |
| Potential throughput | Lower | Higher |
| Numerical stability | Generally better | Requires validation |

### Main takeaway

Mixed precision can improve performance, but engineers must validate numerical accuracy.

---

## 5.5 Attention and FlashAttention

### Standard attention

The attention calculation is:

$$
Attention(Q,K,V) =
Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Where:

- Q = Query
- K = Key
- V = Value
- d_k = Key dimension

For a sequence of length N, the attention matrix has dimensions:

$$
N \times N
$$

Therefore, its memory requirement grows approximately as:

$$
O(N^2)
$$

Doubling sequence length makes the attention matrix four times larger.

### FlashAttention

FlashAttention improves attention performance through:

- Tiling
- Efficient on-chip memory reuse
- Reduced global-memory traffic
- Avoiding materialization of the full attention matrix in HBM

It preserves the mathematical attention computation rather than removing Softmax.

### Main takeaway

FlashAttention improves memory efficiency, particularly for long sequences.

---

## 5.6 Advanced Kernel Optimization

### Kernel fusion

Kernel fusion combines multiple operations into a single GPU kernel.

For example:

Instead of:

1. Kernel 1: Matrix addition
2. Kernel 2: Multiplication
3. Kernel 3: Activation

An engineer may combine them into one kernel.

### Benefits

- Fewer kernel launches
- Reduced launch overhead
- Less intermediate global-memory traffic
- Potentially lower execution time

### Potential disadvantages

Excessive fusion can cause:

- Higher register pressure
- Increased shared-memory usage
- Lower occupancy
- More complicated kernels

### Main takeaway

Kernel fusion is useful, but it does not always improve performance. Engineers should benchmark the result.

---

## 5.7 GPU Profiling and Performance Diagnosis

Profiling helps identify the actual performance bottleneck.

### Common bottlenecks

| Bottleneck | Typical symptom | Possible optimization |
|---|---|---|
| Kernel launch-bound | Many tiny kernels, low GPU utilization | Kernel fusion |
| Memory-bound | High memory bandwidth usage | Tiling and data reuse |
| Compute-bound | High compute-unit utilization | Improve compute efficiency |
| Synchronization-bound | Significant waiting between operations | Reduce synchronization |
| Resource-bound | High register/shared-memory pressure | Optimize resource usage |

These are diagnostic patterns, not definitive conclusions. Multiple bottlenecks can coexist.

### Important performance metrics

- Runtime
- Throughput
- GPU utilization
- Memory bandwidth
- Tensor Core utilization
- Occupancy
- Kernel launch overhead

### Performance evaluation

Runtime is the primary performance outcome.

For example:

| Metric | Before | After |
|---|---:|---:|
| Runtime | 10 ms | 6 ms |
| GPU utilization | 85% | 65% |
| Memory bandwidth | 90% | 55% |

Runtime improved by 40%, even though utilization and bandwidth decreased.

This can indicate
