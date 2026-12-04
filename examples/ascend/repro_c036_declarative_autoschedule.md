# Detailed Operator Guide: `repro_c036_declarative_autoschedule.py`

> **Source file:** [`examples/ascend/repro_c036_declarative_autoschedule.py`](repro_c036_declarative_autoschedule.py)
> **Operator:** FlashMask Prefill Backward (C036 BF16 / D=128 Algorithm) on Huawei Ascend NPU
> **Programming Model:** Declarative TileLang Ascend (`T.MixedKernel` + `T.Pipelined` + `T.Stage` + `T.annotate_buffer_versions` + `T.SimdVF`)

---

## 1. Overview & Purpose

`repro_c036_declarative_autoschedule.py` implements the **FlashMask Prefill Backward** attention operator for **Grouped-Query Attention (GQA)** on Huawei Ascend NPUs, written in a concise, declarative TileLang style.

It serves two roles:

1. **Operator Implementation (C036 BF16 / $D=128$ algorithm):** Computes the backward gradients $dQ$, $dK$, and $dV$ of scaled dot-product attention under **column-wise interval sparsity masks (FlashMask)**, combining six high-performance Ascend optimizations:
   - **Adaptive L2 cache sectioning ($G_{\text{sec}}$):** Partitions query heads into L2-resident sections when the total working set exceeds the L2 budget.
   - **`Prefix`-based dynamic load balancing:** Distributes irregular block-sparse work evenly across all NPU cores using precomputed prefix sums.
   - **Flat-head 1D pipelining:** Flattens the `(Q_head, Q_block)` loops for a KV tile into a single 1D `T.Pipelined` loop so the hardware pipeline does not drain at head boundaries.
   - **4-slot L1 ring (`q_l1`, `do_l1`) & 2-slot L0C (`dq_c`):** Deep multi-buffering to hide GM→L1 load latency and L0C→GM atomic writeback latency.
   - **Independent `qk_c` / `dp_c` L0C accumulators & 2-chunk $dQ$ GEMM:** Avoids L0C serialization between $QK^T$ and $dOV^T$ while fitting all five L0C buffers inside an exact **256 KiB** L0C budget.
   - **Fused 256-byte `SimdVF` microkernels with whole-block unmasked fast path:** Evaluates masking, softmax probability recomputation $P$, and $dS$ directly with 2048-bit CCE SIMD intrinsics using even/odd deinterleaving and zero-shuffle BF16 packing.
2. **Compiler Reproducer & Lowering Profiler:** Expresses the ~1,163-line manually synchronized C036 kernel in ~230 lines of declarative TileLang (`T.Stage` + `T.annotate_buffer_versions`), and wraps `tilelang.lower(..., target="ascend")` with a TVM `@pass_instrument` (`PassTimer`) to profile compiler pass times and isolate auto-scheduling / `InsertSync` bottlenecks.

---

## 2. Mathematical Specification

### 2.1 Forward Attention & FlashMask ($R=2$ Interval Mask)

For a batch index $b \in [0, B)$, query head $h_q \in [0, H_q)$ mapped to KV head $h_{kv} = \lfloor h_q / G \rfloor \in [0, H_{kv})$ (where $G = H_q / H_{kv}$ is the GQA group size), query token $i \in [0, S_q)$, and key/value token $j \in [0, S_k)$:

$$
S_{ij} = s \cdot \langle Q_{i,:},\; K_{j,:} \rangle, \qquad s = \text{softmax\_scale} \;\; \left(\text{default } \frac{1}{\sqrt{128}} \approx 0.08838835\right)
$$

**FlashMask ($R=2$ column-wise interval representation):**
Each key column $j$ stores two `int32` row bounds in `Bounds` (for mask head $m_h \in \{0, h_{kv}\}$):
- `b0[j]` = $\text{upper}_j$ (`Bounds[b, mh, 0, j]`)
- `b1[j]` = $\text{lower}_j$ (`Bounds[b, mh, 1, j]`)

An attention entry $(i, j)$ is **kept (unmasked)** if and only if query row $i$ falls inside the half-open interval $[\text{lower}_j,\; \text{upper}_j)$:

$$
\text{keep}(i, j) \iff (\text{lower}_j \le i) \;\land\; (i < \text{upper}_j)
$$

Masked entries have their scaled score replaced by $\text{\_NEG} = -1.0 \times 10^{30}$ (instead of $-\infty$, avoiding NaN hazards while guaranteeing $\exp(-10^{30} - \text{LSE}_i) = 0$ in FP32):

$$
\tilde{S}_{ij} = \begin{cases}
S_{ij}, & \text{if } \text{lower}_j \le i < \text{upper}_j \\
-10^{30}, & \text{otherwise}
\end{cases}
$$

Using the forward pass log-sum-exp $\text{LSE}_i = \ln \sum_j \exp(\tilde{S}_{ij})$, the attention probability matrix is recomputed on the fly without storing $P$ in global memory:

$$
P_{ij} = \exp\big(\tilde{S}_{ij} - \text{LSE}_i\big)
$$

### 2.2 Backward Gradient Equations

Given upstream gradient $dO \in \mathbb{R}^{S_q \times D}$ and precomputed row scalar $\Delta_i = \sum_{d=0}^{D-1} dO_{i,d} \cdot O_{i,d}$:

| Step | Formula | Shape (per tile) | Precision | Accumulation Scope |
|---|---|---|---|---|
| 1. Score | $S_{\text{raw}} = Q K^T$ | $B_q \times B_k$ (`64 × 128`) | BF16 $\to$ FP32 | Per $(Q, K)$ tile |
| 2. Softmax Recompute | $P = \exp(\text{mask}(s \cdot S_{\text{raw}}) - \text{LSE})$ | $B_q \times B_k$ (`64 × 128`) | FP32 $\to$ BF16 (+ FP32 kept in UB) | Per $(Q, K)$ tile |
| 3. Value Grad-Input | $dP = dO \cdot V^T$ | $B_q \times B_k$ (`64 × 128`) | BF16 $\to$ FP32 | Per $(Q, K)$ tile |
| 4. Score Gradient | $dS = s \cdot P \odot (dP - \Delta)$ | $B_q \times B_k$ (`64 × 128`) | FP32 $\to$ BF16 | Per $(Q, K)$ tile |
| 5. Value Gradient | $dV \mathrel{+}= P^T \cdot dO$ | $B_k \times D$ (`128 × 128`) | BF16 $\to$ FP32 | Accumulated in `dv_c` across all $Q$ blocks & $Q$ heads sharing `kv_head`, then atomic-added to GM |
| 6. Key Gradient | $dK \mathrel{+}= dS^T \cdot Q$ | $B_k \times D$ (`128 × 128`) | BF16 $\to$ FP32 | Accumulated in `dk_c` across all $Q$ blocks & $Q$ heads sharing `kv_head`, then atomic-added to GM |
| 7. Query Gradient | $dQ \mathrel{+}= dS \cdot K$ | $B_q \times D$ (`64 × 128`) | BF16 $\to$ FP32 | Computed per $Q$ block (2 chunks along $B_k$), then atomic-added to GM |

> **Note:** Scaling by $s = \text{softmax\_scale}$ is folded directly into $dS$ (lines 324–325), so both $dK = dS^T Q$ and $dQ = dS K$ automatically include the scale factor without extra scalar multiplications.

### 2.3 Whole-Block Unmasked Fast Path (`_make_block_keep`, lines 32–42)

Most active tiles inside a sparse mask are either **partially masked** (near the mask boundary) or **completely unmasked** (in the interior). Testing per-element bounds for interior blocks wastes vector instructions.

For each KV block `by_kv`, the caller supplies precomputed per-block extrema in `Extrema[bz, mh, by_kv]` (shape `[2, 2]`):
- `ext[0, 0]` = $\max_{j \in \text{block}} \text{upper}_j$
- `ext[1, 0]` = $\min_{j \in \text{block}} \text{upper}_j$
- `ext[0, 1]` = $\max_{j \in \text{block}} \text{lower}_j$
- `ext[1, 1]` = $\min_{j \in \text{block}} \text{lower}_j$

For a query block starting at `m0 = q_start` covering rows $[q_{\min}, q_{\max}]$ where $q_{\min} = m_0$ and $q_{\max} = \min(m_0 + B_q, S_q) - 1$, `block_keep(ext_ub, q_start, by_kv)` evaluates three conditions:

1. **`tail_ok`:** `(by_kv + 1) * block_k <= seq_k` — the KV block does not extend past `seq_k`.
2. **`umin_ok`:** `ext[1, 0] - 1.0 >= q_max` $\iff \forall j \in \text{block},\; q_{\max} < \text{upper}_j$.
3. **`lmax_ok`:** `ext[0, 1] <= q_min` $\iff \forall j \in \text{block},\; \text{lower}_j \le q_{\min}$.

Their product `umin_ok * lmax_ok * tail_ok` is `1.0` if and only if **every** $(i, j)$ in the $64 \times 128$ tile satisfies $\text{lower}_j \le i < \text{upper}_j$ and lies in bounds. When `fast != 0` (line 272), the kernel takes the `else` branch (lines 298–313), bypassing `b0`/`b1` vector loads, `vcmps`, `pand`, and `vsel` entirely.

---

## 3. Kernel Interface & Tensor Contracts

### 3.1 Factory Parameters (`make_declarative_c036_bwd_prim_func`, lines 45–60)

| Parameter | Default | Description |
|---|---|---|
| `batch` | `1` | Batch size $B$ |
| `heads_q` | `32` | Number of query heads $H_q$ |
| `heads_kv` | `4` | Number of KV heads $H_{kv}$ (GQA group size `groups = 32 // 4 = 8`) |
| `head_dim` | `128` | Head dimension $D$ |
| `mask_heads` | `4` | Number of mask heads (`1` for broadcast across KV heads, or `heads_kv`) |
| `mask_dim` | `2` | Number of bound vectors per key (`2` = `[upper, lower]`) |
| `dtype_name` | `"bfloat16"` | Input activation dtype (`Q, K, V, dO`) |
| `softmax_scale` | `0.08838834764831845` | $1/\sqrt{128}$ |
| `block_q` | `64` | Query tile height $B_q$ (`vec_q = block_q // 2 = 32` rows per AIV) |
| `block_k` | `128` | Key/Value tile width $B_k$ |
| `core_count` | `32` | Number of logical Ascend AIC+2AIV core groups launched |
| `l2_budget_bytes` | `128 << 20` (128 MiB) | L2 cache budget used to decide adaptive sectioning ($G_{\text{sec}}$) |
| `version_mode` | `"auto"` | Buffer versioning indexing mode: `"auto"` or `"counter"` |
| `enable_sections` | `True` | Enable/disable adaptive L2 sectioning (`True` vs `False`) |

`seq_q` and `seq_k` are symbolic dynamic dimensions (`T.dynamic("seq_q")`, `T.dynamic("seq_k")`), with `num_kv_blocks = seq_k // block_k` and `num_tasks = batch * heads_kv * num_kv_blocks`.

### 3.2 Kernel Tensor Arguments (`flashmask_prefill_bwd_declarative`, lines 84–98)

| Tensor | Shape | Dtype | Role & Caller Contract |
|---|---|---|---|
| `Q` | `[B, H_q, S_q, D]` | `bfloat16` | Forward query tensor |
| `K` | `[B, H_kv, S_k, D]` | `bfloat16` | Forward key tensor |
| `V` | `[B, H_kv, S_k, D]` | `bfloat16` | Forward value tensor |
| `dO` | `[B, H_q, S_q, D]` | `bfloat16` | Upstream gradient $\partial \mathcal{L} / \partial O$ |
| `LSE` | `[B, H_q, S_q, 1]` | `float32` | Forward log-sum-exp per query token |
| `Delta` | `[B, H_q, S_q]` | `float32` | Precomputed $\Delta = \text{rowsum}(dO \odot O)$ |
| `Bounds` | `[B, mask_heads, 2, S_k]` | `int32` | Per-key mask bounds: `[..., 0, j] = upper_j`, `[..., 1, j] = lower_j` |
| `QRange` | `[B, mask_heads, num_kv_blocks, 2]` | `int32` | Inclusive active Q-block range `[q_lo, q_hi]` for each KV block (`q_count = q_hi + 1 - q_lo`) |
| `Extrema` | `[B, mask_heads, num_kv_blocks, 2, 2]` | `float32` | Per-KV-block min/max of `Bounds` (`[0, :] = max`, `[1, :] = min`) for `block_keep` |
| `dQ` | `[B, H_q, S_q, D]` | `float32` | **Output** query gradient — **must be zero-initialized** (written via atomic add) |
| `dK` | `[B, H_kv, S_k, D]` | `float32` | **Output** key gradient — **must be zero-initialized** (written via atomic add) |
| `dV` | `[B, H_kv, S_k, D]` | `float32` | **Output** value gradient — **must be zero-initialized** (written via atomic add) |
| `Prefix` | `[num_tasks + 1 + B * H_kv * (num_kv_blocks + 1)]` | `int64` | Dual work-prefix table for core load balancing (see Section 6.2) |

---

## 4. Ascend Mixed-Core Execution Model (`AIC` + `2 × AIV`)

The kernel launches a 1-D grid of `core_count = 32` mixed core groups (line 99):

```python
with T.MixedKernel(core_count, sids=2) as (cid, _sid):
```

Each core group (`cid ∈ [0, 32)`) pairs **1 Cube core (AIC)** with **2 Vector sub-cores (AIV0 with `_sid = 0`, AIV1 with `_sid = 1`)**:

- **AIC (Cube Core)** owns L1 (CBuf), L0A, L0B, L0C, and executes all matrix multiplications (`T.gemm`), GM↔L1 loads (`K, V, K^T, Q, dO`), L1→L0 loads, L0C→UB `dual_copy` (via FixPipe), and L0C→GM atomic FP32 stores (`dQ, dK, dV`).
- **AIV0 & AIV1 (Vector Cores)** each have their own private Unified Buffer (UB) and split the `block_q = 64` query rows evenly (`vec_q = 32` rows each):
  - **AIV0 (`_sid = 0`):** processes rows `[0, 32)` of the $Q$ tile (`q_start + 0 .. q_start + 31`).
  - **AIV1 (`_sid = 1`):** processes rows `[32, 64)` of the $Q$ tile (`q_start + 32 .. q_start + 63`).

How the tile moves between AIC and the two AIVs:
1. **GM → UB (`LSE`, `Delta`):** Explicitly sliced by `_sid` (lines 248–255), so AIV0 loads rows `[0, 32)` and AIV1 loads rows `[32, 64)`. (`b0`, `b1`, and `ext_ub` depend only on the KV block, so both AIVs load identical copies.)
2. **L0C → UB (`T.dual_copy(qk_c, qk_ub)` and `T.dual_copy(dp_c, dp_ub)`):** Hardware dual-destination FixPipe M-split (`[64, 128]` L0C $\to$ `[32, 128]` UB per AIV).
3. **UB → L1 (`T.dual_copy(p_ub, p_l1)` and `T.dual_copy(ds_ub, ds_l1)`):** Per-AIV software dual copy assembling the two `[32, 128]` BF16 halves back into the full `[64, 128]` L1 buffer, with automatic ND→NZ fractal format conversion via the `InsertNd2Nz` pass.

---

## 5. On-Chip Memory Hierarchy & Buffer Versioning

All on-chip scratchpads are declared at lines 100–133 and assigned explicit version counts via `T.annotate_buffer_versions` (lines 136–163).

### 5.1 Complete On-Chip Buffer Table (Default: $B_q=64, B_k=128, D=128$, BF16)

| Memory Pool | Buffer | Shape | Dtype | Single Slot | Versions | Total Size | Role |
|---|---|---|---|---:|---:|---:|---|
| **L1 (CBuf)** | `k_l1` | `(128, 128)` | `bf16` | 32 KiB | 1 | 32 KiB | Current KV tile's $K$ (resident across inner loop) |
| **L1 (CBuf)** | `v_l1` | `(128, 128)` | `bf16` | 32 KiB | 1 | 32 KiB | Current KV tile's $V$ (resident across inner loop) |
| **L1 (CBuf)** | `kt_l1` | `(128, 128)` | `bf16` | 32 KiB | 1 | 32 KiB | Transposed $K^T$ (`dn2nz` via `transpose=True`) for $dQ = dS \cdot K$ |
| **L1 (CBuf)** | `q_l1` | `(64, 128)` | `bf16` | 16 KiB | **4** | 64 KiB | 4-slot ring for prefetched $Q$ tiles (Stage 0 $\to$ Stage 2) |
| **L1 (CBuf)** | `do_l1` | `(64, 128)` | `bf16` | 16 KiB | **4** | 64 KiB | 4-slot ring for prefetched $dO$ tiles (Stage 0 $\to$ Stage 1) |
| **L1 (CBuf)** | `p_l1` | `(64, 128)` | `bf16` | 16 KiB | 2 | 32 KiB | Double-buffered $P$ from AIV UB $\to$ AIC $dV$ GEMM |
| **L1 (CBuf)** | `ds_l1` | `(64, 128)` | `bf16` | 16 KiB | 2 | 32 KiB | Double-buffered $dS$ from AIV UB $\to$ AIC $dK, dQ$ GEMMs |
| *L1 Subtotal* | | | | | | **288 KiB** | |
| **L0A** | `qk_a` | `(64, 128)` | `bf16` | 16 KiB | 2 | 32 KiB | Left operand for $QK^T$ ($Q$) and $dOV^T$ ($dO$) |
| **L0A** | `dk_a` | `(128, 64)` | `bf16` | 16 KiB | 2 | 32 KiB | Left operand for $dV$ ($P^T$) and $dK$ ($dS^T$) |
| **L0A** | `dq_a` | `(64, 64)` | `bf16` | 8 KiB | 2 | 16 KiB | Left operand for half-chunk $dQ$ ($dS[:, :64]$ / $dS[:, 64:]$) |
| **L0B** | `qk_b` | `(128, 128)` | `bf16` | 32 KiB | 2 | 64 KiB | Right operand for $QK^T$ ($K$) and $dOV^T$ ($V$) |
| **L0B** | `dk_b` | `(128, 64)` | `bf16` | 16 KiB | 2 | 32 KiB | Right operand for $dV$ ($dO^T$), $dK$ ($Q^T$), and $dQ$ ($K^T$ halves) |
| **L0C** | `qk_c` | `(64, 128)` | `fp32` | 32 KiB | 1 | 32 KiB | $S_{\text{raw}} = QK^T$ accumulator (independent of `dp_c`) |
| **L0C** | `dp_c` | `(64, 128)` | `fp32` | 32 KiB | 1 | 32 KiB | $dP = dOV^T$ accumulator (independent of `qk_c`) |
| **L0C** | `dk_c` | `(128, 128)` | `fp32` | 64 KiB | 1 | 64 KiB | Persistent $dK$ accumulator across `step` loop |
| **L0C** | `dv_c` | `(128, 128)` | `fp32` | 64 KiB | 1 | 64 KiB | Persistent $dV$ accumulator across `step` loop |
| **L0C** | `dq_c` | `(64, 128)` | `fp32` | 32 KiB | **2** | 64 KiB | Double-buffered $dQ$ accumulator (Stage 2 compute / Stage 3 atomic drain) |
| *L0C Subtotal* | | | | | | **256 KiB** | *Exact fit for 256 KiB L0C capacity!* |
| **UB (per AIV)** | `qk_ub` | `(32, 128)` | `fp32` | 16 KiB | 2 | 32 KiB | Receives $S_{\text{raw}}$ from `qk_c`, overwritten in-place with FP32 $P$ |
| **UB (per AIV)** | `dp_ub` | `(32, 128)` | `fp32` | 16 KiB | 2 | 32 KiB | Receives $dP$ from `dp_c` |
| **UB (per AIV)** | `p_ub` | `(32, 128)` | `bf16` | 8 KiB | 2 | 16 KiB | Packed BF16 $P$ before `dual_copy` to `p_l1` |
| **UB (per AIV)** | `ds_ub` | `(32, 128)` | `bf16` | 8 KiB | 2 | 16 KiB | Packed BF16 $dS$ before `dual_copy` to `ds_l1` |
| **UB (per AIV)** | `lse_ub` | `(32, 1)` | `fp32` | 128 B | 2 | 256 B | Per-row `LSE` for this AIV's 32 rows |
| **UB (per AIV)** | `delta_ub` | `(32,)` | `fp32` | 128 B | 2 | 256 B | Per-row `Delta` for this AIV's 32 rows |
| **UB (per AIV)** | `b0`, `b1` | `(128,)` | `int32` | 512 B ea. | 1 | 1 KiB | Current KV tile's `upper` / `lower` mask bounds |
| **UB (per AIV)** | `ext_ub` | `(2, 2)` | `fp32` | 16 B | 1 | 16 B | Current KV tile's extrema for `block_keep` |
| *UB Subtotal* | | | | | | **~97.5 KiB** | *Per AIV sub-core (before alignment padding)* |

### 5.2 Why These Exact Version Counts?

- **`q_l1` and `do_l1` = 4 slots (`l1-ring4`):** `q_l1` is produced in **Stage 0** (GM→L1) and last consumed in **Stage 2** (`dK = dS^T Q`), spanning 3 stages. Giving `q_l1` and `do_l1` 4 slots lets GM→L1 `MTE2` prefetch run multiple steps ahead without WAR stalls while `Stage 1` and `Stage 2` drain previous tiles.
- **Independent `qk_c` and `dp_c` (1 slot each):** Separates the two Cube→Vector outputs so `qk_c -> qk_ub` FixPipe drain and `dp_c = dO @ V^T` Cube execution can overlap cleanly without competing for the same L0C buffer.
- **`dq_c` = 2 slots:** `dq_c` is computed in **Stage 2** and atomically written back to GM in **Stage 3**. Double-buffering `dq_c` completely hides the FixPipe atomic-add latency behind the next iteration's Stage 2 GEMMs, using the last 64 KiB of the 256 KiB L0C pool.
- **`dk_c`, `dv_c`, `k_l1`, `v_l1`, `kt_l1`, `b0`, `b1`, `ext_ub` = 1 slot:** Either loop-invariant across the inner `step` loop (loaded once per KV block) or accumulating in-place across all `step` iterations (`{buf: 1}` opts out of multibuffering so ordinary cross-iteration dependencies are preserved).
- **`version_mode` (`"auto"` vs `"counter"`):**
  - `_ver(n)` returns `n` in `"auto"` mode (letting the compiler select `iteration` indexing for regular/cross-stage single-owner loops) or `(n, "counter")` in `"counter"` mode (explicit epoch-counter indexing).
  - Because `q_l1` (Stage 0 → Stage 2), `ds_l1` (Stage 1 → Stage 2), `dk_a`/`dq_a` (Stage 1 → Stage 2), and `dq_c` (Stage 2 → Stage 3) are accessed across different stages within one owning loop, `"counter"` mode exercises the compiler's cross-stage counter-mode validation/handling, making this toggle key to the reproducer.

---

## 6. Work Scheduling, Adaptive L2 Sectioning & Load Balancing

### 6.1 Adaptive L2 Cache Sectioning (`G_sec`, lines 165–188)

In GQA ($H_q = 32, H_{kv} = 4$), every KV tile is reused across up to $G = 8$ query heads, while each query head's $(Q, dO, dQ, \text{LSE}, \Delta)$ tensors are read/written across many KV tiles. When sequences are long, cycling through all 32 Q heads simultaneously thrashes the L2 cache.

When `enable_sections=True`, the kernel computes the total memory footprint at runtime (lines 167–170):

$$
\text{footprint} =
\underbrace{S_q \cdot B \cdot H_q \cdot \big(D \cdot (2 \cdot 2 + 4) + 8\big)}_{\text{Q-side: } Q\text{(2B)} + dO\text{(2B)} + dQ\text{(4B)} + \text{LSE(4B)} + \Delta\text{(4B)}}
\;+\;
\underbrace{S_k \cdot B \cdot H_{kv} \cdot D \cdot (2 \cdot 2 + 8)}_{\text{KV-side: } K\text{(2B)} + V\text{(2B)} + dK\text{(4B)} + dV\text{(4B)}}
$$

- **Small workload (`footprint <= l2_budget_bytes`, default 128 MiB):**
  - `use_sections = False`, `num_sections = 1`, `scale_p = 1`.
  - All `num_tasks = B * H_kv * num_kv_blocks` KV tiles are scheduled globally in a single pass.
- **Large workload (`footprint > l2_budget_bytes`):**
  - `use_sections = True`.
  - Computes one Q head's working-set size `q_head_bytes = seq_q * (8 * D + 8)` and targets $5/8$ of L2 (`q_target = 5/8 * 128 MiB = 80 MiB`) for the Q-side tensors.
  - Selects the **largest divisor `g_sec` of `groups`** ($\in \{1, 2, 4, 8\}$ for $G=8$) such that `g_sec * q_head_bytes <= q_target` (falling back to `g_sec = 1` if even 1 head exceeds `q_target`).
  - Splits each batch's $H_q$ heads into `sec_per_b = heads_q // g_sec` sequential **sections** (`num_sections = B * sec_per_b`).
  - Within each section, all 32 cores collaborate **only on the `g_sec` Q heads belonging to that section** (`head_base_sec .. head_base_sec + g_sec - 1`) and their single shared `kvh_sec = (sec_in_b * g_sec) // groups`. This keeps the active Q-side working set hot inside L2 across all KV tiles in the section!

### 6.2 Dual-Layout `Prefix` Array & Core Load Balancing (lines 189–224)

Because FlashMask is block-sparse, different KV blocks have very different numbers of active query blocks (`q_count = QRange[bz, mh, by_kv, 1] + 1 - QRange[bz, mh, by_kv, 0]`). Simply dividing KV blocks evenly across cores would cause severe tail imbalance.

Instead, the host precomputes a 1D `int64` array `Prefix` packing **two prefix-sum tables**:

```text
Prefix layout (total length = (num_tasks + 1) + B * H_kv * (num_kv_blocks + 1)):
┌───────────────────────────────────┬─────────────────────────────────────────────────────────┐
│ [0 .. num_tasks]                  │ [num_tasks + 1 .. end]                                  │
│ Global flat prefix sum            │ B * H_kv independent per-(batch, kv_head) prefix tables │
│ (used when use_sections == False) │ each of length (num_kv_blocks + 1)                      │
│ Entry t = Σ (groups * q_count)    │ Entry b = Σ q_count (1 Q head); scaled by g_sec in-kern │
└───────────────────────────────────┴─────────────────────────────────────────────────────────┘
```

For each `section`:
1. **Total work in section:** `total = Prefix[prefix_offset + section_tasks] * scale_p` (where `scale_p = g_sec` when sectioned, else `1`).
2. **Cyclic core-rank rotation (lines 201–205):**
   ```python
   rank = (cid + core_count - section % core_count) % core_count  # when use_sections
   ```
   Rotates the logical rank of each physical core `cid` by `section % 32` across sections so rounding remainders and boundary tasks do not repeatedly fall on the same physical core.
3. **Equal-work slicing (lines 206–207):**
   Each core owns the contiguous work interval `[work_begin, work_end)` where:
   $$\text{work\_begin} = \left\lfloor \frac{\text{total} \cdot \text{rank}}{\text{core\_count}} \right\rfloor, \qquad \text{work\_end} = \left\lfloor \frac{\text{total} \cdot (\text{rank} + 1)}{\text{core\_count}} \right\rfloor$$
4. **Interval intersection per KV task `base` (lines 210–215):**
   For each KV task `base ∈ [0, section_tasks)` with global work span `[task_begin, task_end)`:
   ```python
   local_begin = T.max(work_begin, task_begin) - task_begin
   local_end   = T.min(work_end, task_end) - task_begin
   if local_end > local_begin:
       ...
   ```
   > **Ablation A note (line 209):** The production C036 kernel uses a `while`-loop binary search over `Prefix` to jump straight to the first overlapping `base`. In this reproducer, that `while` loop is intentionally replaced by a simple `for base in range(section_tasks)` scan to decouple compiler auto-schedule investigation from while-loop control-flow restoration.

5. **Why `dK` and `dV` also require atomic adds (lines 355–358):**
   A single KV block `(bz, kv_head, by_kv)` can be updated by multiple iterations/cores for **two independent reasons**:
   - **Cross-core task splitting:** `[work_begin, work_end)` can split a single KV block's `g_count * q_count` work steps across two neighboring cores.
   - **Cross-section accumulation:** When `use_sections=True` and `g_sec < groups`, multiple sections (`groups // g_sec` of them) process disjoint subsets of Q heads that all share the same `kv_head`, and their partial gradients must sum into the same `dK`/`dV` tile.

### 6.3 Flat-Head 1D Pipeline Indexing (lines 233–242)

Inside an active KV block, the `total_local = local_end - local_begin` work items are flattened across both Q heads and active Q blocks into a **single 1D loop**:

```python
pos     = T.cast(local_begin, "int32") + step
h_idx   = pos // q_count                    # Q-head index within group/section
qi      = q_lo + pos - h_idx * q_count      # active Q-block index in [q_lo, q_hi]
by_head = head_base_sec + h_idx             # (or kv_head * groups + h_idx if unsectioned)
q_start = qi * block_q
```

Because `K`, `V`, `K^T`, `Bounds`, and `Extrema` are loaded **once** before this loop (lines 225–230) and shared by all Q heads in the group/section, flattening `(h_idx, qi)` keeps the software pipeline continuously full without draining between Q heads, and accumulates `dK`/`dV` in L0C (`dv_c`, `dk_c`) across all `step` iterations before performing a single atomic GM writeback per KV block.

---

## 7. Inner Pipelined Loop & `T.Stage` Dataflow

The inner loop uses **constrained auto-scheduling** (`T.Stage` + `enable_offset=True`):

```python
for step in T.Pipelined(0, total_local, num_stages=2, annotations={"enable_offset": True}):
```

Here, the programmer specifies the logical pipeline stage (`0, 1, 2, 3`) and per-PIPE source order, while the TileLang Ascend compiler automatically performs dependency analysis, core projection (`AIC` / `AIV0` / `AIV1`), cross-core & intra-core flag insertion (`InsertSync`), and multi-buffer slot indexing.

### 7.1 End-to-End Dataflow Diagram

```mermaid
flowchart LR
    subgraph Preload["Once per KV Tile (before T.Pipelined)"]
        GM_KV["GM: K, V, Bounds, Extrema"]
        GM_KV -->|"MTE2"| L1_KV["L1: k_l1, v_l1, kt_l1 (transposed)"]
        GM_KV -->|"MTE2 (AIV)"| UB_M["UB: b0, b1, ext_ub"]
    end

    subgraph S0["Stage 0: Prefetch & Q->L0A"]
        GM_Q["GM: Q, dO, LSE, Delta"] -->|"MTE2"| L1_Q["L1 (4-slot): q_l1, do_l1"]
        GM_Q -->|"MTE2 (split by _sid)"| UB_L["UB (2-slot): lse_ub, delta_ub"]
        L1_Q -->|"MTE1"| QKA0["L0A: qk_a (Q)"]
    end

    subgraph S1["Stage 1: QK, dP, SimdVF (P & dS), dV"]
        QKA0 --> GEMM1["Cube M: qk_c = Q @ K^T"]
        L1_KV -->|"MTE1 (qk_b)"| GEMM1
        GEMM1 -->|"FixPipe dual_copy (M-split)"| QKUB["UB: qk_ub (32x128 fp32)"]

        L1_Q -->|"MTE1 (do->qk_a)"| GEMM2["Cube M: dp_c = dO @ V^T"]
        L1_KV -->|"MTE1 (v->qk_b)"| GEMM2
        GEMM2 -->|"FixPipe dual_copy (M-split)"| DPUB["UB: dp_ub (32x128 fp32)"]

        QKUB & UB_M & UB_L --> VFP["AIV SimdVF 1: Mask + P = exp(s*S - LSE)"]
        VFP -->|"FP32 P back to qk_ub"| VFD
        VFP -->|"dual_copy ND->NZ"| PL1["L1 (2-slot): p_l1"]

        DPUB & UB_L --> VFD["AIV SimdVF 2: dS = s * P * (dP - Delta)"]
        VFD -->|"dual_copy ND->NZ"| DSL1["L1 (2-slot): ds_l1"]

        PL1 & L1_Q -->|"MTE1 transpose (dk_a, dk_b)"| GEMM3["Cube M: dv_c += P^T @ dO"]
        DSL1 -->|"MTE1 preload: ds^T->dk_a, ds[:,:64]->dq_a"| S2
    end

    subgraph S2["Stage 2: dK & 2-Chunk dQ"]
        L1_Q -->|"MTE1 transpose (q->dk_b)"| GEMM4["Cube M: dk_c += dS^T @ Q"]
        GEMM4 --> DK_OUT["L0C: dk_c (accum across step)"]

        L1_KV -->|"MTE1 kt_l1[:,:64] & [:,64:] -> dk_b"| GEMM5["Cube M: dq_c = dS[:,:64]K[:64] + dS[:,64:]K[64:]"]
        DSL1 -->|"MTE1 ds[:,64:]->dq_a"| GEMM5
        GEMM5 --> DQC["L0C (2-slot): dq_c"]
    end

    subgraph S3["Stage 3: Atomic dQ Drain"]
        DQC -->|"FixPipe atomic add (fp32)"| GM_DQ["GM: dQ"]
    end

    GEMM3 -->|"After loop: FixPipe atomic add"| GM_DKV["GM: dV, dK"]
    DK_OUT -->|"After loop: FixPipe atomic add"| GM_DKV
```

### 7.2 Stage-by-Stage Execution Breakdown

| Stage | Lines | Hardware Pipes | Operations |
|---|---|---|---|
| **Stage 0** | 245–256 | `AIC MTE2`, `AIV MTE2`, `AIC MTE1` | Load `Q -> q_l1`, `dO -> do_l1`; load `_sid`-split `LSE -> lse_ub`, `Delta -> delta_ub`; preload `q_l1 -> qk_a` for Stage 1's $QK^T$. |
| **Stage 1a** | 259–262 | `AIC MTE1`, `AIC M`, `AIC FIXPIPE` | Load `k_l1 -> qk_b`; compute `qk_c = qk_a @ qk_b^T` ($QK^T$); `dual_copy(qk_c, qk_ub)` (M-split to AIV0/AIV1). |
| **Stage 1b** | 264–268 | `AIC MTE1`, `AIC M`, `AIC FIXPIPE` | Load `do_l1 -> qk_a`, `v_l1 -> qk_b`; compute `dp_c = qk_a @ qk_b^T` ($dOV^T$); `dual_copy(dp_c, dp_ub)` (M-split). |
| **Stage 1c** | 270–314 | `AIV S/V`, `AIV MTE3` | Check `block_keep`; run `SimdVF` (masked or fast path) to compute FP32 $P$ (saved back to `qk_ub`) and BF16 $P$ (`p_ub`); `dual_copy(p_ub, p_l1)` (ND→NZ). |
| **Stage 1d** | 316–330 | `AIV V`, `AIV MTE3` | Run `SimdVF` reading `dp_ub`, `qk_ub` (FP32 $P$), and `delta_ub` to compute BF16 $dS$ (`ds_ub`); `dual_copy(ds_ub, ds_l1)` (ND→NZ). |
| **Stage 1e** | 332–337 | `AIC MTE1`, `AIC M` | Load `p_l1^T -> dk_a`, `do_l1^T -> dk_b`; accumulate `dv_c += P^T @ dO` (`clear_accum=(step==0)`); preload `ds_l1^T -> dk_a` and `ds_l1[:, :64] -> dq_a` for Stage 2. |
| **Stage 2** | 340–347 | `AIC MTE1`, `AIC M` | Load `q_l1^T -> dk_b`; accumulate `dk_c += dS^T @ Q` (`clear_accum=(step==0)`); compute `dq_c` in **two $64\times 64$ K-chunks** using `kt_l1[:, :64]` (`clear_accum=True`) and `kt_l1[:, 64:]` (`clear_accum=False`). |
| **Stage 3** | 350–353 | `AIC FIXPIPE` | Enable FP32 atomic add, drain `dq_c -> dQ[bz, by_head, q_start:q_start+64, :]`, restore non-atomic mode. |

### 7.3 All Six `T.gemm` Calls Verified

In TileLang Ascend, `T.gemm(A, B, C, transpose_B=True)` computes $C \leftarrow A \cdot B^T$ (or $C \mathrel{+}= A \cdot B^T$ when `clear_accum=False`).

| # | Line | `A` (L0A) | `B` (L0B) | `C` (L0C) | Logical Math ($A \cdot B^T$) | `clear_accum` |
|---:|---:|---|---|---|---|---|
| 1 | 261 | `qk_a` `(64, 128)` $= Q$ | `qk_b` `(128, 128)` $= K$ | `qk_c` `(64, 128)` | $Q K^T$ | `True` |
| 2 | 267 | `qk_a` `(64, 128)` $= dO$ | `qk_b` `(128, 128)` $= V$ | `dp_c` `(64, 128)` | $dO V^T$ | `True` |
| 3 | 335 | `dk_a` `(128, 64)` $= P^T$ | `dk_b` `(128, 64)` $= dO^T$ | `dv_c` `(128, 128)` | $P^T (dO^T)^T = P^T dO$ | `step == 0` |
| 4 | 342 | `dk_a` `(128, 64)` $= dS^T$ | `dk_b` `(128, 64)` $= Q^T$ | `dk_c` `(128, 128)` | $dS^T (Q^T)^T = dS^T Q$ | `step == 0` |
| 5 | 344 | `dq_a` `(64, 64)` $= dS_{:,0:64}$ | `dk_b` `(128, 64)` $= K^T_{:,0:64}$ | `dq_c` `(64, 128)` | $dS_{:,0:64} K_{0:64,:}$ | `True` |
| 6 | 347 | `dq_a` `(64, 64)` $= dS_{:,64:128}$ | `dk_b` `(128, 64)` $= K^T_{:,64:128}$ | `dq_c` `(64, 128)` | $+ dS_{:,64:128} K_{64:128,:}$ | `False` |

**Why the 2-chunk $dQ$ split + `kt_l1`?**
1. Because `T.gemm` requires `transpose_B=True`, computing $dS \cdot K$ requires the right-hand operand in L0B to be $K^T$ (`[128, 128]`). Preloading `kt_l1` once per KV block using GM→L1 `transpose=True` (`dn2nz`) avoids transposing $K$ on every inner `step`.
2. Splitting the reduction axis $B_k = 128$ into two halves of width $B_q = 64$ lets $dQ$ **reuse `dk_b` `(128, 64)`** and only needs a compact `dq_a` `(64, 64)` (8 KiB/slot) instead of an extra `(128, 128)` L0B buffer (32 KiB/slot).

### 7.4 Steady-State Cross-Iteration Pipeline Overlap

With `enable_offset=True`, four consecutive iterations overlap concurrently across hardware units in steady state:

| Pipeline Cycle | Stage 0 (`MTE2` GM→L1/UB) | Stage 1 (`Cube` $QK, dP, dV$ + `AIV` $P, dS$) | Stage 2 (`Cube` $dK, dQ$) | Stage 3 (`FixPipe` Atomic $dQ$) |
|---:|---|---|---|---|
| $t$ | `step = t` | `step = t - 1` | `step = t - 2` | `step = t - 3` |
| $t+1$ | `step = t + 1` | `step = t` | `step = t - 1` | `step = t - 2` |

---

## 8. Deep Dive: Fused 256-Byte `T.SimdVF` Vector Microkernels

Ascend's Vector unit (AIV) operates on **2048-bit (256-byte)** SIMD registers:
- **`float32` / `int32`:** `64` lanes per vector register (`float32x64`, predicate `full = S.pset(32, "PAT_ALL")`).
- **`bfloat16` / `uint16`:** `128` lanes per vector register (`bfloat16x128`, predicate `b16 = S.pset(16, "PAT_VL128")`).

Each row of `qk_ub` and `dp_ub` has `block_k = 128` FP32 elements (**512 bytes = 2 vector registers**), while each row of `p_ub` and `ds_ub` has `128` BF16 elements (**256 bytes = 1 vector register**).

### 8.1 Even/Odd Deinterleaving & Zero-Shuffle BF16 Packing

Instead of processing columns `[0..63]` and `[64..127]` as contiguous halves (which would require extra permutation/packing instructions when converting to BF16), the kernel uses **dual-destination deinterleaving loads (`vld2`)**:

1. **Load bounds once per tile (masked path only, lines 276–277):**
   ```python
   upper_e, upper_o = S.vld2(b0[0], "DINTLV_B32")   # 128 int32 -> even cols {0,2,...,126} & odd cols {1,3,...,127}
   lower_e, lower_o = S.vld2(b1[0], "DINTLV_B32")
   ```
2. **Per-row score scaling, masking, and softmax recomputation (`for r in range(32)`, lines 279–297):**
   - `se, so = S.vld2(qk_ub[r, 0], "DINTLV_B32")` loads all 128 FP32 scores into matching even/odd 64-lane registers in **one instruction**.
   - Multiply by `scale`: `S.vmuls(se, scale, full)` and `S.vmuls(so, scale, full)`.
   - *(Masked path only)* Compute global query index `row = q_start + _sid * vec_q + r`, evaluate predicates:
     ```python
     ke = S.pand(S.vcmps(upper_e, row, full, op="gt"),
                 S.vcmps(lower_e, row, full, op="le"), full)
     ```
     (and identically for `ko`), then select `S.vsel(se, masked, ke)` replacing masked lanes with `-1.0e30`.
   - Broadcast scalar `LSE[row]` to all 64 lanes via `lse_b = S.vld(lse_ub[r, 0], "BRC_B32")` and compute FP32 probabilities:
     ```python
     pe = S.vexp(S.vsub(se, lse_b, full), full)
     po = S.vexp(S.vsub(so, lse_b, full), full)
     ```
   - **Store FP32 $P$ back into `qk_ub`:** `S.vst2(qk_ub[r, 0], pe, po)` re-interleaves `pe` and `po` into the contiguous 128-element FP32 row (512B) in **one dual-source store**, reusing `qk_ub` so no extra UB buffer is needed to pass FP32 $P$ to the $dS$ `SimdVF`!
   - **Zero-shuffle FP32 $\to$ BF16 packing (lines 294–297):**
     ```python
     pe_b = S.vcvt(pe, "bfloat16", full, round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
     po_b = S.vcvt(po, "bfloat16", full, round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
     pm   = S.vor(T.reinterpret(pe_b, "uint16x128"), T.reinterpret(po_b, "uint16x128"), b16)
     S.vsts(p_ub[r, 0], T.reinterpret(pm, "bfloat16x128"), b16, "NORM_B16")
     ```
     - `vcvt(..., part=0, mode="MODE_ZEROING")` converts the 64 even FP32 values into the **even 16-bit lanes** `[0, 2, 4, ..., 126]` of a 128-lane BF16 register and zeroes all odd lanes.
     - `vcvt(..., part=1, mode="MODE_ZEROING")` converts the 64 odd FP32 values into the **odd 16-bit lanes** `[1, 3, 5, ..., 127]` and zeroes all even lanes.
     - Bitwise OR (`S.vor`) merges both into the exact contiguous 128-element BF16 row `[col0, col1, ..., col127]` in **1 cycle**, followed by a single 256-byte `S.vsts(..., "NORM_B16")` store into `p_ub[r, 0]`.

3. **Second `SimdVF` — $dS$ computation (lines 317–329):**
   - Loads `de, do = S.vld2(dp_ub[r, 0], "DINTLV_B32")` and `pe, po = S.vld2(qk_ub[r, 0], "DINTLV_B32")` (both aligned even/odd) plus broadcast `dl = S.vld(delta_ub[r], "BRC_B32")`.
   - Computes:
     ```python
     dse = S.vmuls(S.vmul(S.vsub(de, dl, full), pe, full), T.float32(scale), full)
     dso = S.vmuls(S.vmul(S.vsub(do, dl, full), po, full), T.float32(scale), full)
     ```
   - Uses the exact same `vcvt(part=0)` + `vcvt(part=1)` + `vor` + `vsts` pattern to write the 128-element BF16 row into `ds_ub[r, 0]`.

---

## 9. Compiler Reproducer & Pass Profiling Driver (`PassTimer` & `main`)

Lines 363–398 provide a standalone CLI harness to lower the kernel for Ascend and profile compilation passes:

```bash
# Default: version_mode="auto", enable_sections=True
python examples/ascend/repro_c036_declarative_autoschedule.py

# Counter-based buffer versioning, with L2 sections
python examples/ascend/repro_c036_declarative_autoschedule.py counter

# Auto buffer versioning, without L2 sections (single global section)
python examples/ascend/repro_c036_declarative_autoschedule.py auto nosec

# Counter buffer versioning, without L2 sections
python examples/ascend/repro_c036_declarative_autoschedule.py counter nosec
```

**What `main()` does:**
1. Parses `sys.argv[1]` (`"auto"` or `"counter"`) and `sys.argv[2]` (`"nosec"` disables `enable_sections`).
2. Builds the TIR `PrimFunc` via `make_declarative_c036_bwd_prim_func(...)`.
3. Installs `PassTimer` (a `@pass_instrument` hook) into `tilelang.tvm.transform.PassContext` and invokes `tilelang.lower(pf, target="ascend")`.
4. Logs every pass entry (`[PASS ENTER]`), prints exit durations for any pass taking $\ge 50\text{ ms}$, and reports total lowering time, generated Ascend kernel source length, and the **top 12 slowest compiler passes**.

---

## 10. Design Assumptions & Subtle Caveats

When modifying or reusing this operator, keep the following implicit invariants in mind:

1. **BF16 specialization in `SimdVF`:** Although `_tile_dtype` validates `"float16"`, `"bfloat16"`, and `"float32"`, the `SimdVF` blocks hardcode `vcvt(..., "bfloat16", ...)` and `reinterpret(..., "bfloat16x128")`, and `element_bytes = 2` is hardcoded (line 62). Changing `dtype_name` to `"float16"` or `"float32"` requires updating those SIMD casts and footprint bytes.
2. **`block_k == 2 * block_q` coupling:** The $dQ$ GEMM splits `ds_l1` and `kt_l1` into `[:, :block_q]` and `[:, block_q:]` (lines 337, 343–346), and the SIMD microkernels process exactly 128 columns per row via one `vld2` pair (`2 × 64` FP32 lanes). Changing `block_q` or `block_k` from `(64, 128)` requires updating both the chunking logic and SIMD vector loop.
3. **Caller must zero-initialize `dQ`, `dK`, `dV`:** All three output gradients use `T.set_atomic("add", "float32")` into GM. Uninitialized output buffers will produce incorrect results.
4. **Non-causal $R=2$ single-interval mask:** `Bounds` assumes `mask_dim == 2` (`upper` at index 0, `lower` at index 1) and `Extrema` assumes `ext[1, 0] = min(upper)` and `ext[0, 1] = max(lower)`. Extending to causal or multi-interval ($R=4$) FlashMask requires updating `Bounds`, `Extrema`, `_make_block_keep`, and the masked `SimdVF` predicate logic.
5. **Linear KV-task scan (`Ablation A`):** Because the binary-search `while` loop was removed in this reproducer, every core loops over all `section_tasks` KV blocks checking `if local_end > local_begin:`. For very large `num_kv_blocks`, restoring the binary search avoids scalar loop overhead on skipped tasks.
6. **Non-empty `step` loop guarantee:** `clear_accum=(step == 0)` for `dv_c` and `dk_c` is safe before the trailing atomic `dV`/`dK` stores because the entire block (lines 215–358) is guarded by `if local_end > local_begin:`, guaranteeing `total_local >= 1`.
