# FlashMask Prefill Backward（C036）算子逐行解析

> 源文件：[repro_c036_declarative_autoschedule.py](file:///home/xutz/tilelang-sync/tilelang/examples/ascend/repro_c036_declarative_autoschedule.py)

本文逐段/逐行解释该 TileLang 算子的功能。这是一个面向华为昇腾（Ascend）NPU 的 **FlashMask Prefill 阶段反向传播（Backward）** 算子，采用 **C036 BF16 / D128** 算法，并用 TileLang 的 **声明式语法**（`T.MixedKernel` + `T.Pipelined` + `T.Stage` + `T.annotate_buffer_versions`）来表达，约 230 行即可描述原本需要约 1163 行手工同步的算法。

---

## 一、文件头：模块文档字符串（L1–L13）

```python
"""Declarative TileLang (T.MixedKernel + T.Pipelined + T.Stage + T.annotate_buffer_versions)
version of FlashMask Prefill Backward (C036 BF16/D128 algorithm).
```

这是一个 FlashMask 注意力机制的 **Prefill（预填充）反向传播** 内核，输入维度为 BF16、头维度 D=128。

文档字符串说明了本文件的定位：

- **目的**：作为一个独立的“上游编译器 bug 复现样例”，展示 C036 算法可以用声明式方式干净地表达（约 230 行 vs 手工同步约 1163 行）。
- **技术要点**（C036 算法特性）：
  - 自适应 `G_sec` L2 分块（adaptive G_sec L2 sections）
  - `WorkPrefix` 负载均衡
  - 扁平头（flat-head）单一 1D 流水线
  - 4-slot 的 L1 Q/dO 缓冲
  - 双 L0C 的 dQ 累加
  - 独立的 QK/dP L0C 累加器
  - 融合的 256B SimdVF 计算 P/dS
- **注意**：本文件不会替换或修改 `cases/flashmask_prefill_bwd/` 中的实现。

---

## 二、导入依赖（L14–L21）

```python
import sys
import time
from typing import Any

import tilelang
import tilelang.ascend.language as T          # TileLang 昇腾方言 DSL
from tilelang.ascend.language import simd as S  # SIMD/SimdVF 向量指令集
from tvm.ir.instrument import pass_instrument  # 编译器 Pass 计时插桩
```

- `T`：TileLang 的昇腾领域专用语言，提供 `prim_func`、`Tensor`、`copy`、`gemm`、`Pipelined`、`Stage`、`MixedKernel` 等高层抽象。
- `S`：`simd` 子模块，提供面向 AIV（Ascend 向量核）的 SIMD/SimdVF 指令（`vld`、`vexp`、`vsel` 等）。
- `pass_instrument`：用于给 TVM/TileLang 的编译 Pass 计时，定位降级（lowering）瓶颈。

---

## 三、全局常量与辅助函数

### 3.1 负无穷掩码常量（L23）

```python
_NEG = -1.0e30
```

用于把被 mask 掉的注意力位置置为一个极小的数值（近似负无穷），使 softmax 后的概率接近 0。

### 3.2 dtype 校验（L26–L29）

```python
def _tile_dtype(dtype: str) -> str:
    if dtype in ("float16", "bfloat16", "float32"):
        return dtype
    raise ValueError(f"Unsupported kernel dtype: {dtype}")
```

只允许 `float16 / bfloat16 / float32` 三种输入 dtype，否则报错。

### 3.3 整块“keep”判定（L32–L42）

```python
def _make_block_keep(seq_q, seq_k, block_m: int, block_n: int):
    """In-kernel whole-block-keep test for non-causal R=2 intervals."""
    def block_keep(ext, m0, j1):
        ...
        return umin_ok * lmax_ok * tail_ok
    return block_keep
```

返回一个闭包 `block_keep(ext, m0, j1)`，用于判断“整个 Q 块是否都不需要 mask”（即全块都被保留、走快速路径）。逐行含义：

```python
q_min = T.cast(m0, "float32")                                  # 当前 Q 块起始行
q_max = T.cast(T.min(m0 + block_m, seq_q) - 1, "float32")      # 当前 Q 块结束行（截断到 seq_q-1）
tail_ok = T.if_then_else((j1 + 1) * block_n <= seq_k, 1.0, 0.0) # KV 块是否为完整块（非尾部截断块）
umin_ok = T.if_then_else(ext[1, 0] - 1.0 >= q_max, 1.0, 0.0)   # 上区间下界是否高于整个块 → 块内无上区间 mask
lmax_ok = T.if_then_else(ext[0, 1] <= q_min, 1.0, 0.0)         # 下区间上界是否低于整个块 → 块内无下区间 mask
return umin_ok * lmax_ok * tail_ok                              # 三者同时成立 → 返回 1.0（keep），否则 0.0
```

FlashMask 用至多 R=2 个区间（`mask_dim=2`）来表示注意力掩码，`ext` 是每个 KV 块的区间极值。当块内没有任何一行落在 mask 区间内时，返回 1.0，内核后续可以跳过 mask 分支（`if fast == 0` 才做 mask）。

---

## 四、主函数：`make_declarative_c036_bwd_prim_func`（L45–L360）

这是内核的构建函数，返回一个 `T.prim_func`。

### 4.1 函数签名与超参数（L46–L59）

```python
def make_declarative_c036_bwd_prim_func(
    batch=1, heads_q=32, heads_kv=4, head_dim=128,
    mask_heads=4, mask_dim=2, dtype_name="bfloat16",
    softmax_scale=0.08838834764831845,  # 1/sqrt(128) ≈ 0.08839
    block_q=64, block_k=128, core_count=32,
    l2_budget_bytes=128 << 20,          # 128 MB L2 预算
    version_mode="auto",                 # "auto"(类C008) 或 "counter"(类C009)
    enable_sections=True,
) -> Any:
```

关键超参数：

- `heads_q=32, heads_kv=4`：GQA（Grouped Query Attention），32 个查询头、4 个 KV 头。
- `head_dim=128`：头维度 D=128。
- `softmax_scale=0.08838834764831845`：即 `1/sqrt(128)`。
- `block_q=64, block_k=128`：Q 分块 64 行，KV 分块 128 列。
- `core_count=32`：AIC 核数量。
- `l2_budget_bytes=128MB`：L2 缓存预算，用于自适应分块。

### 4.2 派生常量（L61–L76）

```python
dtype = _tile_dtype(dtype_name)   # 实际 dtype
element_bytes = 2                 # bf16/fp16 均为 2 字节
groups = heads_q // heads_kv      # GQA 分组数 = 32/4 = 8
scale = float(softmax_scale)      # 缩放因子
seq_q = T.dynamic("seq_q")        # 动态序列长度（运行时确定）
seq_k = T.dynamic("seq_k")
num_kv_blocks = seq_k // block_k  # KV 块数量
num_tasks = batch * heads_kv * num_kv_blocks  # 总任务数（每个 KV 块一个任务）
```

张量形状定义（L69–L74）：

```python
q_shape   = [batch, heads_q, seq_q, head_dim]            # Q / dO / dQ
kv_shape  = [batch, heads_kv, seq_k, head_dim]           # K / V / dK / dV
bounds_shape = [batch, mask_heads, mask_dim, seq_k]      # mask 上下界
ext_shape = [batch, mask_heads, num_kv_blocks, 2, mask_dim]  # 每 KV 块 mask 极值
lse_shape   = [batch, heads_q, seq_q, 1]                 # 行级 log-sum-exp
delta_shape = [batch, heads_q, seq_q]                    # 行级 delta（用于 dS 修正）
```

```python
vec_q = block_q // 2   # = 32。因为 64 行被 2 个 AIV 各处理 32 行（even/odd 拆分）
block_keep = _make_block_keep(seq_q, seq_k, block_q, block_k)  # 整块 keep 判定闭包
```

### 4.3 版本注解辅助函数 `_ver`（L78–L81）

```python
def _ver(n: int):
    if version_mode == "counter" and n > 1:
        return (n, "counter")   # 类 C009：显式 counter 版本控制
    return n                    # 类 C008：简单多缓冲
```

控制多缓冲（multi-buffering / ping-pong）的版本标注方式。

### 4.4 `@T.prim_func` 与内核签名（L83–L98）

```python
@T.prim_func
def flashmask_prefill_bwd_declarative(
    Q, K, V, dO, LSE, Delta, Bounds, QRange, Extrema,
    dQ, dK, dV, Prefix,
):
```

各张量含义：

| 张量 | 形状 | dtype | 含义 |
|------|------|-------|------|
| `Q / dO` | `[batch, heads_q, seq_q, head_dim]` | bf16 | 查询 / 输出梯度 |
| `K / V` | `[batch, heads_kv, seq_k, head_dim]` | bf16 | 键 / 值 |
| `LSE` | `[batch, heads_q, seq_q, 1]` | fp32 | 前向 log-sum-exp |
| `Delta` | `[batch, heads_q, seq_q]` | fp32 | 前向 `rowsum(dO ⊙ O)` 修正项 |
| `Bounds` | `[batch, mask_heads, mask_dim, seq_k]` | int32 | 每个 key 位置对应的 mask 上下界 |
| `QRange` | `[batch, mask_heads, num_kv_blocks, 2]` | int32 | 每个 KV 块的查询范围 |
| `Extrema` | `[batch, mask_heads, num_kv_blocks, 2, mask_dim]` | fp32 | 每 KV 块 mask 区间极值 |
| `dQ / dK / dV` | 对应形状 | fp32 | 输出梯度 |
| `Prefix` | `[num_tasks+1+batch*heads_kv*(num_kv_blocks+1)]` | int64 | 负载均衡的前缀和数组 |

### 4.5 `T.MixedKernel`：混合核声明（L99）

```python
with T.MixedKernel(core_count, sids=2) as (cid, _sid):
```

声明一个 **AIC + AIV 混合内核**：`core_count` 个 AIC 核，每个核配 2 个 AIV 子单元（`sids=2`）。

- `cid`：当前 AIC 核编号（core id）。
- `_sid`：AIV 子单元编号（0 或 1），用于把 64 行 Q 拆成两半（各 32 行，`vec_q`）并行处理。

### 4.6 L1 缓冲区（L101–L107）

```python
k_l1  = T.alloc_l1((block_k, head_dim), dtype)  # [128,128] K 块
v_l1  = T.alloc_l1((block_k, head_dim), dtype)  # [128,128] V 块
kt_l1 = T.alloc_l1((head_dim, block_k), dtype)  # [128,128] K 转置
q_l1  = T.alloc_l1((block_q, head_dim), dtype)  # [64,128] Q 块
do_l1 = T.alloc_l1((block_q, head_dim), dtype)  # [64,128] dO 块
p_l1  = T.alloc_l1((block_q, block_k), dtype)   # [64,128] P（softmax 概率）
ds_l1 = T.alloc_l1((block_q, block_k), dtype)   # [64,128] dS（分数梯度）
```

这些是片内 L1 存储，用于缓存 KV、Q、dO 以及中间结果 P、dS。

### 4.7 L0A / L0B 操作数暂存（L110–L114）

```python
qk_a = T.alloc_l0a((block_q, head_dim), dtype)  # QK gemm 的左操作数（Q 或 dO）
qk_b = T.alloc_l0b((block_k, head_dim), dtype)  # QK gemm 的右操作数（K 或 V）
dk_a = T.alloc_l0a((block_k, block_q), dtype)   # dK gemm 左操作数（dS^T 或 P^T）
dk_b = T.alloc_l0b((head_dim, block_q), dtype)  # dK/dV gemm 右操作数（Q^T 或 dO^T）
dq_a = T.alloc_l0a((block_q, block_q), dtype)   # dQ gemm 左操作数（dS 分块）
```

`L0A / L0B` 是昇腾矩阵乘法单元（Cube）的两个输入缓冲区。

### 4.8 L0C 累加器（L117–L121）

```python
qk_c = T.alloc_l0c((block_q, block_k), "float32")  # QK^T 结果
dp_c = T.alloc_l0c((block_q, block_k), "float32")  # dP = dO @ V^T 结果
dk_c = T.alloc_l0c((block_k, head_dim), "float32") # dK 累加器
dv_c = T.alloc_l0c((block_k, head_dim), "float32") # dV 累加器
dq_c = T.alloc_l0c((block_q, head_dim), "float32") # dQ 累加器
```

`L0C` 是 Cube 单元的输出累加器，保持 fp32 精度。C036 的要点之一是 `qk_c` 和 `dp_c` 相互独立，`dq_c` 使用双槽（2-slot）。

### 4.9 UB 缓冲区（每个 AIV，L124–L132）

```python
qk_ub    = T.alloc_shared((vec_q, block_k), "float32")  # [32,128] QK 从 L0C 搬到 UB
dp_ub    = T.alloc_shared((vec_q, block_k), "float32")  # [32,128] dP 从 L0C 搬到 UB
p_ub     = T.alloc_shared((vec_q, block_k), dtype)      # P 结果（bf16）
ds_ub    = T.alloc_shared((vec_q, block_k), dtype)      # dS 结果（bf16）
lse_ub   = T.alloc_shared((vec_q, 1), "float32")        # LSE
delta_ub = T.alloc_shared((vec_q,), "float32")          # Delta
ext_ub   = T.alloc_shared((2, mask_dim), "float32")     # mask 极值
b0       = T.alloc_shared((block_k,), "int32")          # 每 key 位置下/上界
b1       = T.alloc_shared((block_k,), "int32")
```

`alloc_shared` 分配到 AIV 的 UB（Unified Buffer）。注意 UB 尺寸是 `vec_q`（32）而不是 `block_q`（64），因为每个 AIV 只处理一半行。

### 4.10 多缓冲版本注解（L136–L163）

```python
T.annotate_buffer_versions({
    k_l1: 1, v_l1: 1, kt_l1: 1,
    q_l1: _ver(4), do_l1: _ver(4),   # L1 ring-4（4 槽）
    p_l1: _ver(2), ds_l1: _ver(2),   # 2 槽
    qk_a: _ver(2), qk_b: _ver(2), dk_a: _ver(2), dk_b: _ver(2), dq_a: _ver(2),
    qk_c: 1, dp_c: 1, dk_c: 1, dv_c: 1,
    dq_c: _ver(2),                    # 256 KiB L0C 双槽
    qk_ub: _ver(2), dp_ub: _ver(2), p_ub: _ver(2), ds_ub: _ver(2),
    lse_ub: _ver(2), delta_ub: _ver(2),
    b0: 1, b1: 1, ext_ub: 1,
})
```

声明式地指定每个缓冲区的 **版本数（多缓冲深度）**，让编译器据此生成流水线（ping-pong/ring）并匹配 C036 的硬件容量：`q_l1/do_l1` 为 4 槽，`p_l1/ds_l1` 与 `dq_c` 为 2 槽等。

### 4.11 自适应 L2 分块（L166–L187）

```python
if enable_sections:
    footprint = (
        T.cast(seq_q, "int64") * batch * heads_q * (head_dim * (2*element_bytes + 4) + 8)
        + T.cast(seq_k, "int64") * batch * heads_kv * head_dim * (2*element_bytes + 8)
    )
    use_sections = footprint > l2_budget_bytes   # 工作集是否超过 L2 预算
    q_head_bytes = T.cast(seq_q, "int64") * (head_dim * (2*element_bytes + 4) + 8)
    q_target = T.cast(l2_budget_bytes, "int64") * 5 // 8   # L2 预算的 5/8
    g_sec = T.alloc_var("int32", init=1)
    for cand in T.unroll(1, groups + 1):         # 遍历候选 g_sec ∈ [1, groups]
        if groups % cand == 0:
            if T.cast(cand, "int64") * q_head_bytes <= q_target:
                g_sec = cand                      # 选择能放进 L2 的最大分组数
    sec_per_b = heads_q // g_sec
    num_sections = T.if_then_else(use_sections, batch * sec_per_b, 1)
    scale_p = T.if_then_else(use_sections, T.cast(g_sec, "int64"), T.int64(1))
else:
    use_sections = False; sec_per_b = 1; g_sec = 1; num_sections = 1; scale_p = T.int64(1)
```

自适应决定是否把 Q 头按 `g_sec` 分组以复用 L2：当总工作集超过 L2 预算时，计算能放进 L2（预算的 5/8）的最大 Q 头分组数 `g_sec`，从而生成多个 section 逐个处理，提高 L2 命中率。

### 4.12 Section 外层循环与负载均衡（L189–L207）

```python
for section in range(num_sections):
    bz_sec = section // sec_per_b          # 所属 batch 切片
    sec_in_b = section % sec_per_b         # batch 内的第几个 section
    kvh_sec = (sec_in_b * g_sec) // groups # 对应 KV 头
    head_base_sec = sec_in_b * g_sec       # Q 头起始编号
    prefix_offset = T.if_then_else(use_sections,
        num_tasks + 1 + (bz_sec * heads_kv + kvh_sec) * (num_kv_blocks + 1), 0)
    section_tasks = T.if_then_else(use_sections, num_kv_blocks, num_tasks)
    total = Prefix[prefix_offset + section_tasks] * scale_p   # 本 section 总工作量
    rank = T.if_then_else(use_sections,
        (cid + core_count - section % core_count) % core_count, cid)  # 轮转 rank 均衡负载
    work_begin = total * rank // core_count     # 本核负责的工作区间起点
    work_end   = total * (rank + 1) // core_count  # 终点
```

利用 `Prefix`（前缀和）数组做 **WorkPrefix 负载均衡**：把每个 section 的总工作量按核均分，并通过 `rank` 轮转避免同一核总是处理相同区段。

### 4.13 任务（KV 块）内层循环（L210–L223）

```python
for base in range(section_tasks):
    task_begin = Prefix[prefix_offset + base] * scale_p
    task_end   = Prefix[prefix_offset + base + 1] * scale_p
    local_begin = T.max(work_begin, task_begin) - task_begin   # 本核在本任务内的起始（相对）
    local_end   = T.min(work_end, task_end) - task_begin       # 本核在本任务内的结束（相对）
    if local_end > local_begin:   # 本核在该 KV 块确有工作
        kv_head = T.if_then_else(use_sections, kvh_sec, (base // num_kv_blocks) % heads_kv)
        by_kv   = T.if_then_else(use_sections, base, base % num_kv_blocks)
        bz      = T.if_then_else(use_sections, bz_sec, base // (heads_kv * num_kv_blocks))
        mh      = 0 if mask_heads == 1 else kv_head
        k_start = by_kv * block_k          # 本 KV 块的起始列
        q_lo    = QRange[bz, mh, by_kv, 0] # 该 KV 块对应的 Q 范围起点
        q_count = QRange[bz, mh, by_kv, 1] + 1 - q_lo  # Q 范围长度
        total_local = T.cast(local_end - local_begin, "int32")  # 本核要处理的 Q 块数
```

这一层确定本核在当前 KV 块内需要处理多少个 Q 块（`total_local`），并解析出对应的 `kv_head`、`bz`、`mh`、`k_start`、`q_lo`、`q_count` 等索引。

### 4.14 加载 KV、mask 数据到片内（L225–L230）

```python
T.copy(K[bz, kv_head, k_start:k_start+block_k, :], k_l1)   # 加载 K 块
T.copy(V[bz, kv_head, k_start:k_start+block_k, :], v_l1)   # 加载 V 块
T.copy(K[bz, kv_head, k_start:k_start+block_k, :], kt_l1, transpose=True)  # K 转置（用于 dQ）
T.copy(Bounds[bz, mh, 0, k_start:k_start+block_k], b0)     # mask 下/上界
T.copy(Bounds[bz, mh, 1, k_start:k_start+block_k], b1)
T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)               # mask 极值
```

把当前 KV 块及对应 mask 信息一次性搬到 L1/UB。

### 4.15 扁平头 1D 流水线（L233–L255）

```python
for step in T.Pipelined(0, total_local, num_stages=2, annotations={"enable_offset": True}):
    pos = T.cast(local_begin, "int32") + step
    h_idx = pos // q_count                    # 第几个 Q 头
    qi = q_lo + pos - h_idx * q_count         # 该头内的第几个 Q 块
    by_head = T.if_then_else(use_sections,
        head_base_sec + h_idx, kv_head * groups + h_idx)   # 实际 Q 头编号
    q_start = qi * block_q                    # Q 行起始
```

C036 采用“扁平头”（flat-head）：把该 KV 块覆盖的所有（头 × Q 块）拍平成一维 `[0, total_local)` 的流水线，`num_stages=2` 表示 2 级软件流水。每步解析出 `by_head` 与 `q_start`。

**Stage 0（L245–L256）——GM→L1/UB 加载 + Q 进 L0A：**

```python
with T.Stage(0):
    T.copy(Q[bz, by_head, q_start:q_start+block_q, :], q_l1)   # 加载 Q
    T.copy(dO[bz, by_head, q_start:q_start+block_q, :], do_l1) # 加载 dO
    T.copy(LSE[bz, by_head, q_start+_sid*vec_q:q_start+(_sid+1)*vec_q, :], lse_ub)  # LSE 分半
    T.copy(Delta[bz, by_head, q_start+_sid*vec_q:q_start+(_sid+1)*vec_q], delta_ub) # Delta 分半
    T.copy(q_l1, qk_a)   # Q → L0A（供 QK gemm）
```

Stage 0 负责从全局内存（GM）加载 Q/dO/LSE/Delta，并把 Q 送入 L0A。`_sid` 把 64 行拆成两半分别给两个 AIV。

### 4.16 Stage 1：QK 与 dP 计算（L259–L268）

```python
with T.Stage(1):
    T.copy(k_l1, qk_b)                                        # K → L0B
    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)  # QK^T
    T.dual_copy(qk_c, qk_ub)                                  # L0C → UB

with T.Stage(1):
    T.copy(do_l1, qk_a)                                       # dO → L0A
    T.copy(v_l1, qk_b)                                        # V → L0B
    T.gemm(qk_a, qk_b, dp_c, transpose_B=True, clear_accum=True)  # dP = dO @ V^T
    T.dual_copy(dp_c, dp_ub)                                  # L0C → UB
```

两个并行的 Stage 1：

1. 计算 $\tilde{S} = QK^\top$（`qk_c`），即注意力分数（尚未乘 `scale`、尚未 softmax）：

$$
qk\_c = Q K^\top,\qquad \tilde{S} = \mathrm{scale}\cdot qk\_c
$$

2. 计算 $dP = dO\,V^\top$（`dp_c`）：

$$
dp\_c = dO\,V^\top
$$

`dual_copy` 把 L0C 累加结果搬到 AIV 的 UB 缓冲区，供后续 SimdVF 逐元素计算。

### 4.17 Stage 1：融合 SimdVF 计算 P 与 dS（L270–L330）

这是核心的逐元素部分，分 **mask 分支**（`fast == 0`）与 **快速分支**（`else`）。

#### 4.17.1 mask 分支（L272–L297）

```python
if fast == 0:
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")        # 32 通道全掩码
        b16  = S.pset(16, "PAT_VL128")      # 16 通道掩码（128 位）
        upper_e, upper_o = S.vld2(b0[0], "DINTLV_B32")   # 加载 b0，按 32 位奇偶拆分
        lower_e, lower_o = S.vld2(b1[0], "DINTLV_B32")   # 加载 b1
        masked = S.vdup(T.float32(_NEG), "float32", full) # 广播 -inf
        for r in range(vec_q):                            # 逐行（本 AIV 的 32 行）
            se, so = S.vld2(qk_ub[r, 0], "DINTLV_B32")    # 读 QK 行，拆 even/odd
            se = S.vmuls(se, T.float32(scale), full)      # S * scale
            so = S.vmuls(so, T.float32(scale), full)
            row = q_start + _sid * vec_q + r              # 当前实际行号
            ke = S.pand(S.vcmps(upper_e, row, full, op="gt"),
                        S.vcmps(lower_e, row, full, op="le"), full)  # 行是否在 mask 区间内（keep）
            ko = ...                                        # odd 部分同理
            se = S.vsel(se, masked, ke)                    # 被 mask 位置置 -inf
            so = S.vsel(so, masked, ko)
            lse_b = S.vld(lse_ub[r, 0], "BRC_B32")         # 广播读取 LSE
            pe = S.vexp(S.vsub(se, lse_b, full), full)     # exp(S*scale - LSE) = P
            po = S.vexp(S.vsub(so, lse_b, full), full)
            S.vst2(qk_ub[r, 0], pe, po)                    # 回写 P（覆盖 qk_ub 复用）
            pe_b = S.vcvt(pe, "bfloat16", ...)             # P 转 bf16（even 部分）
            po_b = S.vcvt(po, "bfloat16", ...)             # P 转 bf16（odd 部分）
            pm = S.vor(...)                                 # 合并 even/odd 两个 bf16 半字
            S.vsts(p_ub[r, 0], ..., "NORM_B16")            # 写回 p_ub
```

要点：
- 用 `S.vld2(..., "DINTLV_B32")` 把 32 位元素按 even/odd 拆分，配合 2 个 AIV 并行处理 64 行。
- 先对分数乘以 `scale`，再与 `lse` 相减后 `exp`，得到 softmax 概率 $P_{ij} = \exp(\mathrm{scale}\cdot\tilde{S}_{ij} - L_i)$。
- mask 通过 `vsel` 把非法位置替换为 $-1.0\times10^{30}$（近似 $-\infty$），使 $\exp(-\infty)=0$。
- 结果 P 以 bf16 写入 `p_ub`（供后续 dV gemm）。

#### 4.17.2 快速分支（L298–L313）

与 mask 分支几乎一致，只是省略了 `b0/b1` 的加载与 `vsel` 掩码，直接 `exp(S*scale - LSE)` 得到 P，省去了 mask 计算开销。

#### 4.17.3 P 写回 L1（L314）

```python
T.dual_copy(p_ub, p_l1)   # 把 P 从 UB 写回 L1
```

### 4.18 Stage 1：融合 SimdVF 计算 dS（L316–L330）

```python
with T.Stage(1):
    with T.SimdVF():
        ...
        for r in range(vec_q):
            de, do = S.vld2(dp_ub[r, 0], "DINTLV_B32")   # 读 dP
            pe, po = S.vld2(qk_ub[r, 0], "DINTLV_B32")   # 读 P（复用 qk_ub）
            dl = S.vld(delta_ub[r], "BRC_B32")           # 读 Delta
            dse = S.vmuls(S.vmul(S.vsub(de, dl, full), pe, full), T.float32(scale), full)  # (dP - Delta) * P * scale
            dso = ...
            # 转 bf16 合并后写回 ds_ub
    T.dual_copy(ds_ub, ds_l1)   # dS 写回 L1
```

计算 `dS = (dP - Delta) * P * scale`，即

$$
d\tilde{S}_{ij} = \mathrm{scale}\cdot P_{ij}\,(dP_{ij} - D_i)
$$

这是 FlashAttention 反向的核心公式（注意 `scale` 已乘入 `dS`），结果以 bf16 存入 `ds_l1`。

### 4.19 Stage 1：dV gemm 与 dS 转置准备（L332–L337）

```python
with T.Stage(1):
    T.copy(p_l1, dk_a, transpose=True)          # P^T → L0A [block_k, block_q]
    T.copy(do_l1, dk_b, transpose=True)         # dO^T → L0B [head_dim, block_q]
    T.gemm(dk_a, dk_b, dv_c, transpose_B=True, clear_accum=(step == 0))  # dV += P^T @ dO
    T.copy(ds_l1, dk_a, transpose=True)         # dS^T → L0A [block_k, block_q]
    T.copy(ds_l1[:, :block_q], dq_a)            # dS 左半块 → L0A（供 dQ）
```

- `dv_c += P^T @ dO`：累加 $dV = P^\top dO$（`clear_accum=(step==0)` 表示第一次清零，之后累加）。
- 把 `dS^T` 与 `dS` 左半块准备好，供 Stage 2 的 dK/dQ 使用。

### 4.20 Stage 2：dK 与 dQ gemm（L340–L347）

```python
with T.Stage(2):
    T.copy(q_l1, dk_b, transpose=True)          # Q^T → L0B [head_dim, block_q]
    T.gemm(dk_a, dk_b, dk_c, transpose_B=True, clear_accum=(step == 0))  # dK += dS^T @ Q
    T.copy(kt_l1[:, :block_q], dk_b)            # K 左半块转置
    T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=True)         # dQ = dS[:, :64] @ K[:64]
    T.copy(kt_l1[:, block_q:], dk_b)            # K 右半块转置
    T.copy(ds_l1[:, block_q:], dq_a)            # dS 右半块
    T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=False)        # dQ += dS[:, 64:] @ K[64:]
```

- `dK += dS^T @ Q`（`dk_c` 累加），即 $dK = d\tilde{S}^\top Q$。
- `dQ = dS @ K`，即 $dQ = d\tilde{S}\, K$；由于 `block_k=128` 而 `dq_a`（L0A）只能容纳 `[64,64]`，所以把 K 沿列方向切成两块 `[64,128]`，分两次 gemm 累加到 `dq_c`。

### 4.21 Stage 3：dQ 原子回写（L350–L353）

```python
with T.Stage(3):
    T.set_atomic("add", "float32")                  # 开启 float32 原子加
    T.copy(dq_c, dQ[bz, by_head, q_start:q_start+block_q, :])  # dQ += dq_c
    T.set_atomic_none()                              # 关闭原子
```

因为多个核可能处理同一 Q 块的梯度，用原子加写回 dQ。

### 4.22 KV 块结束后回写 dV/dK（L355–L358）

```python
T.set_atomic("add", "float32")
T.copy(dv_c, dV[bz, kv_head, k_start:k_start+block_k, :])  # dV += dv_c
T.copy(dk_c, dK[bz, kv_head, k_start:k_start+block_k, :])  # dK += dk_c
T.set_atomic_none()
```

一个 KV 块的全部 step 处理完后，把累加的 dV、dK 原子加写回全局内存。

### 4.23 返回（L360）

```python
return flashmask_prefill_bwd_declarative
```

返回构造好的 `T.prim_func`。

---

## 五、Pass 计时插桩（L363–L377）

```python
@pass_instrument
class PassTimer:
    def __init__(self):
        self.t0 = {}
        self.records = []

    def run_before_pass(self, mod, info):
        self.t0[info.name] = time.perf_counter()
        print(f"[PASS ENTER] {info.name}", flush=True)

    def run_after_pass(self, mod, info):
        dt = time.perf_counter() - self.t0.get(info.name, time.perf_counter())
        self.records.append((info.name, dt))
        if dt >= 0.05:
            print(f"[PASS EXIT ] {info.name}: {dt:.3f}s", flush=True)
```

这是一个 `pass_instrument` 装饰的类，用于给每个编译 Pass 计时：进入/退出时打点，耗时 ≥ 50ms 的 Pass 打印出来，并记录所有 Pass 耗时，用于定位降级（InsertSync / auto-schedule）瓶颈。

---

## 六、入口 `main`（L380–L394）

```python
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"       # version_mode
    enable_sections = (sys.argv[2] != "nosec") if len(sys.argv) > 2 else True
    print(f"=== Lowering ... ===")
    pf = make_declarative_c036_bwd_prim_func(version_mode=mode, enable_sections=enable_sections)
    timer = PassTimer()
    t_start = time.perf_counter()
    with tilelang.tvm.transform.PassContext(instruments=[timer]):
        artifact = tilelang.lower(pf, target="ascend")   # 关键：降级到 Ascend
    dt_all = time.perf_counter() - t_start
    print(f"\n=== LOWERING SUCCEEDED in {dt_all:.3f}s (code len={len(artifact.kernel_source)}) ===")
    top = sorted(timer.records, key=lambda x: -x[1])[:12]
    print("Top 12 slowest passes:")
    for name, dt in top:
        print(f"  {dt:8.3f}s  {name}")
```

主流程：

1. 解析命令行参数 `version_mode`（默认 `"auto"`）与 `enable_sections`（默认开启，`"nosec"` 关闭）。
2. 构造 `prim_func`。
3. 用 `PassTimer` 作为插桩，调用 `tilelang.lower(pf, target="ascend")` 把 TileLang 声明式内核 **降级** 成昇腾目标代码。
4. 打印总耗时、生成的 kernel 源码长度，以及最慢的 12 个编译 Pass。

---

## 七、算法整体总结

### 7.1 数学推导

本节给出 FlashAttention（带 FlashMask 掩码）前向与反向的完整数学表达，并与代码中的 `T.gemm` / SimdVF 逐元素计算一一对应。

#### 7.1.1 前向（Forward）

设查询 $Q \in \mathbb{R}^{N_q \times d}$、键 $K \in \mathbb{R}^{N_k \times d}$、值 $V \in \mathbb{R}^{N_k \times d}$，缩放因子 $\mathrm{scale} = 1/\sqrt{d}$。

**缩放注意力分数（logits）：**

$$
\tilde{S}_{ij} = \mathrm{scale}\cdot (Q_i \cdot K_j) = \mathrm{scale}\cdot (QK^\top)_{ij}
$$

对应代码 L261 的 `qk_c = Q @ K^T`，其中 `scale = softmax_scale = 0.088388... = 1/√128`。

**掩码（FlashMask，R=2 区间）：**

每个 key 位置 $j$ 有一个合法的 query 区间 $[\mathrm{lower}_j,\ \mathrm{upper}_j)$（由 `Bounds` 的 `b0/b1` 给出），区间外的位置置为 $-\infty$：

$$
M_{ij} =
\begin{cases}
0, & \mathrm{lower}_j \le i < \mathrm{upper}_j \\[4pt]
-\infty, & \text{otherwise}
\end{cases}
$$

代码中用 `_NEG = -1.0e30` 近似 $-\infty$，并通过 `S.vsel(se, masked, ke)` 实现。

**Softmax 概率：**

$$
P_{ij} = \mathrm{softmax}(\tilde{S}_{ij} + M_{ij})_j
       = \frac{\exp(\tilde{S}_{ij}+M_{ij})}{\sum_{k}\exp(\tilde{S}_{ik}+M_{ik})}
       = \exp\!\big(\tilde{S}_{ij} - L_i\big)
$$

其中行级 log-sum-exp（`LSE`）：

$$
L_i = \log\!\sum_{k}\exp\big(\tilde{S}_{ik}+M_{ik}\big)
$$

对应代码 L291/L307 的 `pe = S.vexp(S.vsub(se, lse_b))`。

**输出：**

$$
O = P\,V
$$

#### 7.1.2 反向（Backward）

已知上游梯度 $dO$ 与前向保存的 $P,\ LSE,\ \mathrm{Delta}$，逐项求导得到：

**1. $dP$（对概率矩阵的梯度）与 $\mathrm{Delta}$：**

$$
dP = dO\,V^\top,
\qquad
D_i = \sum_j dO_{ij}\, O_{ij} \quad (\text{即 } \mathrm{Delta}_i)
$$

对应代码 L267 的 `dp_c = dO @ V^T`；$\mathrm{Delta}$ 在前向已计算并作为输入传入。

**2. $d\tilde{S}$（对缩放分数 $\tilde{S}$ 的梯度，代码中的 `dS`）：**

$$
d\tilde{S}_{ij} = \mathrm{scale}\cdot P_{ij}\,(dP_{ij} - D_i)
$$

对应代码 L324 的 `dse = scale * (dP - Delta) * P`。注意代码里的 `dS` **已包含** `scale` 因子。

**3. $dV$、$dK$、$dQ$：**

$$
dV = P^\top\,dO
$$

$$
dK = d\tilde{S}^\top\, Q
$$

$$
dQ = d\tilde{S}\, K
$$

分别对应代码：

- `dv_c += P^T @ dO`（L335）
- `dk_c += dS^T @ Q`（L342）
- `dq_c = dS @ K`（L344/L347）

将上述七式汇总（其中 `dS` 已含 scale）：

$$
\boxed{\begin{aligned}
\tilde{S} &= \mathrm{scale}\cdot QK^\top, & P &= \exp(\tilde{S} - L) \\
dP &= dO\,V^\top, & d\tilde{S} &= \mathrm{scale}\cdot P\odot(dP - D) \\
dV &= P^\top dO, & dK &= d\tilde{S}^\top Q, & dQ &= d\tilde{S}\,K
\end{aligned}}
$$

### 7.2 数据流与执行结构

1. **外层 section 循环**：自适应 L2 分块，把 Q 头按 `g_sec` 分组以复用 L2。
2. **WorkPrefix 负载均衡**：用前缀和把每个 section 的工作均分到 32 个核，核间 `rank` 轮转。
3. **KV 块任务循环**：每个核定位自己在当前 KV 块内的 Q 块区间。
4. **扁平头 1D 流水线**（`T.Pipelined`，2 级）：对每个 Q 块执行 4 个 Stage：
   - Stage 0：加载 Q/dO/LSE/Delta
   - Stage 1：QK、dP、融合 P/dS（SimdVF）、dV
   - Stage 2：dK、dQ
   - Stage 3：dQ 原子写回
5. **原子写回**：dV/dK 在每个 KV 块结束后原子累加写回。

### 7.3 声明式 vs 手工同步

整个反向流程（含流水线、多缓冲、原子、负载均衡）全部通过 `T.MixedKernel`、`T.Pipelined`、`T.Stage`、`T.annotate_buffer_versions` 等声明式原语表达，无需手工插入同步点——这正是本样例要验证的：TileLang 的自动调度（auto-schedule）与同步插入（InsertSync）降级能力及潜在瓶颈。

---

## 八、数据依赖关系分析

本节以生产-消费（RAW）、写后读（WAR）、写后写（WAW）、跨迭代（loop-carried）四类视角，完整梳理算子内部的**片内缓冲区**数据依赖，并与 auto-schedule 的依赖分析模型（`dependency_analysis.h` 中的 `DependencyKind::kData` / `kOwnerExclusion`、`distance`）对齐。

### 8.1 缓冲区清单与存储角色

| 缓冲区 | 层级 | 形状 | 版本 | 读写角色 |
|---|---|---|---|---|
| `k_l1` | L1 | [128,128] | 1 | K 块（KV 循环不变量，一次加载多次读） |
| `v_l1` | L1 | [128,128] | 1 | V 块（循环不变量） |
| `kt_l1` | L1 | [128,128] | 1 | Kᵀ（循环不变量，供 dQ） |
| `q_l1` | L1 | [64,128] | 4 | Q 块（每 step 加载） |
| `do_l1` | L1 | [64,128] | 4 | dO 块（每 step 加载） |
| `p_l1` | L1 | [64,128] | 2 | P（softmax 概率） |
| `ds_l1` | L1 | [64,128] | 2 | dS（分数梯度，已含 scale） |
| `qk_a` | L0A | [64,128] | 2 | 左操作数：先 Q、后 dO |
| `qk_b` | L0B | [128,128] | 2 | 右操作数：先 K、后 V |
| `dk_a` | L0A | [128,64] | 2 | 先 Pᵀ（dV）、后 dSᵀ（dK） |
| `dk_b` | L0B | [128,64] | 2 | 先 dOᵀ、后 Qᵀ、再 Kᵀ 两段 |
| `dq_a` | L0A | [64,64] | 2 | dS 的 64 列分块 |
| `qk_c` | L0C | [64,128] | 1 | QKᵀ 结果（fp32） |
| `dp_c` | L0C | [64,128] | 1 | dP = dO·Vᵀ（fp32） |
| `dk_c` | L0C | [128,128] | 1 | dK 累加器（跨 step 归约） |
| `dv_c` | L0C | [128,128] | 1 | dV 累加器（跨 step 归约） |
| `dq_c` | L0C | [64,128] | 2 | dQ（每 step 清零） |
| `qk_ub` | UB | [32,128] | 2 | 先存 QK，SimdVF 内覆盖为 P |
| `dp_ub` | UB | [32,128] | 2 | dP |
| `p_ub` | UB | [32,128] | 2 | P（bf16） |
| `ds_ub` | UB | [32,128] | 2 | dS（bf16） |
| `lse_ub` | UB | [32,1] | 2 | LSE |
| `delta_ub` | UB | [32] | 2 | Delta |
| `ext_ub` | UB | [2,2] | 1 | mask 极值（循环不变量） |
| `b0` / `b1` | UB | [128] | 1 | mask 上下界（循环不变量） |

> 全局内存：输入 `Q/K/V/dO/LSE/Delta/Bounds/QRange/Extrema/Prefix`（只读）；输出 `dQ/dK/dV`（原子加）。

### 8.2 生产-消费（RAW）依赖

按“生产者 → 消费者”列出片内数据的读取顺序（同一 step 内）：

| # | 生产者（写） | 消费者（读） | 说明 |
|---|---|---|---|
| 1 | `T.copy(K→k_l1)` | `T.copy(k_l1→qk_b)` | K 进 L0B 算 QK |
| 2 | `T.copy(V→v_l1)` | `T.copy(v_l1→qk_b)` | V 进 L0B 算 dP |
| 3 | `T.copy(K→kt_l1)` | `T.copy(kt_l1→dk_b)` ×2 | Kᵀ 进 L0B 算 dQ |
| 4 | `T.copy(Q→q_l1)` | `T.copy(q_l1→qk_a)` | Q 进 L0A 算 QK |
| 5 | `T.copy(Q→q_l1)` | `T.copy(q_l1→dk_b)` | Qᵀ 进 L0B 算 dK |
| 6 | `T.copy(dO→do_l1)` | `T.copy(do_l1→qk_a)` | dO 进 L0A 算 dP |
| 7 | `T.copy(dO→do_l1)` | `T.copy(do_l1→dk_b)` | dOᵀ 进 L0B 算 dV |
| 8 | `T.copy(LSE→lse_ub)` | SimdVF `S.vld(lse_ub)` | softmax 归一化 |
| 9 | `T.copy(Delta→delta_ub)` | SimdVF `S.vld(delta_ub)` | dS 修正项 |
| 10 | `T.copy(Bounds→b0/b1)` | SimdVF `S.vld2(b0/b1)` | mask 上下界 |
| 11 | `T.copy(Extrema→ext_ub)` | `block_keep(ext_ub,…)` | 整块 keep 判定 |
| 12 | `T.copy(q_l1→qk_a)` | `T.gemm(qk_a,qk_b→qk_c)` | QKᵀ |
| 13 | `T.copy(k_l1→qk_b)` | `T.gemm(→qk_c)` | QKᵀ |
| 14 | `T.gemm(→qk_c)` | `T.dual_copy(qk_c→qk_ub)` | L0C→UB |
| 15 | `T.dual_copy(→qk_ub)` | SimdVF `S.vld2(qk_ub)` | 读 QK 算 P |
| 16 | `T.copy(do_l1→qk_a)` | `T.gemm(→dp_c)` | dP |
| 17 | `T.copy(v_l1→qk_b)` | `T.gemm(→dp_c)` | dP |
| 18 | `T.gemm(→dp_c)` | `T.dual_copy(dp_c→dp_ub)` | L0C→UB |
| 19 | `T.dual_copy(→dp_ub)` | SimdVF `S.vld2(dp_ub)` | 读 dP 算 dS |
| 20 | SimdVF 写回 P 到 `qk_ub` | SimdVF `S.vld2(qk_ub)`（dS） | 读 P 算 dS |
| 21 | SimdVF `S.vsts(→p_ub)` | `T.dual_copy(p_ub→p_l1)` | UB→L1 |
| 22 | SimdVF `S.vsts(→ds_ub)` | `T.dual_copy(ds_ub→ds_l1)` | UB→L1 |
| 23 | `T.dual_copy(→p_l1)` | `T.copy(p_l1→dk_a)` | Pᵀ 进 L0A 算 dV |
| 24 | `T.copy(do_l1→dk_b)` | `T.gemm(dk_a,dk_b→dv_c)` | dV |
| 25 | `T.copy(ds_l1→dk_a)` | `T.gemm(dk_a,dk_b→dk_c)` | dSᵀ 进 L0A 算 dK |
| 26 | `T.copy(q_l1→dk_b)` | `T.gemm(→dk_c)` | Qᵀ 算 dK |
| 27 | `T.copy(ds_l1→dq_a)` ×2 | `T.gemm(dq_a,dk_b→dq_c)` | dS 分块算 dQ |
| 28 | `T.copy(kt_l1→dk_b)` ×2 | `T.gemm(→dq_c)` | Kᵀ 分块算 dQ |
| 29 | `T.gemm(→dq_c)` | `T.copy(dq_c→dQ)` | dQ 写回 |
| 30 | `T.gemm(→dv_c)` | `T.copy(dv_c→dV)` | dV 写回（循环外） |
| 31 | `T.gemm(→dk_c)` | `T.copy(dk_c→dK)` | dK 写回（循环外） |

### 8.3 写后读（WAR）复用冲突

这些缓冲区在同一 step 内被**先读后再次写入**（复用作不同张量），是触发多缓冲（版本 ≥ 2）的核心原因：

| 缓冲区 | 第一次写→读 | 第二次写 | 冲突 | 版本 |
|---|---|---|---|---|
| `qk_a` | 写 Q（Stage0）→ 读（QK gemm） | 写 dO（Stage1b） | WAR | 2 |
| `qk_b` | 写 K（Stage1a）→ 读（QK gemm） | 写 V（Stage1b） | WAR | 2 |
| `dk_a` | 写 Pᵀ（Stage1d）→ 读（dV gemm） | 写 dSᵀ（Stage1d） | WAR | 2 |
| `dk_b` | 写 dOᵀ → 读（dV）→ 写 Qᵀ → 读（dK）→ 写 Kᵀ×2 → 读（dQ） | 多段复用 | WAR | 2 |
| `dq_a` | 写 dS[:,:64] → 读（dQ₁） | 写 dS[:,64:]（Stage2） | WAR | 2 |
| `qk_ub` | 写 QK（dual_copy）→ 读（SimdVF 算 P）→ **原地覆盖写 P** | — | WAR+WAW | 2 |

### 8.4 写后写（WAW）冲突

- **`qk_ub`**：先由 `T.dual_copy(qk_c→qk_ub)` 写入 QK，再由 SimdVF 的 `S.vst2(qk_ub,…)` 原地覆盖为 P（同一存储复用，QK 被 P 顶替）。这是本算子最特殊的“就地变换”依赖。
- **全局内存 `dQ/dK/dV`**：多个 AIC 核、多个 KV 块对同一地址累加，形成跨核 WAW，由 `T.set_atomic("add")` 原子加消解。

### 8.5 跨迭代（loop-carried）依赖与多缓冲距离

在 `T.Pipelined(..., num_stages=2)` 下，Stage 0 的第 `s+1` 次迭代会与 Stage 1/2 的第 `s` 次迭代重叠执行，因此需要多缓冲避免“新写覆盖旧读”。按 `annotate_buffer_versions` 的距离分档：

| 版本 | 缓冲区 | 依赖性质 |
|---|---|---|
| **4（ring-4）** | `q_l1`、`do_l1` | 写于 Stage0、读于 Stage1/2，跨 4 级流水互不干扰 |
| **2** | `p_l1`、`ds_l1`、`qk_ub`、`dp_ub`、`p_ub`、`ds_ub`、`lse_ub`、`delta_ub`、`qk_a`、`qk_b`、`dk_a`、`dk_b`、`dq_a`、`dq_c` | 双缓冲消除相邻迭代 WAR/RAW |
| **1（真累加）** | `dv_c`、`dk_c` | **loop-carried RAW**：`dv_c += PₛᵀdOₛ`、`dk_c += dSₛᵀQₛ` 跨 step 归约，`clear_accum=(step==0)` 只在第一步清零，**强制串行**——这是 dV/dK 无法被多缓冲重叠的算法内禀串行点 |
| **1（循环不变量）** | `k_l1`、`v_l1`、`kt_l1`、`b0`、`b1`、`ext_ub` | 每个 KV 块加载一次、循环内只读，无跨迭代冲突 |

### 8.6 与依赖分析模型（`dependency_analysis.h`）的映射

- **`kData`（生产者→消费者）**：8.2 中所有 RAW 依赖，`storage` 为对应缓冲区的 `Var`，`task_pairs` 记录每对冲突访问（`T.copy`/`T.gemm` 的 `BufferRegion`），`distance` 为同一迭代 0 或由多缓冲解析出的物理距离。
- **`kOwnerExclusion`（多缓冲存储所有者互斥）**：8.3/8.5 中版本 ≥ 2 的缓冲区，其不同“拥有者”（如 `qk_a` 的 Q 阶段与 dO 阶段、`q_l1` 的相邻两次迭代）被建模为 `kOwnerExclusion`，调度时需保证两个所有者的存储生命周期互斥，`distance` 由 InsertSync 依据最终 stage 与物理顺序解析。
- **`distance`**：`q_l1/do_l1` 对应 ring 宽度 4；版本 2 的缓冲对应 2；`dv_c/dk_c` 对应 `-1`（未解析的跨迭代依赖，因版本为 1 而退化为每次迭代一次，构成真正的归约串行链）。
- **原子（`SpecialRegister::kAtomicMode`）**：`T.set_atomic`/`T.set_atomic_none` 作为控制寄存器，被 GM-store `T.copy(…→dQ/dK/dV)` 读取，用于建立跨核 WAW 的同步，而非数据缓冲版本化。

**结论**：算子的关键串行瓶颈来自两处——(1) `dv_c`/`dk_c` 的跨迭代归约（算法内禀，版本 1 不可多缓冲）；(2) `qk_ub` 的 QK→P 就地覆盖（WAR+WAW 复合，需 2 版本）。其余 L0A/L0B/L1/UB 复用冲突均通过版本 2/4 的多缓冲与 `kOwnerExclusion` 建模并行化解。
