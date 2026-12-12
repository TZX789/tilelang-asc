# Experiments — bf16-rowmax-128

计时均为 `python examples/ascend/example_bf16_gemm_4096x4096x128.py --msprof-op`（msprof op 单 launch）。
设备 141.61.15.162 NPU0（Ascend950PR，28 cube cores）。同日设备有约 ±3% 波动，A/B 以相邻测量为准。

## E0 基线归因（fp16opt a7808b2b）

- 配置：BLOCK=224x256x128，MAD=224x128x64，L1=4，L0=2，UB=2，l2cd=4，dual_copy L0C→UB，每 MAD_N 一次 atomic_max。
- 16:xx 测量 40.20 us；18:xx 复测 41.83 us。MFU 27.1–28.2%，BWU 3.16–3.29%。
- per-core：cube 11.95–12.41 us，FIXP 11.17–11.5 us，MTE2 9.96–10 us，**AIV MTE3 26.5 us（82%）**，AIV vec 4.13 us。
- 诊断：删除 `set_atomic` 后 36.35 us → atomic RMW 约 4 us，剩余主因是每行 4B 的小事务写（每 MAD tile 112 行/AIV）。

## E1 行条带 + N 方向累加（候选）

文件：`examples/ascend/_rowmax_strip.py`（新增），example 通过 `ROWMAX_STRIP=1` 分派。
思路：每个 core 独占一个 M 条带，内层遍历全部 N tile；行 max 在 UB 中跨 N 累加，最后每行只写一次 GM（行独占，无需 atomic）。

- 默认 `ROWMAX_BLOCK_M=148`（28 条带，全部 28 cores；最后一条带 100 行）、`ROWMAX_BLOCK_N=256`、MAD_N=128、MAD_K=64。
- 正确性：整数逐位 + 高斯 1e-2 均通过。
- **16.73–16.75 us，256.5 TFLOPS，MFU 67.8%，BW 126.2 GB/s，BWU 7.90%**。
- per-core：cube 12.41 us，MTE2 13.26 us，**FIXP 14.86 us（96.7%）**，AIV vec 5.04 us，AIV MTE3 0.16 us，AIV scalar 0.56 us。
- 相对基线（相邻复测 41.83 us）：**2.50x**，MFU +40.7 pt，BWU +4.7 pt。
- 结论：小事务写已消除；当前由 L0C→UB（FIXP）14.86 us 接近饱和，理论下界约 15.4 us。

## E2 配置扫描（E1 基础上）

| 变体 | Dur (us) | MFU% | FIXP% | 说明 |
| --- | --- | --- | --- | --- |
| BLOCK_M=160 | 17.06 | 66.5 | 85.7 | 26 条带，2 核空闲；B 复读更少但核利用低 |
| BLOCK_M=152 | 17.14 | 66.2 | 90.1 | 27 条带 |
| BLOCK_M=176 | 17.80 | 63.8 | 80.1 | 24 条带 |
| BLOCK_N=128 | 21.93 | 51.7 | 88.4 | N 迭代翻倍，更慢 |
| MAD_N=256 | 21.10 | 53.8 | 94.2 | MMAD 变宽后 cube/epilogue 更慢 |
| L1 stages=2 | 19.46 | 58.3 | 94.5 | 预取不足 |
| L1 stages=3 | 17.03 | 66.7 | 93.7 | 与 4 接近 |
| epilogue stages=3 | 16.79 | 67.6 | 92.5 | 无提升 |
| l2_ctrl_store_cd=0 | 17.00 | 66.8 | 92.9 | 无提升 |
| hoist A copy | 16.71 | 67.9 | 93.2 | 与默认接近（FIXP 受限） |
| unit_flag_ctrl != 3 | 失败 | — | — | 同步不成立，保持 3 |

## E3 f16 epilogue（已否决）

`ROWMAX_F16=1`：把条带 L0C 拆成两个 80 行子块，每个 AIV 用普通 `T.copy` 拷贝自己零起点的 L0C 子块并在 FIXP 中 fp32→fp16，目标是把 L0C→UB 流量减半。

- BLOCK_M=160 正确性通过，但 **20.55 us / MFU 55.2%**，明显慢于 fp32 版本；
- FIXP 86.9% 但总时长更长，推测两路独立 L0C→UB copy 的同步/指令开销抵消了带宽收益；
- 结论：保留 fp32 dual_copy 路径。

## E4 第二轮（2026-12-12）：逼近 FIXP 天花板

设备当日波动约 ±1 us，以下为 5 次交错 A/B 的中位数。

| 变体 | Dur 中位数 (us) | MFU | 说明 |
| --- | --- | --- | --- |
| `BLOCK_M=148` 默认 | 17.10 | ~66.4% | 5 次：17.37/17.51/16.85/17.10/16.50 |
| `BLOCK_M=148 L2B=1` | 16.92 | ~67.1% | 5 次：17.43/17.13/16.75/16.92/16.70；差异在噪声内 |
| `L2B=2` / `L2B=4` | 27.03 / 46.95 | 42% / 24% | B 的 L2 策略 2/4 严重变慢，禁用 |
| `L2A=4` | 17.26 | 65.7% | 无收益 |
| `BLOCK_M=160 + HOIST_A + L1=3 + L2B=1` | 16.54（单次） | 68.6% | 单次最优，但重复性未证实 |

尝试但失败的方向：
- **合并两个 MAD_N 的 dual_copy**（放大单次 L0C→UB 传输）：
  - rank-3 `dual_copy`（前导维 extent=2）不被支持（要求除 row/inner 外 extent=1）；
  - 把 L0C 改成 2D/3D、GEMM 写到 N 偏移：被 `Ascend compact L0 region` 拒绝（GEMM 的 C 区要求 trailing axis -1 零起点）；
  - 保持 MAD_N=256 的单 tile 是唯一合法合并方式，但实测 21.10 us（cube MMAD N=256 变慢）。
- f16 epilogue（E3）仍是最接近减半 FIXP 字节的方案，但两路独立 L0C→UB copy 的开销使其更慢。

结论：L0C→UB 的 FIXP（每核约 2.42 MB）是硬上限；`BLOCK_M=148` 已用满 28 核，单核行数无法再降。除非改变数据通路（如两阶段 kernel），否则 MFU 约 67–69% 是该结构的上限。

## E5 L0C 双缓冲 + 更小 tile（2026-12-12）

为让 drain 与下一 tile 的 GEMM 重叠，新增：
- `ROWMAX_L0C_STAGES`：把 `l0c` 加入 `annotate_buffer_versions`，并在 N 循环上声明
  `multi_buffer_eligible=[l0c]`；
- `ROWMAX_PIPE_N`：N 循环改为 `T.Pipelined(..., num_stages=PIPE, annotations={"enable_offset": True})`，
  epilogue 放在 `T.Stage(1)`（PIPE>1 时）；
- `max_ub` 固定为 1 个版本（跨 N 累加器，绝不能多版本）。

双缓冲生效（无 “did not enable multi-buffering for l0c” 警告）且正确性通过，但性能更差：

| 配置 | Dur (us) | MFU | FIXP% |
| --- | --- | --- | --- |
| 148×128, L0C=2, PIPE=2 | 20.35 | 55.8% | 94.3% |
| 148×128, L0C=2, PIPE=3 | **18.60** | 61.0% | 93.7% |
| 148×128, L0C=2, PIPE=4 | 18.82 | 60.3% | 93.6% |
| 160×128, L0C=2, PIPE=2 | 19.35 | 58.7% | 87.4% |
| 160×128, L0C=2, PIPE=3 | 21.05 | 53.9% | 86.9% |
| 148×256, L0C=1, PIPE=2（对照） | 16.64 | 68.2% | 93.6% |

结论：
- 128 宽的 `block_n` 使每次 L0C→UB 传输减半，单核 FIXP 绝对时间反而升到约 17.5 us，
  即使重叠也无法低于该值；256 宽仍是最优。
- 256 宽 tile 的 L0C 为 148×256×4≈151.5 KB，双缓冲需 303 KB > 256 KB SRAM，无法启用。
- 因此“L0C 双缓冲 + 更小 tile”在该 shape/核数下不成立：重叠收益小于小 tile 带来的 FIXP 效率损失。
- 相关开关保留为实验用（默认 `ROWMAX_L0C_STAGES=1 ROWMAX_PIPE_N=1`，默认性能 16.8–17.0 us 不变）。

## E6 验证“NZ→ND 交给 Vector Core”是否可行（2026-12-12）

思路验证：L0C→UB 的 NZ→ND 变换是否拖慢 FIXP？SDK 的 `asc_copy_l0c2ub` 有
`enable_nz2nd` 参数，但 TileLang 在 `src/ascend/op/copy.cc:742` 硬编码 `NZ2ND_en=1`。
诊断时临时改成 `I(0)`（raw NZ 拷贝）并重建 `libtilelang.so`，只测时间（结果布局错误、未验证精度）。

| 变体 | Dur | FIXP (per core) | FIXP% |
| --- | --- | --- | --- |
| `NZ2ND_en=1`（正常） | 16.75–16.8 us | 14.86–15.6 us | 93.3–96.7% |
| `NZ2ND_en=0`（raw NZ） | 16.67 us | 15.27 us | 96.8% |

结论：去掉 NZ→ND 变换后 FIXP 时间**没有下降**（甚至略高，属噪声）。说明 FIXP 的限速是
L0C→UB 的数据搬运带宽（每核 2.42 MB / ~15 us ≈ 160 GB/s），不是 layout 变换算术。
因此把 NZ→ND 交给 Vector Core：
- 不能减少 L0C 出口字节，也不能提升 FIXP 搬出带宽；
- 方言里只有 ND→NZ 的 SimdVF scatter（`ascend_nd2nz_scatter_callee`），没有 NZ→ND 向量原语；
- 还需在 UB 同时放 NZ 与 ND 两份 tile（148×256×4≈151 KB ×2 > 248 KB UB），只能切块，参考 E5 会更慢。

已恢复 `copy.cc` 并重建；正确性与 16.75 us 性能恢复。构建踩坑：`build.ninja` 中残留
`/tmp/pip-build-env-ae9ttis3/...` 的 cmake/z3 路径，需为 cmake、z3 的 `lib` 与 `include` 建 symlink 后
才能增量重建 `lib/libtilelang.so`。

## 复现命令

```bash
cd /home/x00933219/tilelang-tzx/tilelang-asc
ROWMAX_STRIP=1 ROWMAX_BLOCK_M=148 python examples/ascend/example_bf16_gemm_4096x4096x128.py --no-bench
ROWMAX_STRIP=1 ROWMAX_BLOCK_M=148 python examples/ascend/example_bf16_gemm_4096x4096x128.py --msprof-op
```
不加 `ROWMAX_STRIP=1` 时 example 保持原基线路径。
