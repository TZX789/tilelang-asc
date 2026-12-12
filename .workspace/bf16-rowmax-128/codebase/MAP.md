# Codebase Map — tilelang-asc (row-max kernel)

## 入口与调用关系
- 示例/kernel：`examples/ascend/example_bf16_gemm_4096x4096x128.py`
  - `resolve_heuristic_config()` → `tilelang_deepgemm_heuristics.select_gemm_config`，再覆盖 `direct_store`/`l2_ctrl_store_cd`。
  - `bf16_gemm_4096x4096x128_prog(cfg)` 构建 PrimFunc；`build_bf16_gemm_4096x4096x128` 编译。
  - `verify_correctness`：整数逐位 + 高斯 1e-2。
  - `--msprof-op`：`msprof op --kernel-name=kernel` 单次 launch，解析 duration 与 pipe ratio。
- 测试：`examples/ascend/test_bf16_gemm_4096x4096x128.py`（heuristics 断言目前期望 224x256x128）。

## Kernel 结构（baseline a7808b2b）
- `T.MixedKernel(config.num_blocks=28)` + `T.AscendTileScheduler(224x256, GROUP_M=4 swizzle)`。
- 每输出 tile：GM→L1 A/B，L1→L0A/L0B，`T.gemm` 到 FP32 L0C（MAD 224x128x64，2 个 MAD_N）。
- Epilogue：每个 MAD tile `T.dual_copy` L0C→UB（按 M 对半给两个 AIV），`T.SimdVF` 每行 2×256B load、`vmax`+`vcmax`，每行写 1 个 fp32 到 `max_ub`（32B 行距），再 `dual_copy` 到 `gm_d` 并 `set_atomic("max","float32")`。
- 行 max 在 N 方向没有跨 tile 本地累加：每个 MAD_N=128 都做一次 224 行 atomic 写。

## 已知瓶颈（实测 msprof op，2026-12-11）
- baseline：40.20 us，MFU 28.23%，BWU 3.29%。
- per-core（PipeUtilization，cube0）：aic_cube_time 11.95 us（接近 11.35 us 计算下界），aic_fixpipe 11.17 us，aic_mte2 9.96 us；**aiv_mte3 26.47/24.51 us（82%/77%）**，aiv_vec 4.13 us。
- 原因：每个 MAD tile 每行一次 4B GM atomic store（112 行/AIV/次），304 tile ×2 MAD_N → 大量小事务/atomic RMW。
- 去掉 atomic（仅计时诊断）40.20 → 36.35 us，说明事务数本身是主因，atomic RMW 约 4 us。

## 约束
- L0C ≤ 256 KiB：`block_m*block_n*4`。
- MAD_N 固定 128（256B 行归约），MAD_M 偶数；`make_drain_and_reduce` 要求 MAD_M % 16 == 0。
- 28 cube cores，2 AIV/core；UB 每 AIV 独立，dual_copy 按 M 对半。
- 行归约需要跨 block_n 的 N tiles 累加才能减少写次数。

## 本期候选
- `examples/ascend/_rowmax_strip.py`（新增，未跟踪）：行条带调度。每个 core 独占一个 M 条带，内层遍历 N tile，行 max 在 UB 累加，最后每行写一次 GM（无 atomic）。
  - 默认 BLOCK_M=148（28 条带，全核）、BLOCK_N=256、MAD=148x128x64。
  - 由 `ROWMAX_STRIP=1` 在 `build_bf16_gemm_4096x4096x128` 中分派；未设置时走原基线。
  - 可调 env：`ROWMAX_BLOCK_M/BLOCK_N/MAD_N/L1_STAGES/EPI_STAGES/L2A/L2B/L2CD/HOIST_A/F16/L0C_STAGES/PIPE_N`。
  - `L0C_STAGES>1` 需要 `BLOCK_M*BLOCK_N*4*2 <= 256KiB`；`PIPE_N` 用 `T.Pipelined` + epilogue `T.Stage(1)` 做重叠。
  - f16 路径已实现但更慢（需 BLOCK_M%32==0，每个 AIV 拷零起点 L0C 子块）。

## 可复用
- `--msprof-op` 与 `verify_correctness`。
- 诊断文件 `_diag_rowmax_noatomic.py` 已删除。
