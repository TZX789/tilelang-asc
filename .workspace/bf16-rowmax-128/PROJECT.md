# BF16 GEMM 4096x4096x128 行归约 (row-max)

- contract: operator-harness/project-contract@1
- project_id: bf16-rowmax-128
- revision: r1
- readiness: ready
- decision_sources: 用户 2026-12-11 指令（接入 example_bf16_gemm_4096x4096x128.py 的 row reduction kernel，继续优化 MFU/BWU，在 fp16opt 分支上工作）；现有 kernel 源码与 `test_bf16_gemm_4096x4096x128.py` 作为语义来源。

本文件保存项目目标和开发/交付约定；project.json 保存生命周期、owner 和仓库登记，STATE.md 保存进展。

## 目标与范围

在 Ascend950PR 上优化 `examples/ascend/example_bf16_gemm_4096x4096x128.py` 中的 fused BF16 NT GEMM + 行最大值 kernel：输入 `A[M,K]`、`B[N,K]` (bf16)，输出 `D[M,1]` (fp32)，`D[i] = max_j (A@B^T)[i,j]`。目标是提升 MFU 与 BWU，同时保持既有语义、精度和单 kernel 执行方式。

本期只优化上述固定 shape 的 row-max kernel；不含通用 GEMM、其他 shape、DeepGEMM api 路径或库级调度器改造。

## 事实与计划入口

| 信息 | 唯一事实来源及使用方式 |
| --- | --- |
| 语义、容限与验收 | REQUIREMENTS.md |
| 进展与最佳已验证候选 | STATE.md |
| 实验记录 | EXPERIMENTS.md |
| 代码入口与约束 | codebase/MAP.md |
| 环境 | 远程容器 `x00933219`，repo `/home/x00933219/tilelang-tzx/tilelang-asc`，Ascend950PR；见共享环境记录 |
| 预算与授权 | DECISIONS.md |

## 仓库与集成约束

| 仓库 ID / 角色 | 目标仓库与集成目标 | 规范来源及版本 | 适用约束与未知项 |
| --- | --- | --- | --- |
| operator | `tilelang-asc`，分支 `fp16opt` (HEAD a7808b2b) | 仓库 AGENTS.md 未提供；以现有 example/test 风格为准 | 用户明确要求在 fp16opt 上工作，因此本项目直接在该分支工作，不另建 worktree；保留仓库内既有未跟踪文件。不提交、不推送，除非用户另行要求。 |

## 依赖与能力要求

| 依赖/能力 | 用途与实际要求 | 来源和验证入口 | 不满足时影响 |
| --- | --- | --- | --- |
| Ascend TileLang dev build | 编译/运行 kernel | `python examples/ascend/...` 已加载 `build/` dev root | 无法上板验证 |
| `tilelang_deepgemm_heuristics` | 选择 baseline tiling | example 中 `resolve_heuristic_config` | 可用（已验证） |
| msprof op | 单次 launch 参考计时与 pipe 指标 | example `--msprof-op` | 无法得到可信性能 |

## 早期检查计划

| 检查 ID | 对应规则 | 触发阶段 | 入口与 cwd | 成本/环境 | 通过条件 |
| --- | --- | --- | --- | --- | --- |
| C1 | 现有 correctness 测试 | 每次候选上板前 | `pytest examples/ascend/test_bf16_gemm_4096x4096x128.py -k "not parity"`（repo root） | NPU，中 | 整数/高斯两组均通过 |
| C2 | 单 launch 性能 | 每次候选 | `python examples/ascend/example_bf16_gemm_4096x4096x128.py --msprof-op` | NPU，中 | 输出 duration/MFU/BWU 与 pipe 指标 |
| C3 | API parity（诊断） | 大改语义相关时 | `pytest ... -k parity` | NPU，高 | 与 DeepGEMM api + rowmax 一致 |

## 交付条件与证据范围

| 交付项 ID | 内容与需求 | 必需/诊断 | 证据要求 |
| --- | --- | --- | --- |
| D1 | 源码候选在 fp16opt 工作树 | required | 最终 diff 与构建入口 |
| D2 | 正确性 R1-R3 | required | C1 日志 |
| D3 | 性能对比 baseline vs 最佳候选 | required | C2，msprof op 单次 launch，注明波动 |
| D4 | pipe/仿真归因 | diagnostic | msprof CSV 或 simulator 证据 |

交付形态：本地可用的优化后 example 与记录；不包含 commit/push/PR。发布权限：未授权 commit/push/PR/merge。

## 操作授权

| 动作 | 当前授权与来源 | 范围/条件 |
| --- | --- | --- |
| 本地开发、编译、上板测试 | 用户本次指令 | 仅该 repo/kernel 与 Ascend950PR 设备 |
| commit / push / PR / merge | 未授权 | 保留本地改动 |

## 未决项与修订

| 问题 | 已有依据 | 阻塞范围 | 下一步 |
| --- | --- | --- | --- |
| 是否接受单 kernel 以外的两阶段方案 | 用户要求优化 row reduction kernel | 若单 kernel 无法达标才考虑 | 先走单 kernel 方案 |
| 是否必须消除 atomic_max | 现有实现由调用方预置 -inf | 仅影响实现选择 | 行独占方案可去掉 atomic，保持输出语义 |

r1：首次建立。
