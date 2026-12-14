# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E39/trace.json.gz` (`sha256: 0e336ebf92c92687...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E39/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `1682` | **含源码行号**: `1255` | **累计 WAIT**: `210.751 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1255/1682 (74.6%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:159` | 73 | 37.704 | 17.9% | 0.5165 | 1.6360 | 2.1642 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:239` | 75 | 24.918 | 11.8% | 0.3322 | 0.3376 | 0.3376 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:153` | 47 | 21.658 | 10.3% | 0.4608 | 1.1291 | 2.3255 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 32 | 20.235 | 9.6% | 0.6323 | 1.2688 | 2.2588 | - |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:234` | 75 | 20.218 | 9.6% | 0.2696 | 0.2764 | 0.2764 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:261` | 6 | 16.247 | 7.7% | 2.7078 | 2.8441 | 2.9006 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:151` | 21 | 12.990 | 6.2% | 0.6186 | 1.4139 | 1.6818 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:255` | 6 | 12.336 | 5.8% | 2.0561 | 2.5212 | 2.5297 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:166` | 60 | 9.056 | 4.3% | 0.1509 | 0.8629 | 0.9897 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:124` | 15 | 7.664 | 3.6% | 0.5109 | 1.9594 | 2.1079 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:170` | 10 | 7.367 | 3.5% | 0.7367 | 3.4239 | 3.6558 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:135` | 1 | 7.115 | 3.4% | 7.1145 | 7.1145 | 7.1145 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:251` | 6 | 2.761 | 1.3% | 0.4601 | 2.0662 | 2.7545 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:118` | 13 | 2.632 | 1.2% | 0.2024 | 0.6953 | 0.8164 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:116` | 6 | 2.553 | 1.2% | 0.4256 | 0.7600 | 0.8042 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:182` | 6 | 2.159 | 1.0% | 0.3598 | 0.3824 | 0.3921 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:184` | 6 | 2.094 | 1.0% | 0.3490 | 0.3529 | 0.3545 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:181` | 4 | 0.997 | 0.5% | 0.2492 | 0.3267 | 0.3267 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:131` | 11 | 0.013 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:145` | 8 | 0.010 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 192 | 58.269 | 0.3035 | 0.3352 | 0.3352 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:160` | 64 | 33.085 | 0.5170 | 1.5928 | 2.3412 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 98 | 33.049 | 0.3372 | 0.7338 | 0.8703 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_1 * 1024` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:154` | 40 | 21.252 | 0.5313 | 1.2462 | 1.7036 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:168` | 38 | 17.965 | 0.4728 | 0.7774 | 1.0261 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:172` | 33 | 17.839 | 0.5406 | 1.0435 | 1.1824 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:147` | 28 | 15.203 | 0.5430 | 1.3223 | 1.7939 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `CUBE` | `MMAD` | `tl_kernel.asc:126` | 24 | 8.589 | 0.3579 | 0.5277 | 0.6091 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:125` | 15 | 7.687 | 0.5124 | 1.3305 | 1.6915 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:119` | 11 | 7.327 | 0.6661 | 1.7024 | 1.7855 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:112` | 4 | 4.038 | 1.0094 | 1.2236 | 1.2273 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:137` | 6 | 3.990 | 0.6650 | 1.4270 | 1.6891 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:133` | 7 | 3.939 | 0.5628 | 0.6975 | 0.7218 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `<no-debug-info>` | 11 | 1.542 | 0.1402 | 0.2085 | 0.2394 | - |
| `VECTOR` | `VF` | `tl_kernel.asc:203` | 6 | 0.213 | 0.0355 | 0.0386 | 0.0400 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem);` |
| `VECTOR` | `VF` | `tl_kernel.asc:200` | 6 | 0.207 | 0.0345 | 0.0345 | 0.0345 | `kernel_kernel_simd_vf_0(buf_dyn_shmem);` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:253` | 1 | 0.178 | 0.1776 | 0.1776 | 0.1776 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:103` | 3 | 0.127 | 0.0424 | 0.0424 | 0.0424 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + 10240), ((__cbuf__ bfloat16_t` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:104` | 3 | 0.113 | 0.0376 | 0.0376 | 0.0376 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + 15360), ((__cbuf__ bfloat16_t` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 77 | 16.276 | 7.665 | 32.0% | 0.94 | no |
| `core0.cubecore` | `FIXP` | 41 | 7.929 | 7.479 | 48.5% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 49 | 7.327 | 5.577 | 19.0% | 0.94 | no |
| `core0.cubecore` | `MTE2` | 15 | 4.038 | 0.004 | 0.0% | 0.85 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.178 | 2.901 | 94.2% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 52 | 5.290 | 10.159 | 65.7% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.178 | 2.756 | 94.0% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 53 | 5.290 | 10.076 | 65.5% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 64 | 15.107 | 6.337 | 24.0% | 0.94 | no |
| `core1.cubecore` | `FIXP` | 48 | 7.847 | 4.023 | 28.4% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 43 | 3.671 | 6.967 | 35.8% | 0.94 | no |
| `core1.cubecore` | `MTE2` | 10 | 2.345 | 0.001 | 0.0% | 0.87 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 2.668 | 93.8% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 51 | 5.290 | 4.964 | 48.3% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.168 | 2.497 | 93.7% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 52 | 4.282 | 4.018 | 48.3% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 70 | 13.174 | 9.332 | 28.3% | 0.94 | no |
| `core2.cubecore` | `FIXP` | 40 | 5.937 | 4.053 | 28.9% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 52 | 3.946 | 9.958 | 44.0% | 0.94 | no |
| `core2.cubecore` | `MTE2` | 18 | 3.192 | 0.002 | 0.1% | 0.89 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 2.668 | 97.5% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 51 | 5.290 | 4.964 | 48.3% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 2.531 | 94.3% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 52 | 4.418 | 4.146 | 48.3% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 56 | 12.013 | 6.135 | 25.4% | 0.92 | no |
| `core3.cubecore` | `FIXP` | 49 | 7.966 | 1.778 | 14.9% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 34 | 1.970 | 6.365 | 40.0% | 0.92 | no |
| `core3.cubecore` | `MTE2` | 13 | 2.707 | 0.000 | 0.0% | 0.83 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.084 | 2.675 | 97.0% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 51 | 5.397 | 5.064 | 48.3% | 0.99 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 2.497 | 96.8% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 52 | 4.282 | 4.018 | 48.3% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 69 | 12.226 | 7.216 | 28.2% | 0.93 | no |
| `core4.cubecore` | `FIXP` | 50 | 6.683 | 4.072 | 27.6% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 45 | 5.226 | 6.287 | 38.9% | 0.93 | no |
| `core4.cubecore` | `MTE2` | 14 | 3.817 | 0.004 | 0.1% | 0.80 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 2.668 | 96.8% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 51 | 5.290 | 4.964 | 48.3% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.239 | 2.356 | 90.8% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 52 | 4.282 | 4.018 | 48.3% | 0.98 | no |
| `core5.cubecore` | `CUBE` | 75 | 13.615 | 8.684 | 31.5% | 0.94 | no |
| `core5.cubecore` | `FIXP` | 41 | 7.370 | 4.261 | 30.5% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 49 | 6.681 | 7.835 | 32.5% | 0.94 | no |
| `core5.cubecore` | `MTE2` | 11 | 3.142 | 0.002 | 0.0% | 0.74 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.157 | 2.668 | 94.4% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 51 | 5.290 | 4.964 | 48.3% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 2.460 | 94.3% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 51 | 4.287 | 4.018 | 48.3% | 0.99 | no |

