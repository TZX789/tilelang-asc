# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r7/E20A/trace.json.gz` (`sha256: de30ae24b5fce0c5...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r7/E20A/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `3076` | **含源码行号**: `3076` | **累计 WAIT**: `471.981 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:212` | 113 | 141.551 | 30.0% | 1.2527 | 2.7215 | 5.5885 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:217` | 148 | 82.558 | 17.5% | 0.5578 | 1.1868 | 1.2952 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:231` | 184 | 47.211 | 10.0% | 0.2566 | 0.9779 | 1.0976 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:151` | 30 | 42.964 | 9.1% | 1.4321 | 3.3288 | 7.5988 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:140` | 21 | 31.032 | 6.6% | 1.4777 | 7.4485 | 10.0224 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 16)` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:97` | 45 | 28.688 | 6.1% | 0.6375 | 1.3464 | 1.8824 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:126` | 76 | 21.859 | 4.6% | 0.2876 | 0.8098 | 0.9412 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:109` | 11 | 13.407 | 2.8% | 1.2188 | 3.2630 | 3.4733 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:223` | 184 | 13.399 | 2.8% | 0.0728 | 0.2218 | 1.5521 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:169` | 14 | 11.932 | 2.5% | 0.8523 | 1.8418 | 2.5339 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 16)` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:90` | 5 | 7.031 | 1.5% | 1.4062 | 2.7585 | 2.9109 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((n_tile & 3)));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:103` | 12 | 6.698 | 1.4% | 0.5582 | 1.2724 | 1.4691 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:112` | 12 | 6.272 | 1.3% | 0.5227 | 2.4141 | 2.6291 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:123` | 69 | 5.710 | 1.2% | 0.0827 | 0.7732 | 1.4952 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:241` | 6 | 5.544 | 1.2% | 0.9240 | 1.2455 | 1.2455 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:245` | 12 | 3.536 | 0.8% | 0.2946 | 0.3533 | 0.3533 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:141` | 26 | 1.393 | 0.3% | 0.0536 | 0.0012 | 1.3630 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:186` | 6 | 1.049 | 0.2% | 0.1748 | 0.1823 | 0.1855 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:133` | 20 | 0.024 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 2))` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:188` | 2 | 0.023 | 0.0% | 0.0115 | 0.0115 | 0.0115 | `asc_sync_intra_wait(PIPE_FIX, 17);` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:233` | 135 | 86.718 | 0.6424 | 1.1127 | 1.4327 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:219` | 154 | 57.155 | 0.3711 | 1.0461 | 1.1424 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:155` | 57 | 48.707 | 0.8545 | 1.6263 | 4.3394 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `CUBE` | `MMAD` | `tl_kernel.asc:127` | 51 | 44.030 | 0.8633 | 2.3888 | 3.2739 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:124` | 71 | 42.179 | 0.5941 | 1.5100 | 1.6115 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:92` | 40 | 30.154 | 0.7538 | 1.0178 | 3.4679 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:152` | 20 | 26.299 | 1.3150 | 2.9067 | 4.1279 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:144` | 25 | 25.630 | 1.0252 | 1.3728 | 6.8448 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:173` | 30 | 22.880 | 0.7627 | 1.1499 | 3.6436 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `VECTOR` | `VF` | `tl_kernel.asc:225` | 30 | 16.003 | 0.5334 | 1.2038 | 1.3230 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:104` | 12 | 13.028 | 1.0857 | 2.7598 | 2.9418 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `CUBE` | `MMAD` | `tl_kernel.asc:113` | 14 | 11.575 | 0.8268 | 1.5722 | 1.9315 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:136` | 4 | 9.356 | 2.3389 | 4.1242 | 4.4497 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:110` | 9 | 8.550 | 0.9500 | 2.2423 | 2.7145 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:101` | 7 | 6.497 | 0.9281 | 2.0368 | 2.2067 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:165` | 8 | 5.926 | 0.7408 | 0.8991 | 0.9145 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `VECTOR` | `VF` | `tl_kernel.asc:214` | 32 | 5.595 | 0.1748 | 0.1812 | 0.1812 | `kernel_kernel_simd_vf_0(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:247` | 10 | 2.088 | 0.2088 | 0.3148 | 0.3200 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:243` | 2 | 0.483 | 0.2415 | 0.3105 | 0.3182 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[((((int32_t)block_idx) * ` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 82 | 24.603 | 12.970 | 30.1% | 0.97 | no |
| `core0.cubecore` | `FIXP` | 99 | 15.282 | 18.173 | 35.5% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 78 | 15.047 | 19.199 | 56.0% | 0.95 | no |
| `core0.cubecore` | `MTE2` | 18 | 5.569 | 0.000 | 0.0% | 0.93 | no |
| `core0.veccore0` | `MTE3` | 3 | 0.165 | 1.247 | 88.3% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 148 | 15.799 | 13.098 | 22.8% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.318 | 1.247 | 79.7% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 158 | 5.799 | 13.222 | 44.7% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 65 | 11.942 | 2.560 | 11.8% | 0.95 | no |
| `core1.cubecore` | `FIXP` | 22 | 7.028 | 4.677 | 26.3% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 66 | 12.705 | 10.379 | 36.8% | 0.92 | no |
| `core1.cubecore` | `MTE2` | 11 | 3.613 | 0.804 | 18.2% | 0.91 | no |
| `core1.veccore0` | `MTE3` | 3 | 0.160 | 0.970 | 85.8% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 106 | 12.088 | 21.122 | 46.3% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.301 | 0.965 | 76.2% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 123 | 10.939 | 30.445 | 58.4% | 0.98 | no |
| `core2.cubecore` | `CUBE` | 81 | 17.921 | 4.422 | 12.2% | 0.97 | no |
| `core2.cubecore` | `FIXP` | 55 | 12.643 | 8.759 | 33.5% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 68 | 7.117 | 16.773 | 62.4% | 0.95 | no |
| `core2.cubecore` | `MTE2` | 16 | 6.058 | 1.169 | 7.8% | 0.95 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.086 | 0.353 | 80.5% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 137 | 8.535 | 25.591 | 57.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 2 | 0.211 | 0.353 | 62.5% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 150 | 14.261 | 21.036 | 59.5% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 75 | 20.212 | 4.751 | 10.9% | 0.97 | no |
| `core3.cubecore` | `FIXP` | 70 | 10.219 | 2.738 | 15.6% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 86 | 19.479 | 15.591 | 37.1% | 0.95 | no |
| `core3.cubecore` | `MTE2` | 20 | 4.801 | 2.149 | 30.9% | 0.93 | no |
| `core3.veccore0` | `MTE3` | 3 | 0.096 | 1.244 | 92.8% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 140 | 11.004 | 31.998 | 52.5% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 2 | 0.291 | 0.353 | 54.8% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 140 | 9.391 | 23.203 | 71.1% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 77 | 22.870 | 5.353 | 13.5% | 0.97 | no |
| `core4.cubecore` | `FIXP` | 62 | 11.556 | 0.203 | 1.7% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 94 | 16.575 | 15.438 | 43.2% | 0.96 | no |
| `core4.cubecore` | `MTE2` | 23 | 5.221 | 2.912 | 35.8% | 0.94 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.320 | 0.353 | 52.5% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 138 | 24.461 | 29.198 | 41.0% | 0.98 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.157 | 1.288 | 89.1% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 146 | 15.596 | 30.801 | 45.4% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 80 | 19.791 | 4.793 | 13.1% | 0.96 | no |
| `core5.cubecore` | `FIXP` | 49 | 7.064 | 10.970 | 60.8% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 77 | 12.602 | 13.399 | 42.5% | 0.96 | no |
| `core5.cubecore` | `MTE2` | 19 | 4.892 | 0.000 | 0.0% | 0.94 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.159 | 0.353 | 69.0% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 130 | 13.253 | 19.463 | 54.0% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 2 | 0.308 | 0.353 | 53.4% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 137 | 24.345 | 25.543 | 36.6% | 0.98 | no |

