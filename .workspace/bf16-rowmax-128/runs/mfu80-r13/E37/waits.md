# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E37/trace.json.gz` (`sha256: a90dc8bda5b98cf8...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E37/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2494` | **含源码行号**: `1973` | **累计 WAIT**: `243.714 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1973/2494 (79.1%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:323` | 75 | 49.500 | 20.3% | 0.6600 | 0.6600 | 0.6600 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:328` | 80 | 30.868 | 12.7% | 0.3859 | 0.8373 | 1.6242 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:229` | 23 | 23.474 | 9.6% | 1.0206 | 2.2912 | 3.6376 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 63 | 21.890 | 9.0% | 0.3475 | 0.7594 | 1.4242 | - |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:208` | 15 | 16.715 | 6.9% | 1.1143 | 2.4336 | 2.5176 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:213` | 40 | 15.585 | 6.4% | 0.3896 | 1.1555 | 2.3436 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:334` | 80 | 11.491 | 4.7% | 0.1436 | 0.1436 | 0.1436 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:361` | 6 | 10.761 | 4.4% | 1.7934 | 1.8391 | 1.8558 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:242` | 30 | 9.088 | 3.7% | 0.3029 | 1.0752 | 1.4891 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:355` | 6 | 7.942 | 3.3% | 1.3237 | 1.6147 | 1.6170 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:339` | 80 | 6.943 | 2.9% | 0.0868 | 0.0873 | 0.0873 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:159` | 7 | 6.941 | 2.9% | 0.9916 | 2.4355 | 2.6642 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:156` | 7 | 6.873 | 2.8% | 0.9819 | 2.7529 | 3.5182 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:202` | 9 | 5.313 | 2.2% | 0.5904 | 2.4413 | 3.0345 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:235` | 46 | 5.027 | 2.1% | 0.1093 | 0.8574 | 1.1836 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:219` | 4 | 4.830 | 2.0% | 1.2076 | 2.8577 | 3.0479 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:154` | 4 | 2.487 | 1.0% | 0.6217 | 0.7935 | 0.7976 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:262` | 6 | 2.016 | 0.8% | 0.3360 | 0.3367 | 0.3370 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:351` | 6 | 1.729 | 0.7% | 0.2882 | 1.2926 | 1.7230 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:169` | 2 | 1.709 | 0.7% | 0.8545 | 1.6225 | 1.7079 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 223 | 72.771 | 0.3263 | 0.7762 | 0.8364 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:236` | 40 | 33.699 | 0.8425 | 1.9716 | 3.1200 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:215` | 53 | 32.598 | 0.6151 | 1.1393 | 1.6000 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `CUBE` | `MMAD` | `tl_kernel.asc:237` | 71 | 30.473 | 0.4292 | 1.2097 | 1.9521 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_3 * 1024` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:230` | 30 | 27.138 | 0.9046 | 2.3656 | 2.8733 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:329` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `CUBE` | `MMAD` | `tl_kernel.asc:214` | 15 | 24.808 | 1.6539 | 3.5567 | 3.7952 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:211` | 37 | 23.122 | 0.6249 | 2.4124 | 3.0267 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:324` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:204` | 20 | 18.650 | 0.9325 | 1.7525 | 2.3133 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:244` | 32 | 15.802 | 0.4938 | 1.0683 | 1.5327 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:225` | 15 | 15.727 | 1.0484 | 1.9468 | 2.3006 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:221` | 7 | 15.066 | 2.1523 | 3.4267 | 3.5885 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:248` | 51 | 9.994 | 0.1960 | 0.6855 | 1.1970 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 11 | 6.498 | 0.5907 | 1.2703 | 1.7200 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:183` | 13 | 6.165 | 0.4743 | 0.8641 | 0.8830 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_1 * 1024` |
| `CUBE` | `MMAD` | `tl_kernel.asc:160` | 9 | 5.187 | 0.5764 | 1.1759 | 1.3461 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:157` | 5 | 5.110 | 1.0221 | 1.4578 | 1.4764 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:176` | 8 | 4.516 | 0.5645 | 0.8921 | 0.9182 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:182` | 7 | 4.510 | 0.6442 | 0.8113 | 0.8188 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 78 | 22.361 | 6.946 | 21.4% | 0.94 | no |
| `core0.cubecore` | `FIXP` | 80 | 10.613 | 2.078 | 16.4% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 52 | 9.626 | 9.365 | 45.6% | 0.91 | no |
| `core0.cubecore` | `MTE2` | 16 | 4.395 | 0.002 | 0.1% | 0.89 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.227 | 1.856 | 89.1% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 98 | 16.893 | 13.366 | 44.1% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.178 | 1.724 | 90.6% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 8.524 | 45.6% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 86 | 28.559 | 3.463 | 10.0% | 0.95 | no |
| `core1.cubecore` | `FIXP` | 74 | 12.823 | 8.006 | 32.9% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 32 | 13.830 | 9.736 | 38.7% | 0.93 | no |
| `core1.cubecore` | `MTE2` | 16 | 3.984 | 2.273 | 36.3% | 0.93 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.177 | 1.781 | 91.0% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.503 | 42.4% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.618 | 90.6% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 12.198 | 59.7% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 86 | 24.741 | 2.479 | 7.9% | 0.95 | no |
| `core2.cubecore` | `FIXP` | 67 | 8.893 | 2.257 | 14.5% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 45 | 5.533 | 7.510 | 50.8% | 0.95 | no |
| `core2.cubecore` | `MTE2` | 15 | 3.469 | 3.036 | 40.3% | 0.88 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.774 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.847 | 43.5% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 1.537 | 91.0% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 12.198 | 59.7% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 67 | 20.199 | 2.501 | 10.2% | 0.94 | no |
| `core3.cubecore` | `FIXP` | 61 | 7.885 | 3.638 | 24.8% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 51 | 8.812 | 8.421 | 44.6% | 0.94 | no |
| `core3.cubecore` | `MTE2` | 12 | 4.053 | 0.002 | 0.0% | 0.92 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.789 | 95.6% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 7.636 | 42.8% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.139 | 1.609 | 92.0% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 12.198 | 59.7% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 95 | 25.708 | 6.673 | 16.3% | 0.94 | no |
| `core4.cubecore` | `FIXP` | 59 | 14.936 | 0.359 | 1.5% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 46 | 9.497 | 7.399 | 37.2% | 0.94 | no |
| `core4.cubecore` | `MTE2` | 11 | 3.181 | 0.006 | 0.2% | 0.83 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.088 | 1.788 | 95.3% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 7.009 | 40.8% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.088 | 1.591 | 94.7% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.219 | 12.198 | 59.7% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 86 | 22.371 | 5.496 | 16.4% | 0.94 | no |
| `core5.cubecore` | `FIXP` | 63 | 12.051 | 1.412 | 5.0% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 57 | 12.669 | 9.531 | 35.4% | 0.94 | no |
| `core5.cubecore` | `MTE2` | 10 | 3.964 | 0.000 | 0.0% | 0.86 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 1.773 | 91.9% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 100 | 10.170 | 7.817 | 43.4% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 1.591 | 91.5% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.219 | 12.198 | 59.7% | 0.99 | no |

