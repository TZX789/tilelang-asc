# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r12/E30/trace.json.gz` (`sha256: 501147be4e17fd59...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r12/E30/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2479` | **含源码行号**: `1956` | **累计 WAIT**: `246.233 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1956/2479 (78.9%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:323` | 75 | 46.273 | 18.8% | 0.6170 | 0.6170 | 0.6170 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:328` | 79 | 38.253 | 15.5% | 0.4842 | 0.6999 | 1.5345 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:229` | 20 | 30.767 | 12.5% | 1.5383 | 5.1182 | 5.3479 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:208` | 22 | 23.836 | 9.7% | 1.0834 | 2.7017 | 2.9061 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:213` | 49 | 21.382 | 8.7% | 0.4364 | 1.4630 | 1.7436 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 16.678 | 6.8% | 0.2606 | 0.3781 | 2.0582 | - |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:241` | 16 | 14.601 | 5.9% | 0.9125 | 1.5553 | 1.7285 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:361` | 6 | 10.595 | 4.3% | 1.7659 | 1.8074 | 1.8115 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:334` | 80 | 8.048 | 3.3% | 0.1006 | 0.1006 | 0.1006 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:355` | 6 | 7.879 | 3.2% | 1.3131 | 1.5968 | 1.6030 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:219` | 5 | 5.813 | 2.4% | 1.1625 | 3.0572 | 3.3158 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:159` | 11 | 5.519 | 2.2% | 0.5017 | 0.8533 | 0.8897 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:339` | 80 | 4.073 | 1.6% | 0.0509 | 0.0509 | 0.0509 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:169` | 3 | 2.730 | 1.1% | 0.9101 | 2.0402 | 2.2091 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:202` | 6 | 2.723 | 1.1% | 0.4538 | 1.4662 | 1.5733 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:262` | 6 | 2.016 | 0.8% | 0.3360 | 0.3367 | 0.3370 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:156` | 3 | 1.730 | 0.7% | 0.5766 | 1.5547 | 1.7273 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:351` | 6 | 1.673 | 0.7% | 0.2788 | 1.2503 | 1.6667 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:154` | 2 | 1.280 | 0.5% | 0.6400 | 0.8838 | 0.9109 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:256` | 1 | 0.179 | 0.1% | 0.1788 | 0.1788 | 0.1788 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 224 | 66.036 | 0.2948 | 0.3176 | 0.3176 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:236` | 42 | 38.552 | 0.9179 | 1.9920 | 4.2618 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:215` | 54 | 37.107 | 0.6872 | 1.4122 | 2.4915 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:230` | 29 | 34.161 | 1.1780 | 3.1977 | 5.1073 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:214` | 18 | 32.994 | 1.8330 | 4.0335 | 7.3588 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:237` | 67 | 30.304 | 0.4523 | 0.9267 | 2.5061 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `VECTOR` | `VF` | `tl_kernel.asc:329` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:243` | 27 | 20.500 | 0.7593 | 1.3016 | 1.7067 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `VECTOR` | `VF` | `tl_kernel.asc:324` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:204` | 30 | 19.836 | 0.6612 | 1.1762 | 1.2364 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:225` | 13 | 16.939 | 1.3030 | 3.5612 | 4.2412 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:211` | 36 | 13.570 | 0.3770 | 2.4753 | 5.6158 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:247` | 67 | 8.785 | 0.1311 | 0.1321 | 0.1321 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:176` | 10 | 8.318 | 0.8318 | 1.7200 | 1.8618 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 14 | 7.968 | 0.5691 | 1.5643 | 1.9145 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:157` | 3 | 6.819 | 2.2729 | 3.8951 | 4.0236 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:183` | 13 | 6.604 | 0.5080 | 1.4282 | 1.6388 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:182` | 6 | 6.165 | 1.0276 | 2.1608 | 2.3976 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:160` | 9 | 6.007 | 0.6675 | 1.1045 | 1.1964 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:221` | 4 | 5.046 | 1.2615 | 1.9407 | 2.0242 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 87 | 26.744 | 5.521 | 15.2% | 0.95 | no |
| `core0.cubecore` | `FIXP` | 66 | 12.846 | 3.086 | 15.8% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 51 | 15.136 | 3.017 | 16.6% | 0.93 | no |
| `core0.cubecore` | `MTE2` | 14 | 4.310 | 0.001 | 0.0% | 0.91 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.222 | 1.812 | 89.1% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 8.875 | 46.6% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.179 | 1.668 | 90.3% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 7.802 | 43.4% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 76 | 28.119 | 4.447 | 13.2% | 0.96 | no |
| `core1.cubecore` | `FIXP` | 76 | 9.884 | 4.469 | 23.7% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 49 | 5.638 | 9.851 | 53.4% | 0.93 | no |
| `core1.cubecore` | `MTE2` | 18 | 3.728 | 0.004 | 0.1% | 0.94 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.744 | 90.8% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.741 | 43.2% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.168 | 1.576 | 90.4% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 78 | 30.890 | 3.434 | 10.0% | 0.95 | no |
| `core2.cubecore` | `FIXP` | 61 | 12.265 | 0.353 | 1.9% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 49 | 5.979 | 8.944 | 59.9% | 0.94 | no |
| `core2.cubecore` | `MTE2` | 20 | 4.373 | 1.146 | 11.5% | 0.93 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.762 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.934 | 43.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.152 | 1.579 | 91.2% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 74 | 27.049 | 3.909 | 12.1% | 0.94 | no |
| `core3.cubecore` | `FIXP` | 61 | 11.281 | 5.745 | 25.4% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 38 | 5.398 | 10.942 | 60.2% | 0.93 | no |
| `core3.cubecore` | `MTE2` | 14 | 3.795 | 0.001 | 0.0% | 0.93 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.081 | 1.743 | 95.5% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 7.625 | 42.7% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 1.569 | 95.0% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 1.00 | no |
| `core4.cubecore` | `CUBE` | 88 | 24.347 | 4.271 | 13.7% | 0.95 | no |
| `core4.cubecore` | `FIXP` | 56 | 8.154 | 3.627 | 21.1% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 40 | 14.701 | 9.984 | 34.8% | 0.92 | no |
| `core4.cubecore` | `MTE2` | 13 | 4.099 | 0.002 | 0.0% | 0.93 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 1.739 | 95.1% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 99 | 10.158 | 11.142 | 52.2% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.089 | 1.555 | 94.6% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 84 | 28.553 | 5.339 | 14.3% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 72 | 9.687 | 7.973 | 38.9% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 47 | 16.096 | 15.122 | 41.2% | 0.95 | no |
| `core5.cubecore` | `MTE2` | 17 | 3.841 | 1.573 | 23.6% | 0.90 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.157 | 1.795 | 92.0% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 100 | 10.158 | 7.882 | 43.6% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 1.604 | 91.6% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |

