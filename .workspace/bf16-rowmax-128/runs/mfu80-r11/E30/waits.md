# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r11/E30/trace.json.gz` (`sha256: 8f901e8c79264117...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r11/E30/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2476` | **含源码行号**: `1953` | **累计 WAIT**: `248.411 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1953/2476 (78.9%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:323` | 75 | 46.273 | 18.6% | 0.6170 | 0.6170 | 0.6170 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:328` | 80 | 35.035 | 14.1% | 0.4379 | 1.1843 | 2.0109 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:229` | 19 | 26.046 | 10.5% | 1.3708 | 3.2561 | 3.2703 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:213` | 49 | 21.632 | 8.7% | 0.4415 | 1.6927 | 2.0485 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:208` | 22 | 16.937 | 6.8% | 0.7699 | 2.0636 | 2.3436 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 16.132 | 6.5% | 0.2521 | 0.4198 | 1.5255 | - |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:241` | 18 | 15.628 | 6.3% | 0.8682 | 2.6144 | 2.7267 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:361` | 6 | 10.594 | 4.3% | 1.7657 | 1.8294 | 1.8533 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:159` | 8 | 9.734 | 3.9% | 1.2167 | 2.1994 | 2.2242 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:334` | 80 | 8.048 | 3.2% | 0.1006 | 0.1006 | 0.1006 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:355` | 6 | 7.759 | 3.1% | 1.2931 | 1.5894 | 1.5952 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:202` | 4 | 6.252 | 2.5% | 1.5629 | 4.6228 | 5.2648 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:175` | 3 | 4.651 | 1.9% | 1.5503 | 4.1838 | 4.6485 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:191` | 9 | 4.135 | 1.7% | 0.4594 | 1.2008 | 1.3764 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:339` | 80 | 4.073 | 1.6% | 0.0509 | 0.0509 | 0.0509 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:156` | 8 | 3.439 | 1.4% | 0.4298 | 1.9699 | 2.5630 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:219` | 3 | 2.682 | 1.1% | 0.8941 | 1.7624 | 1.8679 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:154` | 3 | 2.392 | 1.0% | 0.7972 | 1.1910 | 1.2164 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:262` | 6 | 2.016 | 0.8% | 0.3360 | 0.3367 | 0.3370 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:187` | 5 | 1.945 | 0.8% | 0.3891 | 0.9598 | 1.0758 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 224 | 66.036 | 0.2948 | 0.3176 | 0.3176 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:236` | 40 | 34.756 | 0.8689 | 2.1779 | 3.4830 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:237` | 64 | 33.412 | 0.5221 | 1.7935 | 2.5958 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:215` | 64 | 33.272 | 0.5199 | 1.3754 | 1.5176 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `CUBE` | `MMAD` | `tl_kernel.asc:214` | 17 | 28.336 | 1.6668 | 4.8830 | 5.3606 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `VECTOR` | `VF` | `tl_kernel.asc:329` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `VECTOR` | `VF` | `tl_kernel.asc:324` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:230` | 27 | 20.376 | 0.7547 | 2.2792 | 4.8055 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:204` | 30 | 17.690 | 0.5897 | 1.0828 | 1.3667 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:243` | 27 | 17.150 | 0.6352 | 1.3939 | 1.4855 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:225` | 14 | 15.885 | 1.1347 | 2.6817 | 2.8412 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:211` | 36 | 8.373 | 0.2326 | 1.1095 | 3.8079 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:247` | 60 | 7.870 | 0.1312 | 0.1321 | 0.1321 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 15 | 7.141 | 0.4760 | 1.0168 | 1.0788 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:183` | 15 | 6.659 | 0.4439 | 1.1047 | 2.3376 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:221` | 3 | 6.384 | 2.1279 | 4.7547 | 5.2006 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:182` | 6 | 5.473 | 0.9122 | 1.9973 | 2.2988 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:160` | 8 | 4.881 | 0.6101 | 0.9685 | 0.9776 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:176` | 5 | 4.861 | 0.9721 | 1.9248 | 2.0982 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:157` | 5 | 4.475 | 0.8950 | 2.5507 | 2.9673 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 85 | 24.153 | 10.681 | 26.8% | 0.94 | no |
| `core0.cubecore` | `FIXP` | 61 | 9.420 | 6.422 | 33.7% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 38 | 9.336 | 10.482 | 49.3% | 0.92 | no |
| `core0.cubecore` | `MTE2` | 13 | 3.373 | 0.000 | 0.0% | 0.86 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.241 | 1.853 | 88.5% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 8.487 | 45.5% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.330 | 1.708 | 83.8% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 7.645 | 42.9% | 0.98 | no |
| `core1.cubecore` | `CUBE` | 78 | 22.576 | 4.438 | 14.9% | 0.95 | no |
| `core1.cubecore` | `FIXP` | 59 | 11.755 | 2.808 | 14.0% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 48 | 3.440 | 8.926 | 63.1% | 0.91 | no |
| `core1.cubecore` | `MTE2` | 17 | 2.259 | 0.986 | 16.7% | 0.78 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.741 | 90.8% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.504 | 42.4% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.573 | 90.3% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 75 | 22.265 | 3.904 | 12.6% | 0.95 | no |
| `core2.cubecore` | `FIXP` | 55 | 6.114 | 4.264 | 29.2% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 52 | 10.314 | 12.022 | 47.6% | 0.94 | no |
| `core2.cubecore` | `MTE2` | 15 | 3.912 | 0.000 | 0.0% | 0.94 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.754 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.924 | 43.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 1.596 | 91.3% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 85 | 26.906 | 4.276 | 13.0% | 0.94 | no |
| `core3.cubecore` | `FIXP` | 75 | 10.824 | 2.173 | 10.2% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 48 | 3.790 | 7.689 | 47.3% | 0.95 | no |
| `core3.cubecore` | `MTE2` | 17 | 3.425 | 5.265 | 45.3% | 0.89 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.758 | 95.5% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 8.286 | 44.8% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 1.569 | 95.0% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 1.00 | no |
| `core4.cubecore` | `CUBE` | 88 | 29.020 | 4.802 | 12.7% | 0.95 | no |
| `core4.cubecore` | `FIXP` | 73 | 10.779 | 5.538 | 25.4% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 50 | 1.910 | 5.926 | 68.7% | 0.91 | no |
| `core4.cubecore` | `MTE2` | 14 | 3.990 | 0.000 | 0.0% | 0.85 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 1.752 | 95.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 7.985 | 44.0% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.088 | 1.546 | 94.6% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 75 | 29.009 | 4.230 | 12.0% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 63 | 7.817 | 5.284 | 31.2% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 46 | 9.530 | 8.669 | 45.3% | 0.92 | no |
| `core5.cubecore` | `MTE2` | 15 | 4.104 | 0.001 | 0.0% | 0.88 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.157 | 1.736 | 91.7% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 100 | 10.158 | 7.409 | 42.1% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 1.479 | 90.9% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |

