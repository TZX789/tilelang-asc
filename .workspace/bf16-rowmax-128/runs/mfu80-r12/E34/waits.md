# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r12/E34/trace.json.gz` (`sha256: cffd488ab7aca107...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r12/E34/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2763` | **含源码行号**: `2240` | **累计 WAIT**: `278.245 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 2240/2763 (81.1%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:395` | 75 | 50.318 | 18.1% | 0.6709 | 0.6709 | 0.6709 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:400` | 79 | 44.851 | 16.1% | 0.5677 | 0.7437 | 2.1636 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 22.175 | 8.0% | 0.3465 | 0.5662 | 1.7794 | - |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:273` | 6 | 16.835 | 6.0% | 2.8059 | 5.5706 | 6.5461 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(2));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:244` | 38 | 16.168 | 5.8% | 0.4255 | 0.6795 | 0.9552 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:267` | 15 | 16.021 | 5.8% | 1.0680 | 2.4018 | 2.8515 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:288` | 15 | 15.764 | 5.7% | 1.0509 | 2.1912 | 2.2370 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:311` | 28 | 14.861 | 5.3% | 0.5308 | 1.0295 | 1.3030 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:406` | 80 | 12.364 | 4.4% | 0.1545 | 0.1545 | 0.1545 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:433` | 6 | 11.824 | 4.2% | 1.9706 | 2.0197 | 2.0291 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:305` | 8 | 10.092 | 3.6% | 1.2615 | 2.6286 | 2.9182 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:427` | 6 | 8.890 | 3.2% | 1.4816 | 1.8176 | 1.8248 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:411` | 80 | 7.564 | 2.7% | 0.0945 | 0.0945 | 0.0945 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:281` | 7 | 5.207 | 1.9% | 0.7439 | 3.2588 | 4.2461 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:187` | 4 | 4.402 | 1.6% | 1.1005 | 2.4729 | 2.8018 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(2));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:181` | 2 | 4.273 | 1.5% | 2.1367 | 2.4113 | 2.4418 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(3));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:252` | 12 | 4.091 | 1.5% | 0.3409 | 1.8382 | 4.0842 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:158` | 7 | 4.039 | 1.4% | 0.5770 | 1.1610 | 1.3842 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:219` | 5 | 3.198 | 1.1% | 0.6396 | 1.4331 | 1.5424 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:166` | 3 | 2.533 | 0.9% | 0.8444 | 1.8363 | 1.9879 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 224 | 66.036 | 0.2948 | 0.3176 | 0.3176 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:291` | 30 | 32.516 | 1.0839 | 2.0481 | 2.6533 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:253` | 30 | 30.832 | 1.0277 | 2.4239 | 4.2115 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:260` | 43 | 29.379 | 0.6832 | 1.3735 | 1.5703 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `CUBE` | `MMAD` | `tl_kernel.asc:298` | 35 | 28.776 | 0.8222 | 1.6587 | 1.8655 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:282` | 14 | 25.329 | 1.8092 | 3.3147 | 3.3745 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:401` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `VECTOR` | `VF` | `tl_kernel.asc:396` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:240` | 35 | 17.259 | 0.4931 | 0.9233 | 0.9533 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:308` | 25 | 15.873 | 0.6349 | 0.9354 | 1.1715 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:247` | 45 | 15.026 | 0.3339 | 1.7373 | 2.6879 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:270` | 12 | 12.376 | 1.0314 | 2.7355 | 2.8515 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:276` | 5 | 11.537 | 2.3074 | 4.1024 | 4.3509 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:205` | 9 | 8.107 | 0.9008 | 1.8954 | 2.3267 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:174` | 10 | 7.609 | 0.7609 | 1.6538 | 2.0509 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:314` | 47 | 5.679 | 0.1208 | 0.1218 | 0.1218 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:167` | 8 | 5.569 | 0.6961 | 1.3766 | 1.5503 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:161` | 9 | 5.015 | 0.5572 | 2.2303 | 3.0921 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:196` | 6 | 4.924 | 0.8206 | 1.4929 | 1.6442 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:212` | 9 | 4.798 | 0.5331 | 0.8217 | 0.9242 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 96 | 26.084 | 2.552 | 8.9% | 1.00 | no |
| `core0.cubecore` | `FIXP` | 110 | 11.293 | 11.917 | 41.9% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 54 | 9.939 | 4.051 | 25.1% | 0.95 | no |
| `core0.cubecore` | `MTE2` | 21 | 3.225 | 0.004 | 0.1% | 0.95 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.224 | 2.029 | 90.0% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 11.481 | 53.0% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.178 | 1.881 | 91.3% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 10.694 | 51.2% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 69 | 22.848 | 2.728 | 10.7% | 0.97 | no |
| `core1.cubecore` | `FIXP` | 90 | 10.691 | 11.390 | 43.9% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 64 | 6.599 | 3.501 | 28.7% | 0.96 | no |
| `core1.cubecore` | `MTE2` | 24 | 3.519 | 0.001 | 0.0% | 0.95 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.935 | 91.7% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 9.889 | 49.3% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.732 | 91.1% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 12.536 | 60.3% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 89 | 25.388 | 5.914 | 18.9% | 0.96 | no |
| `core2.cubecore` | `FIXP` | 89 | 5.633 | 13.733 | 59.0% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 65 | 9.006 | 3.949 | 23.4% | 0.95 | no |
| `core2.cubecore` | `MTE2` | 20 | 3.485 | 0.001 | 0.0% | 0.95 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.969 | 96.5% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 10.925 | 51.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 1.776 | 92.1% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 12.536 | 60.3% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 75 | 20.510 | 3.930 | 16.1% | 0.89 | no |
| `core3.cubecore` | `FIXP` | 87 | 9.288 | 9.101 | 45.5% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 53 | 4.176 | 3.068 | 37.1% | 0.94 | no |
| `core3.cubecore` | `MTE2` | 25 | 3.389 | 0.002 | 0.1% | 0.94 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.960 | 96.0% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 9.695 | 48.7% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 1.797 | 95.7% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 12.536 | 60.3% | 1.00 | no |
| `core4.cubecore` | `CUBE` | 84 | 22.788 | 3.214 | 12.3% | 0.96 | no |
| `core4.cubecore` | `FIXP` | 71 | 7.458 | 9.025 | 44.5% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 67 | 11.298 | 6.843 | 35.4% | 0.95 | no |
| `core4.cubecore` | `MTE2` | 22 | 3.007 | 0.005 | 0.2% | 0.94 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 1.939 | 95.6% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 9.410 | 48.0% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.089 | 1.764 | 95.2% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.219 | 12.536 | 60.3% | 1.00 | no |
| `core5.cubecore` | `CUBE` | 79 | 29.969 | 4.179 | 12.2% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 87 | 12.396 | 15.047 | 45.9% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 71 | 9.356 | 4.218 | 22.0% | 0.94 | no |
| `core5.cubecore` | `MTE2` | 21 | 4.106 | 0.000 | 0.0% | 0.92 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 1.992 | 92.7% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 99 | 10.158 | 12.495 | 55.1% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 1.826 | 92.5% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.219 | 12.536 | 60.3% | 0.99 | no |

