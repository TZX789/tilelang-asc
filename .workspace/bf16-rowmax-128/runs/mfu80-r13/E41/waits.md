# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E41/trace.json.gz` (`sha256: 357ed3aff92a9092...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E41/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `1786` | **含源码行号**: `1511` | **累计 WAIT**: `426.026 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1511/1786 (84.6%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:345` | 50 | 63.395 | 14.9% | 1.2679 | 1.8527 | 2.3764 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:350` | 50 | 62.547 | 14.7% | 1.2509 | 2.3654 | 2.5933 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:214` | 81 | 57.504 | 13.5% | 0.7099 | 1.3230 | 1.4261 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:220` | 79 | 54.456 | 12.8% | 0.6893 | 1.4179 | 2.4412 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:212` | 31 | 30.415 | 7.1% | 0.9811 | 2.6382 | 2.6539 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 20 | 26.376 | 6.2% | 1.3188 | 1.9108 | 2.3230 | - |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:401` | 6 | 25.814 | 6.1% | 4.3023 | 4.4774 | 4.5485 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:391` | 6 | 20.836 | 4.9% | 3.4726 | 4.1848 | 4.4861 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:178` | 17 | 13.939 | 3.3% | 0.8199 | 1.3548 | 1.5012 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:184` | 16 | 13.336 | 3.1% | 0.8335 | 1.4673 | 1.4782 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:226` | 29 | 13.088 | 3.1% | 0.4513 | 2.6657 | 3.7182 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_1 & 1) ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:176` | 9 | 10.908 | 2.6% | 1.2121 | 1.4800 | 1.4861 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:206` | 2 | 9.064 | 2.1% | 4.5321 | 8.6099 | 9.0630 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:190` | 5 | 7.075 | 1.7% | 1.4150 | 2.6473 | 2.9467 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_1 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:395` | 6 | 5.007 | 1.2% | 0.8344 | 1.0074 | 1.0103 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:375` | 5 | 3.655 | 0.9% | 0.7309 | 0.7327 | 0.7333 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:380` | 5 | 2.832 | 0.7% | 0.5663 | 0.5670 | 0.5673 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:293` | 6 | 2.105 | 0.5% | 0.3508 | 0.3547 | 0.3564 | `asc_sync_intra_wait(PIPE_FIX, 0);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:300` | 5 | 1.645 | 0.4% | 0.3290 | 0.4109 | 0.4109 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:359` | 1 | 0.710 | 0.2% | 0.7097 | 0.7097 | 0.7097 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `MMAD` | `tl_kernel.asc:221` | 68 | 52.217 | 0.7679 | 1.3503 | 2.4661 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:215` | 92 | 51.980 | 0.5650 | 1.2994 | 1.3552 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b), ((__cbuf__ bfloat16_t*)buf_dy` |
| `VECTOR` | `VF` | `<no-debug-info>` | 122 | 41.294 | 0.3385 | 0.3673 | 0.3982 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:222` | 90 | 36.688 | 0.4076 | 1.2076 | 1.3788 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_1 * 1024` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:232` | 43 | 33.975 | 0.7901 | 1.2535 | 1.2921 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:228` | 36 | 25.242 | 0.7012 | 1.3235 | 1.3630 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:208` | 13 | 23.433 | 1.8026 | 4.0067 | 4.0321 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `CUBE` | `MMAD` | `tl_kernel.asc:185` | 13 | 13.256 | 1.0197 | 1.4613 | 1.4679 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:186` | 18 | 10.126 | 0.5626 | 1.4496 | 1.5279 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part * 10240)` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:192` | 7 | 6.947 | 0.9925 | 1.4602 | 1.4679 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:179` | 19 | 6.319 | 0.3326 | 1.3194 | 1.3303 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b), ((__cbuf__ bfloat16_t*)buf_dy` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:172` | 3 | 3.588 | 1.1962 | 1.4896 | 1.4927 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:281` | 5 | 3.125 | 0.6250 | 0.6872 | 0.7048 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:196` | 9 | 2.074 | 0.2304 | 0.2699 | 0.2770 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:276` | 9 | 1.799 | 0.1999 | 0.2067 | 0.2067 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_3 * 1024` |
| `VECTOR` | `VF` | `tl_kernel.asc:381` | 5 | 1.649 | 0.3298 | 0.3338 | 0.3352 | `kernel_kernel_simd_vf_4_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `<no-debug-info>` | 11 | 1.541 | 0.1401 | 0.2494 | 0.3188 | - |
| `VECTOR` | `VF` | `tl_kernel.asc:376` | 5 | 1.336 | 0.2672 | 0.2722 | 0.2739 | `kernel_kernel_simd_vf_4(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:285` | 5 | 1.085 | 0.2170 | 0.2170 | 0.2170 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:275` | 5 | 0.901 | 0.1802 | 0.1976 | 0.1976 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 74 | 23.576 | 13.338 | 36.1% | 0.96 | no |
| `core0.cubecore` | `FIXP` | 56 | 10.017 | 7.442 | 25.9% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 82 | 6.415 | 24.849 | 56.0% | 0.96 | no |
| `core0.cubecore` | `MTE2` | 12 | 3.588 | 0.002 | 0.0% | 0.91 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.180 | 4.548 | 96.2% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 37 | 4.036 | 14.049 | 77.6% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.179 | 4.487 | 96.2% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 38 | 4.067 | 13.681 | 77.0% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 81 | 21.579 | 11.918 | 35.6% | 0.96 | no |
| `core1.cubecore` | `FIXP` | 61 | 11.167 | 4.387 | 24.3% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 73 | 18.459 | 17.079 | 48.0% | 0.96 | no |
| `core1.cubecore` | `MTE2` | 9 | 4.899 | 0.000 | 0.0% | 0.88 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.319 | 4.253 | 93.0% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 37 | 4.036 | 13.085 | 76.4% | 0.98 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.168 | 4.270 | 96.2% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 38 | 3.288 | 13.335 | 80.2% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 72 | 16.530 | 13.901 | 45.7% | 0.96 | no |
| `core2.cubecore` | `FIXP` | 57 | 16.348 | 4.369 | 19.8% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 75 | 11.431 | 22.692 | 66.5% | 0.96 | no |
| `core2.cubecore` | `MTE2` | 6 | 2.093 | 0.000 | 0.0% | 0.48 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.071 | 4.238 | 98.3% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 37 | 4.036 | 12.745 | 75.9% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.152 | 4.264 | 96.6% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 38 | 3.266 | 13.457 | 80.4% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 71 | 18.360 | 11.442 | 27.6% | 0.96 | no |
| `core3.cubecore` | `FIXP` | 48 | 14.381 | 4.094 | 13.0% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 76 | 5.241 | 15.302 | 74.4% | 0.93 | no |
| `core3.cubecore` | `MTE2` | 11 | 6.019 | 9.063 | 51.1% | 0.88 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 4.264 | 98.1% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 37 | 4.030 | 13.281 | 76.7% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 4.275 | 98.1% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 38 | 3.288 | 13.845 | 80.8% | 1.00 | no |
| `core4.cubecore` | `CUBE` | 74 | 14.604 | 10.164 | 41.0% | 0.96 | no |
| `core4.cubecore` | `FIXP` | 63 | 5.582 | 0.378 | 6.3% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 75 | 12.839 | 14.813 | 47.0% | 0.96 | no |
| `core4.cubecore` | `MTE2` | 7 | 3.324 | 0.000 | 0.0% | 0.89 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.090 | 4.262 | 97.9% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 37 | 4.036 | 13.282 | 76.7% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.090 | 4.280 | 98.0% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 38 | 3.288 | 13.138 | 79.9% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 75 | 20.532 | 7.092 | 25.7% | 0.96 | no |
| `core5.cubecore` | `FIXP` | 57 | 15.948 | 1.702 | 6.1% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 80 | 4.202 | 20.186 | 65.6% | 0.96 | no |
| `core5.cubecore` | `MTE2` | 11 | 7.702 | 0.001 | 0.0% | 0.87 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.157 | 4.248 | 96.4% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 37 | 4.036 | 12.985 | 76.2% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.149 | 4.266 | 96.6% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 38 | 3.288 | 13.276 | 80.1% | 0.99 | no |

