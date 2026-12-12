# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r2/diagnostic/OPPROF_20261212112141_ZJLJXVRQKRQPDLOE/trace.json` (`sha256: 0f66f8e275fa1456...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r2/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `3811` | **含源码行号**: `3811` | **累计 WAIT**: `645.308 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:198` | 123 | 141.116 | 21.9% | 1.1473 | 1.7842 | 4.7200 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:99` | 35 | 96.179 | 14.9% | 2.7480 | 6.8334 | 14.0042 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0a_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:95` | 53 | 86.532 | 13.4% | 1.6327 | 3.1274 | 5.1594 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0a_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:82` | 51 | 54.282 | 8.4% | 1.0643 | 1.3482 | 1.4109 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:89` | 83 | 41.056 | 6.4% | 0.4946 | 1.5667 | 2.5830 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0a_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:209` | 192 | 35.462 | 5.5% | 0.1847 | 0.2279 | 0.2279 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:217` | 179 | 31.425 | 4.9% | 0.1756 | 1.7299 | 3.6491 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:118` | 12 | 30.095 | 4.7% | 2.5079 | 10.8288 | 17.6558 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 2))` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:117` | 6 | 28.106 | 4.4% | 4.6843 | 9.8683 | 10.0285 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 18)` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:148` | 3 | 20.067 | 3.1% | 6.6889 | 9.8604 | 10.0952 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 2))` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:203` | 182 | 19.456 | 3.0% | 0.1069 | 1.1289 | 1.2479 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:227` | 11 | 18.575 | 2.9% | 1.6886 | 1.8400 | 1.8400 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:155` | 32 | 15.565 | 2.4% | 0.4864 | 2.5936 | 2.6261 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 16)` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:76` | 12 | 13.366 | 2.1% | 1.1138 | 6.3353 | 10.0939 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((n_tile & 3)));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:111` | 10 | 4.502 | 0.7% | 0.4502 | 1.1827 | 1.4412 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0a_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:136` | 4 | 4.448 | 0.7% | 1.1121 | 1.4828 | 1.4988 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0a_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:140` | 1 | 3.555 | 0.6% | 3.5545 | 3.5545 | 3.5545 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0a_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:231` | 11 | 0.562 | 0.1% | 0.0511 | 0.2758 | 0.2758 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:172` | 3 | 0.538 | 0.1% | 0.1794 | 0.1794 | 0.1794 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:85` | 140 | 0.170 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0a_version_count` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `MMAD` | `tl_kernel.asc:100` | 61 | 96.940 | 1.5892 | 2.6200 | 4.8921 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + ((l0a_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:90` | 70 | 90.808 | 1.2973 | 3.6656 | 10.3152 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + ((l0a_version_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:97` | 46 | 70.950 | 1.5424 | 3.7762 | 6.2000 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0a_version_counter_1 & 1) ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:80` | 80 | 51.982 | 0.6498 | 1.3242 | 1.3727 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:78` | 35 | 50.034 | 1.4295 | 3.7727 | 4.1739 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((n_tile & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:87` | 119 | 49.497 | 0.4159 | 2.3197 | 2.5964 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0a_version_counter_1 & 1) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:211` | 158 | 49.428 | 0.3128 | 1.5880 | 1.6812 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:151` | 41 | 48.452 | 1.1817 | 1.4109 | 2.3218 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:86` | 122 | 47.757 | 0.3915 | 1.3545 | 2.4770 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + ((l0a_version_counter_1 & 1) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:121` | 17 | 34.360 | 2.0212 | 3.3595 | 5.2218 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:96` | 40 | 32.590 | 0.8148 | 3.9765 | 15.1945 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + ((l0a_version_counter_1 & 1) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:200` | 160 | 27.006 | 0.1688 | 0.1752 | 0.1752 | `kernel_kernel_simd_vf_0(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:219` | 22 | 18.202 | 0.8274 | 1.2137 | 1.2212 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:108` | 22 | 13.591 | 0.6178 | 0.7988 | 1.4158 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + ((l0a_version_counter_1 & 1) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:138` | 4 | 12.485 | 3.1214 | 4.4471 | 4.4903 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0a_version_counter_1 & 1) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:141` | 7 | 9.692 | 1.3846 | 2.9798 | 3.5545 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + ((l0a_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:112` | 3 | 8.110 | 2.7034 | 4.8255 | 5.1145 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + ((l0a_version_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:159` | 6 | 6.138 | 1.0229 | 1.5894 | 1.6388 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:129` | 8 | 5.548 | 0.6936 | 0.7727 | 0.7855 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:137` | 2 | 4.364 | 2.1818 | 2.9755 | 3.0636 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + ((l0a_version_counter_1 & 1) ` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 82 | 31.334 | 20.547 | 30.2% | 0.98 | no |
| `core0.cubecore` | `FIXP` | 71 | 9.662 | 11.819 | 31.4% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 151 | 27.807 | 25.777 | 38.9% | 0.97 | no |
| `core0.cubecore` | `MTE2` | 43 | 16.762 | 0.004 | 0.0% | 0.95 | no |
| `core0.veccore0` | `MTE3` | 3 | 0.167 | 1.633 | 90.7% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 152 | 14.612 | 15.901 | 31.3% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.321 | 1.633 | 83.6% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 156 | 5.605 | 17.981 | 41.1% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 76 | 40.450 | 31.582 | 35.1% | 0.99 | no |
| `core1.cubecore` | `FIXP` | 86 | 18.206 | 35.694 | 34.9% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 160 | 41.116 | 26.305 | 30.3% | 0.98 | no |
| `core1.cubecore` | `MTE2` | 34 | 17.298 | 13.354 | 43.5% | 0.97 | no |
| `core1.veccore0` | `MTE3` | 3 | 0.312 | 1.772 | 85.0% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 156 | 5.198 | 17.256 | 44.9% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.156 | 1.772 | 91.9% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 158 | 5.605 | 18.271 | 48.0% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 89 | 41.982 | 26.470 | 30.1% | 0.99 | no |
| `core2.cubecore` | `FIXP` | 77 | 20.872 | 26.451 | 44.0% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 157 | 53.645 | 26.131 | 27.1% | 0.99 | no |
| `core2.cubecore` | `MTE2` | 35 | 18.591 | 0.002 | 0.0% | 0.97 | no |
| `core2.veccore0` | `MTE3` | 3 | 0.294 | 1.760 | 85.7% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 158 | 5.198 | 18.538 | 48.8% | 0.99 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.166 | 1.760 | 91.4% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 156 | 5.605 | 17.004 | 44.1% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 86 | 38.607 | 28.439 | 33.6% | 0.98 | no |
| `core3.cubecore` | `FIXP` | 61 | 15.002 | 13.190 | 28.6% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 170 | 40.865 | 27.210 | 33.6% | 0.97 | no |
| `core3.cubecore` | `MTE2` | 42 | 20.128 | 0.004 | 0.0% | 0.98 | no |
| `core3.veccore0` | `MTE3` | 3 | 0.105 | 1.841 | 94.6% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 151 | 5.198 | 27.962 | 84.2% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.294 | 1.841 | 86.2% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 156 | 5.605 | 16.932 | 44.0% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 80 | 35.375 | 30.196 | 35.2% | 0.98 | no |
| `core4.cubecore` | `FIXP` | 71 | 19.070 | 7.287 | 14.9% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 164 | 37.361 | 29.398 | 35.9% | 0.98 | no |
| `core4.cubecore` | `MTE2` | 34 | 18.804 | 0.002 | 0.0% | 0.98 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.110 | 1.771 | 94.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 155 | 18.205 | 15.722 | 35.2% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.245 | 1.772 | 87.8% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 148 | 5.605 | 33.127 | 85.4% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 40 | 17.802 | 8.056 | 31.1% | 0.99 | no |
| `core5.cubecore` | `FIXP` | 23 | 11.686 | 0.005 | 0.0% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 121 | 31.522 | 10.785 | 23.9% | 0.99 | no |
| `core5.cubecore` | `MTE2` | 37 | 10.433 | 0.002 | 0.0% | 0.96 | no |
| `core5.veccore0` | `MTE3` | 3 | 0.170 | 1.306 | 88.5% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 127 | 9.715 | 11.815 | 32.7% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 2 | 0.307 | 0.276 | 47.4% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 114 | 12.589 | 16.948 | 57.3% | 0.98 | no |

