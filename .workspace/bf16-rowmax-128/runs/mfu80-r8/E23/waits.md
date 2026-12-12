# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r8/E23/trace.json.gz` (`sha256: 6c5aaf24eebad8bb...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r8/E23/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `3161` | **含源码行号**: `3161` | **累计 WAIT**: `468.613 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:235` | 176 | 103.582 | 22.1% | 0.5885 | 1.2508 | 3.5036 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:216` | 118 | 91.161 | 19.4% | 0.7726 | 2.0831 | 3.6412 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:221` | 153 | 87.634 | 18.7% | 0.5728 | 1.2605 | 1.2958 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:227` | 187 | 31.190 | 6.7% | 0.1668 | 1.0476 | 1.1933 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:128` | 39 | 25.626 | 5.5% | 0.6571 | 1.3257 | 1.6145 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:142` | 60 | 25.437 | 5.4% | 0.4239 | 0.8963 | 2.1097 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 16)` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:99` | 33 | 24.380 | 5.2% | 0.7388 | 1.4469 | 2.4685 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:153` | 58 | 24.281 | 5.2% | 0.4186 | 1.5084 | 3.4321 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:156` | 17 | 15.055 | 3.2% | 0.8856 | 3.4821 | 3.7376 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:105` | 8 | 7.256 | 1.6% | 0.9070 | 2.3108 | 2.7964 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:163` | 3 | 6.625 | 1.4% | 2.2083 | 4.4781 | 4.7697 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 18)` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:171` | 8 | 6.435 | 1.4% | 0.8044 | 2.6103 | 2.8739 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 16)` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:111` | 13 | 5.270 | 1.1% | 0.4054 | 1.8189 | 2.3073 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:245` | 4 | 3.646 | 0.8% | 0.9115 | 1.1619 | 1.2152 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:249` | 12 | 3.536 | 0.8% | 0.2946 | 0.3533 | 0.3533 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:134` | 15 | 3.312 | 0.7% | 0.2208 | 0.9892 | 3.2945 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 18)` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:172` | 8 | 2.928 | 0.6% | 0.3660 | 1.8980 | 2.9194 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:190` | 6 | 1.049 | 0.2% | 0.1748 | 0.1823 | 0.1855 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:143` | 60 | 0.073 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_version_counter_2 & 1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:125` | 36 | 0.044 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:237` | 138 | 85.848 | 0.6221 | 1.1510 | 1.2297 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:223` | 156 | 72.119 | 0.4623 | 1.1042 | 1.1491 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:157` | 64 | 47.091 | 0.7358 | 1.6235 | 1.8921 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `VECTOR` | `VF` | `tl_kernel.asc:218` | 30 | 32.064 | 1.0688 | 1.1100 | 1.1915 | `kernel_kernel_simd_vf_0(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:129` | 28 | 31.008 | 1.1074 | 2.3049 | 2.4436 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:94` | 41 | 30.914 | 0.7540 | 1.1297 | 2.4952 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:126` | 41 | 27.905 | 0.6806 | 3.3273 | 7.7491 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:175` | 34 | 25.294 | 0.7439 | 1.2371 | 1.4182 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `VECTOR` | `VF` | `tl_kernel.asc:229` | 30 | 24.419 | 0.8140 | 1.1086 | 1.3558 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:146` | 30 | 22.955 | 0.7652 | 1.0897 | 2.5255 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `CUBE` | `MMAD` | `tl_kernel.asc:106` | 8 | 11.851 | 1.4814 | 2.8478 | 2.8588 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:103` | 9 | 10.495 | 1.1661 | 2.9036 | 2.9121 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:112` | 15 | 8.844 | 0.5896 | 2.8376 | 2.8915 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:115` | 22 | 8.456 | 0.3844 | 0.8351 | 2.0406 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:167` | 7 | 5.250 | 0.7500 | 0.9438 | 0.9891 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:138` | 4 | 4.424 | 1.1061 | 1.6777 | 1.7430 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:154` | 73 | 4.159 | 0.0570 | 0.0570 | 0.0570 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:251` | 10 | 2.380 | 0.2380 | 0.3340 | 0.3455 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:247` | 2 | 0.482 | 0.2409 | 0.3099 | 0.3176 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[((((int32_t)block_idx) * ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:78` | 1 | 0.187 | 0.1867 | 0.1867 | 0.1867 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 131072), (&(gm_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 97 | 20.307 | 7.269 | 18.3% | 0.97 | no |
| `core0.cubecore` | `FIXP` | 83 | 9.675 | 12.346 | 26.7% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 85 | 19.339 | 9.791 | 23.7% | 0.96 | no |
| `core0.cubecore` | `MTE2` | 23 | 5.321 | 0.000 | 0.0% | 0.93 | no |
| `core0.veccore0` | `MTE3` | 3 | 0.164 | 1.216 | 88.1% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 149 | 26.078 | 39.925 | 47.1% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 2 | 0.318 | 0.001 | 0.4% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 141 | 30.404 | 32.790 | 40.1% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 70 | 18.806 | 6.405 | 19.3% | 0.97 | no |
| `core1.cubecore` | `FIXP` | 61 | 7.796 | 0.193 | 2.4% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 66 | 7.151 | 7.099 | 41.0% | 0.93 | no |
| `core1.cubecore` | `MTE2` | 12 | 5.303 | 0.002 | 0.1% | 0.81 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.287 | 0.353 | 55.2% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 126 | 19.439 | 19.648 | 43.2% | 0.98 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.345 | 1.122 | 76.5% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 134 | 12.415 | 20.514 | 62.2% | 0.98 | no |
| `core2.cubecore` | `CUBE` | 58 | 10.510 | 5.357 | 23.8% | 0.96 | no |
| `core2.cubecore` | `FIXP` | 63 | 6.533 | 3.498 | 34.8% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 70 | 6.379 | 5.066 | 36.6% | 0.94 | no |
| `core2.cubecore` | `MTE2` | 19 | 3.401 | 0.002 | 0.1% | 0.93 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.084 | 0.353 | 80.9% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 139 | 10.075 | 28.930 | 52.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.228 | 1.156 | 83.5% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 138 | 18.872 | 24.532 | 56.2% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 52 | 14.052 | 9.861 | 27.0% | 0.97 | no |
| `core3.cubecore` | `FIXP` | 78 | 11.255 | 11.309 | 50.1% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 70 | 8.945 | 10.807 | 44.6% | 0.94 | no |
| `core3.cubecore` | `MTE2` | 24 | 5.664 | 0.000 | 0.0% | 0.94 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.096 | 0.353 | 78.7% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 148 | 7.666 | 21.033 | 73.2% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 2 | 0.276 | 0.353 | 56.2% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 148 | 14.971 | 31.921 | 48.9% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 59 | 17.915 | 10.185 | 25.2% | 0.97 | no |
| `core4.cubecore` | `FIXP` | 104 | 10.447 | 6.844 | 35.7% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 73 | 3.646 | 9.574 | 55.8% | 0.95 | no |
| `core4.cubecore` | `MTE2` | 23 | 5.341 | 0.002 | 0.1% | 0.95 | no |
| `core4.veccore0` | `MTE3` | 3 | 0.320 | 1.213 | 79.1% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 136 | 15.859 | 18.039 | 53.2% | 0.98 | no |
| `core4.veccore1` | `MTE3` | 2 | 0.156 | 0.353 | 69.3% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 145 | 8.658 | 22.759 | 72.3% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 62 | 16.815 | 8.873 | 25.2% | 0.97 | no |
| `core5.cubecore` | `FIXP` | 101 | 12.219 | 11.724 | 42.2% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 75 | 5.942 | 11.656 | 53.0% | 0.94 | no |
| `core5.cubecore` | `MTE2` | 24 | 6.071 | 0.000 | 0.0% | 0.94 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.268 | 0.353 | 56.9% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 137 | 26.658 | 18.991 | 29.6% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 2 | 0.320 | 0.353 | 52.5% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 140 | 23.355 | 34.484 | 45.4% | 0.98 | no |

