# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r4/E8/diagnostic/OPPROF_20261212141534_UYGQMTBVAFVLTKVR/trace.json` (`sha256: fdbac1efba1bbeb9...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r4/E8/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `3592` | **含源码行号**: `3592` | **累计 WAIT**: `640.763 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:202` | 133 | 129.499 | 20.2% | 0.9737 | 1.4832 | 8.1091 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:221` | 154 | 99.403 | 15.5% | 0.6455 | 1.4921 | 2.8915 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:105` | 45 | 66.672 | 10.4% | 1.4816 | 3.7416 | 6.0158 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:96` | 95 | 62.924 | 9.8% | 0.6624 | 1.7415 | 3.0248 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:102` | 47 | 60.953 | 9.5% | 1.2969 | 2.8761 | 7.1188 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:213` | 191 | 44.070 | 6.9% | 0.2307 | 0.2321 | 1.1848 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:93` | 122 | 43.021 | 6.7% | 0.3526 | 1.1099 | 3.1121 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:90` | 45 | 41.173 | 6.4% | 0.9150 | 1.4937 | 1.9430 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:152` | 3 | 19.239 | 3.0% | 6.4129 | 8.2866 | 8.4303 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 2))` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:123` | 6 | 17.973 | 2.8% | 2.9956 | 10.0982 | 11.2121 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 2))` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:207` | 181 | 13.818 | 2.2% | 0.0763 | 0.8158 | 1.0776 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:83` | 11 | 11.405 | 1.8% | 1.0369 | 4.5118 | 7.5048 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((n_tile & 3)));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:122` | 10 | 7.730 | 1.2% | 0.7730 | 3.8823 | 4.0800 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_version_counter_2 & 1) + 18)` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:116` | 19 | 6.188 | 1.0% | 0.3257 | 0.6647 | 0.8812 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:231` | 4 | 5.510 | 0.9% | 1.3776 | 1.4095 | 1.4103 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:113` | 11 | 4.676 | 0.7% | 0.4251 | 1.1064 | 1.1230 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:141` | 6 | 2.922 | 0.5% | 0.4870 | 0.7641 | 0.7861 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:131` | 12 | 1.986 | 0.3% | 0.1655 | 0.8886 | 1.9703 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:176` | 5 | 0.876 | 0.1% | 0.1752 | 0.1752 | 0.1752 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:235` | 12 | 0.564 | 0.1% | 0.0470 | 0.2758 | 0.2758 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `MMAD` | `tl_kernel.asc:97` | 74 | 74.790 | 1.0107 | 2.8211 | 3.8279 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `CUBE` | `MMAD` | `tl_kernel.asc:106` | 72 | 70.388 | 0.9776 | 2.7412 | 2.9861 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:94` | 108 | 60.182 | 0.5572 | 1.6139 | 3.0655 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:215` | 157 | 58.675 | 0.3737 | 1.2942 | 1.4152 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:103` | 44 | 55.799 | 1.2682 | 3.6109 | 5.3091 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:85` | 49 | 40.633 | 0.8293 | 1.1084 | 1.6170 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:126` | 24 | 37.438 | 1.5599 | 3.9106 | 5.6430 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:155` | 40 | 37.165 | 0.9291 | 1.7744 | 1.8164 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `VECTOR` | `VF` | `tl_kernel.asc:204` | 160 | 26.395 | 0.1650 | 0.1752 | 0.1752 | `kernel_kernel_simd_vf_0(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:223` | 22 | 14.251 | 0.6478 | 0.8489 | 0.8576 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:114` | 8 | 6.504 | 0.8130 | 1.5926 | 1.6630 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:142` | 3 | 4.587 | 1.5289 | 3.4744 | 3.8139 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:145` | 7 | 4.413 | 0.6305 | 1.3580 | 1.6655 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `VECTOR` | `VF` | `tl_kernel.asc:209` | 32 | 4.082 | 0.1276 | 0.1339 | 0.1339 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:117` | 14 | 4.081 | 0.2915 | 0.5325 | 0.7661 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:163` | 6 | 2.480 | 0.4133 | 0.6047 | 0.6406 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:134` | 4 | 2.363 | 0.5908 | 1.2112 | 1.3424 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:233` | 10 | 2.156 | 0.2156 | 0.3515 | 0.3679 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[((((int32_t)block_idx) * ` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:237` | 2 | 0.541 | 0.2703 | 0.3570 | 0.3667 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[((((int32_t)block_idx) * ` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:76` | 2 | 0.469 | 0.2345 | 0.2460 | 0.2473 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 131072), (&(gm_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 96 | 21.953 | 22.000 | 34.9% | 0.97 | no |
| `core0.cubecore` | `FIXP` | 77 | 13.622 | 6.966 | 23.9% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 112 | 25.782 | 22.190 | 27.2% | 0.96 | no |
| `core0.cubecore` | `MTE2` | 25 | 7.030 | 3.000 | 29.9% | 0.94 | no |
| `core0.veccore0` | `MTE3` | 3 | 0.166 | 1.371 | 89.2% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 148 | 14.412 | 28.416 | 66.3% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 2 | 0.332 | 0.001 | 0.4% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 146 | 14.923 | 34.067 | 55.7% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 100 | 28.944 | 31.405 | 38.3% | 0.98 | no |
| `core1.cubecore` | `FIXP` | 81 | 14.354 | 10.845 | 25.4% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 113 | 21.103 | 34.135 | 40.7% | 0.97 | no |
| `core1.cubecore` | `MTE2` | 26 | 7.821 | 0.893 | 10.2% | 0.94 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.368 | 0.001 | 0.3% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 155 | 5.062 | 26.222 | 83.7% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.153 | 1.326 | 89.6% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 151 | 5.469 | 22.921 | 80.6% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 103 | 27.561 | 27.073 | 33.0% | 0.98 | no |
| `core2.cubecore` | `FIXP` | 89 | 16.279 | 21.824 | 46.8% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 106 | 22.179 | 28.968 | 33.7% | 0.97 | no |
| `core2.cubecore` | `MTE2` | 26 | 7.888 | 7.506 | 48.7% | 0.95 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.084 | 0.001 | 1.4% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 148 | 5.062 | 26.732 | 84.0% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 2 | 0.216 | 0.001 | 0.6% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 155 | 5.605 | 26.087 | 82.2% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 94 | 38.844 | 22.001 | 21.7% | 0.98 | no |
| `core3.cubecore` | `FIXP` | 79 | 16.002 | 4.285 | 16.9% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 133 | 20.298 | 31.216 | 45.8% | 0.97 | no |
| `core3.cubecore` | `MTE2` | 24 | 7.819 | 0.000 | 0.0% | 0.96 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.139 | 0.001 | 0.9% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 155 | 5.062 | 23.971 | 82.4% | 0.99 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.258 | 1.411 | 84.5% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 148 | 18.944 | 27.758 | 59.4% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 95 | 27.875 | 27.117 | 33.4% | 0.98 | no |
| `core4.cubecore` | `FIXP` | 82 | 14.347 | 4.022 | 10.9% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 128 | 26.887 | 25.385 | 32.3% | 0.97 | no |
| `core4.cubecore` | `MTE2` | 26 | 7.627 | 0.002 | 0.0% | 0.94 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.110 | 0.001 | 1.1% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 158 | 5.062 | 15.399 | 48.0% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.331 | 1.406 | 81.0% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 159 | 5.469 | 13.905 | 49.5% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 73 | 8.494 | 6.191 | 35.5% | 0.98 | no |
| `core5.cubecore` | `FIXP` | 45 | 4.843 | 0.019 | 0.4% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 48 | 11.090 | 10.851 | 44.0% | 0.96 | no |
| `core5.cubecore` | `MTE2` | 17 | 2.917 | 0.004 | 0.1% | 0.91 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.174 | 0.276 | 61.3% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 115 | 8.490 | 21.057 | 53.0% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 2 | 0.367 | 0.276 | 42.9% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 128 | 9.844 | 20.255 | 60.5% | 0.98 | no |

