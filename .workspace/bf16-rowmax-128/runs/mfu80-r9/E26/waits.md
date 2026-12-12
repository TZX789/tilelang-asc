# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r9/E26/trace.json.gz` (`sha256: 87f842734c106908...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r9/E26/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `726` | **含源码行号**: `726` | **累计 WAIT**: `72.429 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:235` | 38 | 18.622 | 25.7% | 0.4901 | 0.9578 | 2.4903 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:221` | 37 | 15.597 | 21.5% | 0.4215 | 0.8933 | 0.8988 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 4));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:216` | 16 | 10.047 | 13.9% | 0.6279 | 1.2917 | 1.4630 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:245` | 6 | 4.765 | 6.6% | 0.7941 | 1.2006 | 1.2006 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:125` | 12 | 4.002 | 5.5% | 0.3335 | 0.6421 | 0.7121 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:227` | 42 | 3.938 | 5.4% | 0.0938 | 0.9725 | 1.0721 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_version_counter_2 & 1) + 6));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:99` | 8 | 3.804 | 5.2% | 0.4755 | 1.4180 | 1.8667 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(n_tile));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:249` | 12 | 3.536 | 4.9% | 0.2946 | 0.3533 | 0.3533 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:114` | 5 | 2.144 | 3.0% | 0.4288 | 0.7638 | 0.7715 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:156` | 6 | 1.370 | 1.9% | 0.2284 | 1.0256 | 1.3673 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:128` | 3 | 1.115 | 1.5% | 0.3717 | 0.5852 | 0.5921 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:190` | 6 | 1.056 | 1.5% | 0.1761 | 0.1841 | 0.1855 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:111` | 2 | 0.858 | 1.2% | 0.4291 | 0.8142 | 0.8570 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:153` | 9 | 0.858 | 1.2% | 0.0953 | 0.4435 | 0.5194 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:105` | 2 | 0.616 | 0.8% | 0.3082 | 0.5850 | 0.6158 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:192` | 4 | 0.053 | 0.1% | 0.0133 | 0.0177 | 0.0188 | `asc_sync_intra_wait(PIPE_FIX, 17);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:191` | 6 | 0.007 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, 16);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:189` | 5 | 0.006 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, 0);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:193` | 3 | 0.004 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, 2);` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:194` | 3 | 0.004 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, 3);` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:223` | 33 | 15.418 | 0.4672 | 0.8024 | 0.8358 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:237` | 29 | 12.939 | 0.4462 | 0.8430 | 0.8685 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `CUBE` | `MMAD` | `tl_kernel.asc:157` | 15 | 7.965 | 0.5310 | 1.0119 | 1.1303 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `VECTOR` | `VF` | `tl_kernel.asc:229` | 6 | 6.472 | 1.0787 | 1.1259 | 1.1376 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `VECTOR` | `VF` | `tl_kernel.asc:218` | 6 | 6.136 | 1.0227 | 1.0835 | 1.0867 | `kernel_kernel_simd_vf_0(buf_dyn_shmem, epilogue_ub_version_counter_2);` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:94` | 6 | 4.639 | 0.7732 | 1.3730 | 1.4200 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + (n_tile * 32768` |
| `CUBE` | `MMAD` | `tl_kernel.asc:115` | 4 | 2.981 | 0.7453 | 1.2300 | 1.3291 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `CUBE` | `MMAD` | `tl_kernel.asc:106` | 3 | 2.362 | 0.7873 | 0.8484 | 0.8570 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:251` | 10 | 2.160 | 0.2160 | 0.3050 | 0.3145 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `CUBE` | `MMAD` | `tl_kernel.asc:129` | 4 | 2.010 | 0.5024 | 0.6210 | 0.6339 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:167` | 2 | 1.676 | 0.8382 | 0.8769 | 0.8812 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:154` | 19 | 1.627 | 0.0856 | 0.2554 | 0.4212 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:175` | 2 | 1.496 | 0.7479 | 1.1117 | 1.1521 | `asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[((epilogue_ub_versio` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:126` | 10 | 1.264 | 0.1264 | 0.4158 | 0.5194 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:103` | 1 | 0.709 | 0.7091 | 0.7091 | 0.7091 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:247` | 2 | 0.486 | 0.2430 | 0.3134 | 0.3212 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[((((int32_t)block_idx) * ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:112` | 2 | 0.114 | 0.0570 | 0.0570 | 0.0570 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:88` | 1 | 0.062 | 0.0618 | 0.0618 | 0.0618 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + 10240), ((__cbuf__ bfloat16_t` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 25 | 5.343 | 2.761 | 28.3% | 0.87 | no |
| `core0.cubecore` | `FIXP` | 23 | 1.676 | 0.208 | 11.0% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 12 | 0.823 | 2.726 | 76.7% | 0.75 | no |
| `core0.cubecore` | `MTE2` | 2 | 1.420 | 0.000 | 0.0% | 0.73 | no |
| `core0.veccore0` | `MTE3` | 3 | 0.165 | 1.202 | 87.9% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 37 | 6.347 | 8.720 | 57.8% | 0.97 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.321 | 1.202 | 78.9% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 37 | 6.262 | 2.467 | 19.8% | 0.95 | no |
| `core1.cubecore` | `CUBE` | 7 | 1.940 | 0.001 | 0.0% | 0.84 | no |
| `core1.cubecore` | `FIXP` | 6 | 0.000 | 0.187 | 99.3% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 27 | 1.232 | 1.068 | 46.3% | 0.68 | no |
| `core1.cubecore` | `MTE2` | 4 | 0.480 | 0.000 | 0.0% | 0.63 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.162 | 0.353 | 68.5% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 34 | 3.607 | 3.013 | 45.4% | 0.97 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.293 | 0.999 | 77.3% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 36 | 1.731 | 4.193 | 70.6% | 0.95 | no |
| `core2.cubecore` | `CUBE` | 8 | 1.559 | 0.001 | 0.0% | 0.92 | no |
| `core2.cubecore` | `FIXP` | 7 | 0.000 | 0.198 | 100.0% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 26 | 0.461 | 1.848 | 60.3% | 0.76 | no |
| `core2.cubecore` | `MTE2` | 4 | 1.232 | 0.001 | 0.1% | 0.78 | no |
| `core2.veccore0` | `MTE3` | 3 | 0.086 | 0.924 | 91.5% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 35 | 1.662 | 3.491 | 67.5% | 0.98 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.216 | 0.924 | 81.1% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 33 | 1.929 | 3.707 | 65.6% | 0.96 | no |
| `core3.cubecore` | `CUBE` | 14 | 1.987 | 0.001 | 0.1% | 0.79 | no |
| `core3.cubecore` | `FIXP` | 11 | 0.344 | 0.185 | 34.8% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 15 | 0.285 | 0.872 | 75.0% | 0.73 | no |
| `core3.cubecore` | `MTE2` | 2 | 0.000 | 0.002 | 100.0% | 0.76 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.247 | 0.353 | 58.8% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 34 | 1.801 | 2.409 | 57.0% | 0.95 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.287 | 0.930 | 76.4% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 36 | 3.345 | 3.853 | 53.4% | 0.94 | no |
| `core4.cubecore` | `CUBE` | 13 | 1.904 | 1.890 | 35.2% | 0.83 | no |
| `core4.cubecore` | `FIXP` | 8 | 1.152 | 0.176 | 7.1% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 16 | 0.285 | 1.321 | 63.0% | 0.64 | no |
| `core4.cubecore` | `MTE2` | 4 | 0.494 | 0.001 | 0.2% | 0.66 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.109 | 0.353 | 76.4% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 31 | 3.158 | 2.379 | 36.2% | 0.98 | no |
| `core4.veccore1` | `MTE3` | 2 | 0.285 | 0.353 | 55.3% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 34 | 4.329 | 5.110 | 42.6% | 0.94 | no |
| `core5.cubecore` | `CUBE` | 17 | 2.584 | 0.593 | 13.7% | 0.85 | no |
| `core5.cubecore` | `FIXP` | 11 | 0.000 | 0.193 | 99.4% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 14 | 0.690 | 1.689 | 70.8% | 0.71 | no |
| `core5.cubecore` | `MTE2` | 8 | 1.013 | 0.004 | 0.4% | 0.73 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.159 | 0.353 | 69.0% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 32 | 3.503 | 4.989 | 58.6% | 0.97 | no |
| `core5.veccore1` | `MTE3` | 2 | 0.315 | 0.353 | 52.9% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 33 | 3.293 | 3.874 | 39.4% | 0.94 | no |

