# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E38/trace.json.gz` (`sha256: f61227abd066bbfd...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E38/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2257` | **含源码行号**: `1735` | **累计 WAIT**: `237.384 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1735/2257 (76.9%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:304` | 75 | 51.072 | 21.5% | 0.6810 | 0.6861 | 0.6861 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:299` | 75 | 45.844 | 19.3% | 0.6112 | 0.6121 | 0.6121 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:214` | 28 | 17.148 | 7.2% | 0.6124 | 1.3496 | 1.4533 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:220` | 32 | 15.057 | 6.3% | 0.4705 | 1.4942 | 2.3345 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:192` | 22 | 13.267 | 5.6% | 0.6030 | 1.3012 | 1.5030 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:210` | 20 | 12.745 | 5.4% | 0.6372 | 1.2868 | 3.2345 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:205` | 41 | 11.172 | 4.7% | 0.2725 | 0.6800 | 0.9061 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:201` | 10 | 10.144 | 4.3% | 1.0144 | 2.6165 | 3.1521 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:337` | 6 | 8.468 | 3.6% | 1.4114 | 1.4735 | 1.4994 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 8.179 | 3.5% | 0.1278 | 0.1464 | 1.5085 | - |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:310` | 80 | 7.661 | 3.2% | 0.0958 | 0.0958 | 0.0958 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:196` | 13 | 6.945 | 2.9% | 0.5342 | 1.2704 | 1.6097 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:331` | 6 | 5.899 | 2.5% | 0.9831 | 1.2041 | 1.2085 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:147` | 4 | 3.910 | 1.6% | 0.9776 | 1.8562 | 2.0406 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:315` | 80 | 3.375 | 1.4% | 0.0422 | 0.0485 | 0.0485 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:150` | 2 | 3.164 | 1.3% | 1.5821 | 2.3531 | 2.4388 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:174` | 4 | 2.863 | 1.2% | 0.7158 | 1.6351 | 1.7927 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:238` | 6 | 2.016 | 0.8% | 0.3360 | 0.3367 | 0.3370 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:193` | 31 | 1.691 | 0.7% | 0.0545 | 0.2758 | 1.1055 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:155` | 3 | 1.400 | 0.6% | 0.4667 | 0.9413 | 1.0018 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 223 | 68.585 | 0.3076 | 0.3228 | 0.5818 | - |
| `VECTOR` | `VF` | `tl_kernel.asc:305` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `VECTOR` | `VF` | `tl_kernel.asc:300` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:190` | 18 | 15.755 | 0.8753 | 1.6576 | 2.9321 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:226` | 34 | 13.846 | 0.4072 | 1.0078 | 1.1818 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:197` | 13 | 13.661 | 1.0508 | 1.9011 | 1.9909 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + 10240)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:198` | 33 | 12.110 | 0.3670 | 0.6965 | 1.6085 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a), ((__cb__ bfloa` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:207` | 44 | 11.810 | 0.2684 | 0.5484 | 0.7042 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:203` | 27 | 11.690 | 0.4330 | 0.8714 | 1.1467 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:216` | 24 | 11.501 | 0.4792 | 1.0326 | 1.3145 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a), ((__cb__ bfloa` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:194` | 32 | 10.773 | 0.3366 | 0.7359 | 1.1533 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:222` | 20 | 10.678 | 0.5339 | 1.1665 | 1.5091 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:211` | 17 | 10.645 | 0.6262 | 1.0816 | 1.2745 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:215` | 13 | 9.456 | 0.7274 | 1.5081 | 1.5267 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + 10240)` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:161` | 10 | 3.117 | 0.3117 | 0.5529 | 0.6091 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:144` | 3 | 3.111 | 1.0370 | 1.7790 | 1.8721 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:165` | 4 | 3.102 | 0.7756 | 1.0106 | 1.0279 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:148` | 5 | 2.781 | 0.5562 | 1.1457 | 1.2436 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 1) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:151` | 1 | 2.754 | 2.7539 | 2.7539 | 2.7539 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + 10240)` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:157` | 7 | 2.569 | 0.3670 | 0.7654 | 0.8976 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 34 | 7.210 | 3.168 | 30.5% | 0.92 | no |
| `core0.cubecore` | `FIXP` | 84 | 9.678 | 4.624 | 32.3% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 33 | 5.884 | 5.719 | 34.1% | 0.90 | no |
| `core0.cubecore` | `MTE2` | 8 | 3.111 | 0.001 | 0.0% | 0.79 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.177 | 1.499 | 89.4% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 4.097 | 28.7% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.179 | 1.331 | 88.2% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 4.082 | 28.6% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 42 | 8.758 | 6.110 | 31.9% | 0.94 | no |
| `core1.cubecore` | `FIXP` | 66 | 10.043 | 6.992 | 27.1% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 52 | 5.369 | 6.218 | 53.6% | 0.94 | no |
| `core1.cubecore` | `MTE2` | 9 | 3.053 | 0.001 | 0.0% | 0.85 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.393 | 88.8% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 99 | 10.158 | 10.885 | 51.7% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.150 | 87.2% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 10.714 | 56.5% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 41 | 11.900 | 6.301 | 25.1% | 0.94 | no |
| `core2.cubecore` | `FIXP` | 83 | 10.804 | 9.407 | 34.3% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 49 | 4.351 | 4.846 | 52.6% | 0.95 | no |
| `core2.cubecore` | `MTE2` | 11 | 2.887 | 0.001 | 0.0% | 0.85 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.393 | 95.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 99 | 10.183 | 10.910 | 51.7% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 1.177 | 88.6% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 10.714 | 56.5% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 39 | 11.638 | 1.604 | 9.0% | 0.93 | no |
| `core3.cubecore` | `FIXP` | 78 | 7.941 | 5.431 | 24.0% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 39 | 3.289 | 5.712 | 63.4% | 0.88 | no |
| `core3.cubecore` | `MTE2` | 9 | 4.221 | 0.001 | 0.0% | 0.89 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.396 | 94.5% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 99 | 10.197 | 10.882 | 51.6% | 0.99 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 1.210 | 93.7% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 10.714 | 56.5% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 37 | 6.468 | 5.892 | 35.4% | 0.93 | no |
| `core4.cubecore` | `FIXP` | 76 | 9.918 | 8.533 | 33.6% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 43 | 5.090 | 3.113 | 22.9% | 0.93 | no |
| `core4.cubecore` | `MTE2` | 15 | 2.119 | 0.006 | 0.3% | 0.89 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.090 | 1.393 | 93.9% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 99 | 10.158 | 10.885 | 51.7% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.090 | 1.175 | 92.9% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.221 | 10.714 | 56.5% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 36 | 7.962 | 4.186 | 30.1% | 0.94 | no |
| `core5.cubecore` | `FIXP` | 88 | 9.316 | 8.873 | 26.6% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 46 | 3.376 | 8.810 | 55.2% | 0.94 | no |
| `core5.cubecore` | `MTE2` | 14 | 3.474 | 0.001 | 0.0% | 0.86 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 1.393 | 89.9% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 99 | 10.158 | 10.885 | 51.7% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.148 | 1.192 | 89.0% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 99 | 10.742 | 10.649 | 49.7% | 0.99 | no |

