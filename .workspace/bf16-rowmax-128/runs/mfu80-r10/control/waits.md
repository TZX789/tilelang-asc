# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r10/control/trace.json.gz` (`sha256: 9abc7376a2e5b3f0...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r10/control/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2881` | **含源码行号**: `2864` | **累计 WAIT**: `299.307 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 2864/2881 (99.4%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:264` | 86 | 60.251 | 20.1% | 0.7006 | 0.7273 | 1.2188 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:301` | 82 | 50.084 | 16.7% | 0.6108 | 1.1092 | 1.2285 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:259` | 95 | 44.454 | 14.8% | 0.4679 | 0.6497 | 1.2594 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:129` | 39 | 21.559 | 7.2% | 0.5528 | 1.3801 | 2.1824 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:160` | 50 | 16.861 | 5.6% | 0.3372 | 1.0660 | 1.2824 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:201` | 36 | 16.033 | 5.4% | 0.4454 | 1.0538 | 1.0976 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:207` | 52 | 13.527 | 4.5% | 0.2601 | 1.0005 | 1.1473 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:313` | 6 | 10.784 | 3.6% | 1.7973 | 1.8505 | 1.8642 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:293` | 93 | 10.572 | 3.5% | 0.1137 | 1.0829 | 1.0945 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:135` | 13 | 10.455 | 3.5% | 0.8042 | 1.4182 | 1.9455 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:269` | 96 | 8.301 | 2.8% | 0.0865 | 0.1036 | 0.1036 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:186` | 12 | 7.442 | 2.5% | 0.6202 | 2.7804 | 3.5158 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:132` | 14 | 6.162 | 2.1% | 0.4401 | 1.4449 | 1.4697 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:323` | 5 | 4.512 | 1.5% | 0.9023 | 1.1559 | 1.2273 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:285` | 95 | 3.668 | 1.2% | 0.0386 | 0.0436 | 0.0436 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:167` | 2 | 3.216 | 1.1% | 1.6082 | 3.0545 | 3.2152 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:171` | 8 | 3.139 | 1.1% | 0.3924 | 1.8981 | 2.6727 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:145` | 5 | 2.800 | 0.9% | 0.5600 | 0.8728 | 0.8909 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:327` | 6 | 1.799 | 0.6% | 0.2999 | 0.3603 | 0.3606 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:224` | 6 | 1.701 | 0.6% | 0.2834 | 0.3124 | 0.3248 | `asc_sync_intra_wait(PIPE_FIX, 17);` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:303` | 71 | 45.728 | 0.6441 | 0.9703 | 1.0370 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `VECTOR` | `VF` | `tl_kernel.asc:286` | 95 | 38.939 | 0.4099 | 0.9111 | 0.9164 | `kernel_kernel_simd_vf_1_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:187` | 31 | 31.927 | 1.0299 | 2.4758 | 4.6545 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:162` | 53 | 31.672 | 0.5976 | 1.1973 | 2.6733 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 29 | 30.964 | 1.0677 | 3.1441 | 5.3812 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `VECTOR` | `VF` | `tl_kernel.asc:260` | 95 | 30.074 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:190` | 30 | 26.417 | 0.8806 | 1.8295 | 1.8939 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:124` | 34 | 23.035 | 0.6775 | 1.3766 | 1.8576 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `CUBE` | `MMAD` | `tl_kernel.asc:191` | 55 | 22.486 | 0.4088 | 0.8872 | 3.6121 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `VECTOR` | `VF` | `tl_kernel.asc:271` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:199` | 19 | 17.269 | 0.9089 | 1.8139 | 3.5103 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:158` | 48 | 14.204 | 0.2959 | 2.0013 | 3.5279 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:180` | 5 | 13.141 | 2.6281 | 3.4445 | 3.5242 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:169` | 7 | 9.985 | 1.4265 | 2.9062 | 3.2164 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:137` | 13 | 7.308 | 0.5622 | 1.3127 | 1.9455 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:133` | 14 | 6.347 | 0.4533 | 1.1191 | 1.4709 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:146` | 3 | 5.967 | 1.9889 | 3.4809 | 3.6515 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:210` | 56 | 5.634 | 0.1006 | 0.1006 | 0.1006 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `VECTOR` | `VF` | `tl_kernel.asc:295` | 16 | 5.081 | 0.3176 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_1_3(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `VECTOR` | `VF` | `tl_kernel.asc:266` | 16 | 5.062 | 0.3164 | 0.3164 | 0.3164 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 69 | 20.808 | 13.255 | 29.9% | 0.94 | no |
| `core0.cubecore` | `FIXP` | 100 | 9.060 | 3.529 | 28.0% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 82 | 9.523 | 10.279 | 51.9% | 0.94 | no |
| `core0.cubecore` | `MTE2` | 12 | 4.612 | 0.000 | 0.0% | 0.91 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.178 | 1.864 | 91.3% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 95 | 18.391 | 9.606 | 34.3% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.256 | 1.228 | 82.8% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 152 | 10.143 | 14.340 | 32.6% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 66 | 18.131 | 3.379 | 15.7% | 0.96 | no |
| `core1.cubecore` | `FIXP` | 63 | 10.890 | 4.699 | 25.2% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 60 | 8.926 | 3.738 | 19.1% | 0.93 | no |
| `core1.cubecore` | `MTE2` | 13 | 2.899 | 0.000 | 0.0% | 0.93 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.764 | 90.9% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.524 | 42.5% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.168 | 1.184 | 87.6% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 163 | 15.997 | 25.529 | 61.4% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 68 | 25.758 | 4.173 | 13.9% | 0.97 | no |
| `core2.cubecore` | `FIXP` | 57 | 4.433 | 6.514 | 47.8% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 69 | 10.747 | 6.004 | 32.3% | 0.96 | no |
| `core2.cubecore` | `MTE2` | 19 | 4.137 | 0.000 | 0.0% | 0.95 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.793 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.726 | 43.1% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.181 | 1.230 | 87.2% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 161 | 14.947 | 22.136 | 56.4% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 89 | 21.588 | 5.079 | 17.4% | 0.95 | no |
| `core3.cubecore` | `FIXP` | 59 | 8.812 | 11.601 | 42.7% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 47 | 10.185 | 3.526 | 24.0% | 0.93 | no |
| `core3.cubecore` | `MTE2` | 17 | 4.536 | 0.002 | 0.0% | 0.91 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.782 | 95.6% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 7.683 | 42.9% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 2 | 0.232 | 0.361 | 60.8% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 156 | 13.106 | 29.320 | 69.0% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 78 | 22.495 | 3.794 | 14.4% | 0.95 | no |
| `core4.cubecore` | `FIXP` | 73 | 7.965 | 7.042 | 37.7% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 44 | 7.111 | 4.605 | 31.7% | 0.93 | no |
| `core4.cubecore` | `MTE2` | 15 | 3.534 | 0.004 | 0.1% | 0.95 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 1.772 | 95.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 8.022 | 44.1% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.233 | 1.104 | 82.6% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 159 | 10.633 | 20.398 | 59.5% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 73 | 23.566 | 1.349 | 5.4% | 0.96 | no |
| `core5.cubecore` | `FIXP` | 59 | 9.669 | 5.204 | 29.2% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 63 | 9.359 | 7.104 | 33.6% | 0.92 | no |
| `core5.cubecore` | `MTE2` | 21 | 3.316 | 0.004 | 0.1% | 0.94 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 1.809 | 92.0% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 100 | 10.158 | 7.561 | 42.6% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.150 | 1.204 | 88.9% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 150 | 11.506 | 17.484 | 39.2% | 0.99 | no |

