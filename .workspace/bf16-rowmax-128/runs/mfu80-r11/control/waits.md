# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r11/control/trace.json.gz` (`sha256: b75e66f7c5fbb1a8...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r11/control/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2887` | **含源码行号**: `2870` | **累计 WAIT**: `291.896 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 2870/2887 (99.4%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:264` | 88 | 56.388 | 19.3% | 0.6408 | 0.7273 | 1.2176 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:259` | 95 | 48.119 | 16.5% | 0.5065 | 0.6881 | 0.9103 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:301` | 82 | 36.838 | 12.6% | 0.4492 | 1.0341 | 1.1018 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:129` | 37 | 21.430 | 7.3% | 0.5792 | 1.2736 | 1.3582 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((n_tile & 3)));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:201` | 38 | 19.766 | 6.8% | 0.5202 | 1.0520 | 1.1655 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:207` | 63 | 19.057 | 6.5% | 0.3025 | 0.9218 | 1.1048 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:160` | 42 | 15.110 | 5.2% | 0.3598 | 1.0877 | 1.3533 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:132` | 14 | 14.350 | 4.9% | 1.0250 | 2.4693 | 2.6667 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:313` | 6 | 10.804 | 3.7% | 1.8006 | 1.8515 | 1.8618 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:135` | 12 | 10.140 | 3.5% | 0.8450 | 1.6749 | 2.4309 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:167` | 8 | 8.956 | 3.1% | 1.1195 | 3.0962 | 3.7055 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_2 & 1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:269` | 96 | 8.301 | 2.8% | 0.0865 | 0.1036 | 0.1036 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:145` | 6 | 4.527 | 1.6% | 0.7545 | 1.3215 | 1.4152 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:323` | 5 | 4.256 | 1.5% | 0.8512 | 1.1468 | 1.2188 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:285` | 96 | 3.680 | 1.3% | 0.0383 | 0.0436 | 0.0436 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:186` | 9 | 3.043 | 1.0% | 0.3381 | 1.7451 | 2.6564 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:171` | 7 | 3.033 | 1.0% | 0.4333 | 1.7172 | 2.0224 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:327` | 6 | 1.799 | 0.6% | 0.2999 | 0.3603 | 0.3606 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:224` | 6 | 1.701 | 0.6% | 0.2834 | 0.3124 | 0.3248 | `asc_sync_intra_wait(PIPE_FIX, 17);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:218` | 2 | 0.358 | 0.1% | 0.1788 | 0.1788 | 0.1788 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `tl_kernel.asc:303` | 68 | 45.676 | 0.6717 | 1.0117 | 1.0315 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `CUBE` | `MMAD` | `tl_kernel.asc:190` | 32 | 39.462 | 1.2332 | 4.6892 | 6.9139 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `VECTOR` | `VF` | `tl_kernel.asc:260` | 95 | 37.525 | 0.3950 | 0.8221 | 0.8352 | `kernel_kernel_simd_vf_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:162` | 47 | 34.304 | 0.7299 | 2.0202 | 3.0848 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:187` | 37 | 33.718 | 0.9113 | 2.0801 | 2.9521 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:191` | 65 | 31.098 | 0.4784 | 1.7171 | 3.9515 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `VECTOR` | `VF` | `tl_kernel.asc:286` | 96 | 30.390 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_1_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `CUBE` | `MMAD` | `tl_kernel.asc:161` | 29 | 28.198 | 0.9724 | 2.3572 | 2.6655 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `VECTOR` | `VF` | `tl_kernel.asc:271` | 79 | 21.405 | 0.2709 | 0.2558 | 0.9018 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:124` | 38 | 21.087 | 0.5549 | 1.0267 | 1.1430 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((n_tile & 3) *` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:169` | 11 | 18.964 | 1.7240 | 3.2309 | 3.4861 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:158` | 41 | 17.430 | 0.4251 | 1.9255 | 3.9515 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:199` | 19 | 16.062 | 0.8454 | 1.9167 | 2.1055 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:180` | 12 | 9.432 | 0.7860 | 2.1990 | 3.0564 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:143` | 11 | 7.814 | 0.7104 | 1.6082 | 1.8061 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:137` | 13 | 7.247 | 0.5574 | 1.0315 | 1.0570 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:210` | 68 | 6.841 | 0.1006 | 0.1006 | 0.1006 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:146` | 3 | 6.512 | 2.1705 | 4.6594 | 5.0697 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:133` | 13 | 6.494 | 0.4995 | 1.1315 | 1.3479 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `VECTOR` | `VF` | `tl_kernel.asc:266` | 16 | 5.062 | 0.3164 | 0.3164 | 0.3164 | `kernel_kernel_simd_vf_1_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 73 | 19.976 | 14.667 | 38.5% | 0.94 | no |
| `core0.cubecore` | `FIXP` | 102 | 9.688 | 3.424 | 20.2% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 78 | 14.393 | 16.932 | 54.0% | 0.93 | no |
| `core0.cubecore` | `MTE2` | 20 | 3.874 | 0.002 | 0.1% | 0.94 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.178 | 1.862 | 91.3% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 9.752 | 48.9% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.202 | 1.220 | 85.8% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 157 | 10.069 | 9.104 | 31.4% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 74 | 27.328 | 3.517 | 11.4% | 0.96 | no |
| `core1.cubecore` | `FIXP` | 68 | 4.814 | 8.688 | 49.0% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 51 | 12.088 | 4.949 | 24.9% | 0.94 | no |
| `core1.cubecore` | `MTE2` | 17 | 3.213 | 0.002 | 0.0% | 0.88 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.177 | 1.770 | 90.9% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.673 | 43.0% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.218 | 87.8% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 152 | 12.936 | 16.159 | 55.5% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 71 | 30.395 | 2.591 | 7.8% | 0.96 | no |
| `core2.cubecore` | `FIXP` | 68 | 7.920 | 9.812 | 48.2% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 49 | 10.787 | 4.525 | 27.9% | 0.94 | no |
| `core2.cubecore` | `MTE2` | 20 | 3.924 | 0.002 | 0.0% | 0.93 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.762 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.774 | 43.3% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 2 | 0.202 | 0.359 | 64.0% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 163 | 13.806 | 21.879 | 61.2% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 66 | 22.646 | 3.695 | 14.0% | 0.95 | no |
| `core3.cubecore` | `FIXP` | 75 | 10.088 | 7.072 | 33.7% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 55 | 9.204 | 4.821 | 30.1% | 0.92 | no |
| `core3.cubecore` | `MTE2` | 18 | 3.731 | 0.004 | 0.1% | 0.92 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 1.804 | 95.7% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 7.636 | 42.8% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.194 | 1.036 | 84.2% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 155 | 12.572 | 19.210 | 46.5% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 61 | 28.287 | 2.463 | 7.3% | 0.94 | no |
| `core4.cubecore` | `FIXP` | 82 | 12.908 | 10.424 | 36.0% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 49 | 8.252 | 4.770 | 28.0% | 0.95 | no |
| `core4.cubecore` | `MTE2` | 18 | 2.770 | 0.001 | 0.0% | 0.84 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 1.785 | 95.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 8.024 | 44.1% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.215 | 1.035 | 82.8% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 153 | 12.981 | 22.410 | 33.8% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 53 | 24.406 | 2.852 | 10.5% | 0.96 | no |
| `core5.cubecore` | `FIXP` | 76 | 9.788 | 13.164 | 50.4% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 60 | 10.892 | 3.268 | 15.4% | 0.96 | no |
| `core5.cubecore` | `MTE2` | 14 | 3.575 | 0.000 | 0.0% | 0.92 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.250 | 1.821 | 87.9% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 98 | 17.293 | 10.939 | 38.7% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.149 | 1.187 | 88.8% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 162 | 14.787 | 12.831 | 46.4% | 0.99 | no |

