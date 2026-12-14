# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E30/trace.json.gz` (`sha256: c165767593b08f89...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E30/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2511` | **含源码行号**: `1988` | **累计 WAIT**: `235.752 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1988/2511 (79.2%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:323` | 75 | 46.273 | 19.6% | 0.6170 | 0.6170 | 0.6170 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:328` | 80 | 34.019 | 14.4% | 0.4252 | 0.9562 | 1.6279 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:229` | 22 | 22.764 | 9.7% | 1.0347 | 3.1902 | 3.3109 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:213` | 49 | 20.099 | 8.5% | 0.4102 | 1.4520 | 2.0376 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:208` | 20 | 19.919 | 8.4% | 0.9959 | 2.6551 | 2.7461 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 16.969 | 7.2% | 0.2651 | 0.4182 | 2.0491 | - |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:241` | 17 | 13.458 | 5.7% | 0.7916 | 1.8766 | 2.5491 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:202` | 8 | 11.844 | 5.0% | 1.4805 | 3.3480 | 3.3618 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:361` | 6 | 10.612 | 4.5% | 1.7687 | 1.8055 | 1.8152 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:334` | 80 | 8.048 | 3.4% | 0.1006 | 0.1006 | 0.1006 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:355` | 6 | 7.901 | 3.4% | 1.3169 | 1.6129 | 1.6176 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:156` | 8 | 7.223 | 3.1% | 0.9029 | 3.4258 | 4.4994 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:339` | 80 | 4.073 | 1.7% | 0.0509 | 0.0509 | 0.0509 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_2 & 1) + ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:219` | 4 | 3.457 | 1.5% | 0.8642 | 2.9355 | 3.4533 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_2 & 1) ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:154` | 4 | 2.307 | 1.0% | 0.5768 | 0.9638 | 0.9939 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:159` | 7 | 2.279 | 1.0% | 0.3256 | 0.6684 | 0.7364 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:262` | 6 | 2.016 | 0.9% | 0.3360 | 0.3367 | 0.3370 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:351` | 6 | 1.676 | 0.7% | 0.2794 | 1.2530 | 1.6703 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:256` | 3 | 0.536 | 0.2% | 0.1788 | 0.1788 | 0.1788 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:255` | 1 | 0.072 | 0.0% | 0.0715 | 0.0715 | 0.0715 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 224 | 66.036 | 0.2948 | 0.3176 | 0.3176 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:215` | 53 | 35.870 | 0.6768 | 1.4714 | 3.0042 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (part_2 * 1024` |
| `CUBE` | `MMAD` | `tl_kernel.asc:236` | 36 | 32.125 | 0.8924 | 1.9673 | 2.0800 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `CUBE` | `MMAD` | `tl_kernel.asc:237` | 61 | 27.102 | 0.4443 | 0.9145 | 2.3703 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `VECTOR` | `VF` | `tl_kernel.asc:329` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, epilogue_ub_aiv0_version_counte` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:204` | 30 | 22.821 | 0.7607 | 1.4693 | 1.6752 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:230` | 32 | 22.522 | 0.7038 | 2.0865 | 2.8006 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:214` | 16 | 21.687 | 1.3555 | 3.0292 | 3.5279 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `VECTOR` | `VF` | `tl_kernel.asc:324` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, epilogue_ub_aiv0_version_counter_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:243` | 28 | 18.164 | 0.6487 | 1.1930 | 1.5073 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:225` | 17 | 15.079 | 0.8870 | 2.0619 | 2.4042 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:211` | 37 | 11.204 | 0.3028 | 0.3953 | 7.4618 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:247` | 71 | 9.313 | 0.1312 | 0.1321 | 0.1321 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:182` | 7 | 7.883 | 1.1261 | 2.3593 | 2.7061 | `asc_mmad(((__cc__ float*)l0c + 30720), ((__ca__ bfloat16_t*)l0a + ((part` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:221` | 6 | 7.536 | 1.2561 | 3.0558 | 3.4545 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:160` | 6 | 7.485 | 1.2476 | 1.9429 | 1.9436 | `asc_mmad(((__cc__ float*)l0c + 10240), ((__ca__ bfloat16_t*)l0a + ((part` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:176` | 11 | 5.218 | 0.4743 | 0.9973 | 1.3200 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `CUBE` | `MMAD` | `tl_kernel.asc:183` | 12 | 5.141 | 0.4284 | 0.8535 | 0.9212 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (part_` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:150` | 6 | 4.507 | 0.7512 | 2.0024 | 2.4855 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:193` | 10 | 4.437 | 0.4437 | 1.2292 | 1.9230 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 68 | 24.496 | 2.282 | 8.0% | 0.95 | no |
| `core0.cubecore` | `FIXP` | 71 | 14.184 | 0.361 | 1.9% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 57 | 9.010 | 9.538 | 51.4% | 0.88 | no |
| `core0.cubecore` | `MTE2` | 15 | 4.507 | 0.002 | 0.0% | 0.91 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.234 | 1.815 | 88.6% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.158 | 9.050 | 47.1% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.176 | 1.671 | 90.5% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.158 | 7.919 | 43.8% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 73 | 27.703 | 3.453 | 10.1% | 0.96 | no |
| `core1.cubecore` | `FIXP` | 62 | 7.830 | 0.353 | 3.5% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 50 | 6.063 | 6.853 | 49.0% | 0.94 | no |
| `core1.cubecore` | `MTE2` | 17 | 4.670 | 0.001 | 0.0% | 0.93 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 1.768 | 90.9% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 100 | 10.158 | 7.814 | 43.4% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.169 | 1.600 | 90.4% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 81 | 22.835 | 4.070 | 14.5% | 0.96 | no |
| `core2.cubecore` | `FIXP` | 79 | 8.331 | 4.099 | 20.2% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 53 | 13.453 | 6.606 | 28.4% | 0.96 | no |
| `core2.cubecore` | `MTE2` | 18 | 4.710 | 3.364 | 29.7% | 0.93 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.071 | 1.776 | 96.2% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 100 | 10.158 | 7.929 | 43.8% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 1.619 | 91.5% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 74 | 19.791 | 4.116 | 17.2% | 0.94 | no |
| `core3.cubecore` | `FIXP` | 75 | 12.933 | 6.139 | 24.7% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 35 | 1.196 | 10.702 | 89.9% | 0.95 | no |
| `core3.cubecore` | `MTE2` | 15 | 4.570 | 3.322 | 28.1% | 0.91 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.081 | 1.757 | 95.6% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 100 | 10.197 | 7.342 | 41.8% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.101 | 1.582 | 94.0% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 87 | 23.438 | 4.828 | 16.5% | 0.94 | no |
| `core4.cubecore` | `FIXP` | 74 | 10.060 | 4.132 | 22.3% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 56 | 5.227 | 8.844 | 62.8% | 0.95 | no |
| `core4.cubecore` | `MTE2` | 14 | 4.373 | 3.363 | 32.9% | 0.90 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.090 | 1.748 | 95.1% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 100 | 10.158 | 7.209 | 41.5% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.216 | 1.547 | 87.7% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 66 | 23.018 | 3.648 | 13.7% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 74 | 10.938 | 3.959 | 18.9% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 50 | 7.825 | 10.351 | 49.5% | 0.92 | no |
| `core5.cubecore` | `MTE2` | 16 | 4.498 | 1.793 | 17.1% | 0.91 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 1.747 | 91.8% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 100 | 10.158 | 7.798 | 43.4% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.149 | 1.558 | 91.3% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.219 | 10.864 | 56.9% | 0.99 | no |

