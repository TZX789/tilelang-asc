# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E36/trace.json.gz` (`sha256: 7b73ff7a7363abf5...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E36/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `2586` | **含源码行号**: `2063` | **累计 WAIT**: `283.432 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 2063/2586 (79.8%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:264` | 155 | 62.693 | 22.1% | 0.4045 | 0.6709 | 0.6709 | `asc_sync_intra_wait(PIPE_V, ((l0c_version_counter_2 & 1) + 2));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:259` | 155 | 62.388 | 22.0% | 0.4025 | 0.7315 | 0.7315 | `asc_sync_intra_wait(PIPE_V, ((l0c_version_counter_2 & 1) + 2));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:180` | 27 | 28.928 | 10.2% | 1.0714 | 2.4315 | 5.0921 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(((3 & ((l0c_version` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 64 | 20.893 | 7.4% | 0.3265 | 0.4765 | 2.0115 | - |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:159` | 18 | 16.739 | 5.9% | 0.9300 | 1.9826 | 3.1030 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:125` | 10 | 16.644 | 5.9% | 1.6644 | 4.7392 | 5.1764 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:168` | 26 | 14.778 | 5.2% | 0.5684 | 1.3868 | 2.1836 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(((3 & ((l0c_version` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:179` | 22 | 13.574 | 4.8% | 0.6170 | 1.5098 | 1.9206 | `asc_sync_intra_wait(PIPE_FIX, (l0c_version_counter_2 & 1));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:279` | 6 | 11.546 | 4.1% | 1.9243 | 1.9573 | 1.9642 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:170` | 60 | 11.016 | 3.9% | 0.1836 | 1.2781 | 2.1830 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:287` | 6 | 8.699 | 3.1% | 1.4498 | 1.7689 | 1.7794 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_FLAG` | `tl_kernel.asc:135` | 8 | 4.155 | 1.5% | 0.5193 | 1.1129 | 1.1352 | `asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(((3 & ((l0c_version` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:116` | 11 | 3.177 | 1.1% | 0.2888 | 1.1173 | 1.2473 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((l0b_version_count` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:114` | 5 | 3.052 | 1.1% | 0.6103 | 0.9166 | 0.9339 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:139` | 14 | 2.119 | 0.8% | 0.1514 | 0.7371 | 2.1036 | `asc_sync_intra_wait(PIPE_FIX, ((l0c_version_counter_2 & 1) + 16));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:283` | 6 | 1.850 | 0.7% | 0.3083 | 1.3830 | 1.8436 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:123` | 2 | 0.427 | 0.1% | 0.2136 | 0.4048 | 0.4261 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(((3 & ((l0c_version` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:206` | 1 | 0.273 | 0.1% | 0.2733 | 0.2733 | 0.2733 | `asc_sync_intra_wait(PIPE_FIX, 17);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:197` | 2 | 0.155 | 0.1% | 0.0776 | 0.0776 | 0.0776 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:203` | 1 | 0.153 | 0.1% | 0.1533 | 0.1533 | 0.1533 | `asc_sync_wait(PIPE_FIX, PIPE_M, static_cast<event_t>(1));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 224 | 65.920 | 0.2943 | 0.3170 | 0.3170 | - |
| `CUBE` | `MMAD` | `tl_kernel.asc:172` | 95 | 62.632 | 0.6593 | 1.7304 | 3.1800 | `asc_mmad(((__cc__ float*)l0c + (((3 & ((l0c_version_counter_2 % 3) >> 31` |
| `CUBE` | `MMAD` | `tl_kernel.asc:171` | 95 | 43.744 | 0.4605 | 1.3901 | 3.0594 | `asc_mmad(((__cc__ float*)l0c + ((((3 & ((l0c_version_counter_2 % 3) >> 3` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:162` | 60 | 42.130 | 0.7022 | 3.0322 | 4.0824 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:182` | 35 | 28.519 | 0.8148 | 1.8888 | 5.0921 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)l0c_versi` |
| `VECTOR` | `VF` | `tl_kernel.asc:260` | 80 | 25.328 | 0.3166 | 0.3176 | 0.3176 | `kernel_kernel_simd_vf_2(buf_dyn_shmem, l0c_version_counter_2);` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:186` | 56 | 21.484 | 0.3836 | 0.5847 | 2.7582 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)l0c_versi` |
| `VECTOR` | `VF` | `tl_kernel.asc:265` | 80 | 20.461 | 0.2558 | 0.2558 | 0.2558 | `kernel_kernel_simd_vf_2_1(buf_dyn_shmem, l0c_version_counter_2);` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:154` | 38 | 18.121 | 0.4769 | 1.3501 | 1.4782 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `CUBE` | `MMAD` | `tl_kernel.asc:126` | 17 | 18.099 | 1.0646 | 2.6876 | 4.7497 | `asc_mmad(((__cc__ float*)l0c + ((((3 & ((l0c_version_counter_2 % 3) >> 3` |
| `CUBE` | `MMAD` | `tl_kernel.asc:127` | 22 | 14.445 | 0.6566 | 1.4496 | 2.8958 | `asc_mmad(((__cc__ float*)l0c + (((3 & ((l0c_version_counter_2 % 3) >> 31` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:117` | 15 | 13.505 | 0.9004 | 1.6920 | 1.9533 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b + ((l0b_version_counter_1 & 3) ` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:141` | 9 | 6.085 | 0.6761 | 1.5120 | 1.6182 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)l0c_versi` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:137` | 15 | 4.808 | 0.3205 | 0.6135 | 0.6448 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)l0c_versi` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:109` | 6 | 4.320 | 0.7200 | 1.2444 | 1.3479 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `<no-debug-info>` | 11 | 1.655 | 0.1504 | 0.2018 | 0.2097 | - |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:285` | 1 | 0.234 | 0.2339 | 0.2339 | 0.2339 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `VECTOR` | `VF` | `tl_kernel.asc:222` | 6 | 0.207 | 0.0345 | 0.0345 | 0.0345 | `kernel_kernel_simd_vf_0(buf_dyn_shmem);` |
| `VECTOR` | `VF` | `tl_kernel.asc:225` | 6 | 0.207 | 0.0345 | 0.0345 | 0.0345 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem);` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:100` | 1 | 0.042 | 0.0424 | 0.0424 | 0.0424 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + 10240), ((__cbuf__ bfloat16_t` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 76 | 32.544 | 17.072 | 24.7% | 0.95 | no |
| `core0.cubecore` | `FIXP` | 83 | 10.893 | 6.284 | 31.9% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 50 | 13.505 | 6.229 | 26.4% | 0.94 | no |
| `core0.cubecore` | `MTE2` | 18 | 4.320 | 0.004 | 0.1% | 0.94 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.179 | 1.964 | 91.7% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 100 | 10.149 | 10.261 | 50.2% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.234 | 1.845 | 88.8% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 101 | 10.149 | 10.633 | 51.1% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 72 | 24.804 | 5.314 | 17.6% | 0.95 | no |
| `core1.cubecore` | `FIXP` | 85 | 11.935 | 12.404 | 50.9% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 53 | 8.169 | 3.884 | 26.4% | 0.94 | no |
| `core1.cubecore` | `MTE2` | 22 | 3.494 | 0.002 | 0.0% | 0.93 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.175 | 1.929 | 91.7% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 99 | 10.149 | 12.486 | 55.1% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.167 | 1.727 | 91.2% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 100 | 8.209 | 12.546 | 60.4% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 91 | 21.738 | 5.738 | 20.9% | 0.98 | no |
| `core2.cubecore` | `FIXP` | 75 | 7.513 | 10.433 | 58.1% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 48 | 6.752 | 2.152 | 18.9% | 0.96 | no |
| `core2.cubecore` | `MTE2` | 27 | 3.272 | 0.007 | 0.1% | 0.93 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 1.904 | 96.4% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 99 | 10.149 | 12.486 | 55.1% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.182 | 1.724 | 90.5% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 100 | 8.209 | 12.546 | 60.4% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 100 | 22.311 | 4.447 | 16.6% | 0.96 | no |
| `core3.cubecore` | `FIXP` | 75 | 7.216 | 8.649 | 54.4% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 24 | 8.827 | 4.891 | 26.3% | 0.91 | no |
| `core3.cubecore` | `MTE2` | 17 | 3.238 | 0.001 | 0.0% | 0.93 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.081 | 1.936 | 96.0% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 99 | 10.187 | 12.447 | 54.9% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.194 | 1.781 | 90.2% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 100 | 8.209 | 12.508 | 60.3% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 83 | 21.715 | 5.175 | 19.2% | 0.96 | no |
| `core4.cubecore` | `FIXP` | 70 | 12.798 | 4.179 | 24.6% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 54 | 10.571 | 3.133 | 17.9% | 0.92 | no |
| `core4.cubecore` | `MTE2` | 22 | 3.544 | 0.007 | 0.1% | 0.94 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.090 | 1.913 | 95.5% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 99 | 10.149 | 12.486 | 55.1% | 1.00 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.210 | 1.739 | 89.2% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 100 | 8.209 | 12.546 | 60.4% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 83 | 15.807 | 5.274 | 25.0% | 0.95 | no |
| `core5.cubecore` | `FIXP` | 81 | 10.540 | 7.190 | 40.5% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 37 | 7.930 | 2.892 | 18.9% | 0.95 | no |
| `core5.cubecore` | `MTE2` | 14 | 4.574 | 0.002 | 0.0% | 0.93 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.158 | 1.901 | 92.3% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 99 | 10.149 | 12.486 | 55.1% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.149 | 1.733 | 92.1% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 100 | 8.209 | 12.546 | 60.4% | 0.99 | no |

