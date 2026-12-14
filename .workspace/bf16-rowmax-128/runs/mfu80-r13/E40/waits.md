# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E40/trace.json.gz` (`sha256: 625b64eee11c6f0c...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r13/E40/tl_kernel.asc`
- **采样核数**: 18 | **总指令事件**: `1952` | **含源码行号**: `1525` | **累计 WAIT**: `262.795 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 完整性与截断告警

- **WARNING**: Partial debug_line coverage: 1525/1952 (78.1%) events have args.code.

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:136` | 57 | 38.968 | 14.8% | 0.6836 | 1.7218 | 2.5970 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:141` | 58 | 32.547 | 12.4% | 0.5612 | 0.8685 | 0.9145 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:219` | 75 | 25.814 | 9.8% | 0.3442 | 0.3491 | 0.3667 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:137` | 62 | 25.447 | 9.7% | 0.4104 | 0.8599 | 0.8927 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `<no-debug-info>` | 32 | 24.208 | 9.2% | 0.7565 | 1.1698 | 1.9861 | - |
| `VECTOR` | `WAIT_INTRA_BLOCK_V` | `tl_kernel.asc:214` | 75 | 20.218 | 7.7% | 0.2696 | 0.2764 | 0.2764 | `asc_sync_intra_wait(PIPE_V, ((epilogue_ub_aiv0_version_counter_1 & 1) + ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:241` | 6 | 19.148 | 7.3% | 3.1914 | 3.3277 | 3.3842 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:235` | 6 | 15.376 | 5.8% | 2.5627 | 3.0797 | 3.0818 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));` |
| `MTE2` | `WAIT_FLAG` | `tl_kernel.asc:132` | 22 | 12.804 | 4.9% | 0.5820 | 1.7153 | 3.4048 | `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:146` | 11 | 12.768 | 4.9% | 1.1607 | 4.6770 | 5.0794 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_1 & 1) ` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:150` | 79 | 10.132 | 3.9% | 0.1283 | 0.8700 | 0.8812 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_1 & 1));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:113` | 13 | 7.895 | 3.0% | 0.6073 | 1.1027 | 1.3339 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:109` | 15 | 4.599 | 1.8% | 0.3066 | 0.7800 | 0.7842 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:118` | 3 | 3.722 | 1.4% | 1.2406 | 1.8809 | 1.8861 | `asc_sync_intra_wait(PIPE_FIX, ((epilogue_ub_aiv0_version_counter_1 & 1) ` |
| `MTE3` | `WAIT_FLAG` | `tl_kernel.asc:231` | 6 | 3.270 | 1.2% | 0.5449 | 2.4480 | 3.2636 | `asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:166` | 4 | 2.236 | 0.8% | 0.5589 | 0.7448 | 0.7448 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:162` | 6 | 2.094 | 0.8% | 0.3490 | 0.3529 | 0.3545 | `asc_sync_intra_wait(PIPE_FIX, 1);` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:165` | 4 | 0.845 | 0.3% | 0.2114 | 0.7157 | 0.8418 | `asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));` |
| `MTE1` | `WAIT_FLAG` | `tl_kernel.asc:108` | 15 | 0.652 | 0.2% | 0.0434 | 0.2950 | 0.3752 | `asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((l1b_version_co` |
| `FIXP` | `WAIT_INTRA_BLOCK` | `tl_kernel.asc:122` | 16 | 0.019 | 0.0% | 0.0012 | 0.0012 | 0.0012 | `asc_sync_intra_wait(PIPE_FIX, (epilogue_ub_aiv0_version_counter_1 & 1));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `VECTOR` | `VF` | `<no-debug-info>` | 192 | 59.338 | 0.3090 | 0.3467 | 0.3642 | - |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:152` | 45 | 35.080 | 0.7796 | 0.9236 | 1.7776 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:148` | 45 | 33.755 | 0.7501 | 0.9159 | 0.9236 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:143` | 77 | 33.653 | 0.4370 | 0.5127 | 0.6000 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a), ((__cb__ bfloa` |
| `CUBE` | `MMAD` | `tl_kernel.asc:142` | 55 | 33.652 | 0.6118 | 0.8987 | 1.0515 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + 10240)` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:134` | 45 | 27.007 | 0.6001 | 0.8805 | 0.9018 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:138` | 79 | 13.965 | 0.1768 | 0.1932 | 0.2461 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b), ((__cbuf__ bfloat16_t*)buf_dy` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:124` | 9 | 7.688 | 0.8543 | 0.9630 | 0.9630 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `FIXP` | `FIX_L0C_TO_UB` | `tl_kernel.asc:120` | 10 | 7.554 | 0.7554 | 0.9603 | 0.9630 | `asc_copy_l0c2ub((&(((__ubuf__ half*)buf_dyn_shmem)[((((int64_t)epilogue_` |
| `CUBE` | `MMAD` | `tl_kernel.asc:114` | 13 | 6.373 | 0.4902 | 0.9224 | 0.9224 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + 10240)` |
| `CUBE` | `MMAD` | `tl_kernel.asc:115` | 16 | 6.216 | 0.3885 | 0.3885 | 0.3885 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a), ((__cb__ bfloa` |
| `MTE2` | `MOV_OUT_TO_L1_MULTI_ND2NZ` | `tl_kernel.asc:106` | 9 | 5.870 | 0.6523 | 0.9852 | 1.0036 | `asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + ((l1b_version_c` |
| `MTE1` | `LOAD_L1_TO_L0B_2DV2` | `tl_kernel.asc:110` | 16 | 2.788 | 0.1742 | 0.1770 | 0.1879 | `asc_copy_l12l0b(((__cb__ bfloat16_t*)l0b), ((__cbuf__ bfloat16_t*)buf_dy` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `<no-debug-info>` | 11 | 1.391 | 0.1264 | 0.1770 | 0.1776 | - |
| `VECTOR` | `VF` | `tl_kernel.asc:180` | 6 | 0.207 | 0.0345 | 0.0345 | 0.0345 | `kernel_kernel_simd_vf_0(buf_dyn_shmem);` |
| `VECTOR` | `VF` | `tl_kernel.asc:183` | 6 | 0.207 | 0.0345 | 0.0345 | 0.0345 | `kernel_kernel_simd_vf_0_1(buf_dyn_shmem);` |
| `MTE3` | `MOV_UB_TO_OUT_ALIGN_V2` | `tl_kernel.asc:233` | 1 | 0.177 | 0.1770 | 0.1770 | 0.1770 | `asc_copy_ub2gm_align((__gm__ uint8_t*)((&(gm_d[(((((int32_t)block_idx) *` |
| `MTE1` | `LOAD_L1_TO_L0A_2DV2` | `tl_kernel.asc:98` | 1 | 0.057 | 0.0570 | 0.0570 | 0.0570 | `asc_copy_l12l0a(((__ca__ bfloat16_t*)l0a + 10240), ((__cbuf__ bfloat16_t` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 59 | 12.588 | 7.896 | 38.5% | 0.97 | no |
| `core0.cubecore` | `FIXP` | 61 | 15.242 | 4.093 | 14.7% | 1.00 | no |
| `core0.cubecore` | `MTE1` | 83 | 2.788 | 6.094 | 68.4% | 0.97 | no |
| `core0.cubecore` | `MTE2` | 31 | 5.870 | 0.007 | 0.1% | 0.85 | no |
| `core0.veccore0` | `MTE3` | 2 | 0.178 | 3.384 | 95.0% | 1.00 | no |
| `core0.veccore0` | `VECTOR` | 52 | 5.463 | 12.132 | 68.9% | 0.99 | no |
| `core0.veccore1` | `MTE3` | 3 | 0.177 | 3.265 | 94.9% | 1.00 | no |
| `core0.veccore1` | `VECTOR` | 53 | 5.290 | 12.077 | 69.5% | 0.99 | no |
| `core1.cubecore` | `CUBE` | 52 | 13.151 | 6.444 | 32.9% | 0.97 | no |
| `core1.cubecore` | `FIXP` | 61 | 13.814 | 0.373 | 2.6% | 1.00 | no |
| `core1.cubecore` | `MTE1` | 69 | 2.811 | 14.119 | 41.5% | 0.92 | no |
| `core1.cubecore` | `MTE2` | 32 | 5.306 | 6.802 | 56.1% | 0.85 | no |
| `core1.veccore0` | `MTE3` | 2 | 0.176 | 3.151 | 94.7% | 1.00 | no |
| `core1.veccore0` | `VECTOR` | 51 | 5.481 | 5.154 | 48.4% | 0.99 | no |
| `core1.veccore1` | `MTE3` | 3 | 0.168 | 3.075 | 94.8% | 1.00 | no |
| `core1.veccore1` | `VECTOR` | 51 | 4.282 | 4.018 | 48.3% | 0.99 | no |
| `core2.cubecore` | `CUBE` | 54 | 13.297 | 6.056 | 31.3% | 0.97 | no |
| `core2.cubecore` | `FIXP` | 60 | 13.754 | 3.778 | 21.5% | 1.00 | no |
| `core2.cubecore` | `MTE1` | 75 | 2.879 | 14.099 | 59.1% | 0.97 | no |
| `core2.cubecore` | `MTE2` | 31 | 5.724 | 2.552 | 30.8% | 0.85 | no |
| `core2.veccore0` | `MTE3` | 2 | 0.070 | 3.151 | 97.8% | 1.00 | no |
| `core2.veccore0` | `VECTOR` | 51 | 5.482 | 5.156 | 48.4% | 1.00 | no |
| `core2.veccore1` | `MTE3` | 3 | 0.151 | 3.083 | 95.3% | 1.00 | no |
| `core2.veccore1` | `VECTOR` | 51 | 4.418 | 4.146 | 48.3% | 0.99 | no |
| `core3.cubecore` | `CUBE` | 55 | 13.294 | 4.781 | 26.4% | 0.96 | no |
| `core3.cubecore` | `FIXP` | 59 | 13.758 | 9.732 | 41.4% | 1.00 | no |
| `core3.cubecore` | `MTE1` | 77 | 2.815 | 9.656 | 42.6% | 0.96 | no |
| `core3.cubecore` | `MTE2` | 26 | 5.331 | 0.004 | 0.1% | 0.84 | no |
| `core3.veccore0` | `MTE3` | 2 | 0.082 | 3.158 | 97.5% | 1.00 | no |
| `core3.veccore0` | `VECTOR` | 51 | 5.587 | 5.254 | 48.4% | 1.00 | no |
| `core3.veccore1` | `MTE3` | 3 | 0.082 | 3.075 | 97.4% | 1.00 | no |
| `core3.veccore1` | `VECTOR` | 51 | 4.282 | 4.018 | 48.3% | 0.99 | no |
| `core4.cubecore` | `CUBE` | 56 | 13.456 | 8.090 | 37.5% | 0.96 | no |
| `core4.cubecore` | `FIXP` | 58 | 13.402 | 0.373 | 2.7% | 1.00 | no |
| `core4.cubecore` | `MTE1` | 72 | 2.673 | 16.509 | 54.5% | 0.96 | no |
| `core4.cubecore` | `MTE2` | 27 | 5.939 | 0.004 | 0.1% | 0.83 | no |
| `core4.veccore0` | `MTE3` | 2 | 0.089 | 3.151 | 97.2% | 1.00 | no |
| `core4.veccore0` | `VECTOR` | 51 | 5.452 | 5.125 | 48.4% | 0.99 | no |
| `core4.veccore1` | `MTE3` | 3 | 0.090 | 3.075 | 97.2% | 1.00 | no |
| `core4.veccore1` | `VECTOR` | 51 | 4.282 | 4.018 | 48.3% | 0.99 | no |
| `core5.cubecore` | `CUBE` | 52 | 14.106 | 7.176 | 22.1% | 0.96 | no |
| `core5.cubecore` | `FIXP` | 58 | 14.108 | 10.409 | 42.4% | 1.00 | no |
| `core5.cubecore` | `MTE1` | 71 | 2.844 | 12.271 | 55.8% | 0.91 | no |
| `core5.cubecore` | `MTE2` | 28 | 4.707 | 3.444 | 42.2% | 0.86 | no |
| `core5.veccore0` | `MTE3` | 2 | 0.156 | 3.151 | 95.3% | 1.00 | no |
| `core5.veccore0` | `VECTOR` | 51 | 5.452 | 5.125 | 48.4% | 0.99 | no |
| `core5.veccore1` | `MTE3` | 3 | 0.149 | 3.075 | 95.4% | 1.00 | no |
| `core5.veccore1` | `VECTOR` | 51 | 4.282 | 4.018 | 48.3% | 0.99 | no |

