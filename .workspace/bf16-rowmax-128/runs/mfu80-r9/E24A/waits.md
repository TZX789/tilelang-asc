# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要

- **Trace**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r9/E24A/trace.json.gz` (`sha256: 1c23dcc2e911ac71...`)
- **关联 `.asc` 源码**: `/home/x00933219/tilelang-tzx/tilelang-asc/.workspace/bf16-rowmax-128/runs/mfu80-r9/E24A/tl_kernel.asc`
- **采样核数**: 6 | **总指令事件**: `787` | **含源码行号**: `787` | **累计 WAIT**: `118.944 us`
- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。

## 1. Top WAIT / 同步阻塞源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:156` | 84 | 53.459 | 44.9% | 0.6364 | 2.1412 | 2.4727 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:128` | 102 | 45.927 | 38.6% | 0.4503 | 1.3239 | 2.4164 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:114` | 16 | 9.485 | 8.0% | 0.5928 | 2.2388 | 2.2606 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:105` | 15 | 9.034 | 7.6% | 0.6023 | 2.5949 | 3.0030 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((l0b_version_count` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:97` | 2 | 0.617 | 0.5% | 0.3085 | 0.3178 | 0.3188 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(5));` |
| `CUBE` | `WAIT_FLAG` | `tl_kernel.asc:121` | 5 | 0.422 | 0.4% | 0.0845 | 0.1055 | 0.1055 | `asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(4));` |

## 2. Top 计算 / 搬运指令源码热点

| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CUBE` | `MMAD` | `tl_kernel.asc:157` | 97 | 55.412 | 0.5713 | 0.8472 | 1.2964 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `CUBE` | `MMAD` | `tl_kernel.asc:129` | 109 | 50.422 | 0.4626 | 0.8053 | 1.1661 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |
| `CUBE` | `MMAD` | `tl_kernel.asc:115` | 21 | 11.905 | 0.5669 | 0.9158 | 1.4406 | `asc_mmad(((__cc__ float*)l0c + 20480), ((__ca__ bfloat16_t*)l0a + (k_mad` |
| `CUBE` | `MMAD` | `tl_kernel.asc:106` | 21 | 10.396 | 0.4950 | 0.8048 | 1.4212 | `asc_mmad(((__cc__ float*)l0c), ((__ca__ bfloat16_t*)l0a + (k_mad_tile_id` |

## 3. 逐核逐 Pipe 覆盖与 WAIT 占比

| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core0.cubecore` | `CUBE` | 122 | 22.301 | 18.519 | 45.3% | 1.00 | no |
| `core1.cubecore` | `CUBE` | 137 | 19.830 | 19.477 | 35.2% | 1.00 | no |
| `core2.cubecore` | `CUBE` | 135 | 22.931 | 22.841 | 40.0% | 1.00 | no |
| `core3.cubecore` | `CUBE` | 132 | 22.739 | 21.404 | 34.1% | 1.00 | no |
| `core4.cubecore` | `CUBE` | 130 | 20.896 | 20.328 | 35.9% | 1.00 | no |
| `core5.cubecore` | `CUBE` | 131 | 19.438 | 16.375 | 33.1% | 1.00 | no |

