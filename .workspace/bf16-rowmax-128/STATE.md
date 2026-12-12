# State — bf16-rowmax-128

## 当前阶段
r1 完成首轮优化与扫描：行条带 + 跨 N 本地累加的候选已实现、验证并测量；当前受 L0C→UB（FIXP）饱和限制，接近该设计下界。工作树改动未提交。

## 基线与最佳已验证
- 基线（fp16opt a7808b2b，同日复测）：BLOCK=224x256x128，MAD=224x128x64，L1=4，L0=2，UB=2，l2cd=4，atomic_max；
  **41.83 us，102.67 TFLOPS，MFU 27.13%，BW 50.52 GB/s，BWU 3.16%**（更早一次 40.20 us / 28.23%）。
  per-core：cube 11.95–12.41 us，FIXP 11.2–11.5 us，MTE2 ~10 us，AIV MTE3 26.5 us（主瓶颈），AIV vec 4.1 us。
- 当前最佳已验证：`ROWMAX_STRIP=1 ROWMAX_BLOCK_M=148`（行条带，148x256x128，MAD 148x128x64，L1=4，28 strips）；
  **16.73–16.75 us，256.5 TFLOPS，MFU 67.8%，BW 126.2 GB/s，BWU 7.90%**。
  per-core：cube 12.41 us，MTE2 13.26 us，FIXP 14.86 us（96.7%），AIV vec 5.04 us，AIV MTE3 0.16 us。
- 提升：约 2.50x；MFU +40.7 pt；BWU +4.7 pt。

## 改动文件（工作树，未提交）
- `examples/ascend/_rowmax_strip.py`（新增，候选实现）
- `examples/ascend/example_bf16_gemm_4096x4096x128.py`（build 中按 `ROWMAX_STRIP=1` 分派到 strip 实现；默认为原基线，不影响现有测试）

## 第二轮（2026-12-12）噪声感知结论
- 5 次交错 A/B：默认中位数 17.10 us，`L2B=1` 中位数 16.92 us；差异约 1%，处于设备波动内（当日 ±1 us）。
- 单次最优 `BLOCK_M=160 + HOIST_A + L1=3 + L2B=1` = 16.54 us / MFU 68.6%，未证实可重复。
- 合并 L0C→UB 传输、2D/3D L0C 布局、MAD_N=256 均被编译器约束或性能否决（见 EXPERIMENTS E4）。
- 推荐稳定配置仍为 `ROWMAX_STRIP=1 ROWMAX_BLOCK_M=148`；可选 `ROWMAX_L2B=1`，收益不显著。
- L0C 双缓冲 + 更小 tile（E5）已实现并验证：`l0c` 可成功双缓冲、正确性通过，但 128 宽 tile 使 FIXP 绝对时间升到 ~17.5 us，最好 18.60 us / MFU 61.0%，仍慢于 256 宽的 16.5–16.7 us / 67–69%。
- NZ→ND 是否可交给 Vector（E6）：临时把 `NZ2ND_en` 改为 0 后实测 FIXP 时间不降（15.27 vs 14.86–15.6 us），证明 FIXP 受数据搬运带宽限制，而非 layout 变换；该方向否决。

## 性能概况
- 算法最小 GM 流量约 2.1 MB（输入 2 MiB + 输出 16 KiB），BWU 分母很小，BWU 提升主要来自 latency 下降。
- 当前 FIXP 96.7%×16.75us≈16.2us 的有效忙时接近每核 L0C 读 2.42 MB 的带宽上限；cube 12.41us 仍有余量，但 L0C 单缓冲 + 输出行归约依赖 drain 后才能复用 L0C。
- 理论下界约 15.4 us（按实测 FIXP 速率）；再降需要减少 L0C→UB 字节或让 drain 与下一 tile GEMM 重叠。

## 已排除
- BLOCK_M 160/152/176、BLOCK_N=128、MAD_N=256、L1=2/3、epi=3、l2cd=0、hoist A、unit_flag_ctrl≠3。
- f16 epilogue（每 AIV 零起点 L0C 子块 + FIXP 转换）：20.55us，更慢。

## 待决问题
- 是否将 strip 实现合入/提交到 fp16opt（当前仅本地工作树）。
- 是否接受两阶段 kernel（GEMM 直存 + 独立归约）以突破 FIXP 限制；本期未做。

## 下一步
- 由用户决定交付/提交；如需继续，可评估 L0C 双缓冲（需要更小 tile 与核数权衡）或两阶段方案。
