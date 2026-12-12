# Requirements — bf16-rowmax-128

## R1 语义
`D[i,0] = max_j (A @ B.T)[i,j]`，A: bf16 [4096,128]，B: bf16 [4096,128]（NT，B 按 N×K 行主序），D: fp32 [4096,1]。
调用方在每次 launch 前把 D 置为 `-inf`；kernel 可用 atomic_max 或行独占直接写，但最终结果必须与上述定义一致。

## R2 正确性
- 小整数用例：与 FP32 参考逐位一致（rtol=0, atol=0）。
- 高斯 BF16 用例：rtol=1e-2, atol=1e-2。
- 参考：`(a.float() @ b.float().T).max(dim=1, keepdim=True)`。

## R3 执行约束
- 单次 kernel launch，输入/输出 layout 不变。
- 目标设备 Ascend950PR（28 cube cores，2 AIV/core）。
- 不改变现有 benchmark 入口和 `-inf` 初始化约定。

## R4 性能
- 以 `msprof op` 单次 launch 为参考计时（`--msprof-op`）。
- 记录 duration、TFLOPS、MFU%、BW(GB/s)、BWU% 与 pipe 指标。
- 目标：显著优于 baseline（40.20 us / MFU 28.23% / BWU 3.29%），并给出可复现的对比。
