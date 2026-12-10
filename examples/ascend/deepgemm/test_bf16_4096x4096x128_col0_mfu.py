"""Benchmark bf16_gemm_nt (M=4096, N=4096, K=128) with direct_store=False and [4096, 1] col-0 UB->GM store.

Computes the full 4096x4096x128 BF16 GEMM and drains L0C -> UB via FixPipe
(`direct_store=False`), but only copies the first element (column 0) of each
output row from UB back to GM, producing a [4096, 1] output tensor.
"""

import argparse
import os
import shutil
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import torch

# Allow importing `examples.ascend.deepgemm` when run directly without shadowing
# an installed `tilelang` package in site-packages if `<repo>/build` is absent.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    if (REPO_ROOT / "build" / "lib").exists() and (REPO_ROOT / "build" / "tvm").exists():
        sys.path.insert(0, str(REPO_ROOT))
    else:
        sys.path.append(str(REPO_ROOT))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from test_fp8_gemm_nt_msprof_op import (
    DEFAULT_AIC_CLOCK_MHZ,
    DEFAULT_NUM_CORES,
    _aic_clock_mhz,
    _ceil_div,
    parse_msprof_op_output,
    requires_ascend,
)

try:
    import pytest
except ImportError:
    pytest = None

M = 4096
N = 4096
K = 128

# Ascend 950PR BF16 peak throughput & memory bandwidth constants.
BF16_FLOPS_PER_CYCLE = 8192
DEFAULT_PEAK_BW_GBPS = 1600.0
DEFAULT_SIM_SOC = "Ascend950PR_9579"
DEFAULT_MSPROF_OUT_DIR = THIS_DIR / "msprof_op_bf16_4096x4096x128_col0"
DEFAULT_SIM_OUT_DIR = THIS_DIR / "msprof_op_sim_bf16_4096x4096x128_col0"


def _peak_bf16_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * BF16_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _peak_bw_gbps() -> float:
    return float(os.environ.get("DEEPGEMM_PEAK_BW_GBPS", str(DEFAULT_PEAK_BW_GBPS)))


def _compute_mfu(flops: float, latency_us: float, peak_tflops: float) -> float:
    achieved_tflops = flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


def _bf16_col0_gemm_bytes(m: int, n: int, k: int) -> float:
    """Minimum algorithmic GM traffic in bytes for BF16 A[M,K], B[N,K] -> D[M,1] (2 B/elem)."""
    return float((m * k + n * k + m * 1) * 2)


def _compute_bwu(total_bytes: float, latency_us: float, peak_bw_gbps: float) -> tuple[float, float]:
    """Return (achieved_bw_gbps, bwu_ratio) using decimal GB/s (1 TB/s = 1000 GB/s)."""
    achieved_bw_gbps = total_bytes / (latency_us * 1e-6) / 1e9
    return achieved_bw_gbps, achieved_bw_gbps / peak_bw_gbps


def resolve_heuristic_config(
    num_cores: int = DEFAULT_NUM_CORES,
    *,
    direct_store: bool = False,
    l2_ctrl_store_cd: int = 2,
    block_m: int = 256,
    block_n: int = 256,
    mad_m: int = 256,
    mad_n: int = 128,
    mad_k: int = 64,
    num_l1_stages: int = 4,
    num_epilogue_stages: int = 2,
):
    """Build optimized BF16 config for 4096x4096x128 (256x256x128, 10 waves, L1=4, UB=2)."""
    from examples.ascend.deepgemm.config import GemmDesc, GemmType, Major, execution_config, select_gemm_config

    desc = GemmDesc(
        m=M,
        n=N,
        k=K,
        a_dtype="bfloat16",
        b_dtype="bfloat16",
        cd_dtype="bfloat16",
        major_a=Major.K,
        major_b=Major.K,
        acc=False,
        gemm_type=GemmType.Normal,
        expected_m=M,
        expected_k=K,
        num_cores=num_cores,
        outer_stride_a=K,
        outer_stride_b=K,
    )
    cfg = execution_config(desc, select_gemm_config(desc))
    return replace(
        cfg,
        block_m=block_m,
        block_n=block_n,
        block_k=128,
        mad_m=mad_m,
        mad_n=mad_n,
        mad_k=mad_k,
        num_l1_stages=num_l1_stages,
        num_l0_stages=2,
        num_epilogue_stages=num_epilogue_stages,
        direct_store=direct_store,
        l2_ctrl_store_cd=l2_ctrl_store_cd,
    )


def format_strategy(cfg) -> str:
    m_tiles = _ceil_div(M, cfg.block_m)
    n_tiles = _ceil_div(N, cfg.block_n)
    total_tiles = m_tiles * n_tiles
    waves = _ceil_div(total_tiles, cfg.num_blocks)
    return "\n".join(
        [
            f"Strategy for bf16_gemm_nt col0 (M={M}, N={N}, K={K}, out=[{M},1] bfloat16, cores={cfg.num_blocks}):",
            f"  Tiling         : BLOCK={cfg.block_m}x{cfg.block_n}x{cfg.block_k}, MAD={cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}",
            f"  Tile grid      : {m_tiles}x{n_tiles}={total_tiles} tiles ({waves} waves on {cfg.num_blocks} cores)",
            f"  Multibuffering : L1={cfg.num_l1_stages}, L0A/L0B={cfg.num_l0_stages}, L0C=1, UB={cfg.num_epilogue_stages}",
            f"  L2 & Epilogue  : l2_ctrl=(A:{cfg.l2_ctrl_a}, B:{cfg.l2_ctrl_b}, CD:{cfg.l2_ctrl_store_cd}), "
            f"direct_store={cfg.direct_store} (UB->GM col0 only)",
        ]
    )


def build_col0_bf16_gemm(m, n, k, config):
    """Build BF16 NT GEMM with L0C->UB epilogue (`direct_store=False`) storing only col 0 [M, 1] to GM."""
    import tilelang
    import tilelang.ascend.language as T

    from examples.ascend.deepgemm.config import Major
    from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS, clamp, physical_shape
    from examples.ascend.deepgemm.kernels.compute import make_compute
    from examples.ascend.deepgemm.kernels.copy import make_gm_to_l1_copy

    assert not config.direct_store, "build_col0_bf16_gemm requires direct_store=False"

    shape_m = m if m is not None else T.dynamic("shape_m")
    shape_n = n if n is not None else T.dynamic("shape_n")
    shape_k = k if k is not None else T.dynamic("shape_k")
    BLOCK_M, BLOCK_N, BLOCK_K = config.block_m, config.block_n, config.block_k
    MAD_M, MAD_N, MAD_K = config.mad_m, config.mad_n, config.mad_k
    num_mad_m_tiles = BLOCK_M // MAD_M
    num_mad_n_tiles = BLOCK_N // MAD_N
    epilogue_versions = (config.num_epilogue_stages, "auto")

    copy_a = make_gm_to_l1_copy(Major.K, config.l2_ctrl_a)
    copy_b = make_gm_to_l1_copy(Major.K, config.l2_ctrl_b)
    compute_k_block = make_compute(config, Major.K, Major.K)

    def tensor(name, shape, dtype):
        strides = (T.dynamic(f"{name}_outer_stride", dtype="int64"), 1)
        return T.StridedTensor(shape, strides, dtype)

    a_type = tensor("a", physical_shape(shape_m, shape_k, Major.K), "bfloat16")
    b_type = tensor("b", physical_shape(shape_n, shape_k, Major.K), "bfloat16")
    d_type = tensor("d", (shape_m, 1), "bfloat16")

    @tilelang.jit(compile_flags=COMPILE_FLAGS)
    def _compile():
        @T.prim_func
        def kernel(gm_a: a_type, gm_b: b_type, gm_d: d_type):
            with T.MixedKernel(config.num_blocks) as (block_idx, sid):
                scheduler = T.AscendTileScheduler(
                    block_m=BLOCK_M,
                    block_n=BLOCK_N,
                    num_cores=config.num_blocks,
                    shape_m=shape_m,
                    shape_n=shape_n,
                )
                l1a = T.alloc_l1(physical_shape(BLOCK_M, BLOCK_K, Major.K), "bfloat16")
                l1b = T.alloc_l1(physical_shape(BLOCK_N, BLOCK_K, Major.K), "bfloat16")
                l0a = T.alloc_l0a((MAD_M, MAD_K), "bfloat16")
                l0b = T.alloc_l0b((MAD_N, MAD_K), "bfloat16")
                l0c = T.alloc_l0c((num_mad_m_tiles, num_mad_n_tiles, MAD_M, MAD_N), "float32")
                epilogue_ub = T.alloc_shared((MAD_M, MAD_N), "bfloat16")
                T.annotate_buffer_versions(
                    {
                        l1a: config.num_l1_stages,
                        l1b: config.num_l1_stages,
                        l0a: config.num_l0_stages,
                        l0b: config.num_l0_stages,
                        epilogue_ub: epilogue_versions,
                    }
                )

                epilogue_idx = T.alloc_var("int32", init=0)
                T.set_mmad_direction("n")
                scheduler.init(block_idx)
                while scheduler.valid():
                    num_k_blocks = T.ceildiv(shape_k, BLOCK_K)
                    m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                    for k_block_idx in range(num_k_blocks):
                        k_idx = k_block_idx * BLOCK_K
                        actual_k = T.min(shape_k - k_idx, BLOCK_K)
                        with T.Task():
                            copy_a(gm_a, l1a, m_idx, k_idx, actual_m, actual_k, 0)
                            copy_b(gm_b, l1b, n_idx, k_idx, actual_n, actual_k, 0)
                        compute_k_block(l1a, l1b, l0a, l0b, l0c, k_block_idx, num_k_blocks, actual_m, actual_n, actual_k)
                    with T.Stage(0):
                        for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                            m_mad_idx = m_mad_tile_idx * MAD_M
                            if m_mad_idx < actual_m:
                                eff_mad_m = clamp(actual_m - m_mad_idx, 0, MAD_M)
                                for n_mad_tile_idx in T.Unroll(num_mad_n_tiles, explicit=True):
                                    n_mad_idx = n_mad_tile_idx * MAD_N
                                    if n_mad_idx < actual_n:
                                        eff_mad_n = clamp(actual_n - n_mad_idx, 0, MAD_N)
                                        if sid == (epilogue_idx & 1):
                                            for _ in T.serial(1):
                                                T.assume_no_conflict(gm_d)
                                                T.copy(
                                                    l0c[m_mad_tile_idx, n_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_n],
                                                    epilogue_ub[0:eff_mad_m, 0:eff_mad_n],
                                                    unit_flag_ctrl=3,
                                                )
                                                if n_idx + n_mad_idx == 0:
                                                    T.copy(
                                                        epilogue_ub[0:eff_mad_m, 0:1],
                                                        gm_d[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, 0:1],
                                                        l2_cache_ctrl=config.l2_ctrl_store_cd,
                                                    )
                                        epilogue_idx += 1
                    scheduler.next_block()

        return kernel

    return _compile()


def build_command(
    *,
    output_dir: Path,
    warmup: int = 3,
    launch_count: int = 1,
    aic_metrics: str = "Default",
    kernel_name: str = "kernel",
    replay_mode: str = "kernel",
    flush_l2: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    cmd = [
        "msprof",
        "op",
        f"--aic-metrics={aic_metrics}",
        f"--kernel-name={kernel_name}",
        f"--launch-count={launch_count}",
        f"--launch-skip-before-match={warmup}",
        f"--replay-mode={replay_mode}",
        f"--output={output_dir}",
        python_exe or sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--warmup",
        str(warmup),
        "--repeat",
        str(launch_count),
    ]
    if not flush_l2:
        cmd.append("--no-flush-l2")
    return cmd


def build_simulator_command(
    *,
    output_dir: Path,
    soc_version: str | None = None,
    warmup: int = 0,
    launch_count: int = 1,
    aic_metrics: str = "PipeUtilization,ResourceConflictRatio",
    kernel_name: str | None = None,
    dump: bool = True,
    core_id: str | None = None,
    python_exe: str | None = None,
) -> list[str]:
    soc = soc_version or os.environ.get("DEEPGEMM_SIM_SOC") or os.environ.get("SIM_SOC") or DEFAULT_SIM_SOC
    cmd = [
        "msprof",
        "op",
        "simulator",
        f"--soc-version={soc}",
        f"--launch-count={launch_count}",
        f"--aic-metrics={aic_metrics}",
        f"--dump={'on' if dump else 'off'}",
        f"--output={output_dir}",
    ]
    if kernel_name:
        cmd.append(f"--kernel-name={kernel_name}")
    if warmup > 0:
        cmd.append(f"--launch-skip-before-match={warmup}")
    if core_id is not None:
        cmd.append(f"--core-id={core_id}")
    cmd.extend(
        [
            python_exe or sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--warmup",
            str(warmup),
            "--repeat",
            str(launch_count),
            "--no-flush-l2",
        ]
    )
    return cmd


def run_worker(*, warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Compile and execute col-0 UB->GM bf16_gemm_nt (4096x4096x128 -> [4096, 1]) inside `msprof op`."""
    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores, direct_store=False, l2_ctrl_store_cd=2)
    # Compile with static (M, N, K) to eliminate dynamic shape scalar overhead in the loop/epilogue.
    kernel = build_col0_bf16_gemm(M, N, K, cfg)

    gen = torch.Generator().manual_seed(0)
    a_cpu = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    b_cpu = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    a = a_cpu.to(device)
    b = b_cpu.to(device)
    d = torch.empty((M, 1), device=device, dtype=torch.bfloat16)

    cache_buf = None
    if flush_l2:
        cache_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        torch.npu.synchronize(device)

    verify = os.environ.get("DEEPGEMM_VERIFY", "1") != "0"
    verified = False
    for idx in range(warmup):
        kernel(a, b, d)
        if verify and idx == 0:
            torch.npu.synchronize(device)
            expected = (a_cpu.float() @ b_cpu[0:1].float().T).bfloat16()
            torch.testing.assert_close(d.cpu(), expected, rtol=1e-2, atol=1e-2)
            verified = True
    torch.npu.synchronize(device)

    for _ in range(repeat):
        if cache_buf is not None:
            cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        kernel(a, b, d)
    torch.npu.synchronize(device)

    if verify and not verified:
        expected = (a_cpu.float() @ b_cpu[0:1].float().T).bfloat16()
        torch.testing.assert_close(d.cpu(), expected, rtol=1e-2, atol=1e-2)


def run_simulator_analysis(
    *,
    output_dir: Path | None = None,
    soc_version: str | None = None,
    warmup: int | None = None,
    launch_count: int | None = None,
    aic_metrics: str | None = None,
    kernel_name: str | None = None,
    dump: bool = True,
    core_id: str | None = None,
) -> Path:
    """Run `msprof op simulator` on col-0 UB->GM bf16_gemm_nt and report all output file paths."""
    if shutil.which("msprof") is None:
        raise RuntimeError("`msprof` CLI not found in PATH")

    out_dir = Path(output_dir or os.environ.get("DEEPGEMM_SIM_OUT_DIR", str(DEFAULT_SIM_OUT_DIR)))
    if out_dir.resolve() != THIS_DIR.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_warmup = int(os.environ.get("DEEPGEMM_SIM_WARMUP", "0")) if warmup is None else warmup
    sim_launches = int(os.environ.get("DEEPGEMM_SIM_LAUNCH_COUNT", "1")) if launch_count is None else launch_count
    sim_metrics = aic_metrics or os.environ.get("DEEPGEMM_SIM_METRICS", "PipeUtilization,ResourceConflictRatio")
    sim_kernel = kernel_name if kernel_name is not None else os.environ.get("DEEPGEMM_SIM_KERNEL_NAME")
    sim_core_id = core_id if core_id is not None else os.environ.get("DEEPGEMM_SIM_CORE_ID")

    cmd = build_simulator_command(
        output_dir=out_dir,
        soc_version=soc_version,
        warmup=sim_warmup,
        launch_count=sim_launches,
        aic_metrics=sim_metrics,
        kernel_name=sim_kernel,
        dump=dump,
        core_id=sim_core_id,
    )
    print(f"\nRunning simulator command:\n  {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"msprof op simulator failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    opprof_dirs = sorted(out_dir.rglob("OPPROF_*"))
    trace_files = sorted(out_dir.rglob("trace.json"))
    viz_files = sorted(out_dir.rglob("visualize_data.bin"))
    dump_dirs = sorted(p for p in out_dir.rglob("dump") if p.is_dir())
    csv_files = sorted(out_dir.rglob("*.csv"))

    if not opprof_dirs and not trace_files and not csv_files:
        raise RuntimeError(
            f"msprof op simulator exited 0 but produced NO output files in {out_dir}.\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    print(f"\n=== msprof op simulator output summary ({out_dir}) ===")
    print(f"  Output root       : {out_dir}")
    print(f"  OPPROF dir(s)     : {[str(p) for p in opprof_dirs] or 'none found'}")
    print(f"  Trace JSON        : {[str(p) for p in trace_files] or 'none found'}")
    print(f"  Insight visualize : {[str(p) for p in viz_files] or 'none found'}")
    print(f"  Dump dir(s)       : {[str(p) for p in dump_dirs] or 'none found'}")
    print(f"  CSV report(s)     : {[str(p) for p in csv_files] or 'none found'}")
    return out_dir


def test_bf16_4096x4096x128_col0_formula_and_command():
    """Host-side check verifying MFU/BWU math for [4096, 1] output and `msprof op` CLI."""
    flops = 2.0 * M * N * K
    assert flops == 4_294_967_296.0
    peak = _peak_bf16_tflops(DEFAULT_NUM_CORES, DEFAULT_AIC_CLOCK_MHZ)
    assert abs(peak - 378.4704) < 1e-3
    mfu = _compute_mfu(flops, 100.0, peak)
    assert abs(mfu - (flops / 100e-6 / 1e12) / peak) < 1e-9

    total_bytes = _bf16_col0_gemm_bytes(M, N, K)
    assert total_bytes == float((M * K + N * K + M) * 2)
    bw_gbps, bwu = _compute_bwu(total_bytes, 100.0, DEFAULT_PEAK_BW_GBPS)
    assert abs(bw_gbps - (total_bytes / 100e-6 / 1e9)) < 1e-9
    assert abs(bwu - bw_gbps / DEFAULT_PEAK_BW_GBPS) < 1e-9

    # Verify 256x256x128 SRAM budget (L1=512KiB, L0A/L0B=64KiB, L0C/UB=256KiB).
    assert (256 + 256) * 128 * 2 * 4 <= 512 * 1024
    assert 256 * 64 * 2 * 2 <= 64 * 1024
    assert 128 * 64 * 2 * 2 <= 64 * 1024
    assert 256 * 256 * 4 <= 256 * 1024
    assert 256 * 128 * 2 * 2 <= 256 * 1024

    cmd = build_command(output_dir=Path("/tmp/test_bf16_4096x4096x128_col0"))
    assert cmd[:2] == ["msprof", "op"]
    assert "--worker" in cmd

    sim_cmd = build_simulator_command(output_dir=Path("/tmp/test_bf16_4096x4096x128_col0_sim"))
    assert sim_cmd[:3] == ["msprof", "op", "simulator"]
    assert any(arg.startswith("--soc-version=") for arg in sim_cmd)
    assert "--dump=on" in sim_cmd
    assert "--no-flush-l2" in sim_cmd


@requires_ascend
def test_bf16_4096x4096x128_col0_mfu():
    """Run `msprof op` on col-0 UB->GM bf16_gemm_nt (M=4096, N=4096, K=128 -> [4096, 1])."""
    if shutil.which("msprof") is None:
        msg = "`msprof` CLI not found in PATH"
        if pytest is not None:
            pytest.skip(msg)
        raise unittest.SkipTest(msg)

    warmup = int(os.environ.get("DEEPGEMM_MSPROF_WARMUP", "3"))
    launch_count = int(os.environ.get("DEEPGEMM_MSPROF_LAUNCH_COUNT", "1"))
    aic_metrics = os.environ.get("DEEPGEMM_MSPROF_METRICS", "Default")
    kernel_name = os.environ.get("DEEPGEMM_MSPROF_KERNEL_NAME", "kernel")
    flush_l2 = os.environ.get("DEEPGEMM_MSPROF_FLUSH_L2", "1") != "0"
    keep_raw = os.environ.get("DEEPGEMM_MSPROF_KEEP_RAW", "0") == "1"
    out_dir = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", str(DEFAULT_MSPROF_OUT_DIR)))
    if out_dir.resolve() != THIS_DIR.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores, direct_store=False, l2_ctrl_store_cd=2)
    clock_mhz = _aic_clock_mhz()
    peak_bf16_tflops = _peak_bf16_tflops(num_cores, clock_mhz)
    peak_bw_gbps = _peak_bw_gbps()
    flops = 2.0 * M * N * K
    total_bytes = _bf16_col0_gemm_bytes(M, N, K)

    cmd = build_command(
        output_dir=out_dir,
        warmup=warmup,
        launch_count=launch_count,
        aic_metrics=aic_metrics,
        kernel_name=kernel_name,
        flush_l2=flush_l2,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"msprof op failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    try:
        metrics = parse_msprof_op_output(out_dir, proc.stdout)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ) from exc
    tflops = flops / (metrics.duration_us * 1e-6) / 1e12
    mfu_pct = _compute_mfu(flops, metrics.duration_us, peak_bf16_tflops) * 100.0
    bw_gbps, bwu = _compute_bwu(total_bytes, metrics.duration_us, peak_bw_gbps)
    bwu_pct = bwu * 100.0
    if not keep_raw:
        shutil.rmtree(out_dir, ignore_errors=True)

    print(
        f"\n=== bf16_gemm_nt col0 (M={M}, N={N}, K={K}, out=[{M},1]) `msprof op` Benchmark on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_bf16={peak_bf16_tflops:.2f} TFLOPS, "
        f"peak_bw={peak_bw_gbps:.0f} GB/s) ==="
    )
    print(format_strategy(cfg))
    print(
        f"\n{'Shape':<14} {'BLOCK (MxNxK)':<14} {'MAD (MxNxK)':<14} {'Cores':>5} | "
        f"{'Dur (us)':>10} {'TFLOPS':>8} {'MFU%':>7} {'BW(GB/s)':>9} {'BWU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 126)
    fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"
    print(
        f"{f'{M}x{N}x{K}':<14} {f'{cfg.block_m}x{cfg.block_n}x{cfg.block_k}':<14} "
        f"{f'{cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}':<14} {cfg.num_blocks:>5} | "
        f"{metrics.duration_us:>10.2f} {tflops:>8.2f} {mfu_pct:>6.2f}% {bw_gbps:>9.2f} {bwu_pct:>6.2f}% | "
        f"{fmt_pct(metrics.aic_mac_ratio)} {fmt_pct(metrics.aic_scalar_ratio)} "
        f"{fmt_pct(metrics.aic_mte2_ratio)} {fmt_pct(metrics.aic_fixpipe_ratio)}"
    )


@requires_ascend
def test_bf16_4096x4096x128_col0_simulator():
    """Run `msprof op simulator` on col-0 UB->GM bf16_gemm_nt and keep output files."""
    if shutil.which("msprof") is None:
        msg = "`msprof` CLI not found in PATH"
        if pytest is not None:
            pytest.skip(msg)
        raise unittest.SkipTest(msg)

    out_dir = run_simulator_analysis()
    assert out_dir.exists()


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="bf16_gemm_nt 4096x4096x128 col0 [4096,1] msprof op benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--no-flush-l2", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        cli = _parse_cli_args(sys.argv[1:])
        run_worker(warmup=cli.warmup, repeat=cli.repeat, flush_l2=not cli.no_flush_l2)
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))
    else:
        class _Runner(unittest.TestCase):
            def test_formula_and_command(self):
                test_bf16_4096x4096x128_col0_formula_and_command()

            def test_mfu(self):
                test_bf16_4096x4096x128_col0_mfu()

            def test_simulator(self):
                test_bf16_4096x4096x128_col0_simulator()

        unittest.main()
