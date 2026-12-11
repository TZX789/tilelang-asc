"""Standalone BF16 NT GEMM kernel (M=4096, N=4096, K=128) extracted from DeepGEMM.

Queries `examples/ascend/deepgemm/_heuristics.pyx` (`tilelang_deepgemm_heuristics`)
for the tiling and multibuffering strategy, then builds a self-contained TileLang
Cube kernel matching `api.bf16_gemm_nt` (`direct_store=True`, `l2_ctrl_store_cd=2`).

Usage on an Ascend NPU host:
    python examples/ascend/example_bf16_gemm_4096x4096x128.py
    python examples/ascend/example_bf16_gemm_4096x4096x128.py --no-bench
    python examples/ascend/example_bf16_gemm_4096x4096x128.py --msprof-op --compare-api
"""

from __future__ import annotations

import argparse
import csv
import enum
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_LIB = REPO_ROOT / "build" / "lib"
if str(REPO_ROOT) not in sys.path:
    if BUILD_LIB.exists() and (REPO_ROOT / "build" / "tvm").exists():
        sys.path.insert(0, str(REPO_ROOT))
    else:
        sys.path.append(str(REPO_ROOT))

M = 4096
N = 4096
K = 128

# Ascend 950PR nominal constants (28 AI Cube cores @ 1650 MHz, 8192 BF16 FLOPs/cycle/core, 1600 GB/s HBM).
BF16_FLOPS_PER_CYCLE = 8192
DEFAULT_NUM_CORES = 28
DEFAULT_AIC_CLOCK_MHZ = 1650.0
DEFAULT_PEAK_BW_GBPS = 1600.0

# Release compiler-reserved UB regions to match DeepGEMM's compilation flags.
COMPILE_FLAGS = [
    "--cce-disable-vf-stack-reserved-ubuf",
    "--cce-disable-asc-reserved-ubuf",
]


class Major(enum.Enum):
    K = 0
    MN = 1


class GemmType(enum.Enum):
    Normal = 0
    MGroupedContiguousWithPsumLayout = 1
    KGroupedContiguousWithPsumLayout = 2
    Batched = 3


@dataclass(frozen=True)
class GemmDesc:
    """Host metadata matching the Cython descriptor in `examples/ascend/deepgemm/_heuristics.pyx`."""

    m: int
    n: int
    k: int
    a_dtype: str
    b_dtype: str
    cd_dtype: str
    major_a: Major = Major.K
    major_b: Major = Major.K
    acc: bool = False
    gemm_type: GemmType = GemmType.Normal
    num_groups: int = 0
    expected_m: int = 0
    expected_k: int = 0
    num_cores: int = DEFAULT_NUM_CORES
    epilogue_kind: str = "identity"
    outer_stride_a: int = 0
    outer_stride_b: int = 0
    outer_stride_d: int = 0
    output_alignment: int = 0
    compiled_dims: str = "nk"
    stride_batch_a: int = 0
    stride_batch_b: int = 0


@dataclass(frozen=True)
class GemmConfig:
    """Resolved tiling, multibuffering, L2 cache hints, and grid configuration."""

    block_m: int
    block_n: int
    block_k: int
    mad_m: int
    mad_n: int
    mad_k: int
    num_l1_stages: int
    num_l0_stages: int
    num_epilogue_stages: int
    num_l1_sf_stages: int
    sf_k_blocks: int
    l2_ctrl_a: int
    l2_ctrl_b: int
    l2_ctrl_store_cd: int
    num_blocks: int
    direct_store: bool = False
    dual_aiv_dequant: bool = False
    resident_a: bool = False
    resident_b: bool = False
    resident_sf: bool = False


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _load_heuristics_select():
    """Import `select_gemm_config` compiled from `examples/ascend/deepgemm/_heuristics.pyx`."""
    try:
        import tilelang  # noqa: F401
        from tilelang_deepgemm_heuristics import select_gemm_config
        return select_gemm_config
    except Exception:
        if BUILD_LIB.exists() and str(BUILD_LIB) not in sys.path:
            sys.path.insert(0, str(BUILD_LIB))
        from tilelang_deepgemm_heuristics import select_gemm_config
        return select_gemm_config


def resolve_heuristic_config(
    num_cores: int = DEFAULT_NUM_CORES,
    *,
    direct_store: bool = True,
    l2_ctrl_store_cd: int = 2,
) -> GemmConfig:
    """Query `_heuristics.pyx` for BF16 NT (M=4096, N=4096, K=128) and apply execution caps."""
    select_gemm_config = _load_heuristics_select()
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
        epilogue_kind="identity",
        outer_stride_a=K,
        outer_stride_b=K,
        outer_stride_d=N,
        compiled_dims="mnk",
    )
    cfg = select_gemm_config(desc, GemmConfig)
    num_tiles = _ceil_div(M, cfg.block_m) * _ceil_div(N, cfg.block_n)
    num_blocks = min(cfg.num_blocks, num_tiles)
    num_l1_stages = cfg.num_l1_stages
    if cfg.resident_a:
        tile_bytes = (cfg.block_m + cfg.block_n) * cfg.block_k * 2
        num_l1_stages = min(num_l1_stages, 512 * 1024 // tile_bytes)
    return replace(
        cfg,
        num_blocks=num_blocks,
        num_l1_stages=num_l1_stages,
        num_epilogue_stages=min(cfg.num_epilogue_stages, 8),
        resident_a=False,
        resident_b=False,
        resident_sf=False,
        direct_store=direct_store,
        l2_ctrl_store_cd=l2_ctrl_store_cd,
    )


def format_strategy(cfg: GemmConfig) -> str:
    """Format the resolved tiling and multibuffering strategy."""
    m_tiles = _ceil_div(M, cfg.block_m)
    n_tiles = _ceil_div(N, cfg.block_n)
    total_tiles = m_tiles * n_tiles
    waves = _ceil_div(total_tiles, cfg.num_blocks)
    return "\n".join(
        [
            f"Strategy for standalone bf16_gemm_nt (M={M}, N={N}, K={K}, dtype=bfloat16, cores={cfg.num_blocks}):",
            f"  Tiling         : BLOCK={cfg.block_m}x{cfg.block_n}x{cfg.block_k}, MAD={cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}",
            f"  Tile grid      : {m_tiles}x{n_tiles}={total_tiles} tiles ({waves} waves on {cfg.num_blocks} cores)",
            f"  Multibuffering : L1={cfg.num_l1_stages}, L0A/L0B={cfg.num_l0_stages}, L0C=1, UB={cfg.num_epilogue_stages}",
            f"  L2 & Epilogue  : l2_ctrl=(A:{cfg.l2_ctrl_a}, B:{cfg.l2_ctrl_b}, CD:{cfg.l2_ctrl_store_cd}), "
            f"direct_store={cfg.direct_store}",
        ]
    )


def bf16_gemm_4096x4096x128_prog(config: GemmConfig):
    """Build the standalone TileLang PrimFunc for BF16 NT GEMM (4096x4096x128).

    Follows DeepGEMM's extracted schedule:
    - Persistent `T.AscendTileScheduler` (GROUP_M=4 swizzle + N-first snake traversal)
    - Multi-buffered L1 (`num_l1_stages=4`) and L0A/L0B (`num_l0_stages=2`)
    - L0A/L0B reuse across MAD tiles when `ceil_div(actual_k, MAD_K) == num_l0_stages`
    - Direct L0C -> GM FixPipe store (`unit_flag_ctrl=3`, `l2_cache_ctrl=config.l2_ctrl_store_cd`)
      when `direct_store=True`, avoiding UB roundtrip and AIV launch overhead.
    """
    import tilelang.ascend.language as T

    BLOCK_M, BLOCK_N, BLOCK_K = config.block_m, config.block_n, config.block_k
    MAD_M, MAD_N, MAD_K = config.mad_m, config.mad_n, config.mad_k
    assert BLOCK_K % MAD_K == 0
    num_mad_m_tiles = BLOCK_M // MAD_M
    num_mad_n_tiles = BLOCK_N // MAD_N
    num_k_blocks = (K + BLOCK_K - 1) // BLOCK_K
    direct_store = config.direct_store
    epilogue_versions = (config.num_epilogue_stages, "auto")

    def _clamp(value, lower, upper):
        return T.max(T.min(value, upper), lower)

    @T.macro
    def compute_k_block(l1a, l1b, l0a, l0b, l0c, k_block_idx, actual_m, actual_n, actual_k):
        with T.Stage(0):
            reuse_l0 = T.ceildiv(actual_k, MAD_K) == config.num_l0_stages
            for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                m_mad_idx = m_mad_tile_idx * MAD_M
                if m_mad_idx < actual_m:
                    eff_mad_m = _clamp(actual_m - m_mad_idx, 0, MAD_M)
                    for n_mad_tile_idx in T.Unroll(num_mad_n_tiles, explicit=True):
                        n_mad_idx = n_mad_tile_idx * MAD_N
                        if n_mad_idx < actual_n:
                            eff_mad_n = _clamp(actual_n - n_mad_idx, 0, MAD_N)
                            for k_mad_tile_idx in T.serial(
                                T.ceildiv(actual_k, MAD_K),
                                annotations={"multi_buffer_eligible": [l0a, l0b]},
                            ):
                                with T.Stage(0):
                                    k_mad_idx = k_mad_tile_idx * MAD_K
                                    eff_mad_k = _clamp(actual_k - k_mad_idx, 0, MAD_K)
                                    is_first = k_block_idx == 0 and k_mad_idx == 0
                                    is_last = k_block_idx + 1 >= num_k_blocks and k_mad_idx + MAD_K >= actual_k
                                    unit_flag_ctrl = T.Select(is_last, 3, 2)
                                    if n_mad_tile_idx == 0 or not reuse_l0:
                                        T.copy(
                                            l1a[m_mad_idx : m_mad_idx + eff_mad_m, k_mad_idx : k_mad_idx + eff_mad_k],
                                            l0a[0:eff_mad_m, 0:eff_mad_k],
                                        )
                                    if num_mad_n_tiles != 1 or m_mad_tile_idx == 0 or not reuse_l0:
                                        T.copy(
                                            l1b[n_mad_idx : n_mad_idx + eff_mad_n, k_mad_idx : k_mad_idx + eff_mad_k],
                                            l0b[0:eff_mad_n, 0:eff_mad_k],
                                        )
                                    T.gemm(
                                        l0a[0:eff_mad_m, 0:eff_mad_k],
                                        l0b[0:eff_mad_n, 0:eff_mad_k],
                                        l0c[m_mad_tile_idx, n_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_n],
                                        transpose_B=True,
                                        clear_accum=is_first,
                                        unit_flag_ctrl=unit_flag_ctrl,
                                    )

    @T.macro
    def run_gemm_tile(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, m_idx, n_idx, actual_m, actual_n):
        for k_block_idx in range(num_k_blocks):
            k_idx = k_block_idx * BLOCK_K
            actual_k = T.min(K - k_idx, BLOCK_K)
            with T.Task():
                T.copy(
                    gm_a[m_idx : m_idx + actual_m, k_idx : k_idx + actual_k],
                    l1a[0:actual_m, 0:actual_k],
                    l2_cache_ctrl=config.l2_ctrl_a,
                )
                T.copy(
                    gm_b[n_idx : n_idx + actual_n, k_idx : k_idx + actual_k],
                    l1b[0:actual_n, 0:actual_k],
                    l2_cache_ctrl=config.l2_ctrl_b,
                )
            compute_k_block(l1a, l1b, l0a, l0b, l0c, k_block_idx, actual_m, actual_n, actual_k)

    if direct_store:

        @T.prim_func
        def kernel(
            gm_a: T.Tensor((M, K), "bfloat16"),
            gm_b: T.Tensor((N, K), "bfloat16"),
            gm_d: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(config.num_blocks) as block_idx:
                scheduler = T.AscendTileScheduler(
                    block_m=BLOCK_M,
                    block_n=BLOCK_N,
                    num_cores=config.num_blocks,
                    shape_m=M,
                    shape_n=N,
                )
                l1a = T.alloc_l1((BLOCK_M, BLOCK_K), "bfloat16")
                l1b = T.alloc_l1((BLOCK_N, BLOCK_K), "bfloat16")
                l0a = T.alloc_l0a((MAD_M, MAD_K), "bfloat16")
                l0b = T.alloc_l0b((MAD_N, MAD_K), "bfloat16")
                l0c = T.alloc_l0c((num_mad_m_tiles, num_mad_n_tiles, MAD_M, MAD_N), "float32")
                T.annotate_buffer_versions(
                    {
                        l1a: config.num_l1_stages,
                        l1b: config.num_l1_stages,
                        l0a: config.num_l0_stages,
                        l0b: config.num_l0_stages,
                    }
                )

                T.set_mmad_direction("n")
                scheduler.init(block_idx)
                while scheduler.valid():
                    m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                    run_gemm_tile(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, m_idx, n_idx, actual_m, actual_n)
                    with T.Stage(0):
                        for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                            m_mad_idx = m_mad_tile_idx * MAD_M
                            if m_mad_idx < actual_m:
                                eff_mad_m = _clamp(actual_m - m_mad_idx, 0, MAD_M)
                                for n_mad_tile_idx in T.Unroll(num_mad_n_tiles, explicit=True):
                                    n_mad_idx = n_mad_tile_idx * MAD_N
                                    if n_mad_idx < actual_n:
                                        eff_mad_n = _clamp(actual_n - n_mad_idx, 0, MAD_N)
                                        T.copy(
                                            l0c[m_mad_tile_idx, n_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_n],
                                            gm_d[
                                                m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m,
                                                n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n,
                                            ],
                                            unit_flag_ctrl=3,
                                            l2_cache_ctrl=config.l2_ctrl_store_cd,
                                        )
                    scheduler.next_block()

        return kernel

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, N), "bfloat16"),
    ):
        with T.MixedKernel(config.num_blocks) as (block_idx, sid):
            scheduler = T.AscendTileScheduler(
                block_m=BLOCK_M,
                block_n=BLOCK_N,
                num_cores=config.num_blocks,
                shape_m=M,
                shape_n=N,
            )
            l1a = T.alloc_l1((BLOCK_M, BLOCK_K), "bfloat16")
            l1b = T.alloc_l1((BLOCK_N, BLOCK_K), "bfloat16")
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
                m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                run_gemm_tile(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, m_idx, n_idx, actual_m, actual_n)
                with T.Stage(0):
                    for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                        m_mad_idx = m_mad_tile_idx * MAD_M
                        if m_mad_idx < actual_m:
                            eff_mad_m = _clamp(actual_m - m_mad_idx, 0, MAD_M)
                            for n_mad_tile_idx in T.Unroll(num_mad_n_tiles, explicit=True):
                                n_mad_idx = n_mad_tile_idx * MAD_N
                                if n_mad_idx < actual_n:
                                    eff_mad_n = _clamp(actual_n - n_mad_idx, 0, MAD_N)
                                    if sid == (epilogue_idx & 1):
                                        for _ in T.serial(1):
                                            T.assume_no_conflict(gm_d)
                                            T.copy(
                                                l0c[m_mad_tile_idx, n_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_n],
                                                epilogue_ub[0:eff_mad_m, 0:eff_mad_n],
                                                unit_flag_ctrl=3,
                                            )
                                            T.copy(
                                                epilogue_ub[0:eff_mad_m, 0:eff_mad_n],
                                                gm_d[
                                                    m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m,
                                                    n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n,
                                                ],
                                                l2_cache_ctrl=config.l2_ctrl_store_cd,
                                            )
                                    epilogue_idx += 1
                scheduler.next_block()

    return kernel


def build_bf16_gemm_4096x4096x128(config: GemmConfig | None = None, *, target=None):
    """Compile the standalone BF16 NT GEMM kernel (4096x4096x128)."""
    import tilelang

    cfg = config or resolve_heuristic_config()
    prog = bf16_gemm_4096x4096x128_prog(cfg)
    return tilelang.compile(prog, target=target, compile_flags=COMPILE_FLAGS)


def ref_program(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Independent FP32 accumulation reference rounded to BF16: (A @ B.T).bfloat16()."""
    return (a.float() @ b.float().T).bfloat16()


def _aic_clock_mhz() -> float:
    return float(os.environ.get("DEEPGEMM_AIC_CLOCK_MHZ", str(DEFAULT_AIC_CLOCK_MHZ)))


def _peak_bf16_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * BF16_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _peak_bw_gbps() -> float:
    return float(os.environ.get("DEEPGEMM_PEAK_BW_GBPS", str(DEFAULT_PEAK_BW_GBPS)))


def _bf16_gemm_bytes(m: int = M, n: int = N, k: int = K) -> float:
    """Minimum algorithmic GM traffic in bytes for C[M,N] = A[M,K] @ B[N,K]^T in BF16."""
    return float((m * k + n * k + m * n) * 2)


def _compute_mfu(flops: float, latency_us: float, peak_tflops: float) -> float:
    achieved_tflops = flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


def _compute_bwu(total_bytes: float, latency_us: float, peak_bw_gbps: float) -> tuple[float, float]:
    achieved_bw_gbps = total_bytes / (latency_us * 1e-6) / 1e9
    return achieved_bw_gbps, achieved_bw_gbps / peak_bw_gbps


def _parse_msprof_op_output(output_dir: Path, stdout_text: str = "") -> dict[str, float | str | None]:
    opprof_dirs = sorted(output_dir.glob("OPPROF_*"))
    search_root = opprof_dirs[-1] if opprof_dirs else output_dir

    def _parse_float(value: str | None) -> float | None:
        if value is None:
            return None
        text = value.strip().rstrip("%")
        if not text or text.upper() in ("N/A", "NA", "NONE", "-"):
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def _pick(row: dict[str, str], keys: tuple[str, ...]) -> float | None:
        lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
        for key in keys:
            val = _parse_float(lowered.get(key.lower()))
            if val is not None:
                return val
        return None

    duration_us = None
    aic_mac_ratio = aic_scalar_ratio = aic_mte2_ratio = aic_fixpipe_ratio = None
    for csv_path in sorted(search_root.rglob("*.csv")):
        name_low = csv_path.name.lower()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        if any(tag in name_low for tag in ("opbasicinfo", "op_basic_info", "op_summary")):
            durations = [
                d
                for r in rows
                if (d := _pick(r, ("Task Duration(us)", "Op Duration(us)", "Duration(us)", "task_duration(us)", "duration(us)")))
                is not None
                and d > 0
            ]
            if durations:
                duration_us = sum(durations) / len(durations)
        if any(tag in name_low for tag in ("pipeutilization", "pipe_utilization", "op_summary", "arithmetic")):
            for dst, cols in (
                ("mac", ("aic_mac_ratio", "mac_ratio")),
                ("scalar", ("aic_scalar_ratio", "scalar_ratio")),
                ("mte2", ("aic_mte2_ratio", "mte2_ratio")),
                ("fixp", ("aic_fixpipe_ratio", "fixpipe_ratio")),
            ):
                vals = [v for r in rows if (v := _pick(r, cols)) is not None]
                if vals:
                    avg = sum(vals) / len(vals)
                    if dst == "mac":
                        aic_mac_ratio = avg
                    elif dst == "scalar":
                        aic_scalar_ratio = avg
                    elif dst == "mte2":
                        aic_mte2_ratio = avg
                    else:
                        aic_fixpipe_ratio = avg

    if duration_us is None and stdout_text:
        match = re.search(r"(?:Task|Op)?\s*Duration\s*\(us\)\s*[:=|\t ]+([0-9]+(?:\.[0-9]+)?)", stdout_text, re.I)
        if match:
            duration_us = float(match.group(1))
    if duration_us is None or duration_us <= 0:
        raise RuntimeError(f"Failed to parse positive kernel duration from {search_root}")
    return {
        "duration_us": duration_us,
        "aic_mac_ratio": aic_mac_ratio,
        "aic_scalar_ratio": aic_scalar_ratio,
        "aic_mte2_ratio": aic_mte2_ratio,
        "aic_fixpipe_ratio": aic_fixpipe_ratio,
    }


def verify_correctness(kernel, device: torch.device, *, rtol: float = 1e-2, atol: float = 1e-2) -> None:
    """Check standalone kernel against FP32 reference using deterministic CPU inputs and NaN sentinel."""
    gen = torch.Generator().manual_seed(0)
    # 1. Exact small-integer test with NaN sentinel to expose missed writes.
    a_int_cpu = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    b_int_cpu = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    d = torch.full((M, N), float("nan"), device=device, dtype=torch.bfloat16)
    kernel(a_int_cpu.to(device), b_int_cpu.to(device), d)
    torch.npu.synchronize(device)
    torch.testing.assert_close(d.cpu(), ref_program(a_int_cpu, b_int_cpu), rtol=0, atol=0)

    # 2. General Gaussian BF16 test.
    a_fp_cpu = torch.randn((M, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    b_fp_cpu = torch.randn((N, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    d.fill_(float("nan"))
    kernel(a_fp_cpu.to(device), b_fp_cpu.to(device), d)
    torch.npu.synchronize(device)
    torch.testing.assert_close(d.cpu(), ref_program(a_fp_cpu, b_fp_cpu), rtol=rtol, atol=atol)


def run_worker(*, variant: str = "standalone", warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Worker invoked inside `msprof op` for either `standalone` or DeepGEMM `api`."""
    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))

    gen = torch.Generator().manual_seed(0)
    a_cpu = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    b_cpu = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    a = a_cpu.to(device)
    b = b_cpu.to(device)
    d = torch.empty((M, N), device=device, dtype=torch.bfloat16)

    if variant == "standalone":
        cfg = resolve_heuristic_config(num_cores, direct_store=True, l2_ctrl_store_cd=2)
        kernel = build_bf16_gemm_4096x4096x128(cfg)
        launch = lambda: kernel(a, b, d)
    elif variant == "api":
        from examples.ascend.deepgemm import api

        launch = lambda: api.bf16_gemm_nt(a, b, d)
    elif variant == "deepgemm_direct":
        from examples.ascend.deepgemm.config import GemmType, Major
        from examples.ascend.deepgemm.kernels import build_bf16_gemm

        cfg = resolve_heuristic_config(num_cores, direct_store=True, l2_ctrl_store_cd=2)
        kernel = build_bf16_gemm(None, N, K, Major.K, Major.K, "bfloat16", False, cfg, "identity", GemmType.Normal)
        launch = lambda: kernel(a, b, d, 1.0)
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    cache_buf = None
    if flush_l2:
        cache_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        torch.npu.synchronize(device)

    verify = os.environ.get("DEEPGEMM_VERIFY", "1") != "0"
    for idx in range(warmup):
        launch()
        if verify and idx == 0:
            torch.npu.synchronize(device)
            torch.testing.assert_close(d.cpu(), ref_program(a_cpu, b_cpu), rtol=1e-2, atol=1e-2)
    torch.npu.synchronize(device)

    for _ in range(repeat):
        if cache_buf is not None:
            cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        launch()
    torch.npu.synchronize(device)


def run_msprof_op_benchmark(*, compare_api: bool = False, warmup: int = 3, launch_count: int = 1, flush_l2: bool = True) -> None:
    if shutil.which("msprof") is None:
        raise RuntimeError("`msprof` CLI not found in PATH")

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores, direct_store=True, l2_ctrl_store_cd=2)
    clock_mhz = _aic_clock_mhz()
    peak_bf16 = _peak_bf16_tflops(num_cores, clock_mhz)
    peak_bw = _peak_bw_gbps()
    flops = 2.0 * M * N * K
    total_bytes = _bf16_gemm_bytes(M, N, K)

    variants = ["standalone", "deepgemm_direct", "api"] if compare_api else ["standalone"]
    print(format_strategy(cfg))
    print(
        f"\n{'Variant':<16} {'Dur (us)':>10} {'TFLOPS':>8} {'MFU%':>7} {'BW(GB/s)':>9} {'BWU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 102)
    fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"

    for variant in variants:
        out_dir = Path("/tmp") / f"msprof_op_standalone_bf16_4096x4096x128_{variant}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "msprof",
            "op",
            "--aic-metrics=Default",
            "--kernel-name=kernel",
            f"--launch-count={launch_count}",
            f"--launch-skip-before-match={warmup}",
            "--replay-mode=kernel",
            f"--output={out_dir}",
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            f"--variant={variant}",
            f"--warmup={warmup}",
            f"--repeat={launch_count}",
        ]
        if not flush_l2:
            cmd.append("--no-flush-l2")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"msprof op failed for {variant}:\n{proc.stdout}\n{proc.stderr}")
        m = _parse_msprof_op_output(out_dir, proc.stdout)
        dur_us = float(m["duration_us"])
        tflops = flops / (dur_us * 1e-6) / 1e12
        mfu_pct = _compute_mfu(flops, dur_us, peak_bf16) * 100.0
        bw_gbps, bwu = _compute_bwu(total_bytes, dur_us, peak_bw)
        print(
            f"{variant:<16} {dur_us:>10.2f} {tflops:>8.2f} {mfu_pct:>6.2f}% {bw_gbps:>9.2f} {bwu * 100:>6.2f}% | "
            f"{fmt_pct(m['aic_mac_ratio'])} {fmt_pct(m['aic_scalar_ratio'])} "
            f"{fmt_pct(m['aic_mte2_ratio'])} {fmt_pct(m['aic_fixpipe_ratio'])}"
        )
        shutil.rmtree(out_dir, ignore_errors=True)


def run_regression_perf(num_cores: int = DEFAULT_NUM_CORES) -> float:
    """Correctness + `do_bench` MFU/BWU report matching `examples/ascend/example_gemm.py`."""
    from tilelang.profiler import do_bench

    device = torch.device("npu", torch.npu.current_device())
    actual_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(actual_cores or num_cores, direct_store=True, l2_ctrl_store_cd=2)
    kernel = build_bf16_gemm_4096x4096x128(cfg)
    verify_correctness(kernel, device)
    print(format_strategy(cfg))
    print("standalone bf16_gemm_nt (4096x4096x128): correctness passed")

    a = torch.randint(-2, 3, (M, K), device=device, dtype=torch.int32).to(torch.bfloat16)
    b = torch.randint(-2, 3, (N, K), device=device, dtype=torch.int32).to(torch.bfloat16)
    d = torch.empty((M, N), device=device, dtype=torch.bfloat16)

    prof = do_bench(lambda: kernel(a, b, d), backend="msprof_detail", _n_warmup=30, _n_repeat=50)
    dur_us = prof.dur_us
    flops = 2.0 * M * N * K
    total_bytes = _bf16_gemm_bytes(M, N, K)
    clock_mhz = _aic_clock_mhz()
    peak_bf16 = _peak_bf16_tflops(cfg.num_blocks, clock_mhz)
    peak_bw = _peak_bw_gbps()
    tflops = prof.tflops(flops)
    mfu_pct = _compute_mfu(flops, dur_us, peak_bf16) * 100.0
    bw_gbps, bwu = _compute_bwu(total_bytes, dur_us, peak_bw)
    print(
        f"standalone bf16_gemm_nt (M={M}, N={N}, K={K}): "
        f"{dur_us:.2f} us | {tflops:.2f} TFLOPS (MFU {mfu_pct:.2f}%) | "
        f"{bw_gbps:.2f} GB/s (BWU {bwu * 100:.2f}%)"
    )
    return prof.dur_ns / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True, help="benchmark after correctness checks")
    parser.add_argument("--msprof-op", action="store_true", help="benchmark using `msprof op` CLI")
    parser.add_argument("--compare-api", action="store_true", help="compare standalone kernel against DeepGEMM api/direct with `--msprof-op`")
    parser.add_argument("--worker", action="store_true", help="internal worker mode invoked by `msprof op`")
    parser.add_argument("--variant", default="standalone", choices=("standalone", "deepgemm_direct", "api"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-flush-l2", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(variant=args.variant, warmup=args.warmup, repeat=args.repeat, flush_l2=not args.no_flush_l2)
        return
    if args.msprof_op:
        run_msprof_op_benchmark(
            compare_api=args.compare_api,
            warmup=args.warmup,
            launch_count=args.repeat,
            flush_l2=not args.no_flush_l2,
        )
        return

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores, direct_store=True, l2_ctrl_store_cd=2)
    kernel = build_bf16_gemm_4096x4096x128(cfg)
    verify_correctness(kernel, device)
    print(format_strategy(cfg))
    print("standalone bf16_gemm_nt (4096x4096x128): correctness passed")
    if args.bench:
        run_regression_perf(num_cores)


if __name__ == "__main__":
    main()
