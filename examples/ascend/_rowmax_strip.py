"""Row-strip variant of the BF16 NT GEMM + row-max kernel (experimental).

Each core owns a whole M strip and loops over all N tiles, accumulating the
per-row maximum locally in UB.  This removes the per-MAD_N atomic GM stores
that dominate the baseline epilogue.

Independent FP32 experiments for 148x256 strips with MAD_N=128:
ROWMAX_UNIFORM=1 moves the tail split to the final store.
ROWMAX_RESIDENT=1 keeps A in L0A across N.
ROWMAX_FULL_K=1 with ROWMAX_RESIDENT=1 uses a single K128 MMAD per MAD_N.
ROWMAX_INTERLEAVE=1 requests a drain after each MAD_N result.
ROWMAX_RING3=1 rotates three L0C and UB slots with resident A.
ROWMAX_SWAP_TAIL=1 exchanges the work of blocks 18 and 27.
ROWMAX_SPLIT_TAIL=1 uses 28x144 main rows and splits the final 64 rows across N.
ROWMAX_LARGE_FIRST=1 or ROWMAX_LARGE_LAST=1 puts four 160-row strips at
the start or end of the grid. The other 24 strips each own 144 rows.
With ROWMAX_LARGE_FIRST=1, ROWMAX_SPECIALIZE=1 selects a separate N loop
per strip size and ROWMAX_L0B4=1 uses four K64 L0B slots.
ROWMAX_B_GROUPS=4 or 16 staggers the first B tile on the E23 schedule.

Optional f16 epilogue (ROWMAX_F16=1) splits the strip's L0C into two M sub-tiles
so each AIV can drain its own zero-origin L0C tile and convert fp32 -> fp16
during FIXP, halving L0C->UB traffic.
"""

from __future__ import annotations

import os

M = 4096
N = 4096
K = 128

COMPILE_FLAGS = [
    "--cce-disable-vf-stack-reserved-ubuf",
    "--cce-disable-asc-reserved-ubuf",
]

NEG_BIG = -3.0e38


def _int_env(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _strip_geometry():
    block_m = _int_env("ROWMAX_BLOCK_M", 148)
    block_n = _int_env("ROWMAX_BLOCK_N", 256)
    mad_n = _int_env("ROWMAX_MAD_N", 128)
    if block_m % 2 != 0:
        raise ValueError(f"ROWMAX_BLOCK_M must be a multiple of 2, got {block_m}")
    if mad_n % 64 != 0 or block_n % mad_n != 0 or mad_n not in (128, 256):
        raise ValueError(f"invalid MAD_N={mad_n} for BLOCK_N={block_n}")
    if block_m * block_n * 4 > 256 * 1024:
        raise ValueError("L0C overflow for strip variant")
    num_m_tiles = (M + block_m - 1) // block_m
    if num_m_tiles > 28:
        raise ValueError(f"row-strip needs <= 28 M strips, got {num_m_tiles}")
    return block_m, block_n, mad_n, num_m_tiles


def build_strip(config, *, target=None, diagnostic=None, fixp_rows=None, replay=False, short_trace=False):
    """Build the row-max kernel. Partial outputs and custom row counts are reserved for probe_mfu.py."""
    import tilelang
    import tilelang.ascend.language as T

    block_m, block_n, MAD_N, num_m_tiles = _strip_geometry()
    base_geometry = (block_m, block_n, MAD_N) == (148, 256, 128)
    split_tail = os.environ.get("ROWMAX_SPLIT_TAIL") == "1"
    large_first = os.environ.get("ROWMAX_LARGE_FIRST") == "1"
    large_last = os.environ.get("ROWMAX_LARGE_LAST") == "1"
    mixed_rows = large_first or large_last
    specialize = os.environ.get("ROWMAX_SPECIALIZE") == "1"
    l0b4 = os.environ.get("ROWMAX_L0B4") == "1"
    b_groups = _int_env("ROWMAX_B_GROUPS", 1)
    if b_groups not in (1, 4, 16):
        raise ValueError("ROWMAX_B_GROUPS must be 1, 4 or 16")
    if b_groups != 1 and not l0b4:
        raise ValueError("Staggered B loads require ROWMAX_L0B4=1")
    if short_trace and not large_first:
        raise ValueError("Short traces require the 160/144 row partition")
    if (specialize or l0b4) and not large_first:
        raise ValueError("R8 variants require ROWMAX_LARGE_FIRST=1")
    if sum((large_first, large_last, split_tail, fixp_rows is not None)) > 1:
        raise ValueError("Select only one row partition or FIXP probe")
    if replay and fixp_rows is None:
        raise ValueError("FIXP replay requires a probe row count")
    if fixp_rows is not None and fixp_rows not in (128, 144, 148, 160):
        raise ValueError("Unsupported FIXP probe size")
    block_k = K
    full_k = os.environ.get("ROWMAX_FULL_K") == "1"
    MAD_K = K if full_k else 64
    num_mad_n_tiles = block_n // MAD_N
    num_n_tiles = (N + block_n - 1) // block_n
    num_k_mad = (block_k + MAD_K - 1) // MAD_K
    total_m = M
    if mixed_rows or split_tail or fixp_rows is not None:
        if config.num_blocks != 28 or not base_geometry:
            raise ValueError("Custom row partitions require the 28-core E8 base configuration")
        if mixed_rows:
            block_m = 160
        elif split_tail:
            block_m = 144
        else:
            block_m = fixp_rows
            total_m = 28 * block_m
    main_rows = num_m_tiles * block_m if split_tail else total_m
    if mixed_rows:
        # Reuse the short-strip code path for all 24 smaller blocks.
        tail_m = 144
    else:
        tail_m = total_m - main_rows if split_tail else total_m - (num_m_tiles - 1) * block_m
    epi_stages = _int_env("ROWMAX_EPI_STAGES", config.num_epilogue_stages)
    epilogue_versions = (epi_stages, "auto")
    store_ctrl = _int_env("ROWMAX_L2CD", config.l2_ctrl_store_cd)
    l2a_ctrl = _int_env("ROWMAX_L2A", config.l2_ctrl_a)
    l2b_ctrl = _int_env("ROWMAX_L2B", config.l2_ctrl_b)
    uniform = os.environ.get("ROWMAX_UNIFORM") == "1"
    resident = os.environ.get("ROWMAX_RESIDENT") == "1"
    interleave = os.environ.get("ROWMAX_INTERLEAVE") == "1"
    ring3 = os.environ.get("ROWMAX_RING3") == "1"
    swap_tail = os.environ.get("ROWMAX_SWAP_TAIL") == "1"
    if diagnostic not in (None, "E17B", "E17C"):
        raise ValueError(f"Unknown row-max diagnostic {diagnostic}")
    if (mixed_rows or split_tail or fixp_rows is not None) and (ring3 or swap_tail or diagnostic):
        raise ValueError("Run custom row partitions independently of R5 experiments")
    if ring3 or swap_tail or diagnostic or mixed_rows or split_tail or fixp_rows is not None:
        if not resident or uniform or full_k or interleave:
            raise ValueError("These variants require the E8 resident K64 schedule with separate tail handling")
    # Three padded 160x128 FP32 slots use 240 KiB of L0C. B still loads 256 columns.
    result_slots = 3 if ring3 else num_mad_n_tiles
    if ring3:
        epilogue_versions = 3
    # Interleaving drains each MAD_N before issuing the next group of GEMMs.
    group_size = 1 if interleave else num_mad_n_tiles
    num_groups = num_mad_n_tiles // group_size
    hoist_a = resident or os.environ.get("ROWMAX_HOIST_A", "0") == "1"
    l1_stages = _int_env("ROWMAX_L1_STAGES", config.num_l1_stages)
    if replay:
        l1_stages = 1
    l1a_stages = 1 if hoist_a else l1_stages
    use_f16 = os.environ.get("ROWMAX_F16", "0") == "1"
    ufc = _int_env("ROWMAX_UFC", 3)
    l0c_stages = _int_env("ROWMAX_L0C_STAGES", 1)
    pipe_stages = _int_env("ROWMAX_PIPE_N", 1)
    epi_dtype = "float16" if use_f16 else "float32"

    # Each K128 B slot occupies 32 KiB, so two slots use the full 64 KiB L0B.
    if full_k and (not resident or config.num_l0_stages != 2):
        raise ValueError("ROWMAX_FULL_K=1 requires ROWMAX_RESIDENT=1 and two L0B stages")
    if uniform or resident or interleave:
        if not base_geometry or use_f16 or pipe_stages != 1 or l0c_stages != 1 or ufc != 3:
            raise ValueError("Row-max experiments require FP32 148x256, MAD_N=128, PIPE_N=L0C_STAGES=1, UFC=3")

    # f16 path: two M sub-tiles so each AIV drains a zero-origin L0C tile.
    if use_f16:
        if block_m % 32 != 0:
            raise ValueError("ROWMAX_F16 requires ROWMAX_BLOCK_M % 32 == 0")
        full_tile_m = block_m // 2
        tail_tile_m = tail_m // 2
        num_mad_m_tiles = 2
    else:
        full_tile_m = block_m
        tail_tile_m = tail_m
        num_mad_m_tiles = 1
    epi_rows = block_m // 2
    has_tail = tail_m != block_m and not uniform and not split_tail
    # A resident strip occupies 160 x 128 BF16 after NZ padding (40 KiB).
    l0a_shape = (num_k_mad, full_tile_m, MAD_K) if resident else (full_tile_m, MAD_K)
    l0a_versions = 1 if resident else config.num_l0_stages

    def _clamp(value, lower, upper):
        return T.max(T.min(value, upper), lower)

    def _is_full(block_idx, m_idx):
        if mixed_rows:
            return block_idx < 4 if large_first else block_idx >= 24
        return (block_idx != 18) if swap_tail else (not has_tail or m_idx + block_m <= M)

    def _start_row(block_idx, strip):
        if mixed_rows:
            # Each preceding large block adds exactly one extra 16-row fractal.
            preceding = T.min(block_idx, 4) if large_first else T.max(block_idx - 24, 0)
            return block_idx * tail_m + preceding * (block_m - tail_m)
        return T.min(block_idx * block_m, M - block_m) if uniform else strip * block_m

    def _rows(block_idx, m_idx):
        if mixed_rows:
            return T.Select(_is_full(block_idx, m_idx), block_m, tail_m)
        if swap_tail:
            return T.Select(block_idx == 18, tail_m, block_m)
        return block_m if uniform or split_tail or fixp_rows is not None else T.min(M - m_idx, block_m)

    def make_compute(tile_m: int, num_tiles: int):
        @T.macro
        def _compute(l1a, l1b, l0a, l0b, l0c, actual_m, actual_n, first_n, n_tile):
            for m_mad_tile_idx in T.Unroll(num_tiles, explicit=True):
                m_mad_idx = m_mad_tile_idx * tile_m
                if m_mad_idx < actual_m:
                    eff_mad_m = _clamp(actual_m - m_mad_idx, 0, tile_m)
                    for local_n in T.Unroll(group_size, explicit=True):
                        n_mad_tile_idx = first_n + local_n
                        slot = (n_tile * num_mad_n_tiles + n_mad_tile_idx) % result_slots if ring3 else n_mad_tile_idx
                        n_mad_idx = n_mad_tile_idx * MAD_N
                        if n_mad_idx < actual_n:
                            eff_mad_n = _clamp(actual_n - n_mad_idx, 0, MAD_N)
                            for k_mad_tile_idx in T.serial(
                                num_k_mad,
                                annotations={"multi_buffer_eligible": [l0b] if resident else [l0a, l0b]},
                            ):
                                with T.Stage(0):
                                    k_mad_idx = k_mad_tile_idx * MAD_K
                                    eff_mad_k = _clamp(block_k - k_mad_idx, 0, MAD_K)
                                    if not resident:
                                        T.copy(
                                            l1a[
                                                m_mad_idx : m_mad_idx + eff_mad_m,
                                                k_mad_idx : k_mad_idx + eff_mad_k,
                                            ],
                                            l0a[0:eff_mad_m, 0:eff_mad_k],
                                        )
                                    T.copy(
                                        l1b[
                                            n_mad_idx : n_mad_idx + eff_mad_n,
                                            k_mad_idx : k_mad_idx + eff_mad_k,
                                        ],
                                        l0b[0:eff_mad_n, 0:eff_mad_k],
                                    )
                                    T.gemm(
                                        l0a[k_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_k] if resident else l0a[0:eff_mad_m, 0:eff_mad_k],
                                        l0b[0:eff_mad_n, 0:eff_mad_k],
                                        l0c[m_mad_tile_idx, slot, 0:eff_mad_m, 0:eff_mad_n],
                                        transpose_B=True,
                                        clear_accum=k_mad_tile_idx == 0,
                                        unit_flag_ctrl=None if replay else T.Select(k_mad_tile_idx + 1 >= num_k_mad, 3, 2),
                                    )

        return _compute

    def make_accumulate_f32(full_rows: int, half_rows: int):
        # Keep the full transfer and credit protocol for both probes. Read one
        # row per AIV in B and all rows in C, retaining lane zero across tiles.
        read_rows = 1 if diagnostic == "E17B" else half_rows

        @T.macro
        def _acc(epilogue_ub, max_ub, l0c, mad_n_idx, sid):
            T.dual_copy(
                l0c[0, mad_n_idx, 0:full_rows, 0:MAD_N],
                epilogue_ub[0:half_rows, 0:MAD_N],
                unit_flag_ctrl=None if replay else ufc,
            )
            with T.SimdVF():
                mask_full = T.simd.pset(32, "PAT_ALL")
                mask_one = T.simd.pset(32, "PAT_VL1")
                for r in T.serial(read_rows):
                    v0 = T.simd.vld(epilogue_ub[r, 0], "NORM")
                    v1 = T.simd.vld(epilogue_ub[r, 64], "NORM")
                    if MAD_N == 128:
                        row_max = T.simd.vmax(v0, v1, mask_full)
                    else:
                        v2 = T.simd.vld(epilogue_ub[r, 128], "NORM")
                        v3 = T.simd.vld(epilogue_ub[r, 192], "NORM")
                        row_max = T.simd.vmax(
                            T.simd.vmax(v0, v1, mask_full),
                            T.simd.vmax(v2, v3, mask_full),
                            mask_full,
                        )
                    prev = T.simd.vld(max_ub[r, 0], "BRC_B32")
                    if diagnostic is None:
                        merged = T.simd.vcmax(T.simd.vmax(row_max, prev, mask_full), mask_full)
                    else:
                        merged = T.simd.vmax(row_max, prev, mask_full)
                    T.simd.vsts(max_ub[r, 0], merged, mask_one, "ONEPT_B32")

        return _acc

    def make_accumulate_f16(tile_m: int):
        @T.macro
        def _acc(epilogue_ub, max_ub, l0c, mad_n_idx, sid):
            T.copy(
                l0c[sid, mad_n_idx, 0:tile_m, 0:MAD_N],
                epilogue_ub[0:tile_m, 0:MAD_N],
                unit_flag_ctrl=3,
            )
            with T.SimdVF():
                mask_full = T.simd.pset(32, "PAT_ALL")
                mask_one = T.simd.pset(32, "PAT_VL1")
                mask_h = T.simd.pset(16, "PAT_ALL")
                for r in T.serial(tile_m):
                    row16 = T.simd.vcmax(T.simd.vld(epilogue_ub[r, 0], "NORM"), mask_h)
                    row_max = T.simd.vcvt(row16, "float32", part=0)
                    prev = T.simd.vld(max_ub[r, 0], "BRC_B32")
                    merged = T.simd.vcmax(T.simd.vmax(row_max, prev, mask_full), mask_full)
                    T.simd.vsts(max_ub[r, 0], merged, mask_one, "ONEPT_B32")

        return _acc

    def make_store(full_rows: int, half_rows: int):
        @T.macro
        def _store(max_ub, gm_d, m_idx):
            T.dual_copy(
                max_ub[0:half_rows, 0:1],
                gm_d[m_idx : m_idx + full_rows, 0:1],
                l2_cache_ctrl=store_ctrl,
            )

        return _store

    @T.macro
    def load_resident(l1a, l0a, rows):
        for part in T.Unroll(num_k_mad, explicit=True):
            T.copy(
                l1a[0:rows, part * MAD_K : (part + 1) * MAD_K],
                l0a[part, 0:rows, 0:MAD_K],
            )

    # compute variants
    compute_full = make_compute(full_tile_m, num_mad_m_tiles)
    compute_tail = make_compute(tail_tile_m, num_mad_m_tiles) if has_tail or split_tail else compute_full
    if use_f16:
        acc_full = make_accumulate_f16(full_tile_m)
        acc_tail = make_accumulate_f16(tail_tile_m) if has_tail else acc_full
    else:
        acc_full = make_accumulate_f32(block_m, block_m // 2)
        acc_tail = make_accumulate_f32(tail_m, tail_m // 2) if has_tail or split_tail else acc_full
    store_full = make_store(block_m, block_m // 2)
    store_tail = make_store(tail_m, tail_m // 2) if has_tail or split_tail else store_full

    def make_sweep(large=None):
        # A compile-time choice removes the unused compute and dual-copy
        # branches before the backend inserts cross-core synchronization.
        def _use_large(block_idx, m_idx):
            return _is_full(block_idx, m_idx) if large is None else large

        def _b_start(block_idx, n_tile):
            # Only rotate GM reads. Pipeline slots and credits follow iteration order.
            if b_groups == 1:
                return n_tile * block_n
            offset = (block_idx % b_groups) * (num_n_tiles // b_groups)
            return ((n_tile + offset) % num_n_tiles) * block_n

        @T.macro
        def _sweep(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, block_idx, sid, m_idx, actual_m):
            for n_tile in T.Pipelined(
                4 if short_trace else num_n_tiles,
                num_stages=pipe_stages,
                annotations={"enable_offset": True} if replay else {"enable_offset": True, "multi_buffer_eligible": [l0c]},
            ):
                n_idx = _b_start(block_idx, n_tile)
                actual_n = block_n if b_groups != 1 else T.min(N - n_idx, block_n)
                if not replay:
                    with T.Task():
                        if not hoist_a:
                            T.copy(
                                gm_a[m_idx : m_idx + actual_m, 0:block_k],
                                l1a[0:actual_m, 0:block_k],
                                l2_cache_ctrl=l2a_ctrl,
                            )
                        T.copy(
                            gm_b[n_idx : n_idx + actual_n, 0:block_k],
                            l1b[0:actual_n, 0:block_k],
                            l2_cache_ctrl=l2b_ctrl,
                        )
                for group in T.Unroll(num_groups, explicit=True):
                    first_n = group * group_size
                    if not replay:
                        if _use_large(block_idx, m_idx):
                            compute_full(l1a, l1b, l0a, l0b, l0c, actual_m, actual_n, first_n, n_tile)
                        else:
                            compute_tail(l1a, l1b, l0a, l0b, l0c, actual_m, actual_n, first_n, n_tile)

                    with T.Stage(1 if pipe_stages > 1 else 0):
                        for offset in T.Unroll(group_size, explicit=True):
                            for _ in T.serial(1):
                                result = first_n + offset
                                slot = (n_tile * num_mad_n_tiles + result) % result_slots if ring3 else result
                                if _use_large(block_idx, m_idx):
                                    acc_full(epilogue_ub, max_ub, l0c, slot, sid)
                                else:
                                    acc_tail(epilogue_ub, max_ub, l0c, slot, sid)

        return _sweep

    if specialize:
        sweep_large = make_sweep(True)
        sweep_small = make_sweep(False)
    else:
        sweep = make_sweep()

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((total_m, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((total_m, 1), "float32"),
    ):
        with T.MixedKernel(config.num_blocks) as (block_idx, sid):
            l1a = T.alloc_l1((block_m, block_k), "bfloat16")
            l1b = T.alloc_l1((block_n, block_k), "bfloat16")
            l0a = T.alloc_l0a(l0a_shape, "bfloat16")
            l0b = T.alloc_l0b((MAD_N, MAD_K), "bfloat16")
            l0c = T.alloc_l0c((num_mad_m_tiles, result_slots, full_tile_m, MAD_N), "float32")
            epilogue_ub = T.alloc_shared((epi_rows, MAD_N), epi_dtype)
            max_ub = T.alloc_shared((epi_rows, 1), "float32")
            version_map = {
                l1a: l1a_stages,
                l1b: l1_stages,
                l0a: l0a_versions,
                # K64 x N128 BF16 uses 16 KiB per slot, up to 64 KiB.
                l0b: 4 if l0b4 else config.num_l0_stages,
                epilogue_ub: epilogue_versions,
                # max_ub is the cross-N running maximum: never version it.
                max_ub: 1,
            }
            if replay:
                version_map[l0c] = 1
            if l0c_stages > 1:
                version_map[l0c] = l0c_stages
            T.annotate_buffer_versions(version_map)

            T.set_mmad_direction("n")
            if block_idx < num_m_tiles:
                strip = T.Select(block_idx == 18, 27, T.Select(block_idx == 27, 18, block_idx)) if swap_tail else block_idx
                m_idx = _start_row(block_idx, strip)
                actual_m = _rows(block_idx, m_idx)
                T.fill(max_ub, NEG_BIG)
                if hoist_a:
                    with T.Task():
                        T.copy(
                            gm_a[m_idx : m_idx + actual_m, 0:block_k],
                            l1a[0:actual_m, 0:block_k],
                            l2_cache_ctrl=l2a_ctrl,
                        )
                if resident:
                    if mixed_rows:
                        # L1 uses a fixed pitch of 10, but L0A packs 9 or 10 fractals.
                        if _is_full(block_idx, m_idx):
                            load_resident(l1a, l0a, block_m)
                        else:
                            load_resident(l1a, l0a, tail_m)
                    elif swap_tail:
                        # The compact L0A pitch must be 7 fractals on the tail and 10 elsewhere.
                        if block_idx == 18:
                            load_resident(l1a, l0a, tail_m)
                        else:
                            load_resident(l1a, l0a, block_m)
                    else:
                        load_resident(l1a, l0a, actual_m)
                if replay:
                    # Compute two results once. Use compiler-inserted M -> FIX events
                    # instead of consuming a new MMAD unit flag on every replay.
                    T.copy(gm_b[0:block_n, 0:block_k], l1b, l2_cache_ctrl=l2b_ctrl)
                    compute_full(l1a, l1b, l0a, l0b, l0c, actual_m, block_n, 0, 0)
                if specialize:
                    if _is_full(block_idx, m_idx):
                        sweep_large(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, block_idx, sid, m_idx, block_m)
                    else:
                        sweep_small(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, block_idx, sid, m_idx, tail_m)
                else:
                    sweep(gm_a, gm_b, l1a, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, block_idx, sid, m_idx, actual_m)

                with T.Stage(0):
                    for _ in T.serial(1):
                        if uniform:
                            # Final AIV0 owns [3996,4022), AIV1 owns [4022,4096).
                            if sid == 0:
                                skip = block_idx * block_m - m_idx
                                T.copy(
                                    max_ub[skip:epi_rows, 0:1],
                                    gm_d[block_idx * block_m : m_idx + epi_rows, 0:1],
                                    l2_cache_ctrl=store_ctrl,
                                )
                            else:
                                T.copy(
                                    max_ub[0:epi_rows, 0:1],
                                    gm_d[m_idx + epi_rows : m_idx + block_m, 0:1],
                                    l2_cache_ctrl=store_ctrl,
                                )
                        elif _is_full(block_idx, m_idx):
                            store_full(max_ub, gm_d, m_idx)
                        else:
                            store_tail(max_ub, gm_d, m_idx)

                if split_tail:
                    # First 16 cores each own one 256-column slice of rows [4032,4096).
                    # Two local reductions yield one contiguous atomic store per AIV.
                    if block_idx < num_n_tiles:
                        tail_a = T.alloc_l1((tail_m, block_k), "bfloat16")
                        tail_b = T.alloc_l1((block_n, block_k), "bfloat16")
                        tail_l0a = T.alloc_l0a((num_k_mad, tail_m, MAD_K), "bfloat16")
                        tail_l0c = T.alloc_l0c((1, num_mad_n_tiles, tail_m, MAD_N), "float32")
                        tail_ub = T.alloc_shared((tail_m // 2, MAD_N), "float32")
                        tail_max = T.alloc_shared((tail_m // 2, 1), "float32")
                        T.fill(tail_max, NEG_BIG)
                        start_n = block_idx * block_n
                        T.copy(gm_a[main_rows:total_m, 0:block_k], tail_a, l2_cache_ctrl=l2a_ctrl)
                        T.copy(gm_b[start_n : start_n + block_n, 0:block_k], tail_b, l2_cache_ctrl=l2b_ctrl)
                        load_resident(tail_a, tail_l0a, tail_m)
                        compute_tail(tail_a, tail_b, tail_l0a, l0b, tail_l0c, tail_m, block_n, 0, 0)
                        for i in T.Unroll(num_mad_n_tiles, explicit=True):
                            acc_tail(tail_ub, tail_max, tail_l0c, i, sid)
                        T.set_atomic("max", "float32")
                        store_tail(tail_max, gm_d, main_rows)
                        T.set_atomic_none()

    return tilelang.compile(kernel, target=target, compile_flags=COMPILE_FLAGS)
