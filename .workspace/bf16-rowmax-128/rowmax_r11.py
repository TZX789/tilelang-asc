"""Rounds 11–13 of the FP16 row-max handoff experiments.

Keep the production example as the unchanged control. Every experiment keeps
the same row ownership and FP16 reduction across all 4096 columns.
"""

from __future__ import annotations

import re

from examples.ascend.example_bf16_gemm_rowmax_4096x4096x128 import (
    AIV_ROWS, B_GROUPS, BLOCK_N, BLOCKS, K, LARGE_BLOCKS, LARGE_M, M, MAD_K, MAD_N, N, N_TILES, SMALL_M,
)

# Static instruction sites in the lowered source, including both branches.
# Digits are L0C tile indices (slot * 2 + sid). M represents the K loop body.
# The repeated FIXP sites in E31-E33 correspond to alternative 80/64-row copies.
ISSUE_ORDER = {
    "E30": "M1 M0 F1 F0 M3 M2 F3 F2 M1 M0 F1 F0 M3 M2 F3 F2",
    "E31": "M0 M1 M0 M1 F0 F1 F1 M2 M3 M2 M3 F2 F3 F3",
    "E32": "M1 M0 M3 M2 M0 M1 F1 F0 F1 M2 M3 F3 F2 F3",
    "E33": "M0 M1 M2 M3 M0 M1 F0 F1 F1 M2 M3 F2 F3 F3",
}
EVENT_CASES = ("E34", "E35", "E36")
# (N, K) per MMAD. A 384 x 128 BF16 operand would exceed 64 KiB of L0B.
SINGLE_SLOT = {"E37": (128, 64), "E38": (128, 128), "E39": (256, 64), "E40": (256, 128), "E41": (384, 64)}
ROTATING_SLOTS = {"E35": 2, "E36": 3}
ISSUE_ORDER["E34"] = ISSUE_ORDER["E30"]
for case in ROTATING_SLOTS:
    ISSUE_ORDER[case] = "M1 M0 F0 F1 M1 M0 F0 F1"
for case, (width, _) in SINGLE_SLOT.items():
    # Each strip has two N128 halves, one N256 tile, or N384 plus an N256 tail.
    ISSUE_ORDER[case] = " ".join(["M1 M0 F1 F0"] * (2 if width == 256 else 4))


def check_events(name, source):
    """Require zero flags and both ready and reuse events between Cube and FIXP."""
    for producer, consumer in (("M", "FIX"), ("FIX", "M")):
        for op in ("notify", "wait"):
            if f"asc_sync_{op}(PIPE_{producer}, PIPE_{consumer}," not in source:
                raise ValueError(f"{name} missing {producer} to {consumer} {op}")
    for line in source.splitlines():
        if "asc_mmad(" in line and not re.search(r", (80|64), 64, 128, 0,", line):
            raise ValueError(f"Expected K64 MMAD with zero unit flag in {line}")
        if "asc_copy_l0c2ub(" in line and (
            "asc_unit_flag_mode>(0)" not in line or "asc_quant_mode>(1)" not in line
        ):
            raise ValueError(f"Expected zero unit flag and FP16 conversion in {line}")


def check_order(name, source):
    """Check the locally lowered schedule against the server build before launch."""
    if name in EVENT_CASES:
        check_events(name, source)
    if name == "E36":
        for op in ("notify", "wait"):
            if f"asc_sync_{op}(PIPE_FIX, PIPE_M, static_cast<event_t>(2))" not in source:
                raise ValueError(f"Missing third L0C slot {op}")
    mad_n, mad_k = SINGLE_SLOT.get(name, (MAD_N, MAD_K))
    tail_n = N % mad_n
    if tail_n and f"gm_b[{(N - tail_n) * K}]" not in source:
        raise ValueError(f"Missing packed B tail for {name}")
    sites = []
    for line in source.splitlines():
        if "asc_mmad(" not in line and "asc_copy_l0c2ub(" not in line:
            continue
        if name in ROTATING_SLOTS:
            # Isolate the L0C operand since UB always uses two versions.
            operand = line.partition("*)l0c + ")[2].partition(",")[0]
            rotation = "& 1" if ROTATING_SLOTS[name] == 2 else "% 3"
            if not re.search(rf"l0c_version_counter_\d+ {rotation}\) \* 20480", operand):
                raise ValueError(f"Expected {ROTATING_SLOTS[name]} rotating L0C slots in {line}")
            tile = int(" + 10240" in operand)
        else:
            addr = re.search(r"\*\)l0c(?: \+ (\d+))?\)", line)
            if not addr:
                raise ValueError(f"Cannot identify L0C tile in {line}")
            tile, remainder = divmod(int(addr[1] or 0), AIV_ROWS * mad_n)
            if remainder:
                raise ValueError(f"Unexpected L0C tile offset in {line}")
        op = "M" if "asc_mmad(" in line else "F"
        # The main loop for both strip sizes precedes the two tail branches.
        width = tail_n if tail_n and len(sites) >= 8 else mad_n
        if name in SINGLE_SLOT:
            if op == "M":
                flags = "3" if mad_k == K else r".*== 1\) \? 3 : 2\)"
                if not re.search(rf", {mad_k}, {width}, {flags},", line):
                    raise ValueError(f"Unexpected {name} K dimension or MMAD flags in {line}")
            elif "asc_unit_flag_mode>(3)" not in line or "asc_quant_mode>(1)" not in line:
                raise ValueError(f"Expected flag 3 and FP16 conversion in {line}")
        if op == "F":
            shape = re.search(rf", {width}, (80|64), {mad_n}, (80|64), ([01]),", line)
            if not shape or shape[1] != shape[2] or int(shape[3]) != tile % 2:
                raise ValueError(f"Unexpected FIXP stride or destination in {line}")
        sites.append(f"{op}{tile}")
    actual = " ".join(sites)
    expected = ISSUE_ORDER[name]
    if actual != expected:
        raise ValueError(f"{name} has a different generated schedule. Expected {expected}, got {actual}")


def check_slot_winners(kernel, device):
    """Alternate unique winners between both N128 halves and both K64 halves."""
    import torch

    rows = torch.arange(M)
    lanes = torch.arange(K)
    a = torch.zeros((M, K), dtype=torch.bfloat16)
    a[rows, rows % K] = (1 + rows // K).bfloat16()
    a = a.to(device)
    d = torch.empty((M, 1), dtype=torch.float16, device=device)
    for phase in range(4):
        # All other scores are negative. Move the winner and change its value
        # on every launch so a stale output cannot satisfy the next check.
        b = torch.full((N, K), -1, dtype=torch.bfloat16)
        tile = (lanes + 5 * phase) % N_TILES
        slot = (lanes // N_TILES + phase) % 2
        col = tile * BLOCK_N + slot * MAD_N + (lanes + phase) % MAD_N
        b[col, lanes] = (1 + phase + lanes % 13).bfloat16()
        d.fill_(float("inf"))
        kernel(a, b.to(device), d)
        expected = (1 + rows // K) * (1 + phase + (rows % K) % 13)
        torch.testing.assert_close(d.cpu().flatten(), expected.half(), rtol=0, atol=0)


def check_slot_reuse(kernel, device):
    """Catch partial K64 drains and old winners surviving a slot wrap or launch."""
    import torch

    rows = torch.arange(M)
    lanes = torch.arange(MAD_K)
    scale = 1 + rows // MAD_K
    a = torch.zeros((M, K), dtype=torch.bfloat16)
    a[rows, rows % MAD_K] = scale.bfloat16()
    a[rows, MAD_K + rows % MAD_K] = scale.bfloat16()
    a = a.to(device)
    d = torch.empty((M, 1), dtype=torch.float16, device=device)
    # Every first half scores 128 * scale. The second half cancels it
    # everywhere except one column per lane. Decrease the winner each launch.
    for phase in (3, 2, 1):
        b = torch.full((N, K), 128, dtype=torch.bfloat16)
        b[:, MAD_K:] = -128
        # Two lanes per 128-column vector. Check both edges, including
        # columns 3839/3840 at the N384 tail and the last column 4095.
        col = ((lanes // 2 + phase) % (N // MAD_N)) * MAD_N + (lanes % 2) * (MAD_N - 1)
        b[col, MAD_K + lanes] = -128 + phase
        d.fill_(float("inf"))
        kernel(a, b.to(device), d)
        torch.testing.assert_close(d.cpu().flatten(), (phase * scale).half(), rtol=0, atol=0)


def program(name):
    import tilelang.ascend.language as T

    if name not in ISSUE_ORDER:
        raise ValueError(f"Unknown row-max candidate {name}")
    events = name in EVENT_CASES
    single = name in SINGLE_SLOT
    specialize = name == "E30" or events or single
    rotate = name in ROTATING_SLOTS
    # Both Vector groups share one slot of 80, 160 or 240 KiB at N128/256/384.
    mad_n, mad_k = SINGLE_SLOT.get(name, (MAD_N, MAD_K))
    block_n = max(BLOCK_N, mad_n)
    n_tiles, tail_n = divmod(N, block_n)
    l0c_tiles = 1 if rotate or single else 2
    l0c_versions = ROTATING_SLOTS.get(name, 1)
    l0b_slots = (64 * 1024) // (mad_n * mad_k * 2)
    interleave = name == "E31"
    paired = name == "E32"
    ub_versions = 3 if name == "E33" else 2
    ub_shape = (2, AIV_ROWS, MAD_N) if paired else (AIV_ROWS, mad_n)

    @T.macro
    def load_a(l1a, l0a, rows):
        # Pack each AIV's rows separately, with all K elements resident in L0A.
        for part in T.Unroll(K // mad_k, explicit=True):
            k = part * mad_k
            T.copy(l1a[0:AIV_ROWS, k : k + mad_k], l0a[part, 0, 0:AIV_ROWS, 0:mad_k])
            T.copy(l1a[AIV_ROWS:rows, k : k + mad_k], l0a[part, 1, 0 : rows - AIV_ROWS, 0:mad_k])

    @T.macro
    def compute_slot(l1b, l0a, l0b, l0c, rows, slot, width):
        col = slot * mad_n
        for part in T.serial(K // mad_k, annotations={"multi_buffer_eligible": [l0b]}):
            with T.Stage(0):
                k = part * mad_k
                T.copy(l1b[col : col + width, k : k + mad_k], l0b[0:width, 0:mad_k])
                for index in T.Unroll(2, explicit=True):
                    # E35/E36 signal the whole slot after both final MMADs.
                    # The other schedules match MMAD and FIXP group order.
                    group = 1 - index if specialize or (paired and rows == LARGE_M) else index
                    height = T.min(AIV_ROWS, rows - group * AIV_ROWS)
                    T.gemm(
                        l0a[part, group, 0:height, 0:mad_k],
                        l0b[0:width, 0:mad_k],
                        l0c[0 if rotate or single else slot, group, 0:height, 0:width],
                        transpose_B=True,
                        clear_accum=part == 0,
                        unit_flag_ctrl=0 if events else T.Select(part + 1 == K // mad_k, 3, 2),
                    )

    @T.macro
    def compute_tile(l1b, l0a, l0b, l0c, rows):
        for slot in T.Unroll(2, explicit=True):
            compute_slot(l1b, l0a, l0b, l0c, rows, slot, mad_n)

    @T.macro
    def update_max(l0c, epilogue_ub, max_ub, slot, sid, height, width):
        T.copy(l0c[slot, sid, 0:height, 0:width], epilogue_ub[0:height, 0:width], unit_flag_ctrl=0 if events else 3)
        with T.SimdVF():
            mask = T.simd.pset(16, "PAT_ALL")
            one = T.simd.pset(16, "PAT_VL1")
            for r in T.serial(height):
                # Fold the valid 128-lane vectors before the horizontal maximum.
                scores = T.simd.vld(epilogue_ub[r, 0], "NORM")
                if width >= 256:
                    second = T.simd.vld(epilogue_ub[r, 128], "NORM")
                    scores = T.simd.vmax(scores, second, mask)
                if width == 384:
                    third = T.simd.vld(epilogue_ub[r, 256], "NORM")
                    scores = T.simd.vmax(scores, third, mask)
                prev = T.simd.vld(max_ub[r, 0], "BRC_B16")
                merged = T.simd.vcmax(T.simd.vmax(scores, prev, mask), mask)
                T.simd.vsts(max_ub[r, 0], merged, one, "ONEPT_B16")

    @T.macro
    def copy_half(l0c, epilogue_ub, slot, sid, height):
        T.copy(l0c[slot, sid, 0:height, 0:MAD_N], epilogue_ub[slot, 0:height, 0:MAD_N], unit_flag_ctrl=3)

    @T.macro
    def update_pair(epilogue_ub, max_ub, height):
        with T.SimdVF():
            mask = T.simd.pset(16, "PAT_ALL")
            one = T.simd.pset(16, "PAT_VL1")
            for r in T.serial(height):
                left = T.simd.vld(epilogue_ub[0, r, 0], "NORM")
                right = T.simd.vld(epilogue_ub[1, r, 0], "NORM")
                prev = T.simd.vld(max_ub[r, 0], "BRC_B16")
                scores = T.simd.vmax(left, right, mask)
                merged = T.simd.vcmax(T.simd.vmax(scores, prev, mask), mask)
                T.simd.vsts(max_ub[r, 0], merged, one, "ONEPT_B16")

    @T.macro
    def strip(block_idx, sid, gm_b, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, strip_m):
        offset = (block_idx % B_GROUPS) * (n_tiles // B_GROUPS)
        for n_tile in T.Pipelined(
            n_tiles,
            num_stages=1,
            annotations={"enable_offset": True} if rotate or single else {"enable_offset": True, "multi_buffer_eligible": [l0c]},
        ):
            col = ((n_tile + offset) % n_tiles) * block_n
            with T.Task():
                T.copy(gm_b[col : col + block_n, 0:K], l1b, l2_cache_ctrl=0)
            if rotate:
                # This inner loop owns the L0C lifetime. Keep the B load and
                # its two consumers in the same outer scheduling stage.
                with T.Stage(0):
                    for n_half in T.serial(2, annotations={"multi_buffer_eligible": [l0c]}):
                        compute_slot(l1b, l0a, l0b, l0c, strip_m, n_half, mad_n)
                        with T.Stage(0):
                            height = T.Select(sid == 0, AIV_ROWS, strip_m - AIV_ROWS)
                            update_max(l0c, epilogue_ub, max_ub, 0, sid, height, mad_n)
            elif specialize and not single:
                compute_tile(l1b, l0a, l0b, l0c, strip_m)
            elif not interleave and not single:
                if block_idx < LARGE_BLOCKS:
                    compute_tile(l1b, l0a, l0b, l0c, LARGE_M)
                else:
                    compute_tile(l1b, l0a, l0b, l0c, SMALL_M)

            if paired:
                with T.Stage(0):
                    for slot in T.Unroll(2, explicit=True):
                        for _ in T.serial(1):
                            if sid == 0 or block_idx < LARGE_BLOCKS:
                                copy_half(l0c, epilogue_ub, slot, sid, AIV_ROWS)
                            else:
                                copy_half(l0c, epilogue_ub, slot, sid, SMALL_M - AIV_ROWS)
                    if sid == 0 or block_idx < LARGE_BLOCKS:
                        update_pair(epilogue_ub, max_ub, AIV_ROWS)
                    else:
                        update_pair(epilogue_ub, max_ub, SMALL_M - AIV_ROWS)
            elif not rotate:
                with T.Stage(0):
                    for slot in T.Unroll(block_n // mad_n, explicit=True):
                        if single:
                            # Consume this half before the next half reuses L0C.
                            compute_slot(l1b, l0a, l0b, l0c, strip_m, slot, mad_n)
                        elif interleave:
                            if block_idx < LARGE_BLOCKS:
                                compute_slot(l1b, l0a, l0b, l0c, LARGE_M, slot, mad_n)
                            else:
                                compute_slot(l1b, l0a, l0b, l0c, SMALL_M, slot, mad_n)
                        for _ in T.serial(1):
                            if specialize:
                                height = T.Select(sid == 0, AIV_ROWS, strip_m - AIV_ROWS)
                                update_max(l0c, epilogue_ub, max_ub, 0 if single else slot, sid, height, mad_n)
                            elif sid == 0 or block_idx < LARGE_BLOCKS:
                                update_max(l0c, epilogue_ub, max_ub, slot, sid, AIV_ROWS, mad_n)
                            else:
                                update_max(l0c, epilogue_ub, max_ub, slot, sid, SMALL_M - AIV_ROWS, mad_n)

    @T.macro
    def finish_tail(sid, l1_tail, l0a, l0b, l0c, epilogue_ub, max_ub, strip_m):
        with T.Stage(0):
            compute_slot(l1_tail, l0a, l0b, l0c, strip_m, 0, tail_n)
            for _ in T.serial(1):
                height = T.Select(sid == 0, AIV_ROWS, strip_m - AIV_ROWS)
                update_max(l0c, epilogue_ub, max_ub, 0, sid, height, tail_n)

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.MixedKernel(BLOCKS) as (block_idx, sid):
            l1a = T.alloc_l1((LARGE_M, K), "bfloat16")
            l1b = T.alloc_l1((block_n, K), "bfloat16")
            l0a = T.alloc_l0a((K // mad_k, 2, AIV_ROWS, mad_k), "bfloat16")
            l0b = T.alloc_l0b((mad_n, mad_k), "bfloat16")
            l0c = T.alloc_l0c((l0c_tiles, 2, AIV_ROWS, mad_n), "float32")
            epilogue_ub = T.alloc_shared(ub_shape, "float16")
            # Initialize one full FP16 vector, then store only the valid rows.
            max_ub = T.alloc_shared((128, 1), "float16")

            # At most 64 KiB of B slots fit in L0B. Only the incoming results rotate
            # in UB, so the running maximum survives the entire strip.
            T.annotate_buffer_versions({l1a: 1, l1b: 4, l0a: 1, l0b: l0b_slots, epilogue_ub: (ub_versions, "auto"), max_ub: 1})
            if rotate or single:
                T.annotate_buffer_versions({l0c: l0c_versions})
            T.set_mmad_direction("n")

            # 4 x 160 + 24 x 144 = 4096. Each preceding large block shifts
            # the first row of this block forward by 16.
            start = block_idx * SMALL_M + T.min(block_idx, LARGE_BLOCKS) * (LARGE_M - SMALL_M)
            rows = T.Select(block_idx < LARGE_BLOCKS, LARGE_M, SMALL_M)
            with T.SimdVF():
                mask = T.simd.pset(16, "PAT_ALL")
                initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                T.simd.vsts(max_ub[0, 0], initial, mask, "NORM_B16")
            with T.Task():
                T.copy(gm_a[start : start + rows, 0:K], l1a[0:rows, 0:K], l2_cache_ctrl=0)
            if block_idx < LARGE_BLOCKS:
                load_a(l1a, l0a, LARGE_M)
            else:
                load_a(l1a, l0a, SMALL_M)

            if specialize:
                if block_idx < LARGE_BLOCKS:
                    strip(block_idx, sid, gm_b, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, LARGE_M)
                else:
                    strip(block_idx, sid, gm_b, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, SMALL_M)
            else:
                strip(block_idx, sid, gm_b, l1b, l0a, l0b, l0c, epilogue_ub, max_ub, rows)

            if tail_n:
                # N384 leaves 256 columns. Share one packed tail buffer across
                # both strip sizes, keeping four full B versions (488 KiB total L1).
                # L0C and UB keep their N384 strides, with only 256 valid lanes.
                l1_tail = T.alloc_l1((tail_n, K), "bfloat16")
                with T.Task():
                    T.copy(gm_b[N - tail_n : N, 0:K], l1_tail, l2_cache_ctrl=0)
                if block_idx < LARGE_BLOCKS:
                    finish_tail(sid, l1_tail, l0a, l0b, l0c, epilogue_ub, max_ub, LARGE_M)
                else:
                    finish_tail(sid, l1_tail, l0a, l0b, l0c, epilogue_ub, max_ub, SMALL_M)

            with T.Stage(0):
                first = start + sid * AIV_ROWS
                if sid == 0 or block_idx < LARGE_BLOCKS:
                    T.copy(max_ub[0:AIV_ROWS, 0:1], gm_d[first : first + AIV_ROWS, 0:1], l2_cache_ctrl=4)
                else:
                    T.copy(max_ub[0 : SMALL_M - AIV_ROWS, 0:1], gm_d[first : start + SMALL_M, 0:1], l2_cache_ctrl=4)

    return kernel


def build(name, *, debug=False):
    import tilelang

    flags = ["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"]
    if debug:
        flags.append("-g")
    return tilelang.compile(program(name), compile_flags=flags)
