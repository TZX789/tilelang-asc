# Ascend SIMT reducer layout failure on a 64 × 24 tile

TileLang inferred **768 independent partial sums for 256 physical accumulator slots**.
The loop assigned work correctly, but the reducer layout counted repeated updates
by the same thread as separate partial sums. Compilation failed in
`ReducerPlanAndMaterialize` before Bisheng ran.

## Minimal reproducer

This scalar sum reproduces the failure on `9fdeccde` with the Ascend backend.
It only lowers the kernel, so it needs no physical NPU.

```python
import tilelang
import tilelang.ascend.language as T


@T.prim_func
def kernel(A: T.Tensor((64, 24), "float32"), B: T.Tensor((1,), "float32")):
    with T.Kernel(1) as _, T.SimtVF(threads=256):
        acc = T.alloc_reducer((1,), "float32", op="sum")
        T.reducer_init(acc)
        for i, j in T.Parallel(64, 24):
            T.reducer_update(acc[0], A[i, j])
        result = T.alloc_fragment((1,), "float32")
        T.finalize_reducer(acc, result)
        T.copy(result, B)


with tilelang.tvm.target.Target("ascend"):
    print(tilelang.lower(kernel, target="ascend").kernel_source)
```

The original compiler reported a non-bijective mapping.

```text
Layout((1, 768) -> (1, 256), transform: (_i, _j) -> (0, (_j % 64 * 12 + _j // 64) % 256))
Index mapping does not form a bijective transform.
```

## Why the layout fails

The compiler groups adjacent FP32 values in pairs. That gives 12 pairs per row
and 768 pairs across 64 rows. The loop assigns each pair to thread
`(i * 12 + j // 2) % 256`. Each thread processes three pairs in sequence and
accumulates all six values into one scalar.

**Many inputs can update one accumulator. Each independent partial sum still
needs a unique (thread, register slot) location.** This uniqueness property is
called injectivity.

During [reducer projection](https://github.com/TZX789/tilelang-asc/blob/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8/src/op/reducer.cc#L157), both loop axes become part
of a replica coordinate. [CompressIterator](https://github.com/TZX789/tilelang-asc/blob/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8/src/layout/utils.cc#L407) multiplies
the extents of the splits directly associated with that coordinate. The outer
`% 256` applies to the combined expression, so it survives in the thread mapping
but does not reduce the computed extent of `64 × 12 = 768`.

| Scalar reduction | 64 × 24 | 64 × 32 |
|---|---|---|
| Inferred loop thread | `(i * 12 + j // 2) % 256` | `(i % 16) * 16 + j // 2` |
| Projected replicas | 64 × 12 = 768 | 16 × 16 = 256 |
| Result before the fix | Three replicas per slot | One replica per slot |

At width 32, exactly 16 rows fit in 256 threads. The compiler can apply the
modulo directly to `i`, so compression sees only 16 distinct row positions.
At width 24, replicas 0, 277, and 554 all map to thread 0, slot 0. The
[destination containment check](https://github.com/TZX789/tilelang-asc/blob/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8/src/layout/utils.cc#L532) cannot invert that mapping.

## Fix and validation

[Commit 3c367770](https://github.com/TZX789/tilelang-asc/commit/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8)
adds an [injectivity check](https://github.com/TZX789/tilelang-asc/blob/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8/src/op/reducer.cc#L244) before accepting a narrow
reducer plan. If the compiler cannot prove uniqueness, it uses the existing
wide plan. For this scalar sum, each thread owns one partial and all 256
participate in the final reduction. The fallback can use more registers for
multi-element reducers.

- The [scalar and column regressions](https://github.com/TZX789/tilelang-asc/blob/3c367770b2e48822ed6c2ecc8b0f1d635a3e7dc8/testing/ascend/language/test_tilelang_ascend_reduce.py#L222)
  both failed before the fix and now lower successfully.
- The 64 × 16 and 64 × 32 controls produced byte-identical Ascend source before and after the fix.
- The original mHC backward kernel compiled with default settings. All three
  gradients matched PyTorch within tolerance for 1,001 and 1,024 tokens in the
  Ascend 950 simulator. Physical NPU verification remains outstanding.
