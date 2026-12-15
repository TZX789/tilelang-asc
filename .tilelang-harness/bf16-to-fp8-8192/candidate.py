"""Compile with an explicit output argument for allocation-free timing."""

import tilelang


def build_candidate(*, aa=False):
    if aa:
        from baseline import serial_cast

        program = serial_cast
    else:
        from examples.ascend.example_bf16_to_fp8_8192 import make_cast

        program = make_cast()
    return tilelang.compile(program, target="ascend")
