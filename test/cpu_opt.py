#!/usr/bin/env python3
"""A `triton-opt`-like driver for the CPU backend's `.mlir` tests.

The Triton wheel ships neither `triton-opt` nor `FileCheck`, so the lit-style
tests in this directory run through this script instead (see `conftest.py`):
it imports the backend, which registers the TritonCPU dialect and passes with
Triton, and then runs the passes named on the command line over the input
file, printing the result to stdout for the `filecheck` package.

Passes are given as `--<pass-arg>[=<options>]`, using the same names and
option syntax as `triton-opt`, e.g.

    cpu_opt.py input.mlir --tritoncpu-accelerate-matmul="canonicalize-k-loop=true" --canonicalize

The input is always split on `// -----` (as with `-split-input-file`, which is
accepted and ignored).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "triton-ext" / "testing"))

import triton_cpu_backend  # noqa: E402, F401  registers the dialect and passes on import
from mlir_runner import run_passes  # noqa: E402
from triton._C.libtriton import passes  # noqa: E402

# MLIR pass argument -> plugin `add_*` function. The plugin's passes take their
# options as a list of MLIR option strings.
CPU_PASSES = {
    "tritoncpu-accelerate-matmul": passes.plugin.add_tritoncpu_accelerate_matmul,
    "tritoncpu-coalesce": passes.plugin.add_tritoncpu_coalesce,
    "make-persistent-kernel": passes.plugin.add_tritoncpu_make_persistent_kernel,
    "tritoncpu-tile-and-fuse": passes.plugin.add_tritoncpu_tile_and_fuse,
    "convert-triton-cpu-to-llvm": passes.plugin.add_tritoncpu_to_llvm,
    "allocate-shared-memory-cpu": passes.plugin.add_tritoncpu_allocate_shared_memory,
    "shared-memory-global-conversion-cpu": passes.plugin.add_tritoncpu_shared_memory_global_conversion,
    "convert-masked-ops-to-llvm": passes.plugin.add_tritoncpu_masked_ops_to_llvm,
    "outline-dot-microkernel": passes.plugin.add_tritoncpu_outline_dot_microkernel,
    "lower-dot-microkernel-to-sme": passes.plugin.add_tritoncpu_lower_dot_microkernel_to_sme,
    "lower-sme-microkernel-to-llvm": passes.plugin.add_tritoncpu_lower_sme_microkernel_to_llvm,
    "tritoncpu-lower-sme": passes.plugin.add_tritoncpu_lower_sme,
}

# Upstream passes, which take no options here.
COMMON_PASSES = {
    "canonicalize": passes.common.add_canonicalizer,
    "cse": passes.common.add_cse,
    "symbol-dce": passes.common.add_symbol_dce,
    "inline": passes.common.add_inliner,
}

IGNORED_FLAGS = {"split-input-file"}


def parse(argv):
    """Split `argv` into the input file and a list of pass adders."""
    inputs, adders = [], []
    for arg in argv[1:]:
        if not arg.startswith("-"):
            inputs.append(arg)
            continue
        name, _, options = arg.lstrip("-").partition("=")
        if name in IGNORED_FLAGS:
            continue
        if name in CPU_PASSES:
            add = CPU_PASSES[name]
            adders.append(lambda pm, add=add, options=options: add(pm, [options] if options else []))
        elif name in COMMON_PASSES:
            if options:
                raise SystemExit(f"{argv[0]}: pass '{name}' takes no options")
            adders.append(COMMON_PASSES[name])
        else:
            raise SystemExit(f"{argv[0]}: unknown pass '{name}'")
    if len(inputs) != 1:
        raise SystemExit(f"usage: {Path(argv[0]).name} <input.mlir> --<pass>[=<options>]...")
    return inputs[0], adders


if __name__ == "__main__":
    path, adders = parse(sys.argv)
    run_passes(adders, [sys.argv[0], path])
