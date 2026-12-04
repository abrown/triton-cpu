# triton-cpu

A CPU backend for [Triton](https://github.com/triton-lang/triton), built as an
out-of-tree [triton-ext](https://github.com/triton-lang/triton-ext) plugin.

The backend is a single shared library (`libtriton_cpu_backend.so`) bundled in
the `triton-cpu-backend` Python wheel. It is loaded by Triton at runtime through
the `triton.backends` entry point and registers its dialect and passes with
`libtriton` on import; no Triton rebuild is required.

## Structure

```text
triton-cpu/
├── cpu/                        TritonCPU dialect, transforms and the -> LLVM conversion
├── plugin/
│   ├── ExportTritonCPU.cpp     tritonGetPluginInfo(): exports the dialect and passes
│   └── CApi.cpp                C ABI (host CPU queries, assembler) called through ctypes
├── python/triton_cpu_backend/  The backend: __init__.py registers the plugin;
│                               compiler.py / driver.py implement BaseBackend / DriverBase
├── python/test/, test/         Backend tests (pytest) and lit-style .mlir tests
├── utils/                      libcpu_utils: the fiber barrier the generated kernels call
├── triton-ext/                 (submodule) shared cmake/, ci/ and testing/ infrastructure
└── triton.txt                  The pinned upstream Triton commit
```

## Prerequisites

- A Clang C++20 compiler. The plugin must be built with the same compiler
  family as `libtriton`, which is Clang for the official Triton wheels (see the
  note in `CMakeLists.txt`); CMake defaults to `clang++` when it is found.
- CMake and Ninja
- Boost (`fiber` and `context`), e.g. `libboost-fiber-dev` or `brew install boost`
- Python 3.10+ with `pip install -r triton-ext/requirements.txt torch`
- A Triton wheel built with `TRITON_EXT_ENABLED=1` at the commit pinned in
  `triton.txt` (all nightly wheels are)
- The LLVM build that wheel was built against

## Build

Check out with the submodule:

```bash
git clone --recurse-submodules https://github.com/kernelize-ai/triton-cpu.git
cd triton-cpu
python -m venv .venv && source .venv/bin/activate
pip install -r triton-ext/requirements.txt torch
```

Install Triton and LLVM from upstream's nightly builds. This works on Linux
when the pinned commit has a nightly wheel; otherwise see
[below](#without-a-nightly-wheel):

```bash
HASH=$(cat triton.txt)
pip install $(python triton-ext/ci/download_triton_wheel.py nightly "triton-*+git${HASH:0:8}-cp312-abi3-*x86_64*.whl")
(cd triton-ext && python ci/download_llvm.py)
```

`download_llvm.py` extracts the LLVM build into `triton-ext/`, where the build
finds it; alternatively point `LLVM_INSTALL_DIR` at any matching LLVM install
(e.g. the one under `~/.triton/llvm/` left behind by a Triton source build).

Build and install the backend wheel:

```bash
TRITON_BACKENDS_IN_TREE=1 make build
make install
```

`TRITON_BACKENDS_IN_TREE=1` is needed only while the backend is absent or
stale: the build probes Triton by importing it, which imports every installed
backend, including this one.

For development, an editable install with a persistent build directory keeps
rebuilds incremental:

```bash
TRITON_BACKENDS_IN_TREE=1 pip install -e . --no-build-isolation --no-deps -Cbuild-dir=build
```

### Without a nightly wheel

Not every Triton commit has a nightly wheel, and Triton publishes none for
macOS. In either case build Triton from source at the pinned commit with
plugins enabled, then build the backend against it:

```bash
git clone https://github.com/triton-lang/triton.git && cd triton && git checkout $(cat ../triton.txt)
pip install -r python/requirements.txt
TRITON_EXT_ENABLED=1 TRITON_BUILD_WITH_CLANG_LLD=1 pip wheel . --no-build-isolation --no-deps -w dist
pip install dist/triton-*.whl
cd ..
export LLVM_INSTALL_DIR=$(ls -d ~/.triton/llvm/llvm-*-macos-*)  # on Linux: llvm-*-ubuntu-*
TRITON_BACKENDS_IN_TREE=1 make build && make install
```

## Test

The tests need `numpy` (and the tutorials the rest of Triton's
`python/test-requirements.txt`), which the Triton wheel does not depend on.

```bash
make test         # .mlir tests in test/ and pytest tests in python/test/
make test-nexus   # the Nexus launcher path (requires `pip install knexus`)
```

The `.mlir` tests run through `test/triton-cpu-opt`, a `triton-opt`-like driver
over the installed backend, and the `filecheck` package; see
`triton-ext/testing/README.md`.

CI also runs upstream Triton's `test_core.py` (minus `test/filtered_test_list.txt`),
`test_launch.py`, the Gluon copy-kernel tests and tutorials against the wheel;
see `.github/workflows/integration-tests-cpu.yml`. The upstream tests need the
small patches in `.github/patches/`.

## Use

```python
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

x, y = torch.randn(4096), torch.randn(4096)
out = torch.empty_like(x)
add_kernel[(4, )](x, y, out, x.numel(), BLOCK=1024)
assert torch.allclose(out, x + y)
```

Set `TRITON_DEFAULT_BACKEND=cpu` to select the backend when a GPU is also
present. Backend-specific knobs (`TRITON_CPU_*`) are listed in
`python/triton_cpu_backend/knobs.py`.
