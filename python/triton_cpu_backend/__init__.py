"""Register the CPU backend as a Triton plugin.

Importing this package loads the compiled plugin library bundled alongside this
file and hands it to Triton's plugin API: its passes become
``libtriton.passes.plugin.add_tritoncpu_*`` functions and its dialect is loaded
by every subsequent ``libtriton.ir.load_dialects``. Triton must already be
imported (so ``libtriton`` is loaded); the plugin resolves its MLIR/LLVM symbols
from that already-loaded library, so no ``LD_LIBRARY_PATH`` or
``TRITON_PLUGIN_PATHS`` is required.

Triton itself imports this package while discovering the ``triton.backends``
entry point (see ``pyproject.toml``); ``compiler`` and ``driver`` hold the
``BaseBackend``/``DriverBase`` implementations it looks for.

An editable install serves this file from the source tree while cmake installs
the library into site-packages, so both are searched.
"""

import ctypes
import functools
import sys
import sysconfig
import warnings
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
PLUGIN_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
PLUGIN_NAME = "libtriton_cpu_backend" + PLUGIN_SUFFIX
PLUGIN_LIBRARY = next(
    (p for p in (PLUGIN_DIR / PLUGIN_NAME, Path(sysconfig.get_paths()["purelib"]) / PLUGIN_DIR.name / PLUGIN_NAME)
     if p.exists()), None)

if PLUGIN_LIBRARY is not None:
    import triton._C.libtriton as libtriton
    libtriton.passes.plugin.extend_with(str(PLUGIN_LIBRARY))  # adds passes
    libtriton.ir.extend_dialects_with(str(PLUGIN_LIBRARY))  # adds dialects
else:
    warnings.warn(
        f"{PLUGIN_NAME} not found next to {PLUGIN_DIR} or in site-packages; "
        "the CPU backend will not compile kernels. Build the backend.", RuntimeWarning, stacklevel=2)


@functools.lru_cache()
def _capi():
    """The plugin's C ABI (see plugin/CApi.cpp), loaded through ctypes."""
    if PLUGIN_LIBRARY is None:
        raise RuntimeError(f"{PLUGIN_NAME} is not available; build the backend")
    lib = ctypes.CDLL(str(PLUGIN_LIBRARY))
    for name in ("triton_cpu_host_triple", "triton_cpu_host_name", "triton_cpu_host_features"):
        getattr(lib, name).restype = ctypes.c_char_p
        getattr(lib, name).argtypes = []
    lib.triton_cpu_free.restype = None
    lib.triton_cpu_free.argtypes = [ctypes.c_void_p]
    lib.triton_cpu_assemble.restype = ctypes.c_int
    lib.triton_cpu_assemble.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    return lib


@functools.lru_cache()
def _host_info():
    """Query the plugin for the host triple, CPU name and features."""
    lib = _capi()
    return (
        lib.triton_cpu_host_triple().decode(),
        lib.triton_cpu_host_name().decode(),
        lib.triton_cpu_host_features().decode(),
    )


def host_triple() -> str:
    """The host's default LLVM target triple."""
    return _host_info()[0]


def host_cpu_name() -> str:
    """The host CPU name, as LLVM's ``-mcpu`` expects it."""
    return _host_info()[1]


def host_cpu_features() -> str:
    """The host CPU features (``+feat,-feat,...``), as LLVM's ``-mattr`` expects them."""
    return _host_info()[2]


def assemble(assembly: str, triple: str, cpu: str, features: str) -> bytes:
    """Assemble `assembly` into a relocatable object with LLVM's integrated assembler."""
    lib = _capi()
    source = assembly.encode("utf-8")
    object_file = ctypes.c_void_p()
    object_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = lib.triton_cpu_assemble(source, len(source), triple.encode("utf-8"), cpu.encode("utf-8"),
                                     features.encode("utf-8"), ctypes.byref(object_file), ctypes.byref(object_size),
                                     ctypes.byref(error))
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown assembler failure"
        if error.value:
            lib.triton_cpu_free(error)
        raise RuntimeError(f"triton-cpu: {message}")
    try:
        return ctypes.string_at(object_file, object_size.value)
    finally:
        lib.triton_cpu_free(object_file)
