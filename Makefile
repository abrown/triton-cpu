# Shortcuts for building, installing and testing the CPU backend extension.
#
# Prerequisites (see README.md): an installed Triton wheel built with
# TRITON_EXT_ENABLED=1 and an LLVM install matching that wheel; point
# LLVM_INSTALL_DIR at the latter (or let triton-ext search for `llvm-*` in
# the triton-ext directory).

WHEEL_DIR ?= dist
BUILD_DIR ?= build
PYTHON ?= python

default: build

.PHONY: build
build:
	$(PYTHON) -m pip wheel . --no-build-isolation --no-deps --wheel-dir $(WHEEL_DIR)

.PHONY: install
install:
	$(PYTHON) -m pip install $(WHEEL_DIR)/*.whl --force-reinstall --no-deps

# A developer build: configure CMake directly into $(BUILD_DIR) so that
# incremental rebuilds are fast. Run `make install-dev` afterwards.
.PHONY: dev
dev:
	cmake -S . -B $(BUILD_DIR) -G Ninja -DPython_EXECUTABLE=$(shell which $(PYTHON))
	cmake --build $(BUILD_DIR)

.PHONY: test
test:
	$(PYTHON) -m pytest test python/test --ignore=python/test/nexus

.PHONY: test-nexus
test-nexus:
	$(PYTHON) -m pytest python/test/nexus

.PHONY: clean
clean:
	rm -rf $(BUILD_DIR) $(WHEEL_DIR)
