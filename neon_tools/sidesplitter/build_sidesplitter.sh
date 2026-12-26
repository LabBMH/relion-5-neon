#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Standalone GPL-3.0 builder for SideSplitter V1.2 (stock oracle + Neon OpenMP/CUDA cuFFT).
# Stages read-only upstream source into sibling sidesplitter-neon/, applies sidesplitter_neon.patch,
# adds sidesplitter_gpu.cu, and compiles into sidesplitter-neon/bin/.
# NEVER mutates the upstream checkout or links into GPL-2.0-or-later relion_lib.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${RELION_DIR}/.." && pwd)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_SIDESPLITTER_SRC="$(neon_default_upstream_dir "${WORKSPACE_ROOT}/sidesplitter-upstream" "${WORKSPACE_ROOT}/external_tools/phase1_companion_methods/SideSplitter")"
SIDESPLITTER_SRC="${SIDESPLITTER_SRC:-${DEFAULT_SIDESPLITTER_SRC}}"
BUILD_ROOT="${BUILD_ROOT:-${WORKSPACE_ROOT}/sidesplitter-neon}"
PATCH_FILE="${PATCH_FILE:-${SCRIPT_DIR}/sidesplitter_neon.patch}"
GPU_SRC="${GPU_SRC:-${SCRIPT_DIR}/sidesplitter_gpu.cu}"
INSTALL_BIN_DIR="${INSTALL_BIN_DIR:-}"
JOBS="${JOBS:-$(nproc)}"
ENABLE_CUDA="${ENABLE_CUDA:-ON}"
BUILD_STOCK=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sidesplitter-src) SIDESPLITTER_SRC="$2"; shift 2 ;;
        --build-root)       BUILD_ROOT="$2"; shift 2 ;;
        --install-bin)      INSTALL_BIN_DIR="$2"; shift 2 ;;
        --jobs|-j)          JOBS="$2"; shift 2 ;;
        --no-cuda)          ENABLE_CUDA="OFF"; shift ;;
        --neon-only)        BUILD_STOCK=0; shift ;;
        -h|--help)
            cat <<EOF
Usage: $0 [options]
  --sidesplitter-src DIR  Read-only upstream SideSplitter V1.2 repo (default: ${SIDESPLITTER_SRC})
  --build-root DIR        Sibling standalone build root (default: ${BUILD_ROOT})
  --install-bin DIR       Optional bin directory to install sidesplitter_neon into
  --jobs, -j N            Parallel build jobs (default: nproc=${JOBS})
  --no-cuda               Disable CUDA cuFFT backend (build CPU OpenMP-only)
  --neon-only             Skip building sidesplitter_stock oracle binary
EOF
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -f "${SIDESPLITTER_SRC}/main.c" || ! -f "${SIDESPLITTER_SRC}/sidesplitter.h" ]]; then
    echo "ERROR: Upstream SideSplitter source tree not found at: ${SIDESPLITTER_SRC}" >&2
    exit 1
fi
if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi
if [[ ! -f "${GPU_SRC}" ]]; then
    echo "ERROR: CUDA backend source not found: ${GPU_SRC}" >&2
    exit 1
fi

mkdir -p "${BUILD_ROOT}/bin"

# ---------------------------------------------------------------------------
# 1. Stage clean copy of upstream SideSplitter into ${BUILD_ROOT}/src_neon
#    (NEVER modifies read-only ${SIDESPLITTER_SRC})
# ---------------------------------------------------------------------------
NEON_STAGE="${BUILD_ROOT}/src_neon"
echo "[sidesplitter] Staging clean copy of upstream SideSplitter in ${NEON_STAGE} ..."
rm -rf "${NEON_STAGE}"
mkdir -p "${NEON_STAGE}"
for f in sidesplitter.h main.c interact.c fouriers.h fouriers.c realspace.h realspace.c suppress.h suppress.c truncate.h truncate.c LICENSE; do
    if [[ -f "${SIDESPLITTER_SRC}/${f}" ]]; then
        cp -a "${SIDESPLITTER_SRC}/${f}" "${NEON_STAGE}/${f}"
    fi
done

echo "[sidesplitter] Applying $(basename "${PATCH_FILE}") ..."
patch -d "${NEON_STAGE}" -p1 --forward < "${PATCH_FILE}"

echo "[sidesplitter] Copying $(basename "${GPU_SRC}") ..."
cp -a "${GPU_SRC}" "${NEON_STAGE}/sidesplitter_gpu.cu"

# ---------------------------------------------------------------------------
# 2. Configure & build out-of-tree via CMake
# ---------------------------------------------------------------------------
if [[ "${ENABLE_CUDA}" == "ON" ]] && ! command -v nvcc >/dev/null 2>&1; then
    for cuda_bin in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
        if [[ -x "${cuda_bin}/nvcc" ]]; then
            export PATH="${cuda_bin}:${PATH}"
            break
        fi
    done
fi

CMAKE_BLD="${BUILD_ROOT}/build"
rm -rf "${CMAKE_BLD}"
mkdir -p "${CMAKE_BLD}"

CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DENABLE_CUDA="${ENABLE_CUDA}"
    -DSIDESPLITTER_NEON_SRC="${NEON_STAGE}"
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="${BUILD_ROOT}/bin"
)
if [[ "${BUILD_STOCK}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DSIDESPLITTER_STOCK_SRC="${SIDESPLITTER_SRC}")
fi

echo "[sidesplitter] Configuring CMake build (ENABLE_CUDA=${ENABLE_CUDA}) ..."
cmake -S "${SCRIPT_DIR}" -B "${CMAKE_BLD}" "${CMAKE_ARGS[@]}"

echo "[sidesplitter] Compiling SideSplitter targets (-j${JOBS}) ..."
cmake --build "${CMAKE_BLD}" -j"${JOBS}"

# ---------------------------------------------------------------------------
# 3. Verify CPU-only --help & dynamic linkage (zero GPU execution!)
# ---------------------------------------------------------------------------
echo "[sidesplitter] Verifying dynamic linkage:"
ldd "${BUILD_ROOT}/bin/sidesplitter_neon"

echo "[sidesplitter] Verifying CPU --help output:"
"${BUILD_ROOT}/bin/sidesplitter_neon" --help

if command -v cuobjdump >/dev/null 2>&1 && [[ "${ENABLE_CUDA}" == "ON" ]]; then
    echo "[sidesplitter] Embedded CUDA fatbin targets:"
    cuobjdump --list-elf "${BUILD_ROOT}/bin/sidesplitter_neon" 2>/dev/null | head -n 20 || true
    cuobjdump --list-ptx "${BUILD_ROOT}/bin/sidesplitter_neon" 2>/dev/null | head -n 10 || true
fi

if [[ -n "${INSTALL_BIN_DIR}" ]]; then
    mkdir -p "${INSTALL_BIN_DIR}"
    install -m 0755 "${BUILD_ROOT}/bin/sidesplitter_neon" "${INSTALL_BIN_DIR}/sidesplitter_neon"
    if [[ "${BUILD_STOCK}" -eq 1 && -x "${BUILD_ROOT}/bin/sidesplitter_stock" ]]; then
        install -m 0755 "${BUILD_ROOT}/bin/sidesplitter_stock" "${INSTALL_BIN_DIR}/sidesplitter_stock"
    fi
    echo "[sidesplitter] Installed binaries into ${INSTALL_BIN_DIR}"
fi

echo "[sidesplitter] Build complete:"
ls -lh "${BUILD_ROOT}/bin/"
