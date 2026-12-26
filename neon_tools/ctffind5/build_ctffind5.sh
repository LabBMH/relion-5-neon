#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Per-node native standalone builder for CTFFIND 5.0.2 (stock oracle + Neon CPU-optimized)
# Links static headless wxBase 3.2 (zero GUI/libwx/libpcre2/liblzma/libcurl dynamic deps)
# and system FFTW3f + LibTIFF with strict IEEE-754 -O3 -march=native -fprotect-parens.
# Zero sudo required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${RELION_DIR}/.." && pwd)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_CISTEM_SRC="$(neon_default_upstream_dir "${WORKSPACE_ROOT}/ctffind5-upstream" "${WORKSPACE_ROOT}/external_tools/phase4_preprocessing/cisTEM_ctffind5_src")"
CISTEM_SRC="${CISTEM_SRC:-${DEFAULT_CISTEM_SRC}}"
BUILD_ROOT="${BUILD_ROOT:-${WORKSPACE_ROOT}/ctffind5-neon}"
WX_VERSION="${WX_VERSION:-3.2.6}"
WX_TARBALL="${WX_TARBALL:-}"
JOBS="${JOBS:-$(nproc)}"
PATCH_FILE="${PATCH_FILE:-${SCRIPT_DIR}/ctffind5_neon_perf.patch}"
INSTALL_BIN_DIR="${INSTALL_BIN_DIR:-}"
REBUILD_WX=0
STOCK_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cistem-src)     CISTEM_SRC="$2"; shift 2 ;;
        --build-root)     BUILD_ROOT="$2"; shift 2 ;;
        --wx-tarball)     WX_TARBALL="$2"; shift 2 ;;
        --wx-version)     WX_VERSION="$2"; shift 2 ;;
        --install-bin)    INSTALL_BIN_DIR="$2"; shift 2 ;;
        --jobs|-j)        JOBS="$2"; shift 2 ;;
        --rebuild-wx)     REBUILD_WX=1; shift ;;
        --stock-only)     STOCK_ONLY=1; shift ;;
        -h|--help)
            cat <<EOF
Usage: $0 [options]
  --cistem-src DIR    Verbatim read-only cisTEM CTFFIND 5.0.2 clone (default: ${CISTEM_SRC})
  --build-root DIR    Sibling build directory (default: ${BUILD_ROOT})
  --wx-tarball FILE   Optional local cached wxWidgets-${WX_VERSION}.tar.bz2
  --wx-version VER    wxWidgets version to download if no tarball given (default: ${WX_VERSION})
  --install-bin DIR   Optional directory to copy ctffind5_neon/ctffind5 binaries into
  --jobs N            Parallel build jobs (default: nproc=${JOBS})
  --rebuild-wx        Force rebuild of static headless wxBase
  --stock-only        Build only ctffind5_stock (skip patching/building ctffind5_neon)
EOF
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -d "${CISTEM_SRC}/src/programs/ctffind" ]]; then
    echo "ERROR: cisTEM CTFFIND5 source tree not found at: ${CISTEM_SRC}" >&2
    exit 1
fi

mkdir -p "${BUILD_ROOT}/downloads" "${BUILD_ROOT}/bin"

# ---------------------------------------------------------------------------
# 1. Build static headless wxBase 3.2 (cached under ${BUILD_ROOT}/wxbase-install)
# ---------------------------------------------------------------------------
WX_PREFIX="${BUILD_ROOT}/wxbase-install"
WX_CONFIG="${WX_PREFIX}/bin/wx-config"

if [[ "${REBUILD_WX}" -eq 1 || ! -x "${WX_CONFIG}" ]]; then
    if [[ -z "${WX_TARBALL}" ]]; then
        WX_TARBALL="${BUILD_ROOT}/downloads/wxWidgets-${WX_VERSION}.tar.bz2"
        if [[ ! -f "${WX_TARBALL}" ]]; then
            WX_URL="https://github.com/wxWidgets/wxWidgets/releases/download/v${WX_VERSION}/wxWidgets-${WX_VERSION}.tar.bz2"
            echo "[ctffind5] Downloading ${WX_URL} ..."
            curl -fL --retry 3 --retry-delay 2 -o "${WX_TARBALL}.tmp" "${WX_URL}"
            mv -f "${WX_TARBALL}.tmp" "${WX_TARBALL}"
        fi
    fi

    if [[ ! -f "${WX_TARBALL}" ]]; then
        echo "ERROR: WX_TARBALL not found: ${WX_TARBALL}" >&2
        exit 1
    fi

    WX_SRC="${BUILD_ROOT}/wxbase-src"
    WX_BLD="${BUILD_ROOT}/wxbase-build"
    rm -rf "${WX_SRC}" "${WX_BLD}" "${WX_PREFIX}"
    mkdir -p "${WX_SRC}" "${WX_BLD}"

    echo "[ctffind5] Extracting ${WX_TARBALL} ..."
    tar -xjf "${WX_TARBALL}" -C "${WX_SRC}" --strip-components=1

    echo "[ctffind5] Configuring static headless wxBase ${WX_VERSION} ..."
    (
        cd "${WX_BLD}"
        "${WX_SRC}/configure" \
            --prefix="${WX_PREFIX}" \
            --disable-gui \
            --disable-shared \
            --enable-unicode \
            --without-libtiff \
            --with-expat=builtin \
            --with-zlib=sys \
            --with-regex=builtin \
            --without-liblzma \
            --without-libcurl \
            --disable-debug_flag \
            CFLAGS="-O3 -march=native -DNDEBUG" \
            CXXFLAGS="-O3 -march=native -DNDEBUG"
        echo "[ctffind5] Building static headless wxBase (-j${JOBS}) ..."
        make -j"${JOBS}"
        make install
    )
    rm -rf "${WX_SRC}" "${WX_BLD}"
else
    echo "[ctffind5] Reusing cached static headless wxBase at ${WX_PREFIX}"
fi

if [[ ! -x "${WX_CONFIG}" ]]; then
    echo "ERROR: wx-config missing after wxBase install: ${WX_CONFIG}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Stage clean copy of cisTEM_ctffind5_src for Neon patched build
#    (NEVER modifies read-only ${CISTEM_SRC})
# ---------------------------------------------------------------------------
NEON_STAGE="${BUILD_ROOT}/src_neon"
CMAKE_EXTRA_ARGS=()

if [[ "${STOCK_ONLY}" -eq 0 ]]; then
    if [[ ! -f "${PATCH_FILE}" ]]; then
        echo "ERROR: Neon performance patch not found: ${PATCH_FILE}" >&2
        exit 1
    fi
    echo "[ctffind5] Staging clean copy of cisTEM sources in ${NEON_STAGE} ..."
    rm -rf "${NEON_STAGE}"
    mkdir -p "${NEON_STAGE}"
    cp -a "${CISTEM_SRC}/src" "${NEON_STAGE}/src"
    cp -a "${CISTEM_SRC}/include" "${NEON_STAGE}/include"
    cp -a "${CISTEM_SRC}/VERSION" "${NEON_STAGE}/VERSION"

    echo "[ctffind5] Applying $(basename "${PATCH_FILE}") ..."
    patch -d "${NEON_STAGE}" -p1 --forward < "${PATCH_FILE}"
    CMAKE_EXTRA_ARGS+=("-DCISTEM_NEON_SRC=${NEON_STAGE}")
fi

# ---------------------------------------------------------------------------
# 3. Configure and build ctffind5_stock (+ ctffind5_neon) out-of-tree
# ---------------------------------------------------------------------------
CMAKE_BLD="${BUILD_ROOT}/build"
rm -rf "${CMAKE_BLD}"
mkdir -p "${CMAKE_BLD}"

echo "[ctffind5] Configuring CMake build ..."
cmake -S "${SCRIPT_DIR}" -B "${CMAKE_BLD}" \
    -DCISTEM_STOCK_SRC="${CISTEM_SRC}" \
    "${CMAKE_EXTRA_ARGS[@]}" \
    -DWX_CONFIG="${WX_CONFIG}" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="${BUILD_ROOT}/bin"

echo "[ctffind5] Compiling CTFFIND 5.0.2 targets (-j${JOBS}) ..."
cmake --build "${CMAKE_BLD}" -j"${JOBS}"

# ---------------------------------------------------------------------------
# 4. Verify zero forbidden dynamic deps via readelf -d (direct) + ldd
# ---------------------------------------------------------------------------
verify_ldd() {
    local bin="$1"
    echo "[ctffind5] Verifying dynamic library dependencies for ${bin}:"
    local needed deps
    needed="$(readelf -d "${bin}" | grep NEEDED || true)"
    deps="$(ldd "${bin}")"
    echo "  Direct DT_NEEDED:"
    echo "${needed}"
    echo "  Full ldd:"
    echo "${deps}"
    if echo "${needed}" | grep -Eq 'libwx|libpcre2|liblzma|libcurl'; then
        echo "ERROR: Forbidden direct DT_NEEDED dependency detected in ${bin}!" >&2
        exit 1
    fi
    if echo "${deps}" | grep -Eq 'libwx|libpcre2|libcurl'; then
        echo "ERROR: Forbidden dynamic dependency detected in ${bin}!" >&2
        exit 1
    fi
    echo "[ctffind5] Dependency check PASSED (zero libwx/libpcre2/libcurl deps; zero direct liblzma)."
}

verify_ldd "${BUILD_ROOT}/bin/ctffind5_stock"
if [[ "${STOCK_ONLY}" -eq 0 ]]; then
    verify_ldd "${BUILD_ROOT}/bin/ctffind5_neon"
    ln -sf ctffind5_neon "${BUILD_ROOT}/bin/ctffind5"
fi

if [[ -n "${INSTALL_BIN_DIR}" ]]; then
    mkdir -p "${INSTALL_BIN_DIR}"
    if [[ "${STOCK_ONLY}" -eq 0 ]]; then
        install -m 0755 "${BUILD_ROOT}/bin/ctffind5_neon" "${INSTALL_BIN_DIR}/ctffind5_neon"
        ln -sf ctffind5_neon "${INSTALL_BIN_DIR}/ctffind5"
    fi
    install -m 0755 "${BUILD_ROOT}/bin/ctffind5_stock" "${INSTALL_BIN_DIR}/ctffind5_stock"
    echo "[ctffind5] Installed binaries into ${INSTALL_BIN_DIR}"
fi

echo "[ctffind5] Build complete:"
ls -lh "${BUILD_ROOT}/bin/"
