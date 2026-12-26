#!/usr/bin/env bash
# MIT License
#
# RELION-5 Neon: Isolated RECOVAR v1.0.0b1 (Python 3.11 / JAX CUDA 12) Installer
# Creates a dedicated conda environment (`recovar-neon` by default) without touching
# `relion-5.0` or modifying the read-only upstream RECOVAR source tree, installs
# RECOVAR with its `[gpu]` extra (`jax[cuda12]`), and prebuilds the custom CUDA
# XLA FFI library (`libcuda_backproject.so`) inside the environment prefix.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${RELION_DIR}/.." && pwd)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_RECOVAR_SRC="$(neon_default_upstream_dir "${WORKSPACE_ROOT}/recovar-upstream" "${WORKSPACE_ROOT}/external_tools/phase1_companion_methods/recovar")"
RECOVAR_ENV_NAME="${RECOVAR_ENV_NAME:-recovar-neon}"
RECOVAR_ENV_PREFIX="${RECOVAR_ENV_PREFIX:-}"
RECOVAR_SRC="${RECOVAR_SRC:-${DEFAULT_RECOVAR_SRC}}"
CUDA_LIB_OUT="${CUDA_LIB_OUT:-}"
DETECTED_NVCC="${NVCC:-${CUDACXX:-}}"
RECREATE=0
FORCE_CUDA_BUILD=0
SKIP_GPU_CHECK="${RECOVAR_SKIP_GPU_CHECK:-0}"

usage() {
    cat <<EOF
Usage: $0 [options]

Install RECOVAR v1.0.0b1 + JAX CUDA 12 into a strictly isolated Python 3.11
conda environment and prebuild libcuda_backproject.so inside the env prefix.

Options:
  --env-name NAME      Conda environment name (default: ${RECOVAR_ENV_NAME})
  --env-prefix PATH    Explicit conda environment prefix (overrides --env-name)
  --recovar-src DIR    Read-only local RECOVAR source directory
                       (default: ${RECOVAR_SRC})
  --nvcc PATH          Explicit path to nvcc compiler
  --cuda-lib PATH      Output path for libcuda_backproject.so
                       (default: <ENV_PREFIX>/lib/recovar/libcuda_backproject.so)
  --recreate           Remove and recreate the target conda environment
  --force-cuda-build   Force rebuild of libcuda_backproject.so
  --skip-gpu-check     Skip live jax.devices() GPU probe (CPU-safe verification only)
  -h, --help           Show this help message and exit

Environment overrides:
  CONDA_BASE, RECOVAR_ENV_NAME, RECOVAR_ENV_PREFIX, RECOVAR_SRC,
  NVCC, CUDACXX, CUDA_LIB_OUT, RECOVAR_SKIP_GPU_CHECK
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name)         RECOVAR_ENV_NAME="$2"; shift 2 ;;
        --env-prefix)       RECOVAR_ENV_PREFIX="$2"; shift 2 ;;
        --recovar-src)      RECOVAR_SRC="$2"; shift 2 ;;
        --nvcc)             DETECTED_NVCC="$2"; shift 2 ;;
        --cuda-lib)         CUDA_LIB_OUT="$2"; shift 2 ;;
        --recreate)         RECREATE=1; shift ;;
        --force-cuda-build) FORCE_CUDA_BUILD=1; shift ;;
        --skip-gpu-check)   SKIP_GPU_CHECK=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# 1. Detect conda executable and base prefix
# ---------------------------------------------------------------------------
CONDA_BIN=""
if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
    CONDA_BIN="${CONDA_EXE}"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
else
    for candidate in \
        "${CONDA_BASE:-}/bin/conda" \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/miniforge3/bin/conda" \
        "${HOME}/mambaforge/bin/conda" \
        "${HOME}/anaconda3/bin/conda"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            CONDA_BIN="${candidate}"
            break
        fi
    done
fi

if [[ -z "${CONDA_BIN}" ]]; then
    echo "ERROR: Could not locate conda. Set CONDA_EXE or CONDA_BASE, or add conda to PATH." >&2
    exit 1
fi

if [[ -z "${CONDA_BASE:-}" ]]; then
    CONDA_BASE="$("${CONDA_BIN}" info --base 2>/dev/null || true)"
    if [[ -z "${CONDA_BASE}" ]]; then
        CONDA_BASE="$(cd "$(dirname "${CONDA_BIN}")/.." && pwd)"
    fi
fi

if [[ -z "${RECOVAR_ENV_PREFIX}" ]]; then
    RECOVAR_ENV_PREFIX="${CONDA_BASE}/envs/${RECOVAR_ENV_NAME}"
fi

# Normalize prefix (resolve parent without requiring prefix to exist yet)
ENV_PARENT="$(dirname "${RECOVAR_ENV_PREFIX}")"
ENV_LEAF="$(basename "${RECOVAR_ENV_PREFIX}")"
mkdir -p "${ENV_PARENT}"
ENV_PREFIX="$(cd "${ENV_PARENT}" && pwd)/${ENV_LEAF}"

# Hard safety guard: NEVER touch relion-5.0
if [[ "${RECOVAR_ENV_NAME}" == "relion-5.0" || "${ENV_LEAF}" == "relion-5.0" ]]; then
    echo "ERROR: Refusing to install RECOVAR into '${ENV_PREFIX}': relion-5.0 must stay strictly isolated!" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Validate read-only local RECOVAR source tree
# ---------------------------------------------------------------------------
if [[ ! -f "${RECOVAR_SRC}/pyproject.toml" || ! -d "${RECOVAR_SRC}/recovar" ]]; then
    echo "ERROR: Local RECOVAR source tree not found at: ${RECOVAR_SRC}" >&2
    echo "       Pass --recovar-src <path> or set RECOVAR_SRC." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 3. Detect nvcc compiler for custom CUDA XLA FFI library build
# ---------------------------------------------------------------------------
if [[ -z "${DETECTED_NVCC}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        DETECTED_NVCC="$(command -v nvcc)"
    else
        for cand in \
            "/usr/local/cuda-12.8/bin/nvcc" \
            "/usr/local/cuda/bin/nvcc" \
            "${CUDA_HOME:-}/bin/nvcc" \
            "${CUDA_PATH:-}/bin/nvcc" \
            "${LOCAL_CUDA_PATH:-}/bin/nvcc"; do
            if [[ -n "${cand}" && -x "${cand}" ]]; then
                DETECTED_NVCC="${cand}"
                break
            fi
        done
    fi
fi

if [[ -z "${DETECTED_NVCC}" || ! -x "${DETECTED_NVCC}" ]]; then
    echo "ERROR: Could not find nvcc. Set NVCC/CUDACXX or pass --nvcc <path/to/nvcc>." >&2
    exit 1
fi

CUDA_LIB_OUT="${CUDA_LIB_OUT:-${ENV_PREFIX}/lib/recovar/libcuda_backproject.so}"

echo "[recovar-neon] Conda binary : ${CONDA_BIN}"
echo "[recovar-neon] Conda base   : ${CONDA_BASE}"
echo "[recovar-neon] Target env   : ${ENV_PREFIX}"
echo "[recovar-neon] RECOVAR src  : ${RECOVAR_SRC} (read-only)"
echo "[recovar-neon] nvcc         : ${DETECTED_NVCC}"
"${DETECTED_NVCC}" --version | tail -n 2 | sed 's/^/[recovar-neon]   /'
echo "[recovar-neon] CUDA FFI lib : ${CUDA_LIB_OUT}"

# ---------------------------------------------------------------------------
# 4. Create isolated Python 3.11 conda environment
# ---------------------------------------------------------------------------
if [[ "${RECREATE}" -eq 1 && -d "${ENV_PREFIX}" ]]; then
    echo "[recovar-neon] Removing existing environment at ${ENV_PREFIX} (--recreate) ..."
    "${CONDA_BIN}" env remove -y -p "${ENV_PREFIX}" || rm -rf "${ENV_PREFIX}"
fi

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "[recovar-neon] Creating isolated Python 3.11 conda environment at ${ENV_PREFIX} ..."
    "${CONDA_BIN}" create -y -p "${ENV_PREFIX}" python=3.11 pip
else
    PY_VER="$("${ENV_PREFIX}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    echo "[recovar-neon] Reusing existing environment at ${ENV_PREFIX} (Python ${PY_VER})"
    if [[ "${PY_VER}" != "3.11" ]]; then
        echo "WARNING: Expected Python 3.11 in ${ENV_PREFIX}, found ${PY_VER}. Use --recreate to rebuild." >&2
    fi
fi

ENV_PYTHON="${ENV_PREFIX}/bin/python"
ENV_RECOVAR="${ENV_PREFIX}/bin/recovar"

# ---------------------------------------------------------------------------
# 5. Stage a temporary copy of RECOVAR so the upstream source stays 100% clean
#    (prevents setuptools_scm from writing recovar/_version.py or *.egg-info
#     into the read-only upstream checkout)
# ---------------------------------------------------------------------------
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/recovar_neon_stage.XXXXXX")"
cleanup_stage() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup_stage EXIT

echo "[recovar-neon] Staging clean temporary build copy in ${STAGE_DIR} ..."
for item in pyproject.toml setup.py setup_helpers.py MANIFEST.in README.md LICENSE recovar; do
    if [[ -e "${RECOVAR_SRC}/${item}" ]]; then
        cp -a "${RECOVAR_SRC}/${item}" "${STAGE_DIR}/${item}"
    fi
done

echo "[recovar-neon] Installing RECOVAR[gpu] (with JAX CUDA 12) into ${ENV_PREFIX} ..."
"${ENV_PYTHON}" -m pip install --upgrade pip setuptools wheel
"${ENV_PYTHON}" -m pip install "${STAGE_DIR}[gpu]"

if [[ ! -x "${ENV_RECOVAR}" ]]; then
    echo "ERROR: recovar CLI entry point missing after pip install: ${ENV_RECOVAR}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 6. Prebuild custom CUDA XLA FFI library inside ENV_PREFIX
#    (avoids ~/.cache/recovar/cuda permission & multi-node race issues;
#     runs with CUDA_VISIBLE_DEVICES="" / JAX_PLATFORMS=cpu so nvcc build
#     never initializes or touches any active GPU)
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "${CUDA_LIB_OUT}")"
BUILD_ARGS=(build_custom_cuda --output "${CUDA_LIB_OUT}")
if [[ "${FORCE_CUDA_BUILD}" -eq 1 ]]; then
    BUILD_ARGS+=(--force)
fi

echo "[recovar-neon] Building custom CUDA XLA FFI extension -> ${CUDA_LIB_OUT} ..."
NVCC="${DETECTED_NVCC}" \
PATH="$(dirname "${DETECTED_NVCC}"):${PATH}" \
CUDA_VISIBLE_DEVICES="" \
JAX_PLATFORMS="cpu" \
"${ENV_RECOVAR}" "${BUILD_ARGS[@]}"

if [[ ! -s "${CUDA_LIB_OUT}" ]]; then
    echo "ERROR: Expected non-empty shared library at ${CUDA_LIB_OUT}, but it is missing or empty." >&2
    exit 1
fi
echo "[recovar-neon] Built custom CUDA library:"
ls -lh "${CUDA_LIB_OUT}"

CUOBJDUMP="$(dirname "${DETECTED_NVCC}")/cuobjdump"
if [[ -x "${CUOBJDUMP}" ]]; then
    echo "[recovar-neon] Embedded CUDA architectures in $(basename "${CUDA_LIB_OUT}"):"
    "${CUOBJDUMP}" --list-elf "${CUDA_LIB_OUT}" 2>/dev/null | sed 's/^/[recovar-neon]   /' || true
fi

# ---------------------------------------------------------------------------
# 7. Verify installation (CPU-safe import check + optional live CUDA probe)
# ---------------------------------------------------------------------------
echo "[recovar-neon] Verifying Python imports (recovar, jax, jax_cuda12_plugin) ..."
CUDA_VISIBLE_DEVICES="" \
JAX_PLATFORMS="cpu" \
RECOVAR_CUDA_LIB="${CUDA_LIB_OUT}" \
"${ENV_PYTHON}" - <<'PY'
import importlib.util
import os
import jax
import jax.ffi
import recovar

cuda_plugin = importlib.util.find_spec("jax_cuda12_plugin")
print(f"[recovar-neon]   recovar version     : {getattr(recovar, '__version__', 'unknown')}")
print(f"[recovar-neon]   recovar location    : {recovar.__file__}")
print(f"[recovar-neon]   jax version         : {jax.__version__}")
print(f"[recovar-neon]   jax FFI include dir : {jax.ffi.include_dir()}")
print(f"[recovar-neon]   jax_cuda12_plugin   : {'present' if cuda_plugin else 'MISSING'}")
print(f"[recovar-neon]   RECOVAR_CUDA_LIB    : {os.environ.get('RECOVAR_CUDA_LIB')}")
assert cuda_plugin is not None, "jax_cuda12_plugin not found: [gpu] extra may not have installed cleanly"
PY

# Run live GPU device check unless explicitly skipped or caller hid GPUs
if [[ "${SKIP_GPU_CHECK}" != "1" && "${CUDA_VISIBLE_DEVICES-unset}" != "" && "${JAX_PLATFORMS:-}" != "cpu" ]]; then
    echo "[recovar-neon] Verifying JAX CUDA device visibility ..."
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    RECOVAR_CUDA_LIB="${CUDA_LIB_OUT}" \
    "${ENV_PYTHON}" - <<'PY'
import jax
devices = jax.devices()
print(f"[recovar-neon]   jax.devices()       : {devices}")
assert any(d.platform == "gpu" for d in devices), f"No CUDA GPU detected by JAX: {devices}"
PY
else
    echo "[recovar-neon] Skipping live GPU jax.devices() probe (CPU-safe mode enabled)."
fi

echo "[recovar-neon] Installation complete."
echo "[recovar-neon]   Python   : ${ENV_PYTHON}"
echo "[recovar-neon]   CUDA lib : ${CUDA_LIB_OUT}"
