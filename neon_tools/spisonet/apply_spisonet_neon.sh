#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Reproducibly construct sibling spisonet-neon/ runtime tree from read-only upstream
# spIsoNet v1.0/v1.1 (external_tools/phase1_companion_methods/spIsoNet @ fc01e76, MIT)
# + audited spisonet_neon.patch + persistent /dev/shm daemon.py.
# Never modifies external_tools/ or global conda site-packages.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RELION_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
ROOT_DIR="$(cd -- "${RELION_DIR}/.." && pwd -P)"

UPSTREAM_DIR="${1:-${ROOT_DIR}/external_tools/phase1_companion_methods/spIsoNet}"
OUT_DIR_RAW="${2:-${ROOT_DIR}/spisonet-neon}"
PATCH_FILE="${SCRIPT_DIR}/spisonet_neon.patch"
DAEMON_FILE="${SCRIPT_DIR}/daemon.py"

if [ ! -d "${UPSTREAM_DIR}/spIsoNet" ]; then
    echo "ERROR: Upstream spIsoNet source directory not found: ${UPSTREAM_DIR}/spIsoNet" >&2
    exit 1
fi
if [ ! -f "${PATCH_FILE}" ]; then
    echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi
if [ ! -f "${DAEMON_FILE}" ]; then
    echo "ERROR: Daemon file not found: ${DAEMON_FILE}" >&2
    exit 1
fi

OUT_DIR_CLEAN="${OUT_DIR_RAW%/}"
while [[ "${OUT_DIR_CLEAN}" == */ ]]; do OUT_DIR_CLEAN="${OUT_DIR_CLEAN%/}"; done
if [ -z "${OUT_DIR_CLEAN}" ] || [ "${OUT_DIR_CLEAN}" = "." ] || [ "${OUT_DIR_CLEAN}" = ".." ] || [ "${OUT_DIR_RAW}" = "/" ]; then
    echo "ERROR: Refusing unsafe output directory: '${OUT_DIR_RAW}'" >&2
    exit 1
fi
OUT_BASE="$(basename -- "${OUT_DIR_CLEAN}")"
if [ -z "${OUT_BASE}" ] || [ "${OUT_BASE}" = "/" ] || [ "${OUT_BASE}" = "." ] || [ "${OUT_BASE}" = ".." ]; then
    echo "ERROR: Refusing unsafe output directory: '${OUT_DIR_RAW}'" >&2
    exit 1
fi

resolve_nonexistent_path() {
    local target="$1"
    local suffix=""
    local cur="${target}"
    while [ ! -e "${cur}" ]; do
        local base
        base="$(basename -- "${cur}")"
        local parent
        parent="$(dirname -- "${cur}")"
        if [ "${parent}" = "${cur}" ]; then
            break
        fi
        suffix="/${base}${suffix}"
        cur="${parent}"
    done
    local base_canon
    base_canon="$(cd -- "${cur}" && pwd -P)"
    printf '%s%s\n' "${base_canon%/}" "${suffix}"
}

OUT_PARENT_RAW="$(dirname -- "${OUT_DIR_CLEAN}")"
OUT_PARENT_CANON="$(resolve_nonexistent_path "${OUT_PARENT_RAW}")"
OUT_DIR="${OUT_PARENT_CANON%/}/${OUT_BASE}"
UPSTREAM_CANON="$(cd -- "${UPSTREAM_DIR}" && pwd -P)"

if [ -L "${OUT_DIR}" ]; then
    echo "ERROR: Refusing symlink output target: '${OUT_DIR}'" >&2
    exit 1
fi
if [ "${OUT_DIR}" = "${UPSTREAM_CANON}" ] || [[ "${UPSTREAM_CANON}" == "${OUT_DIR}"/* ]] || [[ "${OUT_DIR}" == "${UPSTREAM_CANON}"/* ]]; then
    echo "ERROR: Output directory '${OUT_DIR}' must not overlap upstream checkout '${UPSTREAM_CANON}'" >&2
    exit 1
fi
if [ -e "${OUT_DIR}" ] && [ ! -d "${OUT_DIR}" ]; then
    echo "ERROR: Output path exists and is not a directory: '${OUT_DIR}'" >&2
    exit 1
fi
if [ -d "${OUT_DIR}" ] && [ -n "$(ls -A -- "${OUT_DIR}")" ]; then
    if [ ! -f "${OUT_DIR}/.relion_neon_managed" ] && [ ! -d "${OUT_DIR}/spIsoNet" ]; then
        echo "ERROR: Refusing to overwrite unrelated non-empty directory '${OUT_DIR}'" >&2
        exit 1
    fi
fi

mkdir -p -- "${OUT_PARENT_CANON}"
TMP_DIR="$(mktemp -d "${OUT_PARENT_CANON%/}/.${OUT_BASE}.tmp.XXXXXX")"
BAK_PARENT=""
cleanup() {
    rm -rf -- "${TMP_DIR}"
    if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}/${OUT_BASE}" ] && [ ! -e "${OUT_DIR}" ]; then
        mv -- "${BAK_PARENT}/${OUT_BASE}" "${OUT_DIR}" || true
    fi
    if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}" ]; then
        rm -rf -- "${BAK_PARENT}" || true
    fi
}
trap cleanup EXIT

# Copy spIsoNet package cleanly while skipping NFS silly-rename (.nfs*) and __pycache__ artifacts
tar \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.nfs*' \
    --exclude='.DS_Store' \
    -cf - -C "${UPSTREAM_CANON}" spIsoNet | tar -xf - -C "${TMP_DIR}"

if [ -f "${UPSTREAM_CANON}/LICENSE" ]; then
    cp -a -- "${UPSTREAM_CANON}/LICENSE" "${TMP_DIR}/LICENSE"
fi
if [ -f "${UPSTREAM_CANON}/README.md" ]; then
    cp -a -- "${UPSTREAM_CANON}/README.md" "${TMP_DIR}/README.md"
fi

# Normalize CRLF line endings in staged upstream .py files (e.g. map_refine.py) before patching
find "${TMP_DIR}/spIsoNet" -type f -name '*.py' -exec sed -i 's/\r$//' {} +

(cd -- "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")
cp -f -- "${DAEMON_FILE}" "${TMP_DIR}/spIsoNet/bin/daemon.py"
chmod 755 -- "${TMP_DIR}/spIsoNet/bin/daemon.py" \
          "${TMP_DIR}/spIsoNet/bin/spisonet.py" \
          "${TMP_DIR}/spIsoNet/bin/relion_wrapper.py"
touch -- "${TMP_DIR}/.relion_neon_managed"

if [ -d "${OUT_DIR}" ]; then
    BAK_PARENT="$(mktemp -d "${OUT_PARENT_CANON%/}/.${OUT_BASE}.bak.XXXXXX")"
    mv -- "${OUT_DIR}" "${BAK_PARENT}/${OUT_BASE}"
fi
mv -- "${TMP_DIR}" "${OUT_DIR}"
if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}" ]; then
    rm -rf -- "${BAK_PARENT}"
    BAK_PARENT=""
fi
trap - EXIT

echo "Successfully built ${OUT_DIR} from ${UPSTREAM_CANON}"
