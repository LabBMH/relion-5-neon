#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Materialize a patched sibling pyem-neon tree from the read-only upstream
# asarnow/pyem v0.69 clone without mutating external_tools/ or conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"

SRC_DIR="${1:-${REPO_ROOT}/external_tools/phase1_diagnostics_and_curation/pyem}"
DST_DIR_RAW="${2:-${REPO_ROOT}/pyem-neon}"
PATCH_FILE="${SCRIPT_DIR}/pyem_v0.69_neon.patch"

if [ ! -d "${SRC_DIR}/pyem" ]; then
    echo "ERROR: Upstream pyem source directory not found: ${SRC_DIR}/pyem" >&2
    exit 1
fi
if [ ! -f "${PATCH_FILE}" ]; then
    echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

DST_DIR_CLEAN="${DST_DIR_RAW%/}"
while [[ "${DST_DIR_CLEAN}" == */ ]]; do DST_DIR_CLEAN="${DST_DIR_CLEAN%/}"; done
if [ -z "${DST_DIR_CLEAN}" ] || [ "${DST_DIR_CLEAN}" = "." ] || [ "${DST_DIR_CLEAN}" = ".." ] || [ "${DST_DIR_RAW}" = "/" ]; then
    echo "ERROR: Refusing unsafe output directory: '${DST_DIR_RAW}'" >&2
    exit 1
fi
DST_BASE="$(basename -- "${DST_DIR_CLEAN}")"
if [ -z "${DST_BASE}" ] || [ "${DST_BASE}" = "/" ] || [ "${DST_BASE}" = "." ] || [ "${DST_BASE}" = ".." ]; then
    echo "ERROR: Refusing unsafe output directory: '${DST_DIR_RAW}'" >&2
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

DST_PARENT_RAW="$(dirname -- "${DST_DIR_CLEAN}")"
DST_PARENT_CANON="$(resolve_nonexistent_path "${DST_PARENT_RAW}")"
DST_DIR="${DST_PARENT_CANON%/}/${DST_BASE}"
SRC_CANON="$(cd -- "${SRC_DIR}" && pwd -P)"

if [ -L "${DST_DIR}" ]; then
    echo "ERROR: Refusing symlink output target: '${DST_DIR}'" >&2
    exit 1
fi
if [ "${DST_DIR}" = "${SRC_CANON}" ] || [[ "${SRC_CANON}" == "${DST_DIR}"/* ]] || [[ "${DST_DIR}" == "${SRC_CANON}"/* ]]; then
    echo "ERROR: Output directory '${DST_DIR}' must not overlap upstream checkout '${SRC_CANON}'" >&2
    exit 1
fi
if [ -e "${DST_DIR}" ] && [ ! -d "${DST_DIR}" ]; then
    echo "ERROR: Output path exists and is not a directory: '${DST_DIR}'" >&2
    exit 1
fi
if [ -d "${DST_DIR}" ] && [ -n "$(ls -A -- "${DST_DIR}")" ]; then
    if [ ! -f "${DST_DIR}/.relion_neon_managed" ] && [ ! -d "${DST_DIR}/pyem" ]; then
        echo "ERROR: Refusing to overwrite unrelated non-empty directory '${DST_DIR}'" >&2
        exit 1
    fi
fi

mkdir -p -- "${DST_PARENT_CANON}"
TMP_DIR="$(mktemp -d "${DST_PARENT_CANON%/}/.${DST_BASE}.tmp.XXXXXX")"
BAK_PARENT=""
cleanup() {
    rm -rf -- "${TMP_DIR}"
    if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}/${DST_BASE}" ] && [ ! -e "${DST_DIR}" ]; then
        mv -- "${BAK_PARENT}/${DST_BASE}" "${DST_DIR}" || true
    fi
    if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}" ]; then
        rm -rf -- "${BAK_PARENT}" || true
    fi
}
trap cleanup EXIT

tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.nbc' --exclude='*.nbi' \
    -C "${SRC_CANON}" -cf - . | tar -C "${TMP_DIR}" -xf -

(cd -- "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")
touch -- "${TMP_DIR}/.relion_neon_managed"

if [ -d "${DST_DIR}" ]; then
    BAK_PARENT="$(mktemp -d "${DST_PARENT_CANON%/}/.${DST_BASE}.bak.XXXXXX")"
    mv -- "${DST_DIR}" "${BAK_PARENT}/${DST_BASE}"
fi
mv -- "${TMP_DIR}" "${DST_DIR}"
if [ -n "${BAK_PARENT}" ] && [ -d "${BAK_PARENT}" ]; then
    rm -rf -- "${BAK_PARENT}"
    BAK_PARENT=""
fi
trap - EXIT
echo "Successfully created patched pyem-neon tree at: ${DST_DIR}"
