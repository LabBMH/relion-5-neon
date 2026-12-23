#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Materialize a patched sibling pyem-neon tree from the read-only upstream
# asarnow/pyem v0.69 clone without mutating external_tools/ or conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

SRC_DIR="${1:-${REPO_ROOT}/external_tools/phase1_diagnostics_and_curation/pyem}"
DST_DIR="${2:-${REPO_ROOT}/pyem-neon}"
PATCH_FILE="${SCRIPT_DIR}/pyem_v0.69_neon.patch"

if [ ! -d "${SRC_DIR}/pyem" ]; then
    echo "ERROR: Upstream pyem source directory not found: ${SRC_DIR}" >&2
    exit 1
fi
if [ ! -f "${PATCH_FILE}" ]; then
    echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

rm -rf "${DST_DIR}"
mkdir -p "${DST_DIR}"
tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.nbc' --exclude='*.nbi' \
    -C "${SRC_DIR}" -cf - . | tar -C "${DST_DIR}" -xf -

patch -d "${DST_DIR}" -p1 < "${PATCH_FILE}"
echo "Successfully created patched pyem-neon tree at: ${DST_DIR}"
