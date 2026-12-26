#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Materialize a patched sibling pyem-neon tree from a read-only upstream
# asarnow/pyem v0.69 clone without mutating the upstream tree or conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_UPSTREAM="$(neon_default_upstream_dir "${REPO_ROOT}/pyem-upstream" "${REPO_ROOT}/external_tools/phase1_diagnostics_and_curation/pyem")"
SRC_DIR="${1:-${DEFAULT_UPSTREAM}}"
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

neon_apply_prepare "${SRC_DIR}" "${DST_DIR_RAW}" "pyem"

tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.nbc' --exclude='*.nbi' \
    -C "${UPSTREAM_CANON}" -cf - . | tar -C "${TMP_DIR}" -xf -
(cd -- "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")

neon_apply_commit
echo "Successfully created patched pyem-neon tree at: ${OUT_DIR}"
