#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Reproducibly construct sibling topaz-neon/ runtime tree from read-only upstream
# Topaz v0.3.21 (@ 021faba) + audited topaz_v0.3.21_neon.patch + daemon.py.
# Never modifies the upstream checkout or global conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RELION_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
ROOT_DIR="$(cd -- "${RELION_DIR}/.." && pwd -P)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_UPSTREAM="$(neon_default_upstream_dir "${ROOT_DIR}/topaz-upstream" "${ROOT_DIR}/external_tools/phase4_preprocessing/topaz")"
UPSTREAM_DIR="${1:-${DEFAULT_UPSTREAM}}"
OUT_DIR_RAW="${2:-${ROOT_DIR}/topaz-neon}"
PATCH_FILE="${SCRIPT_DIR}/topaz_v0.3.21_neon.patch"
DAEMON_FILE="${SCRIPT_DIR}/daemon.py"

if [ ! -d "${UPSTREAM_DIR}/topaz" ]; then
    echo "ERROR: Upstream Topaz source directory not found: ${UPSTREAM_DIR}/topaz" >&2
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

neon_apply_prepare "${UPSTREAM_DIR}" "${OUT_DIR_RAW}" "topaz"

cp -a -- "${UPSTREAM_CANON}/topaz" "${TMP_DIR}/topaz"
if [ -f "${UPSTREAM_CANON}/LICENSE" ]; then
    cp -a -- "${UPSTREAM_CANON}/LICENSE" "${TMP_DIR}/LICENSE"
fi
find "${TMP_DIR}" -name "__pycache__" -exec rm -rf -- {} +

(cd -- "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")
cp -f -- "${DAEMON_FILE}" "${TMP_DIR}/topaz/daemon.py"
chmod 755 -- "${TMP_DIR}/topaz/daemon.py"

neon_apply_commit
echo "Successfully built ${OUT_DIR} from ${UPSTREAM_CANON}"
