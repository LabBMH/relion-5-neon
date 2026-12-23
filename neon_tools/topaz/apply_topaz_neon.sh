#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Reproducibly construct sibling topaz-neon/ runtime tree from read-only upstream Topaz v0.3.21
# (external_tools/phase4_preprocessing/topaz @ 021faba) + audited topaz_v0.3.21_neon.patch + daemon.py.
# Never modifies external_tools/ or global conda site-packages.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELION_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROOT_DIR="$(cd "${RELION_DIR}/.." && pwd)"

UPSTREAM_DIR="${1:-${ROOT_DIR}/external_tools/phase4_preprocessing/topaz}"
OUT_DIR="${2:-${ROOT_DIR}/topaz-neon}"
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

TMP_DIR="${OUT_DIR}.tmp.$$"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir -p "${TMP_DIR}"
cp -a "${UPSTREAM_DIR}/topaz" "${TMP_DIR}/topaz"
if [ -f "${UPSTREAM_DIR}/LICENSE" ]; then
    cp -a "${UPSTREAM_DIR}/LICENSE" "${TMP_DIR}/LICENSE"
fi
find "${TMP_DIR}" -name "__pycache__" -exec rm -rf {} +

(cd "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")
cp -f "${DAEMON_FILE}" "${TMP_DIR}/topaz/daemon.py"
chmod 755 "${TMP_DIR}/topaz/daemon.py"

rm -rf "${OUT_DIR}"
mv "${TMP_DIR}" "${OUT_DIR}"
trap - EXIT

echo "Successfully built ${OUT_DIR} from ${UPSTREAM_DIR}"
