#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Reproducibly apply RELION-5 Neon patches and persistent daemon onto an upstream
# 3dem/relion-blush (main @ ab48e63) checkout without mutating global conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RELION_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
ROOT_DIR="$(cd -- "${RELION_DIR}/.." && pwd -P)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

UPSTREAM_DIR="${1:-${ROOT_DIR}/relion-blush-upstream}"
OUT_DIR_RAW="${2:-${ROOT_DIR}/relion-blush}"
PATCH_FILE="${SCRIPT_DIR}/blush_neon.patch"
DAEMON_FILE="${SCRIPT_DIR}/daemon.py"

if [ ! -d "${UPSTREAM_DIR}/relion_blush" ]; then
    echo "ERROR: Upstream relion-blush checkout not found: ${UPSTREAM_DIR}/relion_blush" >&2
    echo "Clone first: git clone https://github.com/3dem/relion-blush.git '${UPSTREAM_DIR}' && git -C '${UPSTREAM_DIR}' checkout ab48e63" >&2
    exit 1
fi

neon_apply_prepare "${UPSTREAM_DIR}" "${OUT_DIR_RAW}" "relion_blush"

tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' -C "${UPSTREAM_CANON}" -cf - . | tar -C "${TMP_DIR}" -xf -
(cd -- "${TMP_DIR}" && patch -p1 --no-backup-if-mismatch < "${PATCH_FILE}")
cp -f -- "${DAEMON_FILE}" "${TMP_DIR}/relion_blush/daemon.py"

neon_apply_commit
echo "Successfully built ${OUT_DIR} from ${UPSTREAM_CANON}"
