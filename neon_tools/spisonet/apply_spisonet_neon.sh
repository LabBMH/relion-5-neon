#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Reproducibly construct sibling spisonet-neon/ runtime tree from read-only upstream
# spIsoNet v1.0/v1.1 (@ fc01e76, MIT) + audited spisonet_neon.patch + persistent /dev/shm daemon.py.
# Never modifies the upstream checkout or global conda site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RELION_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
ROOT_DIR="$(cd -- "${RELION_DIR}/.." && pwd -P)"

# shellcheck source=../_apply_common.sh
source "${SCRIPT_DIR}/../_apply_common.sh"

DEFAULT_UPSTREAM="$(neon_default_upstream_dir "${ROOT_DIR}/spisonet-upstream" "${ROOT_DIR}/external_tools/phase1_companion_methods/spIsoNet")"
UPSTREAM_DIR="${1:-${DEFAULT_UPSTREAM}}"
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

neon_apply_prepare "${UPSTREAM_DIR}" "${OUT_DIR_RAW}" "spIsoNet"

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

neon_apply_commit
echo "Successfully built ${OUT_DIR} from ${UPSTREAM_CANON}"
