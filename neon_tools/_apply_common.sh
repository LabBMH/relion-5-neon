#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
# Shared path-safety, temporary staging, rollback trap, and atomic-swap helpers
# sourced by neon_tools/{blush,pyem,topaz,spisonet}/apply_*_neon.sh.
unset CDPATH

neon_default_upstream_dir() {
    local preferred="$1"
    local legacy_fallback="$2"
    if [ -d "${preferred}" ]; then
        printf '%s\n' "${preferred}"
    elif [ -d "${legacy_fallback}" ]; then
        printf '%s\n' "${legacy_fallback}"
    else
        printf '%s\n' "${preferred}"
    fi
}

# Resolve canonical output path without creating any directories first.
neon_resolve_nonexistent_path() {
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

neon_apply_cleanup() {
    if [ -n "${TMP_DIR:-}" ]; then
        rm -rf -- "${TMP_DIR}"
    fi
    if [ -n "${BAK_PARENT:-}" ] && [ -d "${BAK_PARENT}/${OUT_BASE}" ] && [ ! -e "${OUT_DIR}" ]; then
        mv -- "${BAK_PARENT}/${OUT_BASE}" "${OUT_DIR}" || true
    fi
    if [ -n "${BAK_PARENT:-}" ] && [ -d "${BAK_PARENT}" ]; then
        rm -rf -- "${BAK_PARENT}" || true
    fi
}

# Validate upstream and output paths, prevent overlap or clobbering unrelated
# directories, allocate TMP_DIR next to OUT_DIR, and arm the rollback trap.
# Sets: UPSTREAM_CANON, OUT_PARENT_CANON, OUT_BASE, OUT_DIR, TMP_DIR, BAK_PARENT.
neon_apply_prepare() {
    local upstream_raw="$1"
    local out_raw="$2"
    local pkg_subdir="$3"

    local out_clean="${out_raw%/}"
    while [[ "${out_clean}" == */ ]]; do out_clean="${out_clean%/}"; done
    if [ -z "${out_clean}" ] || [ "${out_clean}" = "." ] || [ "${out_clean}" = ".." ] || [ "${out_raw}" = "/" ]; then
        echo "ERROR: Refusing unsafe output directory: '${out_raw}'" >&2
        exit 1
    fi
    OUT_BASE="$(basename -- "${out_clean}")"
    if [ -z "${OUT_BASE}" ] || [ "${OUT_BASE}" = "/" ] || [ "${OUT_BASE}" = "." ] || [ "${OUT_BASE}" = ".." ]; then
        echo "ERROR: Refusing unsafe output directory: '${out_raw}'" >&2
        exit 1
    fi

    local out_parent_raw
    out_parent_raw="$(dirname -- "${out_clean}")"
    OUT_PARENT_CANON="$(neon_resolve_nonexistent_path "${out_parent_raw}")"
    OUT_DIR="${OUT_PARENT_CANON%/}/${OUT_BASE}"
    UPSTREAM_CANON="$(cd -- "${upstream_raw}" && pwd -P)"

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
        if [ ! -f "${OUT_DIR}/.relion_neon_managed" ] && [ ! -d "${OUT_DIR}/${pkg_subdir}" ]; then
            echo "ERROR: Refusing to overwrite unrelated non-empty directory '${OUT_DIR}'" >&2
            exit 1
        fi
    fi

    mkdir -p -- "${OUT_PARENT_CANON}"
    TMP_DIR="$(mktemp -d "${OUT_PARENT_CANON%/}/.${OUT_BASE}.tmp.XXXXXX")"
    BAK_PARENT=""
    trap neon_apply_cleanup EXIT
}

# Mark TMP_DIR as managed and atomically swap it into OUT_DIR with rollback on error.
neon_apply_commit() {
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
}
