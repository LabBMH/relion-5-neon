/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (C) 2026 RELION-5 Neon contributors (LabBMH). */
/* Minimal LD_PRELOAD CUDA allocation fault-injection shim for CLI test #5 (P1A-01 / P1A-02). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*cudaMalloc_fn)(void **, size_t);
typedef int (*cudaMallocHost_fn)(void **, size_t);

static atomic_int g_alloc_seq = 0;
static _Atomic uintptr_t g_real_malloc = 0;
static _Atomic uintptr_t g_real_malloc_host = 0;

static int should_fail(const char *fn_name)
{
    const char *env = getenv("RELION_CUDA_FAULT_N");
    if (!env || !*env) return 0;
    int target = atoi(env);
    if (target <= 0) return 0;
    int cur = atomic_fetch_add(&g_alloc_seq, 1) + 1;
    if (cur == target) {
        fprintf(stderr, "[CUDA_FAULT_SHIM] injected_fail fn=%s N=%d\n", fn_name, cur);
        fflush(stderr);
        return 1;
    }
    return 0;
}

int cudaMalloc(void **devPtr, size_t size)
{
    uintptr_t fp = atomic_load_explicit(&g_real_malloc, memory_order_acquire);
    if (!fp) {
        fp = (uintptr_t)dlsym(RTLD_NEXT, "cudaMalloc");
        atomic_store_explicit(&g_real_malloc, fp, memory_order_release);
    }
    if (should_fail("cudaMalloc")) {
        if (devPtr) *devPtr = NULL;
        return 2; /* cudaErrorMemoryAllocation */
    }
    return ((cudaMalloc_fn)fp)(devPtr, size);
}

int cudaMallocHost(void **ptr, size_t size)
{
    uintptr_t fp = atomic_load_explicit(&g_real_malloc_host, memory_order_acquire);
    if (!fp) {
        fp = (uintptr_t)dlsym(RTLD_NEXT, "cudaMallocHost");
        atomic_store_explicit(&g_real_malloc_host, fp, memory_order_release);
    }
    if (should_fail("cudaMallocHost")) {
        if (ptr) *ptr = NULL;
        return 2; /* cudaErrorMemoryAllocation */
    }
    return ((cudaMallocHost_fn)fp)(ptr, size);
}
