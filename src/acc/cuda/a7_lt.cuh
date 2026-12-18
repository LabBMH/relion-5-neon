// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef A7_LT_CUH_
#define A7_LT_CUH_
// A7 slice 1: shape-specialised algorithm choice for the A2 batched coarse GEMMs (C = A^T B, FP32, no TF32).
// cublasGemmEx(CUBLAS_GEMM_DEFAULT) picks one kernel per shape by heuristic; on sm_89 another cuBLASLt kernel is up
// to 11% faster for the hot A2 shapes (runs/A7/bench.out). The first call of each (m, n, k) runs the default GEMM
// (its output is the result), then times the cuBLASLt heuristic candidates without split-K on the same operands.
// A candidate is admitted only if its output is BITWISE identical to the default output on that call; the fastest
// admitted candidate is used for the shape if it beats the default by >= 3%. Results therefore never change, only
// the kernel. RELION_A7_LT=0 disables (always the default GEMM); RELION_A7_LT_LOG=1 prints each tuned shape.
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

namespace a7 {

inline bool enabled()
{
	static const bool on = [] { const char *e = std::getenv("RELION_A7_LT"); return !(e != nullptr && e[0] == '0'); }();
	return on;
}
inline bool logOn()
{
	static const bool on = [] { const char *e = std::getenv("RELION_A7_LT_LOG"); return e != nullptr && e[0] == '1'; }();
	return on;
}

struct Key
{
	int dev, m, n, k, lda, ldb, ldc;
	bool operator<(const Key &o) const { return std::tie(dev, m, n, k, lda, ldb, ldc) < std::tie(o.dev, o.m, o.n, o.k, o.lda, o.ldb, o.ldc); }
};
struct Entry
{
	int state = 0;            // 0 untuned, 1 being tuned/verified by one thread, 2 decided
	bool useLt = false;
	cublasLtMatmulAlgo_t algo;
	size_t wsNeed = 0;
};
// Tuning is per family (m, n): the k dimension changes with the resolution every iteration. A family's algorithm
// is re-verified (bitwise against the default GEMM, one extra GEMM) at the first call of every exact shape.
inline Key familyOf(const Key &k) { return Key{k.dev, k.m, k.n, 0, 0, 0, 0}; }
struct Registry
{
	std::mutex mu;
	std::map<Key, Entry> e;      // exact shapes
	std::map<Key, Entry> fam;    // families (m, n)
	std::atomic<unsigned long long> callsLt{0}, callsDef{0}, tuned{0}, adopted{0}, bitReject{0}, verified{0}, verifyFail{0};
	std::atomic<unsigned long long> tuneUs{0};
	~Registry()
	{
		if (tuned.load() > 0)
			std::fprintf(stderr, "A7_LT families_tuned=%llu adopted=%llu bit_rejected_candidates=%llu shapes_verified=%llu verify_failed=%llu tune_ms=%.1f calls{lt=%llu default=%llu}\n",
			             tuned.load(), adopted.load(), bitReject.load(), verified.load(), verifyFail.load(), tuneUs.load() / 1000.0, callsLt.load(), callsDef.load());
	}
};
inline Registry &reg() { static Registry r; return r; }

// Shapes below this many flops are not worth a tuning pass (they keep the default GEMM).
constexpr double kMinFlops = 2e8;

enum class Plan { Default, Lt, Tune, Verify };

// Tune: the family is untuned (this thread tunes it). Verify: the family uses a cuBLASLt algorithm that has not been
// checked on this exact shape yet (out = family entry, ex = exact entry). Lt: verified exact shape (out = exact entry).
inline Plan plan(const Key &k, Entry *&out, Entry *&ex)
{
	if (!enabled()) return Plan::Default;
	Registry &r = reg();
	std::lock_guard<std::mutex> lk(r.mu);
	Entry &en = r.e[k];
	ex = &en;    // std::map nodes are stable
	out = &en;
	if (en.state == 2) return en.useLt ? Plan::Lt : Plan::Default;
	if (en.state == 1) return Plan::Default;
	if (2.0 * k.m * k.n * k.k < kMinFlops) { en.state = 2; return Plan::Default; }
	Entry &fe = r.fam[familyOf(k)];
	if (fe.state == 1) return Plan::Default;          // family being tuned by another thread
	en.state = 1;
	out = &fe;
	if (fe.state == 0) { fe.state = 1; return Plan::Tune; }
	if (!fe.useLt) { en.state = 2; return Plan::Default; }
	return Plan::Verify;
}

inline void finish(Entry *en, bool useLt, const cublasLtMatmulAlgo_t *algo, size_t wsNeed, Entry *ex = nullptr)
{
	std::lock_guard<std::mutex> lk(reg().mu);
	for (Entry *x : {en, ex})
	{
		if (x == nullptr) continue;
		x->useLt = useLt;
		if (useLt) { x->algo = *algo; x->wsNeed = wsNeed; }
		x->state = 2;
	}
}

__global__ void cmp_kernel(const float *__restrict__ a, const float *__restrict__ b, size_t n, unsigned int *cnt)
{
	unsigned int local = 0;
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
		local += (__float_as_uint(a[i]) != __float_as_uint(b[i]));
	if (local) atomicAdd(cnt, local);
}

struct LtCall
{
	cublasLtMatmulDesc_t op = nullptr;
	cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
	bool ok = false;
	LtCall(const Key &k)
	{
		cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
		ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
		     cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
		     cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
		     cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, k.k, k.m, k.lda) == CUBLAS_STATUS_SUCCESS &&
		     cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, k.k, k.n, k.ldb) == CUBLAS_STATUS_SUCCESS &&
		     cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, k.m, k.n, k.ldc) == CUBLAS_STATUS_SUCCESS;
	}
	~LtCall()
	{
		if (lc) cublasLtMatrixLayoutDestroy(lc);
		if (lb) cublasLtMatrixLayoutDestroy(lb);
		if (la) cublasLtMatrixLayoutDestroy(la);
		if (op) cublasLtMatmulDescDestroy(op);
	}
	cublasStatus_t run(cublasLtHandle_t lt, const cublasLtMatmulAlgo_t *algo, const float *A, const float *B, float *C,
	                   void *ws, size_t wsBytes, cudaStream_t st) const
	{
		const float one = 1.f, zero = 0.f;
		return cublasLtMatmul(lt, op, &one, A, la, B, lb, &zero, C, lc, C, lc, algo, ws, wsBytes, st);
	}
};

inline cublasStatus_t gemmDefault(cublasHandle_t h, const Key &k, const float *A, const float *B, float *C)
{
	const float one = 1.f, zero = 0.f;
	return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, k.m, k.n, k.k, &one, A, CUDA_R_32F, k.lda, B, CUDA_R_32F, k.ldb,
	                    &zero, C, CUDA_R_32F, k.ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

// Tuned shape: run the chosen cuBLASLt algorithm (falls back to the default GEMM on any error).
inline cublasStatus_t gemmLt(cublasHandle_t h, cublasLtHandle_t lt, const Entry *en, const Key &k, const float *A,
                             const float *B, float *C, void *ws, size_t wsBytes, cudaStream_t st)
{
	LtCall c(k);
	if (c.ok && en->wsNeed <= wsBytes && c.run(lt, &en->algo, A, B, C, ws, wsBytes, st) == CUBLAS_STATUS_SUCCESS)
	{
		reg().callsLt++;
		return CUBLAS_STATUS_SUCCESS;
	}
	reg().callsDef++;
	return gemmDefault(h, k, A, B, C);
}

// Bitwise comparison of two device arrays (n floats); d_cnt = 1 device uint. Synchronises st.
inline unsigned int countDiff(const float *a, const float *b, size_t n, unsigned int *d_cnt, cudaStream_t st)
{
	unsigned int h_cnt = 1;
	cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int), st);
	cmp_kernel<<<256, 256, 0, st>>>(a, b, n, d_cnt);
	cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost, st);
	cudaStreamSynchronize(st);
	return h_cnt;
}

// First call of a family: default GEMM into C (the result), then the cuBLASLt candidates into scratch
// (k.ldc*k.n floats + 1 uint). Always leaves C = default result; decides the family (fe) and this exact shape (ex).
// The handle h must be bound to stream st.
inline cublasStatus_t gemmTune(cublasHandle_t h, cublasLtHandle_t lt, Entry *fe, Entry *ex, const Key &k, const float *A,
                               const float *B, float *C, void *ws, size_t wsBytes, cudaStream_t st, float *scratch)
{
	const cublasStatus_t s0 = gemmDefault(h, k, A, B, C);
	reg().callsDef++;
	if (s0 != CUBLAS_STATUS_SUCCESS || scratch == nullptr || lt == nullptr) { finish(fe, false, nullptr, 0, ex); return s0; }
	cudaEvent_t e0 = nullptr, e1 = nullptr, t0 = nullptr;
	cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&t0);
	cudaEventRecord(t0, st);
	const size_t n = (size_t)k.ldc * k.n;
	unsigned int *d_cnt = reinterpret_cast<unsigned int *>(scratch + n);
	auto timeOf = [&](int reps, auto &&f) {
		float best = 1e30f;
		for (int rep = 0; rep < reps; rep++)
		{
			cudaEventRecord(e0, st);
			if (f() != CUBLAS_STATUS_SUCCESS) return -1.f;
			cudaEventRecord(e1, st);
			cudaEventSynchronize(e1);
			float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
			best = std::min(best, ms);
		}
		return best;
	};
	float tDef = timeOf(2, [&] { return gemmDefault(h, k, A, B, scratch); });
	LtCall c(k);
	cublasLtMatmulPreference_t pref = nullptr;
	cublasLtMatmulHeuristicResult_t res[8];
	int nres = 0;
	if (c.ok && tDef > 0 && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
	    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes)) == CUBLAS_STATUS_SUCCESS)
		cublasLtMatmulAlgoGetHeuristic(lt, c.op, c.la, c.lb, c.lc, c.lc, pref, 8, res, &nres);
	// screen: one timed run per admissible candidate (its output is the bitwise check), then re-time the best two
	std::vector<std::pair<float, int>> ok;
	for (int i = 0; i < nres; i++)
	{
		if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsBytes) continue;
		int splitk = 1; size_t w = 0;
		cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &w);
		if (splitk > 1) continue;
		const float t = timeOf(1, [&] { return c.run(lt, &res[i].algo, A, B, scratch, ws, wsBytes, st); });
		if (t < 0) continue;
		if (countDiff(C, scratch, n, d_cnt, st) != 0) { reg().bitReject++; continue; }
		ok.push_back({t, i});
	}
	std::sort(ok.begin(), ok.end());
	int best = -1;
	float tBest = tDef;
	for (size_t j = 0; j < ok.size() && j < 2; j++)
	{
		const int i = ok[j].second;
		const float t = timeOf(2, [&] { return c.run(lt, &res[i].algo, A, B, scratch, ws, wsBytes, st); });
		if (t > 0 && t < tBest) { tBest = t; best = i; }
	}
	tDef = std::min(tDef, timeOf(1, [&] { return gemmDefault(h, k, A, B, scratch); }));   // default re-timed last too
	const bool adopt = best >= 0 && tBest <= 0.97f * tDef;
	finish(fe, adopt, adopt ? &res[best].algo : nullptr, adopt ? res[best].workspaceSize : 0, ex);
	cudaEventRecord(e1, st);
	cudaEventSynchronize(e1);
	float tuneMs = 0; cudaEventElapsedTime(&tuneMs, t0, e1);
	reg().tuneUs += (unsigned long long)(tuneMs * 1000.f);
	reg().tuned++;
	if (adopt) reg().adopted++;
	if (logOn())
		std::fprintf(stderr, "A7_LT family m=%d n=%d (k=%d): default %.3f ms, best %s %.3f ms (%d candidates, %zu bit-identical), tune %.1f ms\n",
		             k.m, k.n, k.k, tDef, adopt ? "lt" : "default", tBest, nres, ok.size(), tuneMs);
	if (pref) cublasLtMatmulPreferenceDestroy(pref);
	cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(t0);
	return s0;
}

// First call of an exact shape in a family that uses a cuBLASLt algorithm: default GEMM into C (the result), the
// family's algorithm into scratch; the shape uses it from the next call on only if the outputs are bitwise identical.
inline cublasStatus_t gemmVerify(cublasHandle_t h, cublasLtHandle_t lt, const Entry *fe, Entry *ex, const Key &k, const float *A,
                                 const float *B, float *C, void *ws, size_t wsBytes, cudaStream_t st, float *scratch)
{
	const cublasStatus_t s0 = gemmDefault(h, k, A, B, C);
	reg().callsDef++;
	bool good = false;
	if (s0 == CUBLAS_STATUS_SUCCESS && scratch != nullptr && lt != nullptr && fe->wsNeed <= wsBytes)
	{
		LtCall c(k);
		const size_t n = (size_t)k.ldc * k.n;
		good = c.ok && c.run(lt, &fe->algo, A, B, scratch, ws, wsBytes, st) == CUBLAS_STATUS_SUCCESS &&
		       countDiff(C, scratch, n, reinterpret_cast<unsigned int *>(scratch + n), st) == 0;
	}
	reg().verified++;
	if (!good) reg().verifyFail++;
	finish(ex, good, good ? &fe->algo : nullptr, good ? fe->wsNeed : 0);
	return s0;
}

} // namespace a7
#endif
