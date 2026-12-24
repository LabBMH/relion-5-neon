#ifndef CUDA_CUSTOM_ALLOCATOR_CUH_
#define CUDA_CUSTOM_ALLOCATOR_CUH_
// Hybrid dynamic grow-on-demand GPU slab allocator + pooled pinned host allocator.

#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_settings.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <vector>
#include <thread>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/ipc.h>
#include <sys/shm.h>
#include <dlfcn.h>
#endif

#include "src/neon_env.h"
#ifdef _CUDA_ENABLED
// H7-S7: Call per-thread-default-stream cudaEventRecord_ptsz from host .cpp TUs
// to avoid legacy default-stream context write-lock contention (adapted from genisvalentin/relion, GPLv2).
inline cudaError_t h7s7EventRecord(cudaEvent_t ev, cudaStream_t stream)
{
#ifndef _WIN32
	if (!NEON_ENV_CACHED_FLAG("RELION_H7_S7_EVPTSZ", true))
		return cudaEventRecord(ev, stream);
	typedef cudaError_t (*Fn)(cudaEvent_t, cudaStream_t);
	static const Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "cudaEventRecord_ptsz"));
	return fn ? fn(ev, stream) : cudaEventRecord(ev, stream);
#else
	return cudaEventRecord(ev, stream);
#endif
}
#endif

#include "src/macros.h"
#include "src/error.h"
#include "src/parallel.h"

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
#include "src/acc/cuda/shortcuts.cuh"
#include <execinfo.h>
#include <cxxabi.h>
#endif

#ifdef DUMP_CUSTOM_ALLOCATOR_ACTIVITY
#define CUSTOM_ALLOCATOR_REGION_NAME( name ) (fprintf(stderr, "\n%s", name))
#else
#define CUSTOM_ALLOCATOR_REGION_NAME( name ) //Do nothing
#endif


class CudaCustomAllocator
{

	typedef unsigned char BYTE;

	const static unsigned GUARD_SIZE = 4;
	const static BYTE GUARD_VALUE = 145;
	const static int ALLOC_RETRY = 500;
	const static size_t MAX_POOLED_EVENTS = 512;
	const static size_t NUM_FREE_BUCKETS = 48;
	const static size_t MAX_ALLOC_NODE_POOL = 4096;
	const static size_t H8_MAX_PER_CLASS = 16;
	const static size_t H8_MAX_ENTRIES = 512;

	static inline bool allocOptEnabled()
	{
		return NEON_ENV_CACHED_FLAG("RELION_ALLOC_OPT", true);
	}

	// 3-tier dynamic GPU slab pool thresholds
	const static size_t POOL_SMALL_MAX = ((size_t)4 << 20);    // < 4 MiB  -> splittable small slabs (16 -> 32 -> 64 MiB)
	const static size_t POOL_MED_MAX   = ((size_t)64 << 20);   // < 64 MiB -> splittable medium slabs (64 -> 128 MiB)
	const static size_t SMALL_SLAB_INIT = ((size_t)16 << 20);  // 16 MiB
	const static size_t SMALL_SLAB_MAX  = ((size_t)64 << 20);  // 64 MiB
	const static size_t MED_SLAB_INIT   = ((size_t)64 << 20);  // 64 MiB
	const static size_t MED_SLAB_MAX    = ((size_t)128 << 20); // 128 MiB
	const static size_t SLAB_MIN_GRAN   = ((size_t)4 << 20);   // 4 MiB minimum slab granularity when shrinking
	const static size_t DESPERATION_RESERVE = ((size_t)64 << 20); // 64 MiB absolute floor when !hardReserve

	// Pooled pinned host memory settings (power-of-2 buckets from 4 KiB to 16 MiB, capped at 256 MiB)
	const static size_t HOST_POOL_MIN_SHIFT = 12; // 4 KiB
	const static size_t HOST_POOL_MAX_SHIFT = 24; // 16 MiB
	const static size_t HOST_POOL_NUM_BUCKETS = (HOST_POOL_MAX_SHIFT - HOST_POOL_MIN_SHIFT + 1);
	const static size_t HOST_POOL_MAX_BLOCK = ((size_t)1 << HOST_POOL_MAX_SHIFT);
	const static size_t HOST_POOL_MAX_TOTAL = ((size_t)256 << 20); // 256 MiB

	enum PoolClass
	{
		POOL_STATIC = 0,
		POOL_SMALL  = 1,
		POOL_MED    = 2,
		POOL_HUGE   = 3
	};

	struct Slab;

	// Non-throwing RAII CUDA device guard (no-op when deviceId < 0 or already active)
	struct ScopedCudaDevice
	{
		int prevDev;
		bool switched;

		explicit ScopedCudaDevice(int targetDev) : prevDev(-1), switched(false)
		{
			if (targetDev < 0)
				return;
			cudaError_t e = cudaGetDevice(&prevDev);
			if (e != cudaSuccess)
			{
				cudaGetLastError();
				prevDev = -1;
				return;
			}
			if (prevDev != targetDev)
			{
				cudaError_t se = cudaSetDevice(targetDev);
				if (se == cudaSuccess)
					switched = true;
				else
					cudaGetLastError();
			}
		}

		~ScopedCudaDevice()
		{
			if (switched && prevDev >= 0)
			{
				if (cudaSetDevice(prevDev) != cudaSuccess)
					cudaGetLastError();
			}
		}
	};

	// Per-(uid, physical PCI bus ID) 64-byte shared-memory pressure counter for cross-process MPI GPU sharing.
	// Uses plain POD uint64_t + lock-free compiler atomics for well-defined cross-process synchronization.
	// Graceful no-op fallback if SysV IPC or lock-free 64-bit atomics are unavailable.
	class GpuPressureShm
	{
		struct ShmState
		{
			uint64_t pressureEpoch;
			uint8_t pad[56];
		};
		static_assert(sizeof(ShmState) == 64, "ShmState must fit in one 64-byte cache line");

		std::atomic<ShmState*> state_;

	public:
		GpuPressureShm() : state_(NULL) {}

		~GpuPressureShm()
		{
			detach();
		}

		void attach(int devId)
		{
			detach();
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			if (devId < 0)
				return;
			// Hash (uid, physical PCI bus ID) so CUDA_VISIBLE_DEVICES remapping maps to the exact same physical GPU
			uint32_t h = 2166136261u ^ (static_cast<uint32_t>(::getuid()) * 16777619u);
			char busId[32];
			std::memset(busId, 0, sizeof(busId));
			if (cudaDeviceGetPCIBusId(busId, (int)sizeof(busId), devId) == cudaSuccess && busId[0] != '\0')
			{
				for (size_t i = 0; i < sizeof(busId) && busId[i] != '\0'; i++)
				{
					unsigned char c = static_cast<unsigned char>(busId[i]);
					if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
					h ^= static_cast<uint32_t>(c);
					h *= 16777619u;
				}
			}
			else
			{
				cudaGetLastError();
				h ^= (0x5652414Du + static_cast<uint32_t>(devId));
				h *= 16777619u;
			}
			key_t key = static_cast<key_t>(h & 0x7FFFFFFFu);
			if (key == IPC_PRIVATE)
				key = 1;
			int shmid = ::shmget(key, sizeof(ShmState), IPC_CREAT | 0600);
			if (shmid < 0)
				return;
			void *addr = ::shmat(shmid, NULL, 0);
			if (addr == (void*)-1 || addr == NULL)
				return;
			state_.store(reinterpret_cast<ShmState*>(addr), std::memory_order_release);
#else
			(void)devId;
#endif
		}

		void detach()
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.exchange(NULL, std::memory_order_acq_rel);
			if (s != NULL)
				::shmdt(reinterpret_cast<void*>(s));
#endif
		}

		inline uint64_t current() const
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.load(std::memory_order_acquire);
			return (s != NULL) ? __atomic_load_n(&s->pressureEpoch, __ATOMIC_RELAXED) : 0ULL;
#else
			return 0ULL;
#endif
		}

		inline uint64_t bump()
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.load(std::memory_order_acquire);
			return (s != NULL) ? (__atomic_fetch_add(&s->pressureEpoch, 1ULL, __ATOMIC_RELAXED) + 1ULL) : 0ULL;
#else
			return 0ULL;
#endif
		}
	};

public:

	class Alloc
	{
		friend class CudaCustomAllocator;

	private:
		Alloc *prev, *next;
		Alloc *freePrev, *freeNext;
		int freeBucket;
		Slab *ownerSlab;
		BYTE *ptr;
		size_t size;
		bool free;
		cudaEvent_t readyEvent; //Event record used for auto free
		bool freeWhenReady;
		bool inPendingList;
		bool inSweep;
		bool forceFreeAfterSweep;
		cudaStream_t ownerStream;
		std::thread::id ownerThread;
		size_t h8cls;
		const void *h8tid;
		bool h8stale;


#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		BYTE *guardPtr;
		size_t guardCount;
		void *backtrace[20];
		size_t backtraceSize;
#endif

		Alloc():
			prev(NULL), next(NULL),
			freePrev(NULL), freeNext(NULL),
			freeBucket(-1),
			ownerSlab(NULL),
			ptr(NULL),
			size(0),
			free(false),
			readyEvent(0),
			freeWhenReady(false),
			inPendingList(false),
			inSweep(false),
			forceFreeAfterSweep(false),
			ownerStream(0),
			ownerThread(),
			h8cls(0),
			h8tid(NULL),
			h8stale(false)
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
			, guardPtr(NULL), guardCount(0), backtraceSize(0)
#endif
		{}

		void resetForReuse()
		{
			prev = NULL;
			next = NULL;
			freePrev = NULL;
			freeNext = NULL;
			freeBucket = -1;
			ownerSlab = NULL;
			ptr = NULL;
			size = 0;
			free = false;
			readyEvent = 0;
			freeWhenReady = false;
			inPendingList = false;
			inSweep = false;
			forceFreeAfterSweep = false;
			ownerStream = 0;
			ownerThread = std::thread::id();
			h8cls = 0;
			h8tid = NULL;
			h8stale = false;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
			guardPtr = NULL;
			guardCount = 0;
			backtraceSize = 0;
#endif
		}

		~Alloc()
		{
			prev = NULL;
			next = NULL;
			ownerSlab = NULL;
			ptr = NULL;

			if (readyEvent != 0)
				DEBUG_HANDLE_ERROR(cudaEventDestroy(readyEvent));
		}

	public:
		inline
		BYTE *getPtr() { return ptr; }

		inline
		size_t getSize() { return size; }

		inline
		bool isFree() { return free; }

		inline
		cudaEvent_t getReadyEvent() { return readyEvent; }

		inline
		void markReadyEvent(cudaStream_t stream = 0)
		{
			if (readyEvent == 0)
				DEBUG_HANDLE_ERROR(cudaEventCreateWithFlags(&readyEvent, cudaEventDisableTiming));
			DEBUG_HANDLE_ERROR(cudaEventRecord(readyEvent, stream));
			ownerStream = stream;
			ownerThread = std::this_thread::get_id();
		}

		inline
		void doFreeWhenReady() { freeWhenReady = true; }
	};

	static inline bool useStaticAllocatorEnv()
	{
		const char *v = std::getenv("RELION_STATIC_GPU_ALLOC");
		if (v == NULL || v[0] == '\0')
			return false;
		std::string s(v);
		for (size_t i = 0; i < s.size(); i++)
		{
			if (s[i] >= 'A' && s[i] <= 'Z')
				s[i] = static_cast<char>(s[i] - 'A' + 'a');
		}
		return (s == "1" || s == "true" || s == "yes" || s == "on");
	}

private:

	struct Slab
	{
		BYTE *base;
		size_t totalBytes;
		Alloc *first;
		PoolClass poolClass;
		size_t activeAllocs;
		size_t freeBytes;
		uint64_t lastUsedEpoch;

		Slab() :
			base(NULL), totalBytes(0), first(NULL),
			poolClass(POOL_STATIC), activeAllocs(0), freeBytes(0), lastUsedEpoch(0)
		{}
	};

	struct HostPendingFree
	{
		void *ptr;
		size_t bucketIdx;
		cudaEvent_t ev;
	};

	Alloc *first;              // Used in MODE_UNCACHED (cache == false)
	std::vector<Slab*> slabs;  // Used in MODE_STATIC_SLAB & MODE_DYNAMIC_POOL (cache == true)
	size_t totalSize;
	size_t alignmentSize;

	bool cache;
	std::atomic<bool> dynamicMode;
	std::atomic<int> deviceId;
	size_t softBudgetBytes;
	size_t reserveBytes;
	size_t hardFloorBytes;
	int deviceShares;
	bool hardReserve;
	std::atomic<size_t> initFreeBytes;
	std::atomic<int> threadHint;
	std::atomic<size_t> h8TcEffectiveCap;
	size_t smallSlabCount;
	size_t medSlabCount;
	uint64_t allocEpoch;

	GpuPressureShm pressureShm;
	std::atomic<uint64_t> localSeenPressureEpoch;

	// Lock ordering invariant: growMutex MUST ALWAYS be acquired BEFORE mutex.
	// hostMutex is strictly independent and never nested with growMutex or mutex.
	// eventPoolMutex is a strict leaf lock (never nests any other lock, never held across CUDA API calls).
	struct MutexGuard
	{
		std::unique_lock<std::mutex> lk;
		explicit MutexGuard(std::mutex *m) : lk(*m) {}
	};

	std::mutex growMutex;
	std::mutex mutex;
	std::condition_variable sweepCv;
	bool deviceSweepInProgress;
	std::vector<Alloc*> pendingFrees;
	std::vector<cudaEvent_t> deferredEvents;
	int syncingWaiters;

	// O(1) intrusive segregated free lists per PoolClass + recycled Alloc node pool (guarded by mutex)
	Alloc *freeLists[4][NUM_FREE_BUCKETS];
	uint64_t freeMask[4];
	std::vector<Alloc*> allocNodePool;

	// Leaf-locked shared CUDA event pool (guarded ONLY by eventPoolMutex, never held during CUDA API calls)
	std::mutex eventPoolMutex;
	std::vector<cudaEvent_t> eventPool;

	// Separate lock and pools for pinned host memory (NEVER recycled until cudaEventQuery == cudaSuccess)
	std::mutex hostMutex;
	std::condition_variable hostSweepCv;
	bool hostSweepInProgress;
	std::vector<void*> hostFreeBuckets[HOST_POOL_NUM_BUCKETS];
	std::vector<HostPendingFree> hostPendingFrees;
	size_t hostPoolBytes;

	// H8 lazy pending-free polling + H8-S2 per-thread lock-free stream-ordered cache
	// layered on top of Neon's dynamic 3-tier slab pool + GpuPressureShm.
	bool h8Lazy;
	unsigned h8PollEvery;
	size_t h8Calls;
	std::atomic<unsigned long long> h8gen;
	std::atomic<unsigned> h8flushEpoch;

	static inline std::mutex &_h8GlobalRegMutex()
	{
		static std::mutex m;
		return m;
	}

	struct H8TCEntry
	{
		Alloc *a;
		cudaStream_t stream;
		size_t cls;
	};
	struct H8TCache
	{
		std::atomic<CudaCustomAllocator*> owner;
		unsigned long long gen;
		unsigned flushSeen;
		uint64_t pressureSeen;
		size_t bytes;
		std::vector<H8TCEntry> v;
		H8TCache() : owner(NULL), gen(0), flushSeen(0), pressureSeen(0), bytes(0) {}
		~H8TCache()
		{
			std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
			CudaCustomAllocator *o = owner.load(std::memory_order_acquire);
			if (o != NULL)
			{
				o->_h8DetachLocked(*this);
				owner.store(NULL, std::memory_order_release);
			}
			else
			{
				v.clear();
				bytes = 0;
			}
		}
	};
	std::vector<H8TCache*> h8RegisteredCaches;

	// Caller holds _h8GlobalRegMutex() and NEITHER growMutex NOR mutex.
	// Holding _h8GlobalRegMutex() prevents concurrent resize()/enableDynamicMode()/dtor from calling _clear()
	// and deleting Alloc* nodes while we record events outside mutex.
	void _h8ReturnEntriesLocked(std::vector<H8TCEntry> &entries, unsigned long long entryGen)
	{
		if (entries.empty())
			return;
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (entryGen != myGen)
		{
			entries.clear();
			return;
		}
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		const std::thread::id selfTid = std::this_thread::get_id();
		if (allocOptEnabled())
		{
			struct PreparedEntry
			{
				Alloc *a;
				cudaStream_t stream;
				cudaEvent_t ev;
				bool recorded;
				bool newlyAcquired;
			};
			std::vector<PreparedEntry> prep;
			prep.reserve(entries.size());
			std::vector<cudaEvent_t> acquiredEvents;
			acquiredEvents.reserve(entries.size());
			try
			{
				// Record all stale/missing events OUTSIDE mutex into local handles; never mutate Alloc* fields unlocked.
				for (size_t i = 0; i < entries.size(); i++)
				{
					Alloc *a = entries[i].a;
					if (a == NULL || a->free) continue;
					PreparedEntry pe;
					pe.a = a;
					pe.stream = entries[i].stream;
					pe.ev = a->readyEvent;
					pe.recorded = false;
					pe.newlyAcquired = false;
					if (pe.ev == 0 || a->h8stale)
					{
						if (pe.ev == 0)
						{
							pe.ev = _acquireEvent();
							pe.newlyAcquired = true;
							acquiredEvents.push_back(pe.ev);
						}
						DEBUG_HANDLE_ERROR(h7s7EventRecord(pe.ev, pe.stream));
						pe.recorded = true;
					}
					prep.push_back(pe);
				}
			}
			catch (...)
			{
				// Release any newly acquired events that were not yet published to Alloc::readyEvent
				_releaseEventBatchOutOfLock(acquiredEvents);
				entries.clear();
				throw;
			}
			std::vector<cudaEvent_t> unusedNewEvents;
			{
				MutexGuard ml(&mutex);
				const bool genMatch = (h8gen.load(std::memory_order_relaxed) == myGen);
				for (size_t i = 0; i < prep.size(); i++)
				{
					Alloc *a = prep[i].a;
					if (!genMatch || a == NULL || a->free)
					{
						if (prep[i].newlyAcquired)
							unusedNewEvents.push_back(prep[i].ev);
						continue;
					}
					if (prep[i].recorded)
					{
						a->readyEvent = prep[i].ev;
						a->h8stale = false;
					}
					a->ownerStream = prep[i].stream;
					a->ownerThread = selfTid;
					a->freeWhenReady = true;
					if (!a->inPendingList && !a->inSweep)
					{
						a->inPendingList = true;
						pendingFrees.push_back(a);
					}
				}
			}
			if (!unusedNewEvents.empty())
				_releaseEventBatchOutOfLock(unusedNewEvents);
		}
		else
		{
			MutexGuard ml(&mutex);
			if (h8gen.load(std::memory_order_relaxed) == myGen)
			{
				for (size_t i = 0; i < entries.size(); i++)
				{
					Alloc *a = entries[i].a;
					if (a == NULL || a->free) continue;
					if (a->readyEvent == 0 || a->h8stale)
					{
						if (a->readyEvent == 0)
							a->readyEvent = _acquireEvent();
						DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, entries[i].stream));
						a->h8stale = false;
					}
					a->ownerStream = entries[i].stream;
					a->ownerThread = selfTid;
					a->freeWhenReady = true;
					if (!a->inPendingList && !a->inSweep)
					{
						a->inPendingList = true;
						pendingFrees.push_back(a);
					}
				}
			}
		}
		entries.clear();
	}

	// Caller holds _h8GlobalRegMutex() and NEITHER growMutex NOR mutex.
	void _h8DetachLocked(H8TCache &tc)
	{
		_h8ReturnEntriesLocked(tc.v, tc.gen);
		tc.bytes = 0;
		for (size_t i = 0; i < h8RegisteredCaches.size(); i++)
		{
			if (h8RegisteredCaches[i] == &tc)
			{
				h8RegisteredCaches[i] = h8RegisteredCaches.back();
				h8RegisteredCaches.pop_back();
				break;
			}
		}
	}

	void _h8BindOwner(H8TCache &tc)
	{
		std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
		CudaCustomAllocator *prev = tc.owner.load(std::memory_order_acquire);
		if (prev != this)
		{
			if (prev != NULL)
			{
				prev->_h8DetachLocked(tc);
				tc.owner.store(NULL, std::memory_order_release);
			}
			else
			{
				// Previous owner was destroyed; discard stale entries safely on owning thread
				tc.v.clear();
				tc.bytes = 0;
			}
			tc.owner.store(this, std::memory_order_release);
			h8RegisteredCaches.push_back(&tc);
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
		}
	}

	static inline unsigned long long _nextH8Gen()
	{
		static std::atomic<unsigned long long> g{1};
		return g.fetch_add(1, std::memory_order_relaxed);
	}

	static inline bool _h8TcEnabled()
	{
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		return false;
#else
		return NEON_ENV_CACHED_FLAG("RELION_H8_TCACHE", true);
#endif
	}

	static inline bool _h8TcEnvExplicit()
	{
		static const bool hasEnv = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MB");
			return (e != nullptr && *e != '\0');
		}();
		return hasEnv;
	}

	static inline size_t _h8TcMaxBytes()
	{
		static const size_t cap = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MB");
			long mb = (e && *e) ? std::atol(e) : 32L;
			if (mb < 0) mb = 0;
			return (size_t)mb << 20;
		}();
		return cap;
	}

	static inline size_t _computeH8TcCap(size_t perRankFree, int shares = 1)
	{
		if (_h8TcEnvExplicit())
			return _h8TcMaxBytes();
		const size_t tier1AvailFloor = (shares > 1) ? ((size_t)3072 << 20) : ((size_t)4096 << 20);
		const size_t tier2AvailFloor = (shares > 1) ? ((size_t)1536 << 20) : ((size_t)2048 << 20);
		if (perRankFree >= tier1AvailFloor)
			return (size_t)32 << 20;
		if (perRankFree >= tier2AvailFloor)
			return (size_t)8 << 20;
		return 0;
	}

	inline size_t _h8TcMaxBlock() const
	{
		static const size_t envCap = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MAXBLOCK_MB");
			long mb = (e && *e) ? std::atol(e) : 4L;
			if (mb < 0) mb = 0;
			return (size_t)mb << 20;
		}();
		const size_t smallCap = (POOL_SMALL_MAX > alignmentSize) ? (POOL_SMALL_MAX - alignmentSize) : alignmentSize;
		return std::min(envCap, smallCap);
	}

	inline size_t _h8ClassSize(size_t requested) const
	{
		size_t s = _alignUp(requested > 0 ? requested : alignmentSize, alignmentSize);
		if (s <= 8192)
			return s;
		int msb = 63 - __builtin_clzll((unsigned long long)s);
		size_t step = (size_t)1 << std::max(0, msb - 2);
		if (step < alignmentSize) step = alignmentSize;
		return _alignUp(s, step);
	}

	static inline bool _sameStream(cudaStream_t a, cudaStream_t b)
	{
		// Avoid ODR/stream aliasing between .cu (0 == cudaStreamPerThread) and .cpp (0 == legacy default stream)
		// by requiring an explicit non-null matching stream handle (cudaStreamPerThread is 0x2 != 0).
		return (a != (cudaStream_t)0 && a == b);
	}

	static inline H8TCache &_h8Mine()
	{
		static thread_local H8TCache tc;
		return tc;
	}

	static inline const void *_h8ThreadToken()
	{
		return (const void *)&_h8Mine();
	}

	// Flush calling thread's cached blocks back to pendingFrees.
	// LOCK CONTRACT: Caller MUST hold NEITHER _h8GlobalRegMutex() NOR growMutex NOR mutex.
	void _h8FlushMine(H8TCache &tc)
	{
		if (tc.owner.load(std::memory_order_acquire) != this)
		{
			_h8BindOwner(tc);
			return;
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
			return;
		}
		if (tc.v.empty())
			return;
		std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
		if (tc.owner.load(std::memory_order_acquire) != this)
		{
			tc.v.clear();
			tc.bytes = 0;
			return;
		}
		_h8ReturnEntriesLocked(tc.v, tc.gen);
		tc.bytes = 0;
		tc.gen = h8gen.load(std::memory_order_acquire);
	}

	inline void _h8CheckFlush(H8TCache &tc)
	{
		if (tc.owner.load(std::memory_order_acquire) != this)
		{
			_h8BindOwner(tc);
			return;
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
			return;
		}
		const unsigned fe = h8flushEpoch.load(std::memory_order_relaxed);
		const uint64_t pe = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
		if (fe != tc.flushSeen || pe != tc.pressureSeen)
		{
			_h8FlushMine(tc);
			tc.flushSeen = fe;
			tc.pressureSeen = pe;
		}
	}

	static inline size_t _alignUp(size_t val, size_t gran)
	{
		if (gran == 0)
			return val;
		return ((val + gran - 1) / gran) * gran;
	}

	// Half-power-of-2 buckets for Pool 3 huge standalone blocks (>= 64 MiB):
	// 64, 96, 128, 192, 256, 384, 512, 768, 1024 MiB, ...
	static inline size_t _roundUpHugeBucket(size_t size)
	{
		if (size <= POOL_MED_MAX)
			return POOL_MED_MAX;
		size_t lo = POOL_MED_MAX;
		while (lo < size && lo <= (SIZE_MAX >> 1))
			lo <<= 1;
		if (lo < size)
			return size;
		// Check midpoint 0.75 * lo (= 1.5 * (lo/2))
		const size_t half = lo >> 1;
		const size_t mid = half + (half >> 1);
		if (size <= mid)
			return mid;
		return lo;
	}

	static inline bool _isPerThreadStream(cudaStream_t s)
	{
		return (s == cudaStreamPerThread);
	}

	static inline bool _sameStreamAndThread(cudaStream_t aStream, std::thread::id aThread,
	                                        cudaStream_t bStream, std::thread::id bThread)
	{
		if (aThread != bThread)
			return false;
		return (aStream != (cudaStream_t)0 && aStream == bStream);
	}

	// Leaf-locked event pool: NEVER holds mutex, hostMutex, or eventPoolMutex during CUDA API calls.
	cudaEvent_t _acquireEvent()
	{
		{
			std::lock_guard<std::mutex> el(eventPoolMutex);
			if (!eventPool.empty())
			{
				cudaEvent_t ev = eventPool.back();
				eventPool.pop_back();
				return ev;
			}
		}
		cudaEvent_t ev = 0;
		DEBUG_HANDLE_ERROR(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
		return ev;
	}

	// Return an event to eventPool outside mutex/hostMutex; destroys overflow outside all locks.
	void _releaseEventOutOfLock(cudaEvent_t ev)
	{
		if (ev == 0)
			return;
		bool pooled = false;
		{
			std::lock_guard<std::mutex> el(eventPoolMutex);
			if (eventPool.size() < MAX_POOLED_EVENTS)
			{
				eventPool.push_back(ev);
				pooled = true;
			}
		}
		if (!pooled)
			DEBUG_HANDLE_ERROR(cudaEventDestroy(ev));
	}

	void _releaseEventBatchOutOfLock(std::vector<cudaEvent_t> &evs)
	{
		if (evs.empty())
			return;
		std::vector<cudaEvent_t> toDestroy;
		{
			std::lock_guard<std::mutex> el(eventPoolMutex);
			for (size_t i = 0; i < evs.size(); i++)
			{
				if (evs[i] == 0) continue;
				if (eventPool.size() < MAX_POOLED_EVENTS)
					eventPool.push_back(evs[i]);
				else
					toDestroy.push_back(evs[i]);
			}
		}
		for (size_t i = 0; i < toDestroy.size(); i++)
			DEBUG_HANDLE_ERROR(cudaEventDestroy(toDestroy[i]));
		evs.clear();
	}

	// Caller holds mutex. Never calls cudaEventDestroy while holding mutex!
	void _releaseEvent(cudaEvent_t ev)
	{
		if (ev == 0)
			return;
		if (syncingWaiters > 0)
		{
			// Do not hand this event back to active recorders while another thread may be in cudaEventSynchronize/Query(ev)
			deferredEvents.push_back(ev);
			return;
		}
		bool pooled = false;
		{
			std::lock_guard<std::mutex> el(eventPoolMutex);
			if (eventPool.size() < MAX_POOLED_EVENTS)
			{
				eventPool.push_back(ev);
				pooled = true;
			}
		}
		if (!pooled)
			deferredEvents.push_back(ev);
	}

	// Caller holds mutex; moves deferred events into `outDestroy` if pool is full so caller destroys outside mutex.
	void _drainDeferredEventsLocked(std::vector<cudaEvent_t> &outDestroy)
	{
		if (deferredEvents.empty())
			return;
		std::lock_guard<std::mutex> el(eventPoolMutex);
		while (!deferredEvents.empty())
		{
			cudaEvent_t ev = deferredEvents.back();
			deferredEvents.pop_back();
			if (ev == 0) continue;
			if (eventPool.size() < MAX_POOLED_EVENTS)
				eventPool.push_back(ev);
			else
				outDestroy.push_back(ev);
		}
	}

	void _drainDeferredEvents()
	{
		std::vector<cudaEvent_t> toDestroy;
		_drainDeferredEventsLocked(toDestroy);
		for (size_t i = 0; i < toDestroy.size(); i++)
			DEBUG_HANDLE_ERROR(cudaEventDestroy(toDestroy[i]));
	}

	// O(1) Alloc node freelist (caller holds mutex)
	Alloc *_acquireAllocNode()
	{
		if (!allocNodePool.empty())
		{
			Alloc *a = allocNodePool.back();
			allocNodePool.pop_back();
			a->resetForReuse();
			return a;
		}
		return new Alloc();
	}

	void _releaseAllocNode(Alloc *a)
	{
		if (a == NULL)
			return;
		if (a->readyEvent != 0)
		{
			_releaseEvent(a->readyEvent);
			a->readyEvent = 0;
		}
		if (allocNodePool.size() < MAX_ALLOC_NODE_POOL)
		{
			a->resetForReuse();
			try
			{
				allocNodePool.push_back(a);
			}
			catch (...)
			{
				delete a;
			}
		}
		else
		{
			delete a;
		}
	}

	// Monotone segregated free-list bucket index in [0, NUM_FREE_BUCKETS-1]
	// Buckets 0..15: exact 256-byte linear classes (256 B .. 4096 B)
	// Buckets 16..47: 2 sub-bins per power of 2 (> 4 KiB .. >= 256 MiB)
	static inline int _freeBucketForSize(size_t sz)
	{
		if (sz <= 4096)
		{
			const size_t b = (sz > 0) ? ((sz - 1) >> 8) : 0;
			return (int)((b < 16) ? b : 15);
		}
		const int msb = 63 - __builtin_clzll((unsigned long long)sz); // >= 12
		const int sub = (int)((sz >> (msb - 1)) & 1ULL);
		int b = 16 + (msb - 12) * 2 + sub;
		if (b >= (int)NUM_FREE_BUCKETS)
			b = (int)NUM_FREE_BUCKETS - 1;
		return b;
	}

	inline void _freeListInsert(Alloc *a)
	{
		if (!cache || a == NULL || !a->free || a->ownerSlab == NULL)
			return;
		const int cls = (int)a->ownerSlab->poolClass;
		const int b = _freeBucketForSize(a->size);
		a->freeBucket = b;
		a->freePrev = NULL;
		Alloc *head = freeLists[cls][b];
		a->freeNext = head;
		if (head != NULL)
			head->freePrev = a;
		freeLists[cls][b] = a;
		freeMask[cls] |= (1ULL << b);
	}

	inline void _freeListRemove(Alloc *a)
	{
		if (a == NULL || a->freeBucket < 0 || a->ownerSlab == NULL)
			return;
		const int cls = (int)a->ownerSlab->poolClass;
		const int b = a->freeBucket;
		if (a->freePrev != NULL)
			a->freePrev->freeNext = a->freeNext;
		else
			freeLists[cls][b] = a->freeNext;
		if (a->freeNext != NULL)
			a->freeNext->freePrev = a->freePrev;
		if (freeLists[cls][b] == NULL)
			freeMask[cls] &= ~(1ULL << b);
		a->freePrev = NULL;
		a->freeNext = NULL;
		a->freeBucket = -1;
	}

	void _removeFromPending(Alloc *a)
	{
		if (!a->inPendingList)
			return;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			if (pendingFrees[i] == a)
			{
				pendingFrees[i] = pendingFrees.back();
				pendingFrees.pop_back();
				break;
			}
		}
		a->inPendingList = false;
	}

	inline PoolClass _poolClassForSize(size_t size) const
	{
		if (!dynamicMode)
			return POOL_STATIC;
		if (size < POOL_SMALL_MAX)
			return POOL_SMALL;
		if (size < POOL_MED_MAX)
			return POOL_MED;
		return POOL_HUGE;
	}

	// O(1) segregated-list best-fit free search within matching pool tier (caller holds mutex)
	Alloc *_findBestFitFree(size_t size)
	{
		const PoolClass targetClass = _poolClassForSize(size);
		const int cls = (int)targetClass;
		const uint64_t maskAll = freeMask[cls];
		if (maskAll == 0ULL)
			return NULL;

		const int b0 = _freeBucketForSize(size);
		const size_t maxReuse = (targetClass == POOL_HUGE)
			? ((size <= SIZE_MAX / 5) ? ((size * 5) / 2) : SIZE_MAX)
			: SIZE_MAX;

		// 1) Check exact bucket b0 first (bounded scan for tight best-fit)
		Alloc *best = NULL;
		size_t bestSize = (size_t)-1;
		if (maskAll & (1ULL << b0))
		{
			int scanned = 0;
			for (Alloc *a = freeLists[cls][b0]; a != NULL; a = a->freeNext)
			{
				if (a->size >= size && a->size <= maxReuse && a->size < bestSize)
				{
					best = a;
					bestSize = a->size;
					if (bestSize == size)
						return best;
				}
				if (++scanned >= 64 && best != NULL)
					return best;
			}
			if (best != NULL)
				return best;
		}

		// 2) Single-instruction bitmask search for smallest non-empty bucket strictly > b0
		if (b0 + 1 < (int)NUM_FREE_BUCKETS)
		{
			uint64_t hiMask = maskAll & (~0ULL << (b0 + 1));
			while (hiMask != 0ULL)
			{
				const int b = __builtin_ctzll(hiMask);
				hiMask &= (hiMask - 1ULL);
				int scanned = 0;
				for (Alloc *a = freeLists[cls][b]; a != NULL; a = a->freeNext)
				{
					if (a->size >= size && a->size <= maxReuse && a->size < bestSize)
					{
						best = a;
						bestSize = a->size;
					}
					if (++scanned >= 16 && best != NULL)
						return best;
				}
				if (best != NULL)
					return best;
				if (targetClass == POOL_HUGE)
				{
					// Buckets are monotone; if minimum block in bucket b already exceeded maxReuse, stop
					Alloc *head = freeLists[cls][b];
					if (head != NULL && head->size > maxReuse)
						break;
				}
			}
		}
		return best;
	}

	// Carve an allocation from a free Alloc node (caller holds mutex)
	Alloc *_carveFromFreeAlloc(Alloc *curAlloc, size_t size)
	{
		Slab *slab = curAlloc->ownerSlab;

		if (curAlloc->size == size || slab->poolClass == POOL_HUGE)
		{
			_freeListRemove(curAlloc);
			slab->lastUsedEpoch = ++allocEpoch;
			curAlloc->free = false;
			curAlloc->h8cls = 0;
			curAlloc->h8tid = NULL;
			curAlloc->h8stale = false;
			slab->activeAllocs++;
			slab->freeBytes -= curAlloc->size;
			return curAlloc;
		}

		// Acquire new node BEFORE removing curAlloc from freeLists so std::bad_alloc leaves freeLists intact
		Alloc *newAlloc = _acquireAllocNode();
		_freeListRemove(curAlloc);
		slab->lastUsedEpoch = ++allocEpoch;

		newAlloc->ownerSlab = slab;
		newAlloc->ptr = curAlloc->ptr;
		newAlloc->size = size;
		newAlloc->free = false;

		curAlloc->ptr = &(curAlloc->ptr[size]);
		curAlloc->size -= size;

		if (curAlloc->prev == NULL)
			slab->first = newAlloc;
		else
			curAlloc->prev->next = newAlloc;
		newAlloc->prev = curAlloc->prev;
		newAlloc->next = curAlloc;
		curAlloc->prev = newAlloc;

		// Re-insert shrunken free remainder into its new segregated bucket
		_freeListInsert(curAlloc);

		slab->activeAllocs++;
		slab->freeBytes -= size;
		return newAlloc;
	}

	// Safe same-stream immediate reuse for single-stream scratch buffers (never splits or exposes remainder)
	Alloc *_tryReuseSameStreamPending(size_t size, cudaStream_t reqStream, std::thread::id reqThread)
	{
		size_t bestIdx = (size_t)-1;
		size_t bestSize = (size_t)-1;
		const size_t maxReuse = (size <= SIZE_MAX / 2) ? (size * 2) : SIZE_MAX;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *a = pendingFrees[i];
			if (!a->free && a->freeWhenReady &&
			    a->size >= size && a->size <= maxReuse &&
			    _sameStreamAndThread(a->ownerStream, a->ownerThread, reqStream, reqThread))
			{
				if (a->size < bestSize)
				{
					bestSize = a->size;
					bestIdx = i;
					if (a->size == size)
						break;
				}
			}
		}
		if (bestIdx == (size_t)-1)
			return NULL;

		Alloc *a = pendingFrees[bestIdx];
		pendingFrees[bestIdx] = pendingFrees.back();
		pendingFrees.pop_back();
		a->inPendingList = false;
		a->freeWhenReady = false;
		a->h8cls = 0;
		a->h8tid = NULL;
		a->h8stale = false;
		if (a->readyEvent != 0)
		{
			_releaseEvent(a->readyEvent);
			a->readyEvent = 0;
		}
		a->free = false;
		if (a->ownerSlab != NULL)
			a->ownerSlab->lastUsedEpoch = ++allocEpoch;
		return a;
	}

	//Free allocs with recorded ready events (caller holds mutex)
	bool _syncReadyEvents()
	{
		bool somethingReady(false);
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *a = pendingFrees[i];
			if (!a->free && a->freeWhenReady && a->readyEvent != 0)
			{
				DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
				somethingReady = true;
			}
		}
		// Fallback check for any stray nodes marked via deprecated Alloc::doFreeWhenReady()
		if (!somethingReady)
		{
			if (cache)
			{
				for (size_t s = 0; s < slabs.size(); s++)
				{
					Alloc *a = slabs[s]->first;
					while (a != NULL)
					{
						if (!a->free && a->freeWhenReady && a->readyEvent != 0)
						{
							DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
							somethingReady = true;
						}
						a = a->next;
					}
				}
			}
			else
			{
				Alloc *a = first;
				while (a != NULL)
				{
					if (!a->free && a->freeWhenReady && a->readyEvent != 0)
					{
						DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
						somethingReady = true;
					}
					a = a->next;
				}
			}
		}
		return somethingReady;
	}

	// O(P) scan of pendingFrees instead of O(N^2) linked-list restart (caller holds mutex)
	bool _freeReadyAllocs()
	{
		bool somethingFreed(false);
		size_t write_idx = 0;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *curr = pendingFrees[i];
			if (curr->free || !curr->freeWhenReady)
			{
				curr->inPendingList = false;
				continue;
			}
			if (curr->readyEvent != 0)
			{
				cudaError_t e = cudaEventQuery(curr->readyEvent);
				if (e == cudaSuccess)
				{
					curr->inPendingList = false;
					_free(curr);
					somethingFreed = true;
				}
				else if (e == cudaErrorNotReady)
				{
					pendingFrees[write_idx++] = curr;
				}
				else
				{
					// Exception-safe compaction before throwing so already-freed entries cannot remain in pendingFrees
					for (size_t rem = i; rem < pendingFrees.size(); rem++)
						pendingFrees[write_idx++] = pendingFrees[rem];
					pendingFrees.resize(write_idx);
					_printState();
					HandleError(e, __FILE__, __LINE__);
				}
			}
			else
			{
				pendingFrees[write_idx++] = curr;
			}
		}
		pendingFrees.resize(write_idx);
		return somethingFreed;
	}

	size_t _getIdleSlabBytes() const
	{
		size_t idle = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (slabs[s]->activeAllocs == 0)
				idle += slabs[s]->totalBytes;
		}
		return idle;
	}

	// Detach completely-free (activeAllocs == 0) slabs into `outSlabs` for cudaFree outside mutex.
	// If `shedAll` is true, detaches all idle slabs; otherwise sheds LRU idle slabs until
	// remaining idle bytes <= targetIdleBytes (and totalSize <= targetTotalBytes when specified).
	// Caller MUST hold both growMutex and mutex.
	void _detachIdleSlabs(std::vector<Slab*> &outSlabs, bool shedAll, size_t targetIdleBytes = 0, size_t targetTotalBytes = SIZE_MAX)
	{
		if (!dynamicMode || slabs.empty())
			return;

		std::vector<size_t> idleIdx;
		size_t curIdle = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (slabs[s]->activeAllocs == 0 && slabs[s]->poolClass != POOL_STATIC)
			{
				idleIdx.push_back(s);
				curIdle += slabs[s]->totalBytes;
			}
		}
		if (idleIdx.empty())
			return;

		if (!shedAll)
		{
			if (curIdle <= targetIdleBytes && totalSize <= targetTotalBytes)
				return;
			std::sort(idleIdx.begin(), idleIdx.end(), [&](size_t a, size_t b) {
				return slabs[a]->lastUsedEpoch < slabs[b]->lastUsedEpoch;
			});
		}

		std::vector<bool> removeMask(slabs.size(), false);
		outSlabs.reserve(outSlabs.size() + idleIdx.size());
		for (size_t k = 0; k < idleIdx.size(); k++)
		{
			if (!shedAll && curIdle <= targetIdleBytes && totalSize <= targetTotalBytes)
				break;
			const size_t idx = idleIdx[k];
			Slab *slab = slabs[idx];
			// Remove all free nodes of this idle slab from segregated free lists BEFORE detaching
			for (Alloc *fa = slab->first; fa != NULL; fa = fa->next)
				_freeListRemove(fa);
			removeMask[idx] = true;
			curIdle -= slab->totalBytes;
			if (totalSize >= slab->totalBytes)
				totalSize -= slab->totalBytes;
			else
				totalSize = 0;
			if (slab->poolClass == POOL_SMALL && smallSlabCount > 0)
				smallSlabCount--;
			else if (slab->poolClass == POOL_MED && medSlabCount > 0)
				medSlabCount--;
			outSlabs.push_back(slab);
		}

		size_t w = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (!removeMask[s])
				slabs[w++] = slabs[s];
		}
		slabs.resize(w);
	}

	// Free detached slabs outside mutex (caller holds growMutex, device guard active).
	static void _destroyDetachedSlabs(std::vector<Slab*> &detached)
	{
		for (size_t s = 0; s < detached.size(); s++)
		{
			Slab *slab = detached[s];
			if (slab == NULL)
				continue;
			if (slab->base != NULL)
			{
				cudaError_t fe = cudaFree(slab->base);
				if (fe != cudaSuccess)
					cudaGetLastError();
				slab->base = NULL;
			}
			Alloc *a = slab->first;
			while (a != NULL)
			{
				Alloc *nL = a->next;
				delete a;
				a = nL;
			}
			slab->first = NULL;
			delete slab;
		}
		detached.clear();
	}

	size_t _getTotalFreeSpace()
	{
		if (cache)
		{
			size_t total = 0;
			for (size_t s = 0; s < slabs.size(); s++)
				total += slabs[s]->freeBytes;
			return total;
		}
		else
		{
			size_t freeMem = 0, totalMem = 0;
			DEBUG_HANDLE_ERROR(cudaMemGetInfo(&freeMem, &totalMem));
			return freeMem;
		}
	}

	size_t _getTotalUsedSpace()
	{
		size_t total = 0;
		if (cache)
		{
			for (size_t s = 0; s < slabs.size(); s++)
			{
				if (slabs[s]->totalBytes >= slabs[s]->freeBytes)
					total += (slabs[s]->totalBytes - slabs[s]->freeBytes);
			}
		}
		else
		{
			Alloc *a = first;
			while (a != NULL)
			{
				if (!a->free)
					total += a->size;
				a = a->next;
			}
		}
		return total;
	}

	size_t _getNumberOfAllocs()
	{
		size_t total = 0;
		if (cache)
		{
			for (size_t s = 0; s < slabs.size(); s++)
				total += slabs[s]->activeAllocs;
		}
		else
		{
			Alloc *a = first;
			while (a != NULL)
			{
				if (!a->free)
					total++;
				a = a->next;
			}
		}
		return total;
	}

	size_t _getLargestContinuousFreeSpace()
	{
		if (cache)
		{
			size_t largest = 0;
			for (size_t s = 0; s < slabs.size(); s++)
			{
				Alloc *a = slabs[s]->first;
				while (a != NULL)
				{
					if (a->free && a->size > largest)
						largest = a->size;
					a = a->next;
				}
			}
			return largest;
		}
		else
			return _getTotalFreeSpace();
	}

	void _printState()
	{
		if (cache)
		{
			size_t grandTotal = 0;
			for (size_t s = 0; s < slabs.size(); s++)
			{
				Slab *slab = slabs[s];
				printf("Slab[%zu cls=%d active=%zu]: ", s, (int)slab->poolClass, slab->activeAllocs);
				size_t stot = 0;
				Alloc *a = slab->first;
				while (a != NULL)
				{
					stot += a->size;
					if (a->free)
						printf("[%luB] ", (unsigned long) a->size);
					else if (a->freeWhenReady)
						printf("<%luB> ", (unsigned long) a->size);
					else
						printf("(%luB) ", (unsigned long) a->size);
					a = a->next;
				}
				printf("= %luB\n", (unsigned long) stot);
				grandTotal += stot;
			}
			printf("Total pool = %luB (slabs=%zu, idle=%luB)\n",
			       (unsigned long)grandTotal, slabs.size(), (unsigned long)_getIdleSlabBytes());
		}
		else
		{
			size_t total = 0;
			Alloc *a = first;
			while (a != NULL)
			{
				total += a->size;
				if (a->free)
					printf("[%luB] ", (unsigned long) a->size);
				else if (a->freeWhenReady)
					printf("<%luB> ", (unsigned long) a->size);
				else
					printf("(%luB) ", (unsigned long) a->size);
				a = a->next;
			}
			printf("= %luB\n", (unsigned long) total);
		}
		fflush(stdout);
	}

	void _free(Alloc* a)
	{
		if (a == NULL || a->free)
			return;

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size_t guardCount = a->guardCount;
		if (guardCount > 0 && a->guardPtr != NULL)
		{
			std::vector<BYTE> guards(guardCount);
			cudaStream_t stream = 0;
			CudaShortcuts::cpyDeviceToHost<BYTE>( a->guardPtr, guards.data(), guardCount, stream);
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
			for (size_t i = 0; i < guardCount; i ++)
				if (guards[i] != GUARD_VALUE)
				{
					fprintf (stderr, "ERROR: CORRUPTED BYTE GUARDS DETECTED\n");

					char ** messages = backtrace_symbols(a->backtrace, a->backtraceSize);

					// skip first stack frame (points here)
					for (size_t bi = 1; bi < a->backtraceSize && messages != NULL; ++bi)
					{
						char *mangled_name = 0, *offset_begin = 0, *offset_end = 0;

						for (char *p = messages[bi]; *p; ++p)
						{
							if (*p == '(')
								mangled_name = p;
							else if (*p == '+')
								offset_begin = p;
							else if (*p == ')')
							{
								offset_end = p;
								break;
							}
						}

						if (mangled_name && offset_begin && offset_end && mangled_name < offset_begin)
						{
							*mangled_name++ = '\0';
							*offset_begin++ = '\0';
							*offset_end++ = '\0';

							int status;
							char * real_name = abi::__cxa_demangle(mangled_name, 0, 0, &status);
							if (status == 0)
							{
								std::cerr << "[bt]: (" << bi << ") " << messages[bi] << " : "
										  << real_name << "+" << offset_begin << offset_end
										  << std::endl;
							}
							else
							{
								std::cerr << "[bt]: (" << bi << ") " << messages[bi] << " : "
										  << mangled_name << "+" << offset_begin << offset_end
										  << std::endl;
							}
						}
						else
						{
							std::cerr << "[bt]: (" << bi << ") " << messages[bi] << std::endl;
						}
					}
					std::cerr << std::endl;

					exit(EXIT_FAILURE);
				}
		}
#endif

		if (a->inPendingList)
			_removeFromPending(a);

		a->free = true;

		// Return event to pool and clear deferred-free state
		if (a->readyEvent != 0)
		{
			_releaseEvent(a->readyEvent);
			a->readyEvent = 0;
		}
		a->freeWhenReady = false;
		a->h8cls = 0;
		a->h8tid = NULL;
		a->h8stale = false;

		if (cache)
		{
			Slab *slab = a->ownerSlab;
			// CRITICAL: update slab accounting BEFORE coalescing mutates a->size
			if (slab != NULL)
			{
				if (slab->activeAllocs > 0)
					slab->activeAllocs--;
				slab->freeBytes += a->size;
				slab->lastUsedEpoch = ++allocEpoch;
			}

			// Previous neighbor is free, concatenate strictly within this slab
			if (a->prev != NULL && a->prev->free)
			{
				Alloc *prevNode = a->prev;
				_freeListRemove(prevNode);
				a->size += prevNode->size;
				a->ptr = prevNode->ptr;

				Alloc *ppL = prevNode->prev;
				if (ppL == NULL)
				{
					if (slab != NULL)
						slab->first = a;
				}
				else
					ppL->next = a;

				_releaseAllocNode(prevNode);
				a->prev = ppL;
			}

			// Next neighbor is free, concatenate strictly within this slab
			if (a->next != NULL && a->next->free)
			{
				Alloc *nextNode = a->next;
				_freeListRemove(nextNode);
				a->size += nextNode->size;

				Alloc *nnL = nextNode->next;
				if (nnL != NULL)
					nnL->prev = a;
				_releaseAllocNode(nextNode);
				a->next = nnL;
			}

			_freeListInsert(a);
		}
		else
		{
			if (a->ptr != NULL)
				DEBUG_HANDLE_ERROR(cudaFree(a->ptr));
			a->ptr = NULL;

			if (a->prev != NULL)
				a->prev->next = a->next;
			else
				first = a->next;

			if (a->next != NULL)
				a->next->prev = a->prev;

			delete a;
		}
	};

	void _setupStatic()
	{
		if (totalSize > 0)
		{
			BYTE *rawPtr = NULL;
			HANDLE_ERROR(cudaMalloc((void**)&rawPtr, totalSize));

			Slab *slab = NULL;
			Alloc *root = NULL;
			try
			{
				slab = new Slab();
				root = new Alloc();
				slabs.reserve(slabs.size() + 1);
			}
			catch (...)
			{
				delete root;
				delete slab;
				cudaFree(rawPtr);
				throw;
			}

			slab->base = rawPtr;
			slab->totalBytes = totalSize;
			slab->poolClass = POOL_STATIC;
			slab->activeAllocs = 0;
			slab->freeBytes = totalSize;
			slab->lastUsedEpoch = ++allocEpoch;

			root->ownerSlab = slab;
			root->ptr = rawPtr;
			root->size = totalSize;
			root->free = true;
			slab->first = root;

			slabs.push_back(slab);
			cache = true;
			dynamicMode.store(false, std::memory_order_release);
			first = NULL;
			_freeListInsert(root);
		}
		else
		{
			cache = false;
			dynamicMode.store(false, std::memory_order_release);
			first = new Alloc();
			first->prev = NULL;
			first->next = NULL;
			first->size = 0;
			first->free = true;
		}
	}

	// Caller holds growMutex and mutex (and ScopedCudaDevice active)
	void _clear()
	{
		pendingFrees.clear();
		for (int c = 0; c < 4; c++)
		{
			freeMask[c] = 0ULL;
			for (size_t b = 0; b < NUM_FREE_BUCKETS; b++)
				freeLists[c][b] = NULL;
		}

		// Free all slabs (MODE_STATIC_SLAB & MODE_DYNAMIC_POOL)
		for (size_t s = 0; s < slabs.size(); s++)
		{
			Slab *slab = slabs[s];
			if (slab == NULL)
				continue;
			if (slab->base != NULL)
			{
				cudaError_t fe = cudaFree(slab->base);
				if (fe != cudaSuccess)
					cudaGetLastError();
				slab->base = NULL;
			}
			Alloc *a = slab->first;
			while (a != NULL)
			{
				Alloc *nL = a->next;
				delete a;
				a = nL;
			}
			slab->first = NULL;
			delete slab;
		}
		slabs.clear();
		smallSlabCount = 0;
		medSlabCount = 0;

		// Free all uncached allocations (MODE_UNCACHED: fix latent multi-node leak)
		Alloc *a = first;
		while (a != NULL)
		{
			Alloc *nL = a->next;
			if (a->ptr != NULL)
			{
				cudaError_t fe = cudaFree(a->ptr);
				if (fe != cudaSuccess)
					cudaGetLastError();
				a->ptr = NULL;
			}
			delete a;
			a = nL;
		}
		first = NULL;
		totalSize = 0;
	}

	// Host pinned pool helpers (caller holds hostMutex)
	static inline size_t _hostBucketIndex(size_t bytes, size_t &bucketBytes)
	{
		size_t b = 0;
		size_t sz = (size_t)1 << HOST_POOL_MIN_SHIFT;
		while (sz < bytes && b + 1 < HOST_POOL_NUM_BUCKETS)
		{
			sz <<= 1;
			b++;
		}
		bucketBytes = sz;
		return b;
	}

	void _reclaimReadyHostAllocs()
	{
		std::vector<cudaEvent_t> released;
		size_t write_idx = 0;
		for (size_t i = 0; i < hostPendingFrees.size(); i++)
		{
			HostPendingFree &hpf = hostPendingFrees[i];
			cudaError_t e = cudaEventQuery(hpf.ev);
			if (e == cudaSuccess)
			{
				released.push_back(hpf.ev);
				hostFreeBuckets[hpf.bucketIdx].push_back(hpf.ptr);
			}
			else if (e == cudaErrorNotReady)
			{
				hostPendingFrees[write_idx++] = hpf;
			}
			else
			{
				// Exception-safe compaction before throwing so already-freed entries cannot be double-freed
				for (size_t rem = i; rem < hostPendingFrees.size(); rem++)
					hostPendingFrees[write_idx++] = hostPendingFrees[rem];
				hostPendingFrees.resize(write_idx);
				_releaseEventBatchOutOfLock(released);
				HandleError(e, __FILE__, __LINE__);
			}
		}
		hostPendingFrees.resize(write_idx);
		_releaseEventBatchOutOfLock(released);
	}

	void _clearHostPool()
	{
		for (size_t i = 0; i < hostPendingFrees.size(); i++)
		{
			if (hostPendingFrees[i].ev != 0)
			{
				cudaEventSynchronize(hostPendingFrees[i].ev);
				cudaEventDestroy(hostPendingFrees[i].ev);
			}
			if (hostPendingFrees[i].ptr != NULL)
				cudaFreeHost(hostPendingFrees[i].ptr);
		}
		hostPendingFrees.clear();
		for (size_t b = 0; b < HOST_POOL_NUM_BUCKETS; b++)
		{
			for (size_t i = 0; i < hostFreeBuckets[b].size(); i++)
				cudaFreeHost(hostFreeBuckets[b][i]);
			hostFreeBuckets[b].clear();
		}
		hostPoolBytes = 0;
	}

public:

	CudaCustomAllocator(size_t size, size_t alignmentSize_, int devId = -1):
		first(NULL),
		totalSize(size),
		alignmentSize(alignmentSize_ > 0 ? alignmentSize_ : 256),
		cache(true),
		dynamicMode(false),
		deviceId(devId),
		softBudgetBytes(0),
		reserveBytes(0),
		hardFloorBytes(DESPERATION_RESERVE),
		deviceShares(1),
		hardReserve(false),
		initFreeBytes(0),
		threadHint(1),
		h8TcEffectiveCap(_h8TcMaxBytes()),
		smallSlabCount(0),
		medSlabCount(0),
		allocEpoch(0),
		localSeenPressureEpoch(0),
		deviceSweepInProgress(false),
		syncingWaiters(0),
		hostSweepInProgress(false),
		hostPoolBytes(0),
		h8Lazy(neon_env::flag("RELION_H8_LAZY", true)),
		h8PollEvery((unsigned)neon_env::intVal("RELION_H8_POLL_EVERY", 16, 1, 1000000, false)),
		h8Calls(0),
		h8gen(_nextH8Gen()),
		h8flushEpoch(0)
	{
		for (int c = 0; c < 4; c++)
		{
			freeMask[c] = 0ULL;
			for (size_t b = 0; b < NUM_FREE_BUCKETS; b++)
				freeLists[c][b] = NULL;
		}
		eventPool.reserve(MAX_POOLED_EVENTS);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		_setupStatic();
	}

	void setDeviceId(int devId)
	{
		MutexGuard gl(&growMutex);
		MutexGuard ml(&mutex);
		deviceId.store(devId, std::memory_order_relaxed);
	}

	inline bool isDynamicMode() const
	{
		return dynamicMode.load(std::memory_order_relaxed);
	}

	inline size_t getInitFreeBytes() const
	{
		return initFreeBytes.load(std::memory_order_relaxed);
	}

	inline int getThreadHint() const
	{
		return threadHint.load(std::memory_order_relaxed);
	}

	inline size_t getReserveBytes() const
	{
		return reserveBytes;
	}

	// 3-tier runtime free-VRAM admission policy (shared-GPU scaled when deviceShares > 1):
	//   Tier 0 (Abundant):       avail >= tier1AvailFloor (4 GiB solo / 3 GiB shared) && freePerThr >= 512 MiB (or non-dynamic/unknown)
	//   Tier 1 (Moderate-tight): tier2AvailFloor <= avail < tier1AvailFloor || 200 MiB <= freePerThr < 512 MiB
	//   Tier 2 (Very tight):     avail < tier2AvailFloor (2 GiB solo / 1.5 GiB shared) || freePerThr < 200 MiB
	inline int getVramAdmissionTier() const
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return 0;
		const size_t avail = initFreeBytes.load(std::memory_order_relaxed);
		if (avail == 0)
			return 0;
		const int shares = std::max(1, deviceShares);
		const size_t perRankReserve = reserveBytes / (size_t)shares;
		const int n_thr = std::max(1, threadHint.load(std::memory_order_relaxed));
		const size_t freePerThr = (avail > perRankReserve) ? ((avail - perRankReserve) / (size_t)n_thr) : 0;
		const size_t tier2AvailFloor = (shares > 1) ? ((size_t)1536 << 20) : ((size_t)2048 << 20);
		const size_t tier1AvailFloor = (shares > 1) ? ((size_t)3072 << 20) : ((size_t)4096 << 20);
		if (avail < tier2AvailFloor || freePerThr < (200ULL << 20))
			return 2;
		if (avail < tier1AvailFloor || freePerThr < (512ULL << 20))
			return 1;
		return 0;
	}

	void refreshFreeMemoryHint()
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) == cudaSuccess)
		{
			size_t curPoolFree = 0;
			int shares = 1;
			{
				MutexGuard ml(&mutex);
				curPoolFree = _getTotalFreeSpace();
				shares = (deviceShares > 0) ? deviceShares : 1;
			}
			const size_t perRankFree = (memFree / (size_t)shares) + curPoolFree;
			initFreeBytes.store(perRankFree, std::memory_order_relaxed);
			const size_t newCap = _computeH8TcCap(perRankFree, shares);
			const size_t oldCap = h8TcEffectiveCap.exchange(newCap, std::memory_order_relaxed);
			if (newCap < oldCap)
			{
				_h8FlushMine(_h8Mine());
				h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
			}
		}
		else
		{
			cudaGetLastError();
		}
	}

	void resize(size_t size)
	{
		_h8FlushMine(_h8Mine());
		std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
		ScopedUnlockableLock gl(&growMutex);
		ScopedUnlockableLock ml(&mutex);
		_waitDeviceSweepDone(ml);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		dynamicMode.store(false, std::memory_order_release);
		h8gen.store(_nextH8Gen(), std::memory_order_release);
		_clear();
		pressureShm.detach();
		initFreeBytes.store(0, std::memory_order_relaxed);
		h8TcEffectiveCap.store(_h8TcMaxBytes(), std::memory_order_relaxed);
		totalSize = size;
		_setupStatic();
	}

#ifndef CUDA_NO_CUSTOM_ALLOCATION
	void enableDynamicMode(int devId, size_t softBudget, size_t reserve, int shares = 1, bool hardRes = false, size_t hardFloor = 0, int nrThreads = 1)
	{
		_h8FlushMine(_h8Mine());
		std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
		ScopedUnlockableLock gl(&growMutex);
		ScopedUnlockableLock ml(&mutex);
		_waitDeviceSweepDone(ml);
		dynamicMode.store(false, std::memory_order_release);
		h8gen.store(_nextH8Gen(), std::memory_order_release);
		deviceId.store(devId, std::memory_order_relaxed);
		ScopedCudaDevice devGuard(devId);
		_clear();
		cache = true;
		softBudgetBytes = softBudget;
		reserveBytes = reserve;
		deviceShares = (shares > 0) ? shares : 1;
		threadHint.store((nrThreads > 0) ? nrThreads : 1, std::memory_order_relaxed);
		hardReserve = hardRes;
		hardFloorBytes = hardRes ? std::max<size_t>(hardFloor, DESPERATION_RESERVE) : DESPERATION_RESERVE;
		smallSlabCount = 0;
		medSlabCount = 0;
		totalSize = 0;
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) == cudaSuccess)
		{
			const size_t perRankFree = memFree / (size_t)deviceShares;
			initFreeBytes.store(perRankFree, std::memory_order_relaxed);
			h8TcEffectiveCap.store(_computeH8TcCap(perRankFree, deviceShares), std::memory_order_relaxed);
		}
		else
		{
			cudaGetLastError();
			initFreeBytes.store(0, std::memory_order_relaxed);
			h8TcEffectiveCap.store(_h8TcMaxBytes(), std::memory_order_relaxed);
		}
		pressureShm.attach(devId);
		localSeenPressureEpoch.store(pressureShm.current(), std::memory_order_relaxed);
		// Publish dynamicMode LAST with release semantics after all state and SHM are initialized
		dynamicMode.store(true, std::memory_order_release);
	}
#endif

	struct ScopedUnlockableLock
	{
		std::unique_lock<std::mutex> lk;
		explicit ScopedUnlockableLock(std::mutex *l, bool deferLock = false)
			: lk(deferLock ? std::unique_lock<std::mutex>(*l, std::defer_lock)
			               : std::unique_lock<std::mutex>(*l))
		{}
		void unlock() { if (lk.owns_lock()) lk.unlock(); }
		void lock() { if (!lk.owns_lock()) lk.lock(); }
	};

	// Caller holds mutex via ml. Waits until any in-flight out-of-lock pendingFrees sweep finishes.
	void _waitDeviceSweepDone(ScopedUnlockableLock &ml)
	{
		while (deviceSweepInProgress)
			sweepCv.wait(ml.lk);
	}

	// Single-sweeper out-of-lock cudaEventQuery over pendingFrees.
	// Snapshots {Alloc*, cudaEvent_t} under mutex so the unlocked loop NEVER dereferences Alloc* and
	// performs ZERO heap allocations; RAII rollback guard guarantees sweep flags/CV never deadlock on throw.
	// Caller holds mutex via ml (and MUST NOT hold growMutex). Returns with ml locked.
	bool _freeReadyAllocsOutOfLock(ScopedUnlockableLock &ml)
	{
		if (deviceSweepInProgress)
		{
			while (deviceSweepInProgress)
				sweepCv.wait(ml.lk);
			return true;
		}
		if (pendingFrees.empty())
			return false;

		struct SweepItem
		{
			Alloc *a;
			cudaEvent_t ev;
		};

		// Pre-allocate before mutating any shared state so std::bad_alloc cannot leave sweep active
		std::vector<SweepItem> items;
		items.reserve(pendingFrees.size());
		std::vector<uint8_t> itemState; // 0 = notReady, 1 = ready, 2 = committed
		itemState.reserve(pendingFrees.size());

		size_t keepIdx = 0;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *curr = pendingFrees[i];
			if (curr == NULL)
				continue;
			if (curr->free || !curr->freeWhenReady)
			{
				curr->inPendingList = false;
				continue;
			}
			if (curr->readyEvent == 0)
			{
				pendingFrees[keepIdx++] = curr;
				continue;
			}
			curr->inSweep = true;
			curr->forceFreeAfterSweep = false;
			SweepItem si;
			si.a = curr;
			si.ev = curr->readyEvent;
			items.push_back(si);
			itemState.push_back(0);
		}
		pendingFrees.resize(keepIdx);

		if (items.empty())
			return false;

		deviceSweepInProgress = true;
		syncingWaiters++;

		struct DeviceSweepRollback
		{
			CudaCustomAllocator *self;
			ScopedUnlockableLock &lk;
			std::vector<SweepItem> &items;
			std::vector<uint8_t> &state;
			bool committed;
			DeviceSweepRollback(CudaCustomAllocator *s, ScopedUnlockableLock &l,
			                    std::vector<SweepItem> &it, std::vector<uint8_t> &st)
				: self(s), lk(l), items(it), state(st), committed(false) {}
			~DeviceSweepRollback()
			{
				if (committed)
					return;
				lk.lock();
				for (size_t i = 0; i < items.size(); i++)
				{
					if (state[i] == 2)
						continue;
					Alloc *curr = items[i].a;
					if (curr == NULL)
						continue;
					curr->inSweep = false;
					if (curr->forceFreeAfterSweep)
					{
						curr->forceFreeAfterSweep = false;
						curr->inPendingList = false;
						try { self->_free(curr); } catch (...) {}
					}
					else if (curr->free || !curr->freeWhenReady)
					{
						curr->inPendingList = false;
					}
					else
					{
						curr->inPendingList = true;
						try { self->pendingFrees.push_back(curr); } catch (...) { curr->inPendingList = false; }
					}
				}
				self->syncingWaiters--;
				self->deviceSweepInProgress = false;
				self->sweepCv.notify_all();
			}
		};

		DeviceSweepRollback rollback(this, ml, items, itemState);
		ml.unlock();

		// Unlocked loop: ONLY queries snapshotted cudaEvent_t handles, zero Alloc* dereferences, zero allocations.
		cudaError_t firstErr = cudaSuccess;
		for (size_t i = 0; i < items.size(); i++)
		{
			cudaError_t e = cudaEventQuery(items[i].ev);
			if (e == cudaSuccess)
			{
				itemState[i] = 1;
			}
			else if (e != cudaErrorNotReady)
			{
				firstErr = e;
				break;
			}
		}

		std::vector<cudaEvent_t> toDestroy;
		ml.lock();
		bool somethingFreed = false;
		for (size_t i = 0; i < items.size(); i++)
		{
			Alloc *curr = items[i].a;
			curr->inSweep = false;
			if (itemState[i] == 1 || curr->forceFreeAfterSweep)
			{
				curr->forceFreeAfterSweep = false;
				curr->inPendingList = false;
				itemState[i] = 2;
				_free(curr);
				somethingFreed = true;
			}
			else if (curr->free || !curr->freeWhenReady)
			{
				curr->inPendingList = false;
				itemState[i] = 2;
			}
			else
			{
				curr->inPendingList = true;
				pendingFrees.push_back(curr);
				itemState[i] = 2;
			}
		}
		syncingWaiters--;
		if (syncingWaiters == 0)
			_drainDeferredEventsLocked(toDestroy);
		deviceSweepInProgress = false;
		rollback.committed = true;
		sweepCv.notify_all();

		if (!toDestroy.empty())
		{
			struct RelockOnExit
			{
				ScopedUnlockableLock &lk;
				explicit RelockOnExit(ScopedUnlockableLock &l) : lk(l) {}
				~RelockOnExit() { lk.lock(); }
			};
			ml.unlock();
			RelockOnExit relock(ml);
			for (size_t i = 0; i < toDestroy.size(); i++)
				DEBUG_HANDLE_ERROR(cudaEventDestroy(toDestroy[i]));
		}
		if (firstErr != cudaSuccess)
		{
			_printState();
			HandleError(firstErr, __FILE__, __LINE__);
		}
		return somethingFreed;
	}

	// Single-sweeper out-of-lock cudaEventQuery over hostPendingFrees.
	// Pre-allocates state before mutating hostPendingFrees, uses RAII rollback guard, and releases events
	// AFTER clearing hostSweepInProgress and notifying hostSweepCv.
	// Caller holds hostMutex via hml. Returns with hml locked.
	void _reclaimReadyHostAllocsOutOfLock(ScopedUnlockableLock &hml)
	{
		if (hostSweepInProgress)
		{
			while (hostSweepInProgress)
				hostSweepCv.wait(hml.lk);
			return;
		}
		if (hostPendingFrees.empty())
			return;

		// Pre-allocate before mutating shared state so std::bad_alloc cannot strand hostSweepInProgress
		std::vector<uint8_t> itemState(hostPendingFrees.size(), 0); // 0 = notReady, 1 = ready, 2 = committed
		std::vector<cudaEvent_t> released;
		released.reserve(hostPendingFrees.size());

		hostSweepInProgress = true;
		std::vector<HostPendingFree> batch;
		batch.swap(hostPendingFrees);

		struct HostSweepRollback
		{
			CudaCustomAllocator *self;
			ScopedUnlockableLock &lk;
			std::vector<HostPendingFree> &batch;
			std::vector<uint8_t> &state;
			bool committed;
			HostSweepRollback(CudaCustomAllocator *s, ScopedUnlockableLock &l,
			                  std::vector<HostPendingFree> &b, std::vector<uint8_t> &st)
				: self(s), lk(l), batch(b), state(st), committed(false) {}
			~HostSweepRollback()
			{
				if (committed)
					return;
				lk.lock();
				for (size_t i = 0; i < batch.size(); i++)
				{
					if (state[i] == 2)
						continue;
					try { self->hostPendingFrees.push_back(batch[i]); } catch (...) {}
				}
				self->hostSweepInProgress = false;
				self->hostSweepCv.notify_all();
			}
		};

		HostSweepRollback rollback(this, hml, batch, itemState);
		hml.unlock();

		// Unlocked loop: zero heap allocations, zero throwing calls
		cudaError_t firstErr = cudaSuccess;
		for (size_t i = 0; i < batch.size(); i++)
		{
			cudaError_t e = cudaEventQuery(batch[i].ev);
			if (e == cudaSuccess)
			{
				itemState[i] = 1;
			}
			else if (e != cudaErrorNotReady)
			{
				firstErr = e;
				break;
			}
		}

		hml.lock();
		for (size_t i = 0; i < batch.size(); i++)
		{
			if (itemState[i] == 1)
			{
				hostFreeBuckets[batch[i].bucketIdx].push_back(batch[i].ptr);
				released.push_back(batch[i].ev);
				itemState[i] = 2;
			}
			else
			{
				hostPendingFrees.push_back(batch[i]);
				itemState[i] = 2;
			}
		}
		hostSweepInProgress = false;
		rollback.committed = true;
		hostSweepCv.notify_all();

		if (!released.empty())
		{
			struct RelockOnExit
			{
				ScopedUnlockableLock &lk;
				explicit RelockOnExit(ScopedUnlockableLock &l) : lk(l) {}
				~RelockOnExit() { lk.lock(); }
			};
			hml.unlock();
			RelockOnExit relock(hml);
			_releaseEventBatchOutOfLock(released);
		}

		if (firstErr != cudaSuccess)
			HandleError(firstErr, __FILE__, __LINE__);
	}

	struct SyncWaiterGuard
	{
		CudaCustomAllocator *self;
		ScopedUnlockableLock &lk;
		bool active;
		SyncWaiterGuard(CudaCustomAllocator *s, ScopedUnlockableLock &l) : self(s), lk(l), active(true)
		{
			self->syncingWaiters++;
		}
		void finish()
		{
			if (!active) return;
			active = false;
			lk.lock();
			self->syncingWaiters--;
			if (self->syncingWaiters == 0)
				self->_drainDeferredEvents();
		}
		~SyncWaiterGuard()
		{
			if (active)
			{
				active = false;
				lk.lock();
				self->syncingWaiters--;
				if (self->syncingWaiters == 0)
					self->_drainDeferredEvents();
			}
		}
	};

	void trimIdleSlabs(uint64_t observedEpoch = 0)
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		_h8FlushMine(_h8Mine());
		h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		std::vector<Slab*> detached;
		ScopedUnlockableLock gl(&growMutex);
		{
			ScopedUnlockableLock ml(&mutex);
			if (!dynamicMode.load(std::memory_order_relaxed))
				return;
			uint64_t latest = pressureShm.current();
			uint64_t nextEpoch = (observedEpoch > latest) ? observedEpoch : latest;
			localSeenPressureEpoch.store(nextEpoch, std::memory_order_relaxed);
			_waitDeviceSweepDone(ml);
			_freeReadyAllocs();
			_detachIdleSlabs(detached, /*shedAll=*/true);
		}
		_destroyDetachedSlabs(detached);
	}

	inline void flushThreadCache()
	{
		_h8FlushMine(_h8Mine());
	}

	size_t getTotalSize()
	{
		MutexGuard ml(&mutex);
		return totalSize;
	}

	// Non-fatal speculative allocation for optional caches (A2 projection matrix / workspace).
	Alloc* tryAlloc(size_t requestedSize, size_t keepFree = 0)
	{
		if (requestedSize == 0 || !cache)
			return NULL;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t curPress = pressureShm.current();
			if (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(curPress);
		}
		size_t size = requestedSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size += alignmentSize * GUARD_SIZE;
#endif
		size = _alignUp(size, alignmentSize);

		ScopedUnlockableLock gl(&growMutex, /*deferLock=*/true);
		ScopedUnlockableLock ml(&mutex);
		_waitDeviceSweepDone(ml);
		_freeReadyAllocs();

		auto _initMemGuard = [&](Alloc *out) -> Alloc*
		{
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
			if (out != NULL && size >= alignmentSize * GUARD_SIZE)
			{
				out->guardPtr = out->ptr + size - alignmentSize * GUARD_SIZE;
				out->guardCount = alignmentSize * GUARD_SIZE;
				CudaShortcuts::memInit<BYTE>(out->guardPtr, GUARD_VALUE, out->guardCount, 0);
				DEBUG_HANDLE_ERROR(cudaStreamSynchronize(0));
			}
#endif
			return out;
		};

		if (!dynamicMode.load(std::memory_order_relaxed))
		{
			if (_getTotalFreeSpace() < size + keepFree)
				return NULL;
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL)
				return NULL;
			return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
		}

		// Bug B fix: carving an already-allocated free block uses 0 bytes of new driver VRAM,
		// but must still respect keepFree/reserveBytes (and whole-slab consumption for POOL_HUGE).
		// Fast-path when pool free space alone covers consumed + minFree, OR on solo-GPU Tier 0
		// when availHint comfortably exceeds totalSize + consumed + minFree + 1 GiB margin;
		// otherwise fall through to growMutex + cudaMemGetInfo() so real driver memFree is checked.
		Alloc *curAlloc = _findBestFitFree(size);
		if (curAlloc != NULL)
		{
			const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : _poolClassForSize(size);
			const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
			const size_t minFree = std::max(keepFree, reserveBytes);
			constexpr size_t kTier0Margin = 1024ULL << 20;
			const size_t freeSpace = _getTotalFreeSpace();
			const bool poolCovers = (freeSpace >= consumed) && ((freeSpace - consumed) >= minFree);
			const size_t availHint = initFreeBytes.load(std::memory_order_relaxed);
			const bool tier0SafeFastPath = (deviceShares <= 1) && (getVramAdmissionTier() == 0) &&
					(availHint > kTier0Margin) &&
					((availHint - kTier0Margin) > totalSize) &&
					((availHint - kTier0Margin - totalSize) > consumed) &&
					((availHint - kTier0Margin - totalSize - consumed) > minFree);
			if (poolCovers || tier0SafeFastPath)
				return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
		}

		ml.unlock();
		gl.lock();
		ml.lock();
		_waitDeviceSweepDone(ml);
		_freeReadyAllocs();
		curAlloc = _findBestFitFree(size);
		const size_t curTotalPool = totalSize;
		const size_t curSmallSlabs = smallSlabCount;
		const size_t curMedSlabs = medSlabCount;
		ml.unlock();

		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess)
		{
			cudaGetLastError();
			return NULL;
		}
		const size_t minFree = std::max(keepFree, reserveBytes);

		if (curAlloc != NULL)
		{
			ml.lock();
			curAlloc = _findBestFitFree(size);
			if (curAlloc != NULL)
			{
				const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : _poolClassForSize(size);
				const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
				if (memFree >= minFree || (memFree + _getTotalFreeSpace() >= consumed + minFree))
					return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
				ml.unlock();
				return NULL;
			}
			ml.unlock();
			// Free block was stolen while mutex was unlocked for cudaMemGetInfo(); fall through to slab growth.
		}

		const PoolClass pcls = _poolClassForSize(size);
		size_t allocBytes = size;
		if (pcls == POOL_SMALL)
		{
			size_t geom = (curSmallSlabs >= 2) ? SMALL_SLAB_MAX : ((curSmallSlabs == 1) ? SMALL_SLAB_INIT * 2 : SMALL_SLAB_INIT);
			allocBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
		}
		else if (pcls == POOL_MED)
		{
			size_t geom = (curMedSlabs >= 1) ? MED_SLAB_MAX : MED_SLAB_INIT;
			allocBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
		}
		else
		{
			size_t bucketed = _roundUpHugeBucket(size);
			allocBytes = (memFree >= minFree && (memFree - minFree) >= bucketed) ? bucketed : _alignUp(size, alignmentSize);
		}
		allocBytes = _alignUp(allocBytes, alignmentSize);

		if (deviceShares > 1 && softBudgetBytes > 0)
		{
			if (curTotalPool + size > softBudgetBytes)
				return NULL;
			const size_t budgetRem = softBudgetBytes - curTotalPool;
			if (allocBytes > budgetRem)
			{
				allocBytes = (pcls == POOL_HUGE)
						? size
						: std::max(size, (budgetRem / alignmentSize) * alignmentSize);
			}
		}

		// Bug A fix: never shed idle slabs unconditionally on speculative tryAlloc().
		// 1) Shrink-before-shed if current driver memFree already covers (size + minFree).
		// 2) Feasibility pre-check: if memFree + idleSlabs < size + minFree, return NULL with 0 cudaFree().
		// 3) Deficit-only LRU shed: detach only enough LRU idle slabs to cover the deficit.
		const size_t availForGrow = (memFree > minFree) ? (memFree - minFree) : 0;
		if (availForGrow < allocBytes)
		{
			if (availForGrow >= size)
			{
				if (pcls == POOL_HUGE)
				{
					allocBytes = size;
				}
				else
				{
					const size_t shrunk = (availForGrow / SLAB_MIN_GRAN) * SLAB_MIN_GRAN;
					size_t clamped = std::max(size, std::min(allocBytes, shrunk));
					if (clamped > availForGrow)
						clamped = std::max(size, (availForGrow / alignmentSize) * alignmentSize);
					allocBytes = clamped;
				}
			}
			else
			{
				std::vector<Slab*> detached;
				ml.lock();
				_waitDeviceSweepDone(ml);
				_freeReadyAllocs();
				curAlloc = _findBestFitFree(size);
				if (curAlloc != NULL)
				{
					const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : pcls;
					const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
					if (memFree >= minFree || (memFree + _getTotalFreeSpace() >= consumed + minFree))
						return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
					ml.unlock();
					return NULL;
				}
				const size_t curIdlePool = _getIdleSlabBytes();
				const size_t deficit = (memFree < minFree)
						? (size + (minFree - memFree))
						: (size - (memFree - minFree));
				if (curIdlePool < deficit)
				{
					ml.unlock();
					return NULL;
				}
				const size_t targetIdle = (curIdlePool > deficit) ? (curIdlePool - deficit) : 0;
				_detachIdleSlabs(detached, /*shedAll=*/false, targetIdle);
				ml.unlock();

				if (!detached.empty())
				{
					_destroyDetachedSlabs(detached);
					if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess)
					{
						cudaGetLastError();
						return NULL;
					}
				}
				const size_t postAvail = (memFree > minFree) ? (memFree - minFree) : 0;
				if (postAvail < size)
					return NULL;
				allocBytes = size;
			}
		}

		BYTE *rawPtr = NULL;
		cudaError_t merr = cudaMalloc((void**)&rawPtr, allocBytes);
		if (merr != cudaSuccess || rawPtr == NULL)
		{
			cudaGetLastError();
			return NULL;
		}
		Slab *slab = NULL;
		Alloc *root = NULL;
		try
		{
			slab = new Slab();
			root = new Alloc();
		}
		catch (...)
		{
			delete root;
			delete slab;
			cudaFree(rawPtr);
			throw;
		}
		slab->poolClass = pcls;
		slab->base = rawPtr;
		slab->totalBytes = allocBytes;
		slab->freeBytes = allocBytes;
		root->ownerSlab = slab;
		root->ptr = rawPtr;
		root->size = allocBytes;
		root->free = true;
		slab->first = root;

		ml.lock();
		slab->lastUsedEpoch = ++allocEpoch;
		try
		{
			slabs.push_back(slab);
		}
		catch (...)
		{
			ml.unlock();
			delete root;
			delete slab;
			cudaFree(rawPtr);
			throw;
		}
		totalSize += allocBytes;
		if (pcls == POOL_SMALL) smallSlabCount++;
		else if (pcls == POOL_MED) medSlabCount++;
		_freeListInsert(root);
		Alloc *out = _initMemGuard(_carveFromFreeAlloc(root, size));
		return out;
	}

	bool canServe(size_t bytes, size_t nAllocs, size_t keepFree = 0)
	{
		size_t need = bytes + nAllocs * alignmentSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		need += nAllocs * alignmentSize * GUARD_SIZE;
#endif
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (!cache)
		{
			size_t memFree = 0, memTotal = 0;
			if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess) { cudaGetLastError(); return false; }
			return memFree >= need + keepFree;
		}
		size_t poolFree = 0, largestFree = 0, curTotalPool = 0;
		bool dyn = false;
		{
			ScopedUnlockableLock ml(&mutex);
			_waitDeviceSweepDone(ml);
			_freeReadyAllocs();
			poolFree = _getTotalFreeSpace();
			largestFree = _getLargestContinuousFreeSpace();
			curTotalPool = totalSize;
			dyn = dynamicMode.load(std::memory_order_relaxed);
		}
		if (!dyn)
			return (poolFree >= need + keepFree) && (largestFree >= need);
		if (poolFree >= need + keepFree && largestFree >= need)
			return true;
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess) { cudaGetLastError(); return false; }
		const size_t minFree = std::max(keepFree, reserveBytes);
		size_t growable = (memFree > minFree) ? (memFree - minFree) : 0;
		if (deviceShares > 1 && softBudgetBytes > 0)
		{
			size_t budgetRem = (softBudgetBytes > curTotalPool) ? (softBudgetBytes - curTotalPool) : 0;
			if (growable > budgetRem) growable = budgetRem;
		}
		return (poolFree + growable) >= need;
	}

	void deferFree(Alloc *a, cudaStream_t stream = cudaStreamPerThread)
	{
		freeWhenReady(a, stream);
	}

	Alloc* allocCached(size_t requestedSize, cudaStream_t reqStream = cudaStreamPerThread)
	{
		if (!cache || !_h8TcEnabled())
			return alloc(requestedSize, reqStream);
		const size_t cap = h8TcEffectiveCap.load(std::memory_order_relaxed);
		if (cap == 0)
		{
			H8TCache &tc = _h8Mine();
			if (!tc.v.empty())
				_h8CheckFlush(tc);
			return alloc(requestedSize, reqStream);
		}
		const size_t maxBlk = _h8TcMaxBlock();
		const size_t cls = _h8ClassSize(requestedSize);
		if (cls == 0 || cls > maxBlk)
			return alloc(requestedSize, reqStream);

		H8TCache &tc = _h8Mine();
		_h8CheckFlush(tc);
		for (size_t i = tc.v.size(); i > 0; i--)
		{
			H8TCEntry &e = tc.v[i - 1];
			if (e.cls == cls && _sameStream(e.stream, reqStream))
			{
				Alloc *a = e.a;
				tc.bytes -= e.cls;
				e = tc.v.back();
				tc.v.pop_back();
				a->h8stale = true;
				return a;
			}
		}
		Alloc *a = alloc(cls, reqStream);
		if (a != NULL)
		{
			a->h8cls = cls;
			a->h8tid = _h8ThreadToken();
			a->h8stale = false;
		}
		return a;
	}

	void deferFreeCached(Alloc *a, cudaStream_t stream = cudaStreamPerThread, bool keepRecorded = false)
	{
		(void)keepRecorded;
		if (a == NULL)
			return;
		if (!cache || !_h8TcEnabled())
		{
			freeWhenReady(a, stream);
			return;
		}
		const size_t maxBytes = h8TcEffectiveCap.load(std::memory_order_relaxed);
		if (maxBytes == 0)
		{
			H8TCache &tc = _h8Mine();
			if (!tc.v.empty())
				_h8CheckFlush(tc);
			freeWhenReady(a, stream);
			return;
		}
		if (a->h8cls == 0 || a->h8tid != _h8ThreadToken())
		{
			freeWhenReady(a, stream);
			return;
		}
		H8TCache &tc = _h8Mine();
		_h8CheckFlush(tc);
		if (allocOptEnabled())
		{
			if (a->h8cls > maxBytes)
			{
				freeWhenReady(a, stream);
				return;
			}
			// Bucketed evicting thread-local cache (prevents small 512 B blocks from starving all other size classes)
			size_t clsCount = 0;
			for (size_t i = 0; i < tc.v.size(); i++)
			{
				if (tc.v[i].cls == a->h8cls)
					clsCount++;
			}
			if (clsCount >= H8_MAX_PER_CLASS)
			{
				freeWhenReady(a, stream);
				return;
			}
			// Evict oldest entries from OTHER size classes if byte budget or total entry cap is exceeded;
			// CRITICAL: evicted victims MUST record on victim.stream, NEVER on caller's stream!
			std::vector<H8TCEntry> evicted;
			while (!tc.v.empty() && (tc.v.size() >= H8_MAX_ENTRIES || tc.bytes + a->h8cls > maxBytes))
			{
				H8TCEntry victim = tc.v.front();
				tc.v.erase(tc.v.begin());
				tc.bytes -= victim.cls;
				evicted.push_back(victim);
			}
			if (tc.v.size() < H8_MAX_ENTRIES && tc.bytes + a->h8cls <= maxBytes)
			{
				H8TCEntry e;
				e.a = a;
				e.stream = stream;
				e.cls = a->h8cls;
				tc.v.push_back(e);
				tc.bytes += e.cls;
				for (size_t i = 0; i < evicted.size(); i++)
					freeWhenReady(evicted[i].a, evicted[i].stream);
				return;
			}
			for (size_t i = 0; i < evicted.size(); i++)
				freeWhenReady(evicted[i].a, evicted[i].stream);
			freeWhenReady(a, stream);
			return;
		}
		if (tc.v.size() < 256 && tc.bytes + a->h8cls <= maxBytes)
		{
			H8TCEntry e;
			e.a = a;
			e.stream = stream;
			e.cls = a->h8cls;
			tc.v.push_back(e);
			tc.bytes += e.cls;
			return;
		}
		freeWhenReady(a, stream);
	}

	// Unified scratch helpers for E1 / CUB / D8 / D10: route through H8TCache when RELION_ALLOC_OPT=1
	inline Alloc* allocScratch(size_t requestedSize, cudaStream_t stream = cudaStreamPerThread)
	{
		if (allocOptEnabled())
			return allocCached(requestedSize, stream);
		return alloc(requestedSize, stream, true);
	}

	inline void freeScratch(Alloc *a, cudaStream_t stream = cudaStreamPerThread, bool streamSynced = false)
	{
		if (a == NULL)
			return;
		if (allocOptEnabled())
		{
			deferFreeCached(a, stream);
			return;
		}
		if (streamSynced)
			free(a);
		else
			freeWhenReady(a, stream);
	}

	// Ultra-low-overhead (~1 ns relaxed atomic load) cross-process pressure poll.
	inline void pollMemoryPressure()
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		uint64_t cur = pressureShm.current();
		if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
			trimIdleSlabs(cur);
	}

	Alloc* alloc(size_t requestedSize, cudaStream_t reqStream = cudaStreamPerThread, bool allowSameStreamReuse = false)
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));

		// Respond to cross-process GPU memory pressure before locking (1 ns fast check)
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t curPress = pressureShm.current();
			if (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(curPress);
		}

		size_t size = requestedSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size += alignmentSize * GUARD_SIZE;
#endif
		if (cache)
		{
			if (size == 0)
				size = alignmentSize;
			size = _alignUp(size, alignmentSize);
		}

		// STRICT RAII LOCK ORDER: gl declared OUTSIDE ml so ~ml() ALWAYS unlocks before ~gl()
		ScopedUnlockableLock gl(&growMutex, /*deferLock=*/true);
		ScopedUnlockableLock ml(&mutex);

		const bool optOn = allocOptEnabled();
		bool polled = false;
		if (!optOn)
		{
			if (!h8Lazy || ((++h8Calls) % h8PollEvery) == 0)
			{
				_freeReadyAllocs();
				polled = true;
			}
		}

#ifdef DUMP_CUSTOM_ALLOCATOR_ACTIVITY
		if (totalSize > 0)
			fprintf(stderr, " %.4f", 100.*(float)size/(float)totalSize);
#endif

		Alloc *newAlloc = NULL;

		if (cache && !dynamicMode.load(std::memory_order_relaxed))
		{
			// ---------------- MODE_STATIC_SLAB ----------------
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL && !polled)
			{
				if (optOn)
					_freeReadyAllocsOutOfLock(ml);
				else
					_freeReadyAllocs();
				polled = true;
				curAlloc = _findBestFitFree(size);
			}

#ifndef CUSTOM_ALLOCATOR_MEMGUARD
			if (curAlloc == NULL && allowSameStreamReuse)
			{
				Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
				if (reused != NULL)
					return reused;
			}
#endif

			if (curAlloc == NULL)
			{
				h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
				ml.unlock();
				_h8FlushMine(_h8Mine());
				ml.lock();
				_waitDeviceSweepDone(ml);
				_freeReadyAllocs();
				curAlloc = _findBestFitFree(size);
			}

			if (curAlloc == NULL)
			{
#ifdef DEBUG_CUDA
				size_t spaceDiff = _getTotalFreeSpace();
#endif
				for (int i = 0; i <= ALLOC_RETRY; i++)
				{
					_waitDeviceSweepDone(ml);
					std::vector<cudaEvent_t> waitEvents;
					waitEvents.reserve(pendingFrees.size());
					for (size_t p = 0; p < pendingFrees.size(); p++)
					{
						Alloc *pa = pendingFrees[p];
						if (!pa->free && pa->freeWhenReady && pa->readyEvent != 0)
							waitEvents.push_back(pa->readyEvent);
					}
					if (!waitEvents.empty())
					{
						{
							SyncWaiterGuard wg(this, ml);
							ml.unlock();
							for (size_t e = 0; e < waitEvents.size(); e++)
								DEBUG_HANDLE_ERROR(cudaEventSynchronize(waitEvents[e]));
							wg.finish();
						}
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
							break;
					}
					else
					{
						ml.unlock();
						usleep(1000);
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
							break;
					}
				}
#ifdef DEBUG_CUDA
				spaceDiff = _getTotalFreeSpace() - spaceDiff;
				printf("DEBUG_INFO: Out of memory handled by waiting for unfinished tasks, which freed %lu B.\n", spaceDiff);
#endif
				if (curAlloc == NULL)
				{
					printf("ERROR: CudaCustomAllocator out of memory\n [requestedSpace:             %lu B]\n [largestContinuousFreeSpace: %lu B]\n [totalFreeSpace:             %lu B]\n",
							(unsigned long) size, (unsigned long) _getLargestContinuousFreeSpace(), (unsigned long) _getTotalFreeSpace());
					_printState();
					fflush(stdout);
					ml.unlock();
					CRITICAL(ERRGPUCAOOM);
				}
			}

			newAlloc = _carveFromFreeAlloc(curAlloc, size);
		}
		else if (cache && dynamicMode.load(std::memory_order_relaxed))
		{
			// ---------------- MODE_DYNAMIC_POOL ----------------
			// 1. Fast path (mutex ONLY, zero CUDA driver calls)
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL && !polled)
			{
				if (optOn)
					_freeReadyAllocsOutOfLock(ml);
				else
					_freeReadyAllocs();
				polled = true;
				curAlloc = _findBestFitFree(size);
			}
			if (curAlloc != NULL)
			{
				newAlloc = _carveFromFreeAlloc(curAlloc, size);
			}
#ifndef CUSTOM_ALLOCATOR_MEMGUARD
			else if (allowSameStreamReuse)
			{
				Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
				if (reused != NULL)
					return reused;
			}
#endif

			// 2. Slow path: grow slab / shed idle slabs under pressure / wait on pendingFrees
			if (newAlloc == NULL)
			{
				const PoolClass pcls = _poolClassForSize(size);
				const int maxRetries = (deviceShares > 1) ? 400 : ALLOC_RETRY;
				const int despAttempt = (deviceShares > 1) ? 20 : 1;
				bool prevMallocFailed = false;

				for (int attempt = 0; attempt <= maxRetries && newAlloc == NULL; attempt++)
				{
					// Acquire locks in strict growMutex -> mutex order; flush calling thread's H8TCache first
					ml.unlock();
					if (attempt == 0)
					{
						_h8FlushMine(_h8Mine());
					}
					gl.lock();
					ml.lock();

					_waitDeviceSweepDone(ml);
					_freeReadyAllocs();
					curAlloc = _findBestFitFree(size);
					if (curAlloc != NULL)
					{
						newAlloc = _carveFromFreeAlloc(curAlloc, size);
						ml.unlock();
						gl.unlock();
						break;
					}
#ifndef CUSTOM_ALLOCATOR_MEMGUARD
					if (allowSameStreamReuse)
					{
						Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
						if (reused != NULL)
						{
							ml.unlock();
							gl.unlock();
							return reused;
						}
					}
#endif

					// Compute desired new slab size for this pool tier
					size_t targetBytes = size;
					if (pcls == POOL_SMALL)
					{
						size_t geom = SMALL_SLAB_INIT;
						if (smallSlabCount >= 2)
							geom = SMALL_SLAB_MAX;
						else if (smallSlabCount == 1)
							geom = SMALL_SLAB_INIT * 2;
						targetBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
					}
					else if (pcls == POOL_MED)
					{
						size_t geom = (medSlabCount >= 1) ? MED_SLAB_MAX : MED_SLAB_INIT;
						targetBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
					}
					else // POOL_HUGE
					{
						targetBytes = _roundUpHugeBucket(size);
					}
					targetBytes = _alignUp(targetBytes, alignmentSize);

					const size_t curTotalPool = totalSize;
					const size_t curIdlePool = _getIdleSlabBytes();
					const uint64_t curPress = pressureShm.current();
					const bool peerPressed = (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed));

					// Query VRAM headroom outside mutex (still holding growMutex)
					ml.unlock();
					size_t memFree = 0, memTotal = 0;
					cudaError_t qerr = cudaMemGetInfo(&memFree, &memTotal);
					if (qerr != cudaSuccess)
					{
						gl.unlock();
						HandleError(qerr, __FILE__, __LINE__);
					}
					size_t headroom = (memFree > reserveBytes) ? (memFree - reserveBytes) : 0;

					// Bug C fix — Shrink before shed:
					// When headroom already satisfies `size` (merely smaller than geometric `targetBytes`),
					// clamp `targetBytes` to fit `headroom` and skip slab shedding & h8flushEpoch++!
					if (!prevMallocFailed && !peerPressed && headroom < targetBytes && headroom >= size)
					{
						if (pcls == POOL_HUGE)
						{
							targetBytes = size;
						}
						else
						{
							const size_t shrunk = (headroom / SLAB_MIN_GRAN) * SLAB_MIN_GRAN;
							size_t clamped = std::max(size, std::min(targetBytes, shrunk));
							if (clamped > headroom)
								clamped = std::max(size, (headroom / alignmentSize) * alignmentSize);
							targetBytes = clamped;
						}
					}

					// Pressure-driven shedding ONLY:
					// - Never trim steady-state idle slabs on a solo GPU while headroom is healthy.
					// - Full shed (`shedAll = true`) strictly for prior cudaMalloc OOM (fragmentation)
					//   or cross-process peer pressure.
					// - Deficit-only LRU shed when headroom < size.
					// - Fair trim on shared GPU exceeding fair soft budget with large idle pool.
					const bool needShedAll = prevMallocFailed || peerPressed;
					const bool needDeficitShed = (!needShedAll && headroom < size);
					const bool needFairTrim = (!needShedAll && !needDeficitShed && deviceShares > 1 &&
					                           softBudgetBytes > 0 && curTotalPool > softBudgetBytes &&
					                           curIdlePool > ((size_t)256 << 20));
					const size_t deficit = needDeficitShed
							? ((memFree < reserveBytes) ? (size + (reserveBytes - memFree)) : (size - (memFree - reserveBytes)))
							: 0;
					if (needShedAll || needDeficitShed || needFairTrim)
					{
						if (needShedAll || (needDeficitShed && curIdlePool < deficit))
							h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
						std::vector<Slab*> detached;
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							if (peerPressed)
							{
								_detachIdleSlabs(detached, /*shedAll=*/true);
								localSeenPressureEpoch.store(curPress, std::memory_order_relaxed);
							}
							ml.unlock();
							if (!detached.empty())
								_destroyDetachedSlabs(detached);
							gl.unlock();
							break;
						}
						if (needShedAll)
						{
							_detachIdleSlabs(detached, /*shedAll=*/true);
						}
						else if (needDeficitShed)
						{
							const size_t liveIdle = _getIdleSlabBytes();
							const size_t targetIdle = (liveIdle > deficit) ? (liveIdle - deficit) : 0;
							_detachIdleSlabs(detached, /*shedAll=*/false, targetIdle);
						}
						else
						{
							_detachIdleSlabs(detached, /*shedAll=*/false, ((size_t)128 << 20), softBudgetBytes);
						}
						if (peerPressed)
							localSeenPressureEpoch.store(curPress, std::memory_order_relaxed);
						ml.unlock();

						if (!detached.empty())
						{
							_destroyDetachedSlabs(detached);
							qerr = cudaMemGetInfo(&memFree, &memTotal);
							if (qerr != cudaSuccess)
							{
								gl.unlock();
								HandleError(qerr, __FILE__, __LINE__);
							}
							headroom = (memFree > reserveBytes) ? (memFree - reserveBytes) : 0;
						}
					}

					// After giving peers/pendingFrees time to release (despAttempt), allow dipping
					// into heuristic thread-pad reserve down to hardFloorBytes (strictly respecting
					// explicit --free_gpu_memory if set, or DESPERATION_RESERVE = 64 MiB otherwise).
					size_t effHeadroom = headroom;
					if (attempt >= despAttempt && memFree > hardFloorBytes)
					{
						const size_t desp = memFree - hardFloorBytes;
						if (desp > effHeadroom)
							effHeadroom = desp;
					}

					// On prior cudaMalloc OOM (fragmentation), shrink immediately to exact aligned `size`.
					size_t allocBytes = prevMallocFailed ? size : targetBytes;
					if (effHeadroom < allocBytes && effHeadroom >= size)
					{
						if (pcls == POOL_HUGE)
							allocBytes = size;
						else
							allocBytes = std::max(size, (effHeadroom / alignmentSize) * alignmentSize);
					}

					if (effHeadroom >= allocBytes)
					{
						BYTE *rawPtr = NULL;
						cudaError_t merr = cudaMalloc((void**)&rawPtr, allocBytes);
						if (merr == cudaSuccess && rawPtr != NULL)
						{
							Slab *slab = NULL;
							Alloc *root = NULL;
							try
							{
								slab = new Slab();
								root = new Alloc();
							}
							catch (...)
							{
								delete root;
								delete slab;
								cudaFree(rawPtr);
								gl.unlock();
								throw;
							}

							slab->base = rawPtr;
							slab->totalBytes = allocBytes;
							slab->poolClass = pcls;
							slab->activeAllocs = 0;
							slab->freeBytes = allocBytes;
							slab->lastUsedEpoch = 0;

							root->ownerSlab = slab;
							root->ptr = rawPtr;
							root->size = allocBytes;
							root->free = true;
							slab->first = root;

							// Insert new slab AND carve caller's Alloc in the SAME mutex critical section (no steal race!)
							ml.lock();
							try
							{
								slabs.push_back(slab);
							}
							catch (...)
							{
								ml.unlock();
								delete root;
								delete slab;
								cudaFree(rawPtr);
								gl.unlock();
								throw;
							}
							totalSize += allocBytes;
							if (pcls == POOL_SMALL)
								smallSlabCount++;
							else if (pcls == POOL_MED)
								medSlabCount++;
							_freeListInsert(root);
							newAlloc = _carveFromFreeAlloc(root, size);
							ml.unlock();
							gl.unlock();
							break;
						}
						else if (merr == cudaErrorMemoryAllocation)
						{
							cudaGetLastError();
							prevMallocFailed = true;
							localSeenPressureEpoch.store(pressureShm.bump(), std::memory_order_relaxed);
						}
						else
						{
							gl.unlock();
							HandleError(merr, __FILE__, __LINE__);
						}
					}
					else
					{
						// Notify peer MPI ranks sharing this GPU to shed idle slabs
						localSeenPressureEpoch.store(pressureShm.bump(), std::memory_order_relaxed);
					}

					// Release growMutex BEFORE sleeping/syncing so sibling threads can proceed and free
					gl.unlock();
					ml.lock();
					_waitDeviceSweepDone(ml);

					std::vector<cudaEvent_t> waitEvents;
					waitEvents.reserve(pendingFrees.size());
					for (size_t p = 0; p < pendingFrees.size(); p++)
					{
						Alloc *pa = pendingFrees[p];
						if (!pa->free && pa->freeWhenReady && pa->readyEvent != 0)
							waitEvents.push_back(pa->readyEvent);
					}
					if (!waitEvents.empty())
					{
						{
							SyncWaiterGuard wg(this, ml);
							ml.unlock();
							for (size_t e = 0; e < waitEvents.size(); e++)
								DEBUG_HANDLE_ERROR(cudaEventSynchronize(waitEvents[e]));
							wg.finish();
						}
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							break;
						}
					}
					else
					{
						ml.unlock();
						if (deviceShares > 1)
						{
							// Adaptive backoff across ~5.5s so sibling MPI ranks finish in-flight work/CPU prep
							const unsigned sleepUs = (attempt < 50) ? 1000u : ((attempt < 150) ? 5000u : 20000u);
							usleep(sleepUs);
						}
						else
						{
							usleep(1000u);
						}
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							break;
						}
					}
				}

				if (newAlloc == NULL)
				{
					size_t memFree = 0, memTotal = 0;
					cudaMemGetInfo(&memFree, &memTotal);
					printf("ERROR: CudaCustomAllocator (dynamic pool) out of memory\n"
					       " [requestedSpace:             %lu B]\n"
					       " [largestContinuousFreeSpace: %lu B]\n"
					       " [totalPoolFreeSpace:         %lu B]\n"
					       " [totalPoolAllocated:         %lu B]\n"
					       " [cudaMemGetInfo free/total:  %lu / %lu B]\n"
					       " [reserveBytes / hardReserve: %lu B / %d]\n",
							(unsigned long) size,
							(unsigned long) _getLargestContinuousFreeSpace(),
							(unsigned long) _getTotalFreeSpace(),
							(unsigned long) totalSize,
							(unsigned long) memFree,
							(unsigned long) memTotal,
							(unsigned long) reserveBytes,
							hardReserve ? 1 : 0);
					_printState();
					fflush(stdout);
					ml.unlock();
					CRITICAL(ERRGPUCAOOM);
				}
			}
		}
		else
		{
			// ---------------- MODE_UNCACHED ----------------
			newAlloc = new Alloc();
			newAlloc->size = size;
			newAlloc->free = false;
			DEBUG_HANDLE_ERROR(cudaMalloc((void**)&(newAlloc->ptr), size));

			newAlloc->next = first;
			if (first != NULL)
				first->prev = newAlloc;
			first = newAlloc;
		}

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		ml.unlock();
		newAlloc->backtraceSize = backtrace(newAlloc->backtrace, 20);
		newAlloc->guardPtr = newAlloc->ptr + requestedSize;
		newAlloc->guardCount = size - requestedSize;
		if (newAlloc->guardCount > 0)
		{
			cudaStream_t stream = 0;
			CudaShortcuts::memInit<BYTE>(newAlloc->guardPtr, GUARD_VALUE, newAlloc->guardCount, stream);
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
		}
#endif

		return newAlloc;
	};

	~CudaCustomAllocator()
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			// Hold _h8GlobalRegMutex() across owner detachment, h8gen bump, and _clear() so no
			// concurrent _h8FlushMine() or ~H8TCache() can dereference Alloc* during teardown.
			std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
			for (size_t i = 0; i < h8RegisteredCaches.size(); i++)
			{
				H8TCache *c = h8RegisteredCaches[i];
				// Signal owning thread via atomic release; never mutate c->v/c->bytes cross-thread
				c->owner.store(NULL, std::memory_order_release);
			}
			h8RegisteredCaches.clear();
			h8gen.store(_nextH8Gen(), std::memory_order_release);
			ScopedUnlockableLock gl(&growMutex);
			ScopedUnlockableLock ml(&mutex);
			_waitDeviceSweepDone(ml);
			dynamicMode.store(false, std::memory_order_release);
			_clear();
			_drainDeferredEvents();
			for (size_t i = 0; i < allocNodePool.size(); i++)
				delete allocNodePool[i];
			allocNodePool.clear();
			pressureShm.detach();
		}
		{
			ScopedUnlockableLock hml(&hostMutex);
			while (hostSweepInProgress)
				hostSweepCv.wait(hml.lk);
			_clearHostPool();
		}
		{
			std::lock_guard<std::mutex> el(eventPoolMutex);
			for (size_t i = 0; i < eventPool.size(); i++)
				cudaEventDestroy(eventPool[i]);
			eventPool.clear();
		}
	}

	//Thread-safe wrapper functions

	void markReadyEvent(Alloc* a, cudaStream_t stream = cudaStreamPerThread)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (allocOptEnabled())
		{
			const std::thread::id selfTid = std::this_thread::get_id();
			cudaEvent_t ev = a->readyEvent;
			bool newlyAcquired = false;
			if (ev == 0)
			{
				ev = _acquireEvent();
				newlyAcquired = true;
			}
			cudaError_t recErr = h7s7EventRecord(ev, stream);
			if (recErr != cudaSuccess)
			{
				if (newlyAcquired)
					_releaseEventOutOfLock(ev);
				HandleError(recErr, __FILE__, __LINE__);
			}
			MutexGuard ml(&mutex);
			a->readyEvent = ev;
			a->h8stale = false;
			a->ownerStream = stream;
			a->ownerThread = selfTid;
			return;
		}
		MutexGuard ml(&mutex);
		if (a->readyEvent == 0)
			a->readyEvent = _acquireEvent();
		DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, stream));
		a->h8stale = false;
		a->ownerStream = stream;
		a->ownerThread = std::this_thread::get_id();
	}

	void freeWhenReady(Alloc* a, cudaStream_t stream = cudaStreamPerThread)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (allocOptEnabled())
		{
			if (a->free)
				return;
			const std::thread::id selfTid = std::this_thread::get_id();
			cudaEvent_t ev = a->readyEvent;
			const bool needRecord = (ev == 0 || a->h8stale);
			bool newlyAcquired = false;
			if (needRecord)
			{
				if (ev == 0)
				{
					ev = _acquireEvent();
					newlyAcquired = true;
				}
				cudaError_t recErr = h7s7EventRecord(ev, stream);
				if (recErr != cudaSuccess)
				{
					if (newlyAcquired)
						_releaseEventOutOfLock(ev);
					HandleError(recErr, __FILE__, __LINE__);
				}
			}
			{
				MutexGuard ml(&mutex);
				if (a->free)
				{
					if (newlyAcquired)
						_releaseEvent(ev);
					return;
				}
				if (needRecord)
				{
					a->readyEvent = ev;
					a->h8stale = false;
					a->ownerStream = stream;
					a->ownerThread = selfTid;
				}
				a->freeWhenReady = true;
				if (!a->inPendingList && !a->inSweep)
				{
					a->inPendingList = true;
					pendingFrees.push_back(a);
				}
			}
		}
		else
		{
			MutexGuard ml(&mutex);
			if (a->free)
				return;
			if (a->readyEvent == 0 || a->h8stale)
			{
				if (a->readyEvent == 0)
					a->readyEvent = _acquireEvent();
				DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, stream));
				a->h8stale = false;
				a->ownerStream = stream;
				a->ownerThread = std::this_thread::get_id();
			}
			a->freeWhenReady = true;
			if (!a->inPendingList && !a->inSweep)
			{
				a->inPendingList = true;
				pendingFrees.push_back(a);
			}
		}
		// Ultra-fast 1-ns cross-process pressure check outside mutex
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t cur = pressureShm.current();
			if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(cur);
		}
	}

	void free(Alloc* a)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		std::vector<cudaEvent_t> toDestroy;
		{
			ScopedUnlockableLock ml(&mutex);
			if (a->inSweep)
			{
				// Sweeper currently owns `a` out-of-lock; request unconditional _free(a) when sweep commits
				// and wait for completion without dereferencing `a` again.
				a->forceFreeAfterSweep = true;
				_waitDeviceSweepDone(ml);
			}
			else
			{
				_free(a);
			}
			if (syncingWaiters == 0 && !deferredEvents.empty())
				_drainDeferredEventsLocked(toDestroy);
		}
		for (size_t i = 0; i < toDestroy.size(); i++)
			DEBUG_HANDLE_ERROR(cudaEventDestroy(toDestroy[i]));
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t cur = pressureShm.current();
			if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(cur);
		}
	}

	// Pooled pinned host allocator (returns NULL if oversized or pool capped -> caller falls back to posix_memalign)
	void* hostAlloc(size_t bytes, bool &isPinned, size_t &allocBytes)
	{
		isPinned = false;
		allocBytes = 0;
		if (bytes == 0 || bytes > HOST_POOL_MAX_BLOCK)
			return NULL;

		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t bucketBytes = 0;
		const size_t b = _hostBucketIndex(bytes, bucketBytes);

		ScopedUnlockableLock hml(&hostMutex);
		if (allocOptEnabled())
		{
			if (!hostFreeBuckets[b].empty())
			{
				void *p = hostFreeBuckets[b].back();
				hostFreeBuckets[b].pop_back();
				isPinned = true;
				allocBytes = bucketBytes;
				return p;
			}
			if (!hostPendingFrees.empty() || hostSweepInProgress)
			{
				_reclaimReadyHostAllocsOutOfLock(hml);
				if (!hostFreeBuckets[b].empty())
				{
					void *p = hostFreeBuckets[b].back();
					hostFreeBuckets[b].pop_back();
					isPinned = true;
					allocBytes = bucketBytes;
					return p;
				}
			}
		}
		else
		{
			_reclaimReadyHostAllocs();
			if (!hostFreeBuckets[b].empty())
			{
				void *p = hostFreeBuckets[b].back();
				hostFreeBuckets[b].pop_back();
				isPinned = true;
				allocBytes = bucketBytes;
				return p;
			}
		}

		if (hostPoolBytes + bucketBytes > HOST_POOL_MAX_TOTAL)
			return NULL;
		// Reserve budget before releasing lock to call cudaHostAlloc
		hostPoolBytes += bucketBytes;
		hml.unlock();

		void *p = NULL;
		cudaError_t err = cudaHostAlloc(&p, bucketBytes, cudaHostAllocDefault);
		if (err != cudaSuccess || p == NULL)
		{
			// Clear sticky error and return budget; caller falls back to posix_memalign
			cudaGetLastError();
			hml.lock();
			hostPoolBytes -= bucketBytes;
			return NULL;
		}

		isPinned = true;
		allocBytes = bucketBytes;
		return p;
	}

	// Deferred host-pinned free: buffer is NEVER recycled until stream event completes (cudaEventQuery == cudaSuccess)
	void hostFreeWhenReady(void *ptr, size_t allocBytes, cudaStream_t stream)
	{
		if (ptr == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t bucketBytes = 0;
		const size_t b = _hostBucketIndex(allocBytes, bucketBytes);

		if (allocOptEnabled())
		{
			cudaEvent_t ev = _acquireEvent();
			DEBUG_HANDLE_ERROR(h7s7EventRecord(ev, stream));
			HostPendingFree hpf;
			hpf.ptr = ptr;
			hpf.bucketIdx = b;
			hpf.ev = ev;
			MutexGuard hml(&hostMutex);
			hostPendingFrees.push_back(hpf);
			return;
		}

		MutexGuard hml(&hostMutex);
		cudaEvent_t ev = _acquireEvent();
		DEBUG_HANDLE_ERROR(h7s7EventRecord(ev, stream));
		HostPendingFree hpf;
		hpf.ptr = ptr;
		hpf.bucketIdx = b;
		hpf.ev = ev;
		hostPendingFrees.push_back(hpf);
	}

	void syncReadyEvents()
	{
		_h8FlushMine(_h8Mine());
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		ScopedUnlockableLock ml(&mutex);
		_waitDeviceSweepDone(ml);
		_syncReadyEvents();
	}

	void freeReadyAllocs()
	{
		_h8FlushMine(_h8Mine());
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		ScopedUnlockableLock ml(&mutex);
		if (allocOptEnabled())
			_freeReadyAllocsOutOfLock(ml);
		else
		{
			_waitDeviceSweepDone(ml);
			_freeReadyAllocs();
		}
	}

	size_t getTotalFreeSpace()
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		MutexGuard ml(&mutex);
		return _getTotalFreeSpace();
	}

	size_t getTotalUsedSpace()
	{
		MutexGuard ml(&mutex);
		return _getTotalUsedSpace();
	}

	size_t getNumberOfAllocs()
	{
		MutexGuard ml(&mutex);
		return _getNumberOfAllocs();
	}

	size_t getLargestContinuousFreeSpace()
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		MutexGuard ml(&mutex);
		return _getLargestContinuousFreeSpace();
	}

	void printState()
	{
		MutexGuard ml(&mutex);
		_printState();
	}
};
//

#endif
