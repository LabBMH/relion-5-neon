// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_CTF_CACHE_JOB_H_
#define ACC_CTF_CACHE_JOB_H_

#include "src/acc/acc_ctf_cache.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <new>

namespace acc_ctf_cache {

// Published before iterate(); read by workers; reset only after they join.
inline Store *&active() { static Store *store = nullptr; return store; }

class Job
{
    const unsigned rank;
    const char *dir = nullptr;
    std::optional<Store> store;

public:
    explicit Job(unsigned rank, bool worker = true) : rank(rank)
    {
        if (!worker) return;
        // Q6: on by default (user decision 2026-11-25); RELION_CTF_CACHE=0 disables it.
        const char *enabled = std::getenv("RELION_CTF_CACHE");
        if (enabled && std::strcmp(enabled, "0") == 0) return;
        // DIAGNOSTICS_DIR: recompute every hit and compare bytes (slow).
        // STATS_DIR: counters only; the cache behaves exactly as in production.
        dir = std::getenv("RELION_CTF_CACHE_DIAGNOSTICS_DIR");
        const bool verify = dir && *dir;
        if (!verify) dir = std::getenv("RELION_CTF_CACHE_STATS_DIR");
        try { store.emplace(verify); }
        catch (const std::bad_alloc &) { return; }
        active() = &*store;
    }
    Job(const Job &) = delete;
    Job &operator=(const Job &) = delete;
    ~Job() { if (store) active() = nullptr; }

    // Controlling thread, after expectation() has joined its workers.
    static void end_expectation() { if (auto *s = active()) s->end_expectation(); }

    void flush() const
    {
        if (!store || !dir || !*dir) return;
        char path[4096];
        const int len = std::snprintf(path, sizeof(path), "%s/cache-rank%u.txt", dir, rank);
        if (len < 0 || size_t(len) >= sizeof(path))
        {
            std::fprintf(stderr, "Q6 CTF cache: output path too long\n");
            return;
        }
        FILE *out = std::fopen(path, "wx");
        if (!out) { std::perror(path); return; }
        auto put = [out](const char *name, uint64_t n) {
            std::fprintf(out, "%s %llu\n", name, static_cast<unsigned long long>(n));
        };
        const auto &s = store->stats();
        const char *const scopes[] = {"eligible", "no_ctf", "volume", "tomo", "multiple_images",
                                      "padded", "premultiplied", "even_zernike", "magnification", "shape"};
        static_assert(sizeof(scopes)/sizeof(*scopes) == size_t(Scope::count), "scope labels");
        put("version", 2);
        put("rank", rank);
        for (size_t i = 0; i < s.calls.size(); ++i) put(scopes[i], s.calls[i]);
        put("payload_bytes", store->payload_bytes());
        put("hits", s.hits);
        put("inserted", s.inserted);
        put("raced", s.raced);
        put("key_cap", s.key_cap);
        put("byte_cap", s.byte_cap);
        put("allocation", s.allocation);
        put("different_size", s.different_size);
        put("compared", s.compared);
        put("mismatches", s.mismatches);
        put("evicted", s.evicted);
        put("evicted_bytes", s.evicted_bytes);
        put("generations", s.generations);
        put("entries", store->size());
        put("max_payload_bytes", max_payload_bytes);
        put("complete", 1);
        const bool ok = !std::ferror(out);
        if (std::fclose(out) != 0 || !ok)
            std::fprintf(stderr, "Q6 CTF cache: write failed: %s\n", path);
        if (s.mismatches)
            std::fprintf(stderr, "Q6 CTF cache: byte mismatch on rank %u; see %s\n", rank, path);
    }
};

} // namespace acc_ctf_cache
#endif
