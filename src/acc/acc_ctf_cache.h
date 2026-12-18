// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_CTF_CACHE_H_
#define ACC_CTF_CACHE_H_

#include "src/acc/acc_ctf_cache_key.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>

namespace acc_ctf_cache {

using acc_ctf_cache_key::Key;
using acc_ctf_cache_key::Scope;
using acc_ctf_cache_key::max_keys;
using acc_ctf_cache_key::max_payload_bytes;

struct Stats
{
    std::array<uint64_t, size_t(Scope::count)> calls{};
    uint64_t hits = 0, inserted = 0, raced = 0, key_cap = 0, byte_cap = 0;
    uint64_t allocation = 0, different_size = 0, compared = 0, mismatches = 0;
    uint64_t evicted = 0, evicted_bytes = 0, generations = 0;
};

// Bounded, job-local store of immutable CTF coefficient arrays.
//
// Lifetime: a hit takes a reference under the mutex and copies after unlocking,
// so an entry may be evicted by another worker while it is being read.
// Eviction: when an insertion would exceed the key or byte cap, every entry not
// used in the current generation (expectation) is dropped, oldest first, until
// the new entry fits. Entries used in the current generation are never evicted,
// so a working set larger than the cap falls back (counted), it does not thrash.
class Store
{
    struct Entry
    {
        std::shared_ptr<const unsigned char[]> data;
        size_t bytes;
        uint64_t used;
    };
    const bool verify;
    Stats s;
    std::map<Key, Entry> entries;
    std::mutex mutex;
    size_t payload = 0;
    uint64_t generation = 0;
    uint64_t oldest = 0; // no entry has used < oldest

    // Caller holds the mutex.
    bool make_room(size_t bytes)
    {
        auto full = [&] { return entries.size() >= max_keys || bytes > max_payload_bytes - payload; };
        if (!full()) return true;
        if (bytes > max_payload_bytes) return false;
        // Entries only become stale at end_expectation(), so a failed scan stays
        // failed until then: `oldest` reaching `generation` makes later calls O(1).
        for (; full(); ++oldest)
        {
            if (oldest >= generation) return false;
            for (auto it = entries.begin(); it != entries.end() && full();)
            {
                if (it->second.used != oldest) { ++it; continue; }
                payload -= it->second.bytes;
                ++s.evicted;
                s.evicted_bytes += it->second.bytes;
                it = entries.erase(it);
            }
            if (!full()) break;
        }
        return true;
    }

public:
    explicit Store(bool verify = false) : verify(verify) {}
    // Inspect only after workers have joined.
    size_t payload_bytes() const { return payload; }
    size_t size() const { return entries.size(); }
    const Stats &stats() const { return s; }

    // Controlling thread, between expectations, after workers have joined.
    void end_expectation()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        ++generation;
        s.generations = generation;
    }

    void exclude(Scope scope)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        ++s.calls[size_t(scope)];
    }

    template<class Producer>
    void fill(const Key &key, void *out, size_t bytes, Producer produce)
    {
        std::shared_ptr<const unsigned char[]> hit;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            ++s.calls[size_t(Scope::eligible)];
            const auto it = entries.find(key);
            if (it != entries.end() && it->second.bytes == bytes)
            {
                hit = it->second.data;
                it->second.used = generation;
                if (!verify) ++s.hits;
            }
        }
        if (hit)
        {
            if (verify)
            {
                // Rebuild independently; if there is a mismatch use the fresh bytes.
                produce();
                const bool mismatch = std::memcmp(out, hit.get(), bytes) != 0;
                const std::lock_guard<std::mutex> lock(mutex);
                ++s.hits;
                ++s.compared;
                s.mismatches += mismatch;
            }
            else std::memcpy(out, hit.get(), bytes);
            return;
        }

        // Concurrent misses run independently. First insertion wins, other
        // callers keep fresh bytes. No producer runs under the mutex.
        produce();
        std::shared_ptr<unsigned char[]> copy;
        try
        {
            copy.reset(new unsigned char[bytes]);
            std::memcpy(copy.get(), out, bytes);
        }
        catch (const std::bad_alloc &)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            ++s.allocation;
            return;
        }
        const std::lock_guard<std::mutex> lock(mutex);
        auto it = entries.find(key);
        if (it != entries.end())
        {
            if (it->second.bytes == bytes) ++s.raced;
            else ++s.different_size;
            return;
        }
        if (!make_room(bytes))
        {
            if (entries.size() >= max_keys) ++s.key_cap;
            else ++s.byte_cap;
            return;
        }
        try
        {
            entries.emplace(key, Entry{std::move(copy), bytes, generation});
            payload += bytes;
            ++s.inserted;
        }
        catch (const std::bad_alloc &)
        {
            ++s.allocation;
        }
    }
};

} // namespace acc_ctf_cache
#endif
