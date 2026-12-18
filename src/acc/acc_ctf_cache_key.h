// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_CTF_CACHE_KEY_H_
#define ACC_CTF_CACHE_KEY_H_
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace acc_ctf_cache_key {

enum Flag : uint32_t {
    PHASE_FLIPPED = 1u, ONLY_FLIP_PHASES = 2u, INTACT_FIRST_PEAK = 4u,
    DAMPING = 8u, PADDING = 16u, PREMULTIPLIED = 32u, INTACT_AFTER_PEAK = 64u
};
using Key = std::array<uint64_t, 20>;
constexpr size_t max_keys = 1024;
// Per follower. One late ribosome working grid is 47-67 MB; the cap must hold
// at least two grids across a grid change (Q6/I52).
constexpr size_t max_payload_bytes = size_t(512) * 1024 * 1024;
enum class Scope { eligible, no_ctf, volume, tomo, multiple_images, padded, premultiplied, even_zernike, magnification, shape, count };
inline Scope scope(bool ctf, bool volume, bool tomo, bool single, bool padded,
                   bool premultiplied, bool even_zernike, bool magnification, bool shape)
{
    if (!ctf) return Scope::no_ctf;
    if (volume) return Scope::volume;
    if (tomo) return Scope::tomo;
    if (!single) return Scope::multiple_images;
    if (padded) return Scope::padded;
    if (premultiplied) return Scope::premultiplied;
    if (even_zernike) return Scope::even_zernike;
    if (magnification) return Scope::magnification;
    if (!shape) return Scope::shape;
    return Scope::eligible;
}

template<class T> uint64_t value_bits(T v)
{
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "expected RFLOAT");
    // Use a same-width integer before widening, even on big endian hosts.
    if constexpr (sizeof(T) == 4)
    {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }
    else
    {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }
}

} // namespace acc_ctf_cache_key
#endif
