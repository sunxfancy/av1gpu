#pragma once
#include "pack.h"

// Shared by the HIP pack kernel and its host consumer. Each segment is
// 256-byte aligned, including the sentinel slots for coeffs and itemCount.
struct GpRecordLayout {
    size_t bt, frame, tx, coeff, pal, map, counts, bytes;

    __host__ __device__ static size_t align(size_t n) {
        return (n + 255) & ~size_t(255);
    }
    __host__ __device__ static GpRecordLayout make(GpPackPrefix t, bool counted) {
        GpRecordLayout l{};
        l.bt = align(size_t(t.blocks) * sizeof(av1g_block));
        l.frame = l.bt + align(size_t(t.blocks) * sizeof(uint32_t));
        l.tx = l.frame + align((size_t(t.blocks) + 1) * sizeof(uint32_t));
        l.coeff = l.tx + align(size_t(t.txbs) * sizeof(av1g_txb));
        l.pal = l.coeff + align((t.coeffs + 1) * sizeof(int16_t));
        l.map = l.pal + align(size_t(t.palettes) * sizeof(av1g_palette));
        l.counts = l.map + align(t.maps);
        l.bytes = l.counts + (counted ? align((size_t(t.blocks) + t.txbs + 1) * sizeof(uint32_t)) : 0);
        return l;
    }
};

// Verify every step of the scan before k_pack. The final prefix then fits
// the host's 64-bit layout arithmetic even for UINT32_MAX superblocks.
__host__ __device__ inline bool gp_valid_pack_step(GpPackPrefix a, GpPackPrefix b, GpSbOut s,
                                                   uint32_t txCap, uint32_t coeffCap, bool palette) {
    return s.nBlocks && s.nBlocks <= GP_MAX_LEAVES && s.nTxb <= txCap && s.nCoeffs <= coeffCap &&
           s.nPal <= (palette ? GP_SB_PAL : 0u) && s.nMap <= (palette ? GP_SB_MAP : 0u) &&
           b.blocks >= a.blocks && b.blocks - a.blocks == s.nBlocks &&
           b.txbs >= a.txbs && b.txbs - a.txbs == s.nTxb &&
           b.palettes >= a.palettes && b.palettes - a.palettes == s.nPal &&
           b.coeffs >= a.coeffs && b.coeffs - a.coeffs == s.nCoeffs &&
           b.maps >= a.maps && b.maps - a.maps == s.nMap;
}

void gp_launch_pack_reserved(const GpBatch &batch, const GpPackOff *offsets, const GpPackPrefix *total,
                             uint8_t *storage, size_t capacity, hipStream_t stream);
