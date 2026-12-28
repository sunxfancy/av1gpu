#include "../../av1core/include/av1g/hip_workspace.h"
#include "../../av1core/include/av1g/hip_check.h"
// GPU entropy coding of DecisionRecords that are already on the GPU (output of k_pack),
// through av1core's device entry point av1g_gpu::run_batch_device (stream-ordered, no allocations or
// syncs inside, byte-identical to the CPU writer).  This file only manages the scratch buffer, the
// symbol-capacity retry and the download of the packed tile payloads.
#include "entropy_dev.h"
#include "hip_lifetime.h"
#include "pinned.h"
#include "av1g/gpu_entropy.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// (the error is also cleared from the thread's last-error state: left there, a failed allocation made the next batch's
// cub size query in this thread fail, so its scratch came out too small: "scratch too small: N < M")
#define ECK(x)                                                                                     \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                      \
        if (e_ != hipSuccess) {                                                                   \
            (void)av1g_hip::last(__FILE__, __LINE__);                                                                    \
            err = std::string("HIP: ") + hipGetErrorString(e_) + " at " #x;                      \
            return -1;                                                                             \
        }                                                                                          \
    } while (0)

std::atomic<uint64_t> gp_trusted_checked{0}, gp_trusted_diffs{0};

// GP_CHECK_TRUSTED: the differences the device found (DevStatus::reserved)
static void note_trusted_check(const av1g_gpu::DevBatch &b, const av1g_gpu::DevStatus &st) {
    if (!b.checkTrusted) return;
    gp_trusted_checked++;
    gp_trusted_diffs += (uint64_t)st.reserved;
    if (st.reserved) fprintf(stderr, "[av1gpu] GP_CHECK_TRUSTED: %d differences between the trusted and the derived records\n", st.reserved);
}

int gp_entropy_dev(const GpDevRecords &R, hipStream_t st, GpEntScratch &scr,
                   std::vector<std::vector<std::vector<uint8_t>>> &tileBytes, double *gpuMs, std::string &err) {
    const uint32_t nF = (uint32_t)R.fp.size();
    std::vector<av1g_gpu::DevFrame> frames(nF);
    for (uint32_t f = 0; f < nF; f++) {
        frames[f].fp = R.fp[f];
        frames[f].blockBase = R.blk0[f];
        frames[f].nBlocks = R.blk0[f + 1] - R.blk0[f];
        frames[f].txbBase = R.txb0[f];
        frames[f].nTxb = R.txb0[f + 1] - R.txb0[f];
        frames[f].coeffBase = R.coef0[f];
        if (R.palettes && f + 1 < R.pal0.size()) {
            frames[f].palBase = R.pal0[f];
            frames[f].nPal = R.pal0[f + 1] - R.pal0[f];
            frames[f].mapBase = R.map0[f];
            frames[f].nMap = R.map0[f + 1] - R.map0[f];
        }
        if (R.ctxLvl)
            for (int p = 0; p < 3; p++) frames[f].ctxOff[p] = R.ctx0[3 * (size_t)f + p];
    }
    av1g_gpu::DevBatch b;
    b.frames = frames.data();
    b.nFrames = nF;
    b.blocks = R.blocks;
    b.blockTxb = R.blockTxbRel;
    b.txb = R.txb;
    b.coeffs = R.coeffs;
    b.palettes = R.palettes;
    b.colorMap = R.colorMap;
    b.symbolCapacity = scr.symbolHint;
    static const bool useTrusted = !getenv("GP_TRUSTED") || atoi(getenv("GP_TRUSTED")) != 0;
    if (R.ctxLvl && useTrusted) {
        b.miSize = R.miSize; b.yMode = R.yMode; b.skip = R.skip; b.txSize = R.txSize;
        b.ctxLvl = R.ctxLvl; b.ctxDc = R.ctxDc;
        b.itemCount = R.itemCount;
        static const bool check = getenv("GP_CHECK_TRUSTED") && atoi(getenv("GP_CHECK_TRUSTED")) != 0;
        b.checkTrusted = check;
    }
    struct TimingEvents {
        hipEvent_t start = nullptr, end = nullptr;
        ~TimingEvents() {
            for (auto event : {end, start}) {
                if (!event) continue;
                const auto rc = AV1G_HIP_CHECK(hipEventDestroy(event));
                if (rc != hipSuccess) fprintf(stderr, "entropy event cleanup: HIP %d\n", (int)rc);
            }
        }
    } timing;
    hipEvent_t created = nullptr;
    ECK(AV1G_HIP_CHECK(hipEventCreate(&created)));
    timing.start = created;
    ECK(AV1G_HIP_CHECK(hipEventCreate(&created)));
    timing.end = created;
    av1g_gpu::DevResult r;
    std::vector<uint8_t> res;
    std::vector<uint64_t> off;
    for (int attempt = 0; attempt < 2; attempt++) {
        const size_t need = av1g_gpu::run_batch_device_scratch_bytes(b);
        if (need > scr.bytes) {
            void *old = scr.p;
            scr.p = nullptr;
            scr.bytes = 0;
            if (old) ECK(AV1G_HIP_CHECK(av1g_hip::retire(old, st)));
            ECK(av1gpu::acquireHip(scr.p, [&](auto p) {
                return AV1G_HIP_CHECK(av1g_hip::allocate(p, need, st));
            }));
            scr.bytes = need;
        }
        ECK(AV1G_HIP_CHECK(hipEventRecord(timing.start, st)));
        if (av1g_gpu::run_batch_device(b, st, scr.p, need, r, err)) return -1;
        ECK(AV1G_HIP_CHECK(hipEventRecord(timing.end, st)));
        // Validate host metadata before sizing or staging either download.
        if (!nF || !r.nTiles || !r.result || !r.bytes ||
            r.resultBytes != sizeof(av1g_gpu::DevStatus) + (uint64_t(r.nTiles) + 1) * sizeof(uint64_t) ||
            r.frameTile0.size() != uint64_t(nF) + 1 || r.frameTile0.front() != 0 ||
            r.frameTile0.back() != r.nTiles || !std::is_sorted(r.frameTile0.begin(), r.frameTile0.end())) {
            err = "invalid entropy result layout";
            return -1;
        }
        res.resize(r.resultBytes);
        {
            GpPinnedStage &PS = gp_pinned();
            if (PS.stage(res.data(), r.result, r.resultBytes, st) || PS.flush(st)) { err = "pinned download failed"; return -1; }
        }
        av1g_gpu::DevStatus status;
        memcpy(&status, res.data(), sizeof status);
        const bool retry = status.error == av1g_gpu::AV1G_GPU_ERR_SYMBOLS && attempt == 0;
        if (status.error && !retry) {
            err = "run_batch_device error " + std::to_string(status.error);
            return -1;
        }
        // k_tilerange derives the count from a uint32 prefix sum. A retry
        // does not produce a usable offset table. Only trust its symbol count.
        if (!status.symbolCapacity || status.symbols > UINT32_MAX ||
            (b.symbolCapacity && status.symbolCapacity != b.symbolCapacity) ||
            status.symbolCapacity / 2 + 256ull * r.nTiles != r.bytesCapacity ||
            retry != (status.symbols > status.symbolCapacity)) {
            err = "invalid entropy symbol counters, status " + std::to_string(status.error);
            return -1;
        }
        if (retry) {
            b.symbolCapacity = status.symbols + status.symbols / 8;   // rerun with the exact need (+12 %)
            scr.symbolHint = std::max(scr.symbolHint, b.symbolCapacity);
            continue;
        }
        if (status.bytes > r.bytesCapacity || status.bytes > std::vector<uint8_t>().max_size()) {
            err = "invalid entropy payload size " + std::to_string(status.bytes);
            return -1;
        }
        off.resize(size_t(r.nTiles) + 1);
        memcpy(off.data(), res.data() + sizeof status, off.size() * sizeof(uint64_t));
        if (off.front() != 0 || off.back() != status.bytes || !std::is_sorted(off.begin(), off.end())) {
            err = "invalid entropy tile offsets";
            return -1;
        }
        note_trusted_check(b, status);
        break;
    }
    float ms = 0;
    ECK(AV1G_HIP_CHECK(hipEventElapsedTime(&ms, timing.start, timing.end)));
    if (gpuMs) *gpuMs = ms;
    std::vector<uint8_t> bytes(off[r.nTiles]);
    {
        GpPinnedStage &PS = gp_pinned();
        if (PS.stage(bytes.data(), r.bytes, bytes.size(), st) || PS.flush(st)) { err = "pinned download failed"; return -1; }
    }
    tileBytes.assign(nF, {});
    for (uint32_t f = 0; f < nF; f++)
        for (uint32_t t = r.frameTile0[f]; t < r.frameTile0[f + 1]; t++)
            tileBytes[f].emplace_back(bytes.begin() + off[t], bytes.begin() + off[t + 1]);
    return 0;
}

// An async error can also report an earlier failure. Never retry a free
// whose submission status is uncertain, even during cancellation.
static void release_entropy_buffer(void *&p, hipStream_t st, const char *name) {
    if (!p) return;
    void *ptr = p;
    p = nullptr;
    const auto rc = AV1G_HIP_CHECK(av1g_hip::retire(ptr, st));
    if (rc != hipSuccess)
        fprintf(stderr, "entropy cleanup %s: retire HIP %d (%s), stream=%p batch=%s\n",
                name, (int)rc, hipGetErrorString(rc), (void *)st, av1g_hip::batch.c_str());
}

void gp_dev_records_free(GpDevRecords &R, hipStream_t st) {
    release_entropy_buffer(R.pool, st, "pool");
    release_entropy_buffer(R.maps, st, "maps");
    R.miSize = R.yMode = R.skip = R.txSize = R.ctxLvl = R.ctxDc = nullptr;
    R.itemCount = nullptr;
}

void gp_ent_scratch_free(GpEntScratch &s, hipStream_t st) {
    release_entropy_buffer(s.p, st, "scratch");
    s.bytes = 0;
}
