#include "../../av1core/include/av1g/hip_workspace.h"
#include "../../av1core/include/av1g/hip_check.h"
#include "hip_ingest_state.h"
// Ingest pipeline: CPU entropy-decode workers -> pinned arena -> batcher (H2D + GPU IDCT/finalize)
// -> consumer (ingest_next_batch / ingest_release_batch).  See ingest_api.h for the contract.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <sys/stat.h>
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime.h>
#ifdef AV1GPU_HAVE_AMF
#include "amf_jpeg.h"
#endif
#include "ingest_api.h"
#include "jpeg_reader.h"
#include "kernels.hiph"

void ingest_fill_meta(const ingest::JpegInfo &in, ingest_image *o);

namespace ingest {

static inline double thread_cpu_ms() {
#ifdef _WIN32
  FILETIME c, e, k, u;  // 100 ns units
  if (!GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) return 0;
  auto ms = [](const FILETIME &t) { return (double)(((unsigned long long)t.dwHighDateTime << 32) | t.dwLowDateTime) / 1e4; };
  return ms(k) + ms(u);
#else
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
#endif
}
static inline size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// ------------------------------------------------------------------ pinned arena (FIFO first-fit)
class Arena {
 public:
  // lazy: only the size now; the memory is pinned by the first alloc (map() under the lock)
  bool init(size_t cap, bool lazy = false, int device = 0) {
    cap_ = align_up(cap, 4096);
    free_[0] = cap_;
    device_ = device;
    return lazy || map();
  }
  bool map() {
#ifndef _WIN32
    // huge pages, faulted in here and then registered: cudaHostAlloc of the 256 MiB arena took 145 ms on an L4 host
    // (g6.4xlarge), all of it with the driver lock held (the encoders' CUDA calls wait); this way the pages are
    // faulted in 18 ms outside the driver and registered in 5 ms
    void *p = mmap(nullptr, cap_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
      madvise(p, cap_, MADV_HUGEPAGE);
      std::memset(p, 0, cap_);
      if (AV1G_HIP_PROBE(hipErrorNotSupported, hipHostRegister(p, cap_, hipHostRegisterPortable)) == hipSuccess) {
        base_ = (uint8_t *)p;
        mapped_ = true;
        return true;
      }
      av1g_hip::last(__FILE__, __LINE__);
      munmap(p, cap_);
    }
#endif
    return AV1G_HIP_CHECK(hipHostMalloc((void **)&base_, cap_, hipHostMallocPortable)) == hipSuccess;
  }
  ~Arena() {
#ifndef _WIN32
    if (mapped_) {
      AV1G_HIP_CHECK(hipHostUnregister(base_));
      munmap(base_, cap_);
      return;
    }
#endif
    if (base_) AV1G_HIP_CHECK(hipHostFree(base_));
  }
  size_t cap() const { return cap_; }
  // Only the dispatcher's separate, eagerly mapped upload arena uses this.
  // Never wait for storage held by a consumer of this dispatcher's work.
  uint8_t *try_alloc(size_t n) {
    std::lock_guard<std::mutex> lk(m_);
    if (closing_ || !base_ || !n || n > cap_ || serving_ != next_ticket_) return nullptr;
    n = align_up(n, 256);
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->second < n) continue;
      const size_t off = it->first, sz = it->second;
      free_.erase(it);
      if (sz > n) free_[off + n] = sz - n;
      used_ += n;
      peak_.record(used_);
      return base_ + off;
    }
    return nullptr;
  }
  // Blocks until it fits (FIFO among waiters). Returns nullptr if closing or n > cap.
  uint8_t *alloc(size_t n) {
    n = align_up(std::max<size_t>(n, 1), 256);
    if (n > cap_) return nullptr;
    std::unique_lock<std::mutex> lk(m_);
    if (!base_) {   // lazy arena: its first use (a worker thread)
      if (map_failed_) return nullptr;
      AV1G_HIP_CHECK(hipSetDevice(device_));
      if (!map()) { map_failed_ = true; return nullptr; }
    }
    uint64_t ticket = next_ticket_++;
    for (;;) {
      if (closing_) return nullptr;
      if (ticket == serving_) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
          if (it->second >= n) {
            size_t off = it->first, sz = it->second;
            free_.erase(it);
            if (sz > n) free_[off + n] = sz - n;
            used_ += n;
            peak_.record(used_);
            ++serving_;
            cv_.notify_all();
            return base_ + off;
          }
        }
      }
      cv_.wait(lk);
    }
  }
  void release(uint8_t *p, size_t n) {
    n = align_up(std::max<size_t>(n, 1), 256);
    std::lock_guard<std::mutex> lk(m_);
    size_t off = (size_t)(p - base_);
    auto it = free_.emplace(off, n).first;
    auto nx = std::next(it);
    if (nx != free_.end() && it->first + it->second == nx->first) {
      it->second += nx->second;
      free_.erase(nx);
    }
    if (it != free_.begin()) {
      auto pv = std::prev(it);
      if (pv->first + pv->second == it->first) {
        pv->second += it->second;
        free_.erase(it);
      }
    }
    used_ -= n;
    cv_.notify_all();
  }
  void close() {
    std::lock_guard<std::mutex> lk(m_);
    closing_ = true;
    cv_.notify_all();
  }
  size_t peak() const { return peak_.get(); }

 private:
  uint8_t *base_ = nullptr;
  bool mapped_ = false;   // mmap + cudaHostRegister (else cudaHostAlloc)
  bool map_failed_ = false;
  int device_ = 0;
  size_t cap_ = 0, used_ = 0;
  ArenaPeak peak_;
  std::map<size_t, size_t> free_;
  std::mutex m_;
  std::condition_variable cv_;
  uint64_t next_ticket_ = 0, serving_ = 0;
  bool closing_ = false;
};

struct Item {
  int index = 0;
  JpegInfo info;
  ingest_image meta;
  uint8_t *chunk = nullptr;
  size_t chunk_bytes = 0;
  int cls = 0;
  long long pixels = 0;
  bool hw = false;
  std::vector<uint8_t> bits;    // the JPEG file (hardware route only)
};

struct Batch {
  int64_t id = 0;
  int cls = 0;
  std::vector<std::unique_ptr<Item>> items;
  std::vector<ingest_image> metas;
  long long pixels = 0;
  std::chrono::steady_clock::time_point t_first;
  hipStream_t stream = nullptr;
  hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, evh0 = nullptr, evh1 = nullptr;
  int n_hw = 0;
  uint8_t *d_pool = nullptr, *d_scratch = nullptr, *d_native = nullptr;
  size_t pool_bytes = 0, scratch_bytes = 0, native_bytes = 0, coef_bytes = 0;
  bool scratch_freed = false;
  std::vector<uint8_t> hdesc;
  // Sole owner until ev2 succeeds or the device drains during teardown.
  uint8_t *upload = nullptr;
  size_t upload_bytes = 0, upload_offset = 0;
  std::vector<uint8_t> decoded[3];
  void finish_upload(Arena &arena) {
    if (upload) arena.release(upload, upload_bytes);
    upload = nullptr;
    for (auto &p : decoded) std::vector<uint8_t>().swap(p);
  }
};

struct HostFree {
  Arena *arena;
  std::vector<std::pair<uint8_t *, size_t>> chunks;
};
static void host_free_cb(void *p) {
  auto *h = static_cast<HostFree *>(p);
  for (auto &c : h->chunks) h->arena->release(c.first, c.second);
  delete h;
}

}  // namespace ingest

using namespace ingest;

struct ingest_ctx {
  ingest_config cfg;
  Arena arena;
  Arena uploads;
  std::vector<std::thread> workers;
  std::thread batcher;
  std::vector<hipStream_t> streams;
  int stream_prio = 0;

  std::mutex m;
  std::condition_variable cv_jobs, cv_ready, cv_done, cv_inflight;
  std::vector<std::string> paths;
  size_t next_job = 0;
  bool submit_finished = false;
  bool stopping = false;
  int active_workers = 0;
  std::deque<std::unique_ptr<Item>> ready;
  std::deque<std::unique_ptr<Batch>> done;
  std::unordered_map<int64_t, std::unique_ptr<Batch>> held;
  // A failed submission may still reference hdesc or coefficient chunks.
  // Keep ownership until ingest_destroy drains the device.
  std::vector<std::unique_ptr<Batch>> failed;
  bool batcher_finished = false;
  int inflight = 0;
  int64_t next_batch_id = 0;
  std::vector<ingest_fallback> fallbacks;
  std::string error;

  // Hardware JPEG decoder (AMD AMF backend; used by the batcher thread only)
  bool hw = false;
#ifdef AV1GPU_HAVE_AMF
  std::unique_ptr<AmfJpeg> amf;
#endif
  // stats
  int64_t n_hw = 0, n_hw_failed = 0;
  double hw_ms = 0, batcher_cpu = 0;
  int64_t n_decoded = 0, n_batches = 0, n_released = 0, pixels = 0, coef_bytes = 0;
  double cpu_read = 0, cpu_decode = 0, cpu_copy = 0, gpu_ms = 0, h2d_ms = 0;
  size_t device_bytes = 0, device_peak = 0;
};

static void set_error(ingest_ctx *c, const std::string &e) {
  std::lock_guard<std::mutex> lk(c->m);
  if (c->error.empty()) c->error = e;
  c->cv_done.notify_all();
}

#define CK(call)                                                                              \
  do {                                                                                        \
    hipError_t _e = (call);                                                                  \
    if (_e != hipSuccess) {                                                                  \
      set_error(c, std::string(#call) + ": " + hipGetErrorString(_e));                       \
      return false;                                                                           \
    }                                                                                         \
  } while (0)

static bool read_file(const std::string &p, std::vector<uint8_t> &buf) {
  FILE *f = fopen(p.c_str(), "rb");
  if (!f) return false;
  // regular files only: fopen also opens a directory, whose end offset (LONG_MAX on ext4) made the resize throw
  struct stat st;
  if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode)) { fclose(f); return false; }
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
  long n = ftell(f);
  if (n <= 0) { fclose(f); return false; }
  fseek(f, 0, SEEK_SET);
  buf.resize((size_t)n);
  size_t got = fread(buf.data(), 1, (size_t)n, f);
  fclose(f);
  return got == (size_t)n;
}

// Structural check for the hardware route: exactly one scan whose entropy-coded data contains
// only stuffed bytes (FF00), fill bytes and RSTn, terminated by EOI at the end of the file (a short
// 00/FF/whitespace tail is allowed).  Anything else -- truncation (no EOI), a stray marker from
// corruption, a second scan -- goes to the CPU route, where libjpeg-turbo's recovery behaviour
// (e.g. mid-gray fill of a truncated tail) is reproduced exactly; NVJPG would leave such regions
// unwritten / decode them differently.  Cost: one memchr pass over the file (~0.1 ms/MB).
static bool hw_stream_clean(const std::vector<uint8_t> &b) {
  const uint8_t *p = b.data(), *end = p + b.size();
  // trim padding tail
  size_t k = 0;
  while (end - p > 2 && k < 4096 &&
         (end[-1] == 0x00 || end[-1] == 0xFF || end[-1] == 0x0A || end[-1] == 0x0D || end[-1] == 0x20)) {
    --end;
    ++k;
  }
  if (end - p < 4 || p[0] != 0xFF || p[1] != 0xD8) return false;
  const uint8_t *q = p + 2;
  // marker segments up to SOS
  for (;;) {
    while (q < end && *q == 0xFF && q + 1 < end && q[1] == 0xFF) ++q;  // fill bytes
    if (end - q < 4 || q[0] != 0xFF) return false;
    const uint8_t m = q[1];
    const size_t len = ((size_t)q[2] << 8) | q[3];
    if (len < 2 || q + 2 + len > end) return false;
    q += 2 + len;
    if (m == 0xDA) break;
  }
  // entropy-coded data
  while (q < end) {
    const uint8_t *f = static_cast<const uint8_t *>(memchr(q, 0xFF, (size_t)(end - q)));
    if (!f || f + 1 >= end) return false;  // no EOI
    uint8_t m = f[1];
    while (m == 0xFF && f + 2 < end) {
      ++f;
      m = f[1];
    }
    if (m == 0x00 || (m >= 0xD0 && m <= 0xD7)) {
      q = f + 2;
      continue;
    }
    return m == 0xD9 && f + 2 == end;  // EOI must end the (trimmed) file
  }
  return false;
}

static void add_fallback(ingest_ctx *c, int index, int reason, int w, int h) {
  std::lock_guard<std::mutex> lk(c->m);
  c->fallbacks.push_back({index, reason, w, h});
}

// ------------------------------------------------------------------ worker
static void worker_main(ingest_ctx *c) {
#ifdef _WIN32
  // nice 1..9 -> below normal, 10..19 -> lowest (negative values would need privileges on Linux too: ignored)
  if (c->cfg.nice_workers > 0)
    SetThreadPriority(GetCurrentThread(), c->cfg.nice_workers >= 10 ? THREAD_PRIORITY_LOWEST : THREAD_PRIORITY_BELOW_NORMAL);
#else
  if (c->cfg.nice_workers) setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), c->cfg.nice_workers);
#endif
  CoefReader reader;
  std::vector<uint8_t> buf;
  for (;;) {
    int index;
    std::string path;
    {
      std::unique_lock<std::mutex> lk(c->m);
      c->cv_jobs.wait(lk, [&] { return c->stopping || c->next_job < c->paths.size() || c->submit_finished; });
      if (c->stopping || c->next_job >= c->paths.size()) {
        if (c->stopping || c->submit_finished) break;
        continue;
      }
      index = (int)c->next_job++;
      path = c->paths[index];
      av1g_hip::batch = path;
      ++c->active_workers;
    }
    double t0 = thread_cpu_ms();
    bool ok = read_file(path, buf);
    double t1 = thread_cpu_ms();
    auto item = std::make_unique<Item>();
    item->index = index;
    int fb = ok ? INGEST_FB_NONE : INGEST_FB_READ_ERROR;
    double t2 = t1, t2b = t1, t3 = t1;
    bool routed = false;
    if (ok && c->hw) {
      // header only; baseline Huffman files supported by the AMF MJPEG decoder go to the hardware route
      fb = reader.read(buf.data(), buf.size(), c->cfg.max_mp, false, true, item->info);
      reader.reset();
      const JpegInfo &in = item->info;
      const bool sub_ok = in.sub == INGEST_SUB_420 && in.ncomp == 3;
      if (!fb && sub_ok && !in.progressive && !in.arithmetic && hw_stream_clean(buf)) {
        item->hw = true;
        item->bits.swap(buf);
        routed = true;
      }
      if (fb) routed = true;  // fallback decided from the header
      t2 = t2b = t3 = thread_cpu_ms();
    }
    if (routed) {
    } else if (ok && !c->cfg.legacy_coef) {
      // entropy decode straight into the pinned arena (IDCT hook); alloc may block, which is
      // not CPU time, so the measured CPU time stays clean
      fb = reader.read_fast(buf.data(), buf.size(), c->cfg.max_mp, item->info, [&](size_t bytes) -> int16_t * {
        if (bytes > c->arena.cap()) return nullptr;
        item->chunk = c->arena.alloc(bytes);
        item->chunk_bytes = bytes;
        return reinterpret_cast<int16_t *>(item->chunk);
      });
      t2 = t2b = t3 = thread_cpu_ms();
      if (fb && item->chunk) {
        c->arena.release(item->chunk, item->chunk_bytes);
        item->chunk = nullptr;
      }
    } else if (ok) {
      fb = reader.read(buf.data(), buf.size(), c->cfg.max_mp, true, true, item->info);
      t2 = thread_cpu_ms();
      if (!fb) {
        item->chunk_bytes = item->info.total_blocks() * 128;
        if (item->chunk_bytes > c->arena.cap()) fb = INGEST_FB_TOO_BIG;
      }
      if (!fb) {
        item->chunk = c->arena.alloc(item->chunk_bytes);  // may block (not CPU time)
        if (!item->chunk) fb = INGEST_FB_TOO_BIG;          // arena closing
      }
      t2b = thread_cpu_ms();
      if (!fb) reader.copy_coefs(reinterpret_cast<int16_t *>(item->chunk));
      reader.reset();
      t3 = thread_cpu_ms();
    }
    if (fb) {
      reader.reset();
      add_fallback(c, index, fb, item->info.width, item->info.height);
    } else {
      ingest_fill_meta(item->info, &item->meta);
      item->meta.index = index;
      item->meta.cpu_ms_read = (float)(t1 - t0);
      item->meta.cpu_ms_decode = (float)(t2 - t1);
      item->meta.cpu_ms_copy = (float)(t3 - t2b);
      item->pixels = (long long)item->info.width * item->info.height;
      item->cls = item->meta.tiled ? INGEST_CLASS_TILED
                  : (double)item->pixels < c->cfg.small_mp * 1e6 ? INGEST_CLASS_SMALL
                                                                 : INGEST_CLASS_REGULAR;
    }
    {
      std::lock_guard<std::mutex> lk(c->m);
      c->cpu_read += t1 - t0;
      if (!fb) {
        c->cpu_decode += item->meta.cpu_ms_decode;
        c->cpu_copy += item->meta.cpu_ms_copy;
        ++c->n_decoded;
        c->ready.push_back(std::move(item));
      } else {
        c->cpu_decode += t2 - t1;
      }
      --c->active_workers;
      c->cv_ready.notify_all();
    }
  }
  std::lock_guard<std::mutex> lk(c->m);
  c->cv_ready.notify_all();
}

// ------------------------------------------------------------------ batch dispatch (batcher thread)
static bool hw_decode(ingest_ctx *c, Batch *b, const std::vector<int> &hw_items, const std::vector<int> &first_plane,
                      const std::vector<PlaneDesc> &planes, const std::vector<uint8_t *> &dst, hipStream_t hs);

static void retain_failed_batch(ingest_ctx *c, std::unique_ptr<Batch> b) {
  std::lock_guard<std::mutex> lk(c->m);
  c->failed.push_back(std::move(b));
  --c->inflight;
  c->cv_inflight.notify_all();
}

static bool dispatch(ingest_ctx *c, std::unique_ptr<Batch> b) {
  {
    std::unique_lock<std::mutex> lk(c->m);
    c->cv_inflight.wait(lk, [&] { return c->stopping || !c->error.empty() || c->inflight < c->cfg.max_inflight; });
    if (c->stopping || !c->error.empty()) {
      for (auto &it : b->items)
        if (it->chunk) c->arena.release(it->chunk, it->chunk_bytes);
      return false;
    }
    ++c->inflight;
    b->id = c->next_batch_id++;
    av1g_hip::batch = "ingest " + std::to_string(b->id);
  }
  struct SubmissionGuard {
    ingest_ctx *ctx;
    std::unique_ptr<Batch> &batch;
    ~SubmissionGuard() { if (batch) retain_failed_batch(ctx, std::move(batch)); }
  } guard{c, b};
  const bool rotate = c->cfg.apply_orientation != 0;
  const bool act = c->cfg.activity != 0;
  const size_t A = (size_t)c->cfg.align;
  const size_t n = b->items.size();

  std::vector<PlaneDesc> planes;
  std::vector<OutDesc> outs;
  std::vector<ActDesc> acts;
  std::vector<ActPixDesc> apix;
  std::vector<uint16_t> qts;
  std::vector<int> first_plane(n, -1), hw_items;
  long long blk = 0, tiles = 0, act_elems = 0, apix_blocks = 0;
  size_t nat = 0, pool = 0;

  // native planes: CPU-path (coefficient) images first so the IDCT kernel sees a contiguous,
  // blk0-sorted prefix of `planes`; hardware-decoded images after them (no coefficients).
  int n_coef_planes = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (size_t i = 0; i < n; ++i) {
      Item &it = *b->items[i];
      if ((pass == 0) == it.hw) continue;
      if (it.hw) hw_items.push_back((int)i);
      const JpegInfo &in = it.info;
      first_plane[i] = (int)planes.size();
      for (int k = 0; k < in.ncomp; ++k) {
        PlaneDesc p{};
        p.blk0 = blk;
        p.wb = in.wb[k];
        p.hb = in.hb[k];
        p.qt = (int)(qts.size() / 64);
        qts.insert(qts.end(), in.qt[k], in.qt[k] + 64);
        p.nat_pitch = in.wb[k] * 8;
        p.nat_off = (long long)nat;
        const size_t pbytes = (size_t)p.nat_pitch * in.hb[k] * 8;
        nat = align_up(nat + pbytes, 256);
        if (!it.hw) blk += (long long)in.wb[k] * in.hb[k];
        it.meta.nat_off[k] = c->cfg.keep_native ? p.nat_off : -1;
        it.meta.nat_pitch[k] = p.nat_pitch;
        planes.push_back(p);
      }
    }
    if (pass == 0) n_coef_planes = (int)planes.size();
  }

  b->metas.resize(n);
  for (size_t i = 0; i < n; ++i) {
    Item &it = *b->items[i];
    ingest_image &m = it.meta;
    const JpegInfo &in = it.info;
    const int W = in.width, H = in.height;
    const bool orient = rotate && in.orientation > 1;
    const bool swap = orient && in.orientation >= 5;
    const int Wo = swap ? H : W, Ho = swap ? W : H;
    const int fp = first_plane[i];
    m.width = Wo;
    m.height = Ho;
    m.oriented = orient ? 1 : 0;
    m.decoder_used = it.hw ? 1 : 0;
    m.w8 = (int)align_up(Wo, 8);
    m.h8 = (int)align_up(Ho, 8);
    m.aw = (int)align_up(Wo, A);
    m.ah = (int)align_up(Ho, A);
    // 4:4:4 output (cfg.out_444 = 1): full-size chroma planes; out_444 = 2 (source format): full-size for 4:4:4
    // JPEGs, 4:2:0 (an exact copy of the native chroma for 4:2:0 JPEGs) otherwise
    const int cfull = !m.mono && (c->cfg.out_444 == 1 || (c->cfg.out_444 == 2 && in.sub == INGEST_SUB_444)) ? 1 : 0;
    m.chroma_full = cfull;
    m.y_pitch = m.aw;
    m.c_pitch = cfull ? m.aw : m.aw / 2;
    m.icc = in.icc.empty() ? nullptr : in.icc.data();
    m.exif = in.exif.empty() ? nullptr : in.exif.data();
    // output planes
    m.y_off = (long long)pool;
    pool = align_up(pool + (size_t)m.y_pitch * m.ah, 256);
    if (!m.mono) {
      const int ch = cfull ? m.ah : m.ah / 2;
      m.cb_off = (long long)pool;
      pool = align_up(pool + (size_t)m.c_pitch * ch, 256);
      m.cr_off = (long long)pool;
      pool = align_up(pool + (size_t)m.c_pitch * ch, 256);
    } else {
      m.cb_off = m.cr_off = -1;
    }
    for (int k = 0; k < (m.mono ? 1 : 3); ++k) {
      OutDesc o{};
      o.out_off = k == 0 ? m.y_off : (k == 1 ? m.cb_off : m.cr_off);
      o.out_pitch = k == 0 ? m.y_pitch : m.c_pitch;
      o.out_w = (k == 0 || cfull) ? m.aw : m.aw / 2;
      o.out_h = (k == 0 || cfull) ? m.ah : m.ah / 2;
      o.tiles_x = (o.out_w + 63) / 64;
      o.tile0 = tiles;
      tiles += (long long)o.tiles_x * ((o.out_h + 15) / 16);
      // luma with smaller sampling factors than a chroma component (e.g. Y 1x1, Cb / Cr 2x2): upsampled the way
      // libjpeg-turbo's decoder does it, as subsampled chroma is for 4:4:4 output (not replicated)
      const bool y_sub = in.h[0] != in.hmax || in.v[0] != in.vmax;
      o.chroma = k == 0 ? (y_sub ? 2 : 0) : cfull ? 2 : 1;
      o.src = fp + k;
      o.W = W;
      o.H = H;
      o.Wo = Wo;
      o.Ho = Ho;
      o.hs = in.h[k];
      o.vs = in.v[k];
      o.hmax = in.hmax;
      o.vmax = in.vmax;
      o.orient = orient ? in.orientation : 1;
      outs.push_back(o);
    }
    // activity
    m.act_off = -1;
    m.act_w = m.w8 / 8;
    m.act_h = m.h8 / 8;
    if (act) {
      size_t bytes = (size_t)m.act_w * m.act_h * 16;
      m.act_off = (long long)pool;
      pool = align_up(pool + bytes, 256);
      PlaneDesc &py = planes[fp];
      long long target;
      int target_pitch;
      // luma native block grid == output grid when Y is full-res and not rotated
      bool direct = !orient && in.h[0] == in.hmax && in.v[0] == in.vmax && py.wb == m.act_w && py.hb == m.act_h;
      if (direct) {
        target = m.act_off;
        target_pitch = m.act_w;
      } else {
        ActDesc d{};
        d.src_off = (long long)nat;
        target = (long long)nat;
        target_pitch = py.wb;
        nat = align_up(nat + (size_t)py.wb * py.hb * 16, 256);
        d.dst_off = m.act_off;
        d.src_w = py.wb;
        d.src_h = py.hb;
        d.dst_w = m.act_w;
        d.dst_h = m.act_h;
        d.W = (in.h[0] == in.hmax) ? W : (int)((long)W * in.h[0] / in.hmax);  // luma-plane pixel space
        d.H = (in.v[0] == in.vmax) ? H : (int)((long)H * in.v[0] / in.vmax);
        d.Wo = Wo;
        d.Ho = Ho;
        d.orient = orient ? in.orientation : 1;
        d.t0 = act_elems;
        act_elems += (long long)m.act_w * m.act_h;
        acts.push_back(d);
      }
      if (!it.hw) {
        py.has_act = 1;
        py.act_off = target;
        py.act_in_native = !direct;
        py.act_pitch = target_pitch;
      } else {
        ActPixDesc a{};
        a.nat_off = py.nat_off;
        a.act_off = target;
        a.act_in_native = !direct;
        a.blk0 = apix_blocks;
        a.wb = py.wb;
        a.hb = py.hb;
        a.nat_pitch = py.nat_pitch;
        a.act_pitch = target_pitch;
        a.vis_w = (int)(((long)W * in.h[0] + in.hmax - 1) / in.hmax);
        a.vis_h = (int)(((long)H * in.v[0] + in.vmax - 1) / in.vmax);
        a.qt = py.qt;
        apix_blocks += (long long)py.wb * py.hb;
        apix.push_back(a);
      }
    }
    m.quality = in.quality;
    b->metas[i] = m;
  }
  const size_t coef_bytes = (size_t)blk * 128;
  const size_t sz_planes = align_up(planes.size() * sizeof(PlaneDesc), 256);
  const size_t sz_outs = align_up(outs.size() * sizeof(OutDesc), 256);
  const size_t sz_acts = align_up(acts.size() * sizeof(ActDesc), 256);
  const size_t sz_apix = align_up(apix.size() * sizeof(ActPixDesc), 256);
  const size_t desc_bytes = sz_planes + sz_outs + sz_acts + sz_apix + align_up(qts.size() * 2, 256);
  const size_t o_out = sz_planes, o_act = o_out + sz_outs, o_apix = o_act + sz_acts, o_qt = o_apix + sz_apix;
  // scratch layout: [coef][native][desc]
  const size_t nat_base = align_up(coef_bytes, 256);
  const size_t desc_base = align_up(nat_base + nat, 256);
  b->scratch_bytes = desc_base + desc_bytes;
  b->pool_bytes = std::max<size_t>(pool, 256);
  b->native_bytes = nat;
  b->coef_bytes = coef_bytes;

  hipStream_t s = c->streams[b->id % c->streams.size()];
  b->stream = s;
  CK(AV1G_HIP_CHECK(hipEventCreate(&b->ev0)));
  CK(AV1G_HIP_CHECK(hipEventCreate(&b->ev1)));
  CK(AV1G_HIP_CHECK(hipEventCreate(&b->evh0)));
  CK(AV1G_HIP_CHECK(hipEventCreate(&b->evh1)));
  CK(AV1G_HIP_CHECK(hipEventCreateWithFlags(&b->ev2, hipEventBlockingSync)));  // consumer sleeps instead of spinning
  CK(AV1G_HIP_CHECK(av1g_hip::allocate((void **)&b->d_scratch, b->scratch_bytes, s)));
  CK(AV1G_HIP_CHECK(av1g_hip::allocate((void **)&b->d_pool, b->pool_bytes, s)));
  b->d_native = b->d_scratch + nat_base;
  {
    std::lock_guard<std::mutex> lk(c->m);
    c->device_bytes += b->scratch_bytes + b->pool_bytes;
    c->device_peak = std::max(c->device_peak, c->device_bytes);
  }
  // The coefficient workers have their own FIFO arena. This optional
  // reservation covers the descriptor and the hardware-decoded suffix.
  b->upload_offset = hw_items.empty() ? nat : size_t(planes[first_plane[hw_items.front()]].nat_off);
  if (b->upload_offset > nat || nat - b->upload_offset > SIZE_MAX - desc_bytes) {
    set_error(c, "invalid input upload layout");
    return false;
  }
  b->upload_bytes = desc_bytes + (nat - b->upload_offset);
  b->upload = c->uploads.try_alloc(b->upload_bytes);
  if (!b->upload) b->hdesc.resize(desc_bytes);
  uint8_t *hdesc = b->upload ? b->upload : b->hdesc.data();
  std::memset(hdesc, 0, desc_bytes);
  std::memcpy(hdesc, planes.data(), planes.size() * sizeof(PlaneDesc));
  std::memcpy(hdesc + o_out, outs.data(), outs.size() * sizeof(OutDesc));
  std::memcpy(hdesc + o_act, acts.data(), acts.size() * sizeof(ActDesc));
  std::memcpy(hdesc + o_apix, apix.data(), apix.size() * sizeof(ActPixDesc));
  std::memcpy(hdesc + o_qt, qts.data(), qts.size() * 2);

  CK(AV1G_HIP_CHECK(hipEventRecord(b->ev0, s)));
  uint8_t *d_desc = b->d_scratch + desc_base;
  CK(AV1G_HIP_CHECK(hipMemcpyAsync(d_desc, hdesc, desc_bytes, hipMemcpyHostToDevice, s)));
  size_t coff = 0;
  std::unique_ptr<HostFree> hf(new HostFree{&c->arena, {}});
  for (auto &it : b->items) {
    if (it->hw) continue;
    CK(AV1G_HIP_CHECK(hipMemcpyAsync(b->d_scratch + coff, it->chunk, it->chunk_bytes, hipMemcpyHostToDevice, s)));
    coff += it->chunk_bytes;
    hf->chunks.emplace_back(it->chunk, it->chunk_bytes);
  }
  CK(AV1G_HIP_CHECK(hipEventRecord(b->ev1, s)));
  const PlaneDesc *d_planes = reinterpret_cast<const PlaneDesc *>(d_desc);
  const OutDesc *d_outs = reinterpret_cast<const OutDesc *>(d_desc + o_out);
  const ActDesc *d_acts = reinterpret_cast<const ActDesc *>(d_desc + o_act);
  const ActPixDesc *d_apix = reinterpret_cast<const ActPixDesc *>(d_desc + o_apix);
  const uint16_t *d_qt = reinterpret_cast<const uint16_t *>(d_desc + o_qt);
  launch_idct(reinterpret_cast<const short *>(b->d_scratch), blk, d_planes, n_coef_planes, d_qt, b->d_native,
              b->d_pool, s);
  CK(AV1G_HIP_CHECK(hipEventRecord(b->evh0, s)));
  if (!hw_items.empty()) {
    std::vector<uint8_t *> dst(planes.size(), nullptr);  // native output plane addresses
    for (size_t k = 0; k < planes.size(); ++k)
      dst[k] = b->d_native + planes[k].nat_off;
    if (!hw_decode(c, b.get(), hw_items, first_plane, planes, dst, s)) return false;
  }
  CK(AV1G_HIP_CHECK(hipEventRecord(b->evh1, s)));
  launch_act_pixels(d_apix, (int)apix.size(), apix_blocks, d_qt, b->d_native, b->d_pool, s);
  launch_finalize(d_outs, (int)outs.size(), tiles, d_planes, b->d_native, b->d_pool, s);
  launch_act_remap(d_acts, (int)acts.size(), act_elems, b->d_native, b->d_pool, s);
  CK(av1g_hip::last(__FILE__, __LINE__));
  CK(AV1G_HIP_CHECK(hipEventRecord(b->ev2, s)));
  if (!hf->chunks.empty()) {
    HostFree *payload = hf.release();
    const auto status = AV1G_HIP_CHECK(hipLaunchHostFunc(s, host_free_cb, payload));
    if (status != hipSuccess) {
      delete payload;  // the batch still owns every chunk
      CK(status);
    }
    for (auto &it : b->items) it->chunk = nullptr;
  }
  for (auto &it : b->items) {  // bitstreams are no longer needed once the stream got this far
    if (it->hw) std::vector<uint8_t>().swap(it->bits);
  }
  if (!c->cfg.keep_native && !av1g_hip::workspaceActive()) {
    CK(AV1G_HIP_CHECK(av1g_hip::retire(b->d_scratch, s)));
    b->scratch_freed = true;
    b->d_native = nullptr;
    std::lock_guard<std::mutex> lk(c->m);
    c->device_bytes -= b->scratch_bytes;
  }
  b->n_hw = (int)std::count_if(b->metas.begin(), b->metas.end(), [](const ingest_image &m) { return m.decoder_used == 1; });
  {
    std::lock_guard<std::mutex> lk(c->m);
    ++c->n_batches;
    c->coef_bytes += (int64_t)coef_bytes;
    c->pixels += b->pixels;
    c->n_hw += b->n_hw;
    c->done.push_back(std::move(b));
    c->cv_done.notify_all();
  }
  return true;
}

#ifdef AV1GPU_HAVE_AMF
// Rescue a single image that AMF rejected: decode coefficients on CPU via libjpeg-turbo and run the GPU IDCT
// kernel directly into the hardware destination planes on stream `hs`.
static bool hw_rescue_cpu(ingest_ctx *c, Item &it, int fp, const std::vector<PlaneDesc> &planes,
                          const std::vector<uint8_t *> &dst, hipStream_t hs) {
  CoefReader reader;
  JpegInfo info;
  std::vector<int16_t> hcoef;
  const int fb = reader.read_fast(it.bits.data(), it.bits.size(), c->cfg.max_mp, info, [&](size_t bytes) -> int16_t * {
    hcoef.resize(bytes / sizeof(int16_t));
    return hcoef.data();
  });
  reader.reset();
  if (fb || info.ncomp != it.info.ncomp) return false;
  std::vector<PlaneDesc> rp(info.ncomp);
  std::vector<uint16_t> rqt;
  long long blk = 0;
  for (int k = 0; k < info.ncomp; ++k) {
    PlaneDesc p{};
    p.blk0 = blk;
    p.wb = info.wb[k];
    p.hb = info.hb[k];
    p.qt = (int)(rqt.size() / 64);
    rqt.insert(rqt.end(), info.qt[k], info.qt[k] + 64);
    p.nat_pitch = planes[fp + k].nat_pitch;
    p.nat_off = (long long)(dst[fp + k] - dst[fp]);
    blk += (long long)info.wb[k] * info.hb[k];
    rp[k] = p;
  }
  const size_t cbytes = align_up((size_t)blk * 128, 256);
  const size_t pbytes = align_up(rp.size() * sizeof(PlaneDesc), 256);
  const size_t qbytes = align_up(rqt.size() * 2, 256);
  uint8_t *d_tmp = nullptr;
  if (AV1G_HIP_CHECK(av1g_hip::allocate((void **)&d_tmp, cbytes + pbytes + qbytes, hs)) != hipSuccess) return false;
  hipError_t err = AV1G_HIP_CHECK(hipMemcpyAsync(d_tmp, hcoef.data(), (size_t)blk * 128, hipMemcpyHostToDevice, hs));
  if (err == hipSuccess) err = AV1G_HIP_CHECK(hipMemcpyAsync(d_tmp + cbytes, rp.data(), rp.size() * sizeof(PlaneDesc), hipMemcpyHostToDevice, hs));
  if (err == hipSuccess) err = AV1G_HIP_CHECK(hipMemcpyAsync(d_tmp + cbytes + pbytes, rqt.data(), rqt.size() * 2, hipMemcpyHostToDevice, hs));
  if (err == hipSuccess) {
    launch_idct(reinterpret_cast<const short *>(d_tmp), blk, reinterpret_cast<const PlaneDesc *>(d_tmp + cbytes),
                (int)rp.size(), reinterpret_cast<const uint16_t *>(d_tmp + cbytes + pbytes), dst[fp], nullptr, hs);
    err = av1g_hip::last(__FILE__, __LINE__);
  }
  const hipError_t freed = AV1G_HIP_CHECK(av1g_hip::retire(d_tmp, hs));
  const hipError_t drained = AV1G_HIP_CHECK(av1g_hip::synchronize(hs));
  if (err == hipSuccess) err = freed != hipSuccess ? freed : drained;
  if (err != hipSuccess) fprintf(stderr, "JPEG IDCT upload: HIP %d (%s)\n", (int)err, hipGetErrorString(err));
  return err == hipSuccess;
}

static bool hw_decode(ingest_ctx *c, Batch *b, const std::vector<int> &hw_items, const std::vector<int> &first_plane,
                      const std::vector<PlaneDesc> &planes, const std::vector<uint8_t *> &dst, hipStream_t hs) {
  for (int idx : hw_items) {
    Item &it = *b->items[idx];
    const int fp = first_plane[idx], width = it.info.width, height = it.info.height;
    auto &decoded = b->decoded;
    if (!c->amf->decode(it.bits.data(), it.bits.size(), width, height, decoded)) {
      {
        std::lock_guard<std::mutex> lk(c->m);
        ++c->n_hw_failed;
      }
      it.meta.decoder_used = b->metas[idx].decoder_used = 0;
      if (!hw_rescue_cpu(c, it, fp, planes, dst, hs)) {
        set_error(c, "AMF JPEG decode and CPU rescue failed");
        return false;
      }
      continue;
    }
    hipError_t err = hipSuccess;
    for (int k = 0; k < 3 && err == hipSuccess; ++k) {
      const int w = planes[fp+k].nat_pitch, h = planes[fp+k].hb * 8;
      if (decoded[k].size() != size_t(w) * h) { set_error(c, "AMF plane dimensions mismatch"); return false; }
      const size_t bytes = decoded[k].size();
      const uint8_t *src = decoded[k].data();
      if (b->upload) {
        const size_t off = size_t(planes[fp+k].nat_off);
        if (off < b->upload_offset || off > b->native_bytes || bytes > b->native_bytes - off) {
          set_error(c, "AMF plane outside upload buffer");
          return false;
        }
        // Relative to the end of the native pool, leaving the header intact.
        auto *p = b->upload + (b->upload_bytes - (b->native_bytes - off));
        std::memcpy(p, src, bytes);
        src = p;
      }
      err = AV1G_HIP_CHECK(hipMemcpy2DAsync(dst[fp+k], planes[fp+k].nat_pitch,
          src, w, w, h, hipMemcpyHostToDevice, hs));
    }
    if (err != hipSuccess) { set_error(c, "AMF plane upload failed"); return false; }
    // Only the pageable fallback reuses the upload source on the next image.
    if (!b->upload) {
      const auto drained = AV1G_HIP_CHECK(av1g_hip::synchronize(hs));
      if (drained != hipSuccess) { set_error(c, "AMF upload sync failed"); return false; }
    }
  }
  return true;
}
#else
static bool hw_decode(ingest_ctx *c, Batch *, const std::vector<int> &, const std::vector<int> &,
                      const std::vector<PlaneDesc> &, const std::vector<uint8_t *> &, hipStream_t) {
  set_error(c, "hardware JPEG decode is not enabled in this build (AMF not configured)");
  return false;
}
#endif

static void batcher_main(ingest_ctx *c) {
  AV1G_HIP_CHECK(hipSetDevice(c->cfg.device));
  const double cpu0 = thread_cpu_ms();
  std::unique_ptr<Batch> open[3];
  auto limit_hit = [&](const Batch &b, const Item &it) {
    if (b.cls == INGEST_CLASS_TILED) return true;
    return b.pixels + it.pixels > c->cfg.batch_pixels || (int)b.items.size() >= c->cfg.max_batch_images;
  };
  for (;;) {
    std::vector<std::unique_ptr<Batch>> to_send;
    bool finished = false;
    {
      std::unique_lock<std::mutex> lk(c->m);
      c->cv_ready.wait_for(lk, std::chrono::milliseconds(5), [&] {
        return c->stopping || !c->ready.empty() ||
               (c->submit_finished && c->next_job >= c->paths.size() && c->active_workers == 0);
      });
      if (c->stopping) break;
      while (!c->ready.empty()) {
        auto it = std::move(c->ready.front());
        c->ready.pop_front();
        auto &ob = open[it->cls];
        if (ob && limit_hit(*ob, *it)) to_send.push_back(std::move(ob));
        if (!ob) {
          ob = std::make_unique<Batch>();
          ob->cls = it->cls;
          ob->t_first = std::chrono::steady_clock::now();
        }
        ob->pixels += it->pixels;
        ob->items.push_back(std::move(it));
        if (ob->cls == INGEST_CLASS_TILED) to_send.push_back(std::move(ob));
      }
      finished = c->submit_finished && c->next_job >= c->paths.size() && c->active_workers == 0 &&
                 c->ready.empty();
    }
    auto now = std::chrono::steady_clock::now();
    for (auto &ob : open) {
      if (!ob) continue;
      bool full = ob->pixels >= c->cfg.batch_pixels || (int)ob->items.size() >= c->cfg.max_batch_images;
      bool aged = std::chrono::duration<double, std::milli>(now - ob->t_first).count() >= c->cfg.max_wait_ms;
      if (full || aged || finished) to_send.push_back(std::move(ob));
    }
    for (auto &b : to_send)
      if (!dispatch(c, std::move(b))) {
        std::lock_guard<std::mutex> lk(c->m);
        if (c->error.empty() && !c->stopping) c->error = "dispatch failed";
        c->cv_done.notify_all();
      }
    if (finished && !open[0] && !open[1] && !open[2]) break;
  }
  std::lock_guard<std::mutex> lk(c->m);
  c->batcher_cpu = thread_cpu_ms() - cpu0;
  c->batcher_finished = true;
  c->cv_done.notify_all();
}

// ------------------------------------------------------------------ C API
extern "C" {

int ingest_abi_version(void) { return INGEST_ABI_VERSION; }

int ingest_sizeof(int which) {
  switch (which) {
    case 0: return (int)sizeof(ingest_config);
    case 1: return (int)sizeof(ingest_image);
    case 2: return (int)sizeof(ingest_batch);
    case 3: return (int)sizeof(ingest_stats);
    case 4: return (int)sizeof(ingest_fallback);
  }
  return -1;
}

void ingest_default_config(ingest_config *cfg) {
  std::memset(cfg, 0, sizeof(*cfg));
  cfg->n_workers = 2;
  cfg->device = 0;
  cfg->max_inflight = 3;
  cfg->max_wait_ms = 30;
  cfg->max_batch_images = 256;
  cfg->apply_orientation = 0;
  cfg->activity = 1;
  cfg->keep_native = 0;
  cfg->align = 64;
  cfg->nice_workers = 19;
  cfg->legacy_coef = 0;
  cfg->decoder = 0;
  cfg->hw_batch = 32;
  cfg->pinned_bytes = 512ll << 20;
  cfg->batch_pixels = 16000000;
  cfg->max_mp = 35.6;
  cfg->small_mp = 1.0;
}

ingest_ctx *ingest_create(const ingest_config *cfg, char *err, int errlen) {
  auto c = std::make_unique<ingest_ctx>();
  if (cfg) c->cfg = *cfg;
  else ingest_default_config(&c->cfg);
  auto fail = [&](const char *msg) -> ingest_ctx * {
    if (err && errlen > 0) snprintf(err, errlen, "%s", msg);
    return nullptr;
  };
  ingest_config &k = c->cfg;
  if (k.align < 8 || (k.align & (k.align - 1))) return fail("align must be a power of 2 >= 8");
  k.n_workers = std::max(1, k.n_workers);
  k.max_inflight = std::max(1, k.max_inflight);
  k.max_batch_images = std::max(1, k.max_batch_images);
  // Blocking sync so waits (ours and nvJPEG's) sleep instead of spinning a core; only possible
  // before the primary context is active, otherwise ignored.
  AV1G_HIP_PROBE(hipErrorSetOnActiveProcess, hipSetDeviceFlags(hipDeviceScheduleBlockingSync));
  av1g_hip::last(__FILE__, __LINE__);
  if (AV1G_HIP_CHECK(hipSetDevice(k.device)) != hipSuccess) return fail("hipSetDevice failed");
  if (AV1G_HIP_CHECK(hipFree(nullptr)) != hipSuccess) return fail("HIP context creation failed (GPU full?)");
  if (kernels_warmup() != hipSuccess) return fail("loading the ingest kernels failed");
  // Highest stream priority for all ingest work: its kernels are tiny (~0.03 ms/MP) but gate the
  // pipeline, so they should not queue behind a co-running encoder's long kernels.
  // INGEST_STREAM_PRIORITY=0 disables (diagnostic).
  {
    int least = 0, greatest = 0;
    AV1G_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least, &greatest));
    const char *sp = getenv("INGEST_STREAM_PRIORITY");
    c->stream_prio = (sp && atoi(sp) == 0) ? least : greatest;
  }
#ifdef AV1GPU_HAVE_AMF
  if (k.decoder == 0) {
    hipDeviceProp_t props{};
    auto amf = std::make_unique<AmfJpeg>();
    if (AV1G_HIP_CHECK(hipGetDeviceProperties(&props, k.device)) != hipSuccess)
      return fail("device properties query failed");
    if (amf->open(props.luid)) {
      c->amf = std::move(amf);
      c->hw = true;
    }
  }
#endif
  hipMemPool_t mp;
  if (!av1g_hip::workspaceActive() && AV1G_HIP_PROBE(hipErrorNotSupported, hipDeviceGetDefaultMemPool(&mp, k.device)) == hipSuccess) {
    uint64_t thr = 1ull << 30;
    AV1G_HIP_CHECK(hipMemPoolSetAttribute(mp, hipMemPoolAttrReleaseThreshold, &thr));
  }
  if (!c->arena.init((size_t)k.pinned_bytes, k.lazy_arena != 0, k.device)) return fail("hipHostMalloc of the pinned arena failed");
  if (c->hw && av1g_hip::workspaceActive() && !c->uploads.init(size_t(256) << 20, false, k.device))
    return fail("hipHostMalloc of the upload arena failed");
  if (!ingest::createStreams(c->streams, size_t(k.max_inflight) + 1,
          [&](hipStream_t *p) { return AV1G_HIP_CHECK(hipStreamCreateWithPriority(p, hipStreamNonBlocking, c->stream_prio)); },
          [](hipStream_t s) { AV1G_HIP_CHECK(av1g_hip::destroyStream(s)); }))
    return fail("stream create failed");
  ingest_ctx *raw = c.release();
  for (int i = 0; i < k.n_workers; ++i) raw->workers.emplace_back(worker_main, raw);
  raw->batcher = std::thread(batcher_main, raw);
  return raw;
}

int ingest_submit(ingest_ctx *c, const char *const *paths, int n) {
  std::lock_guard<std::mutex> lk(c->m);
  if (c->submit_finished) return -1;
  for (int i = 0; i < n; ++i) c->paths.emplace_back(paths[i]);
  c->cv_jobs.notify_all();
  return (int)c->paths.size();
}

void ingest_finish_submit(ingest_ctx *c) {
  std::lock_guard<std::mutex> lk(c->m);
  c->submit_finished = true;
  c->cv_jobs.notify_all();
  c->cv_ready.notify_all();
}

int ingest_next_batch(ingest_ctx *c, ingest_batch *out, int timeout_ms) {
  if (AV1G_HIP_CHECK(hipSetDevice(c->cfg.device)) != hipSuccess) {
    set_error(c, "setting input consumer device failed");
    return -2;
  }
  std::unique_ptr<Batch> b;
  {
    std::unique_lock<std::mutex> lk(c->m);
    auto pred = [&] { return c->stopping || !c->error.empty() || !c->done.empty() || c->batcher_finished; };
    if (timeout_ms < 0) c->cv_done.wait(lk, pred);
    else if (!c->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) return -1;
    if (c->stopping) return 0;
    if (!c->error.empty()) return -2;
    if (c->done.empty()) return 0;
    b = std::move(c->done.front());
    c->done.pop_front();
  }
  av1g_hip::batch = "ingest " + std::to_string(b->id);
  if (const auto err = AV1G_HIP_CHECK(hipEventSynchronize(b->ev2))) {
    fprintf(stderr, "JPEG ingest batch %llu: HIP %d (%s)\n", (unsigned long long)b->id, (int)err, hipGetErrorString(err));
    set_error(c, "kernel failure");
    retain_failed_batch(c, std::move(b));
    return -2;
  }
  b->finish_upload(c->uploads);
  // ev2 covers the last access to decoded scratch. No encoder receives
  // the native planes in this mode, so no further stream fence is needed.
  if (!c->cfg.keep_native && av1g_hip::workspaceActive()) {
    if (AV1G_HIP_CHECK(av1g_hip::releaseCompleted(b->d_scratch)) != hipSuccess) {
      set_error(c, "invalid ingest scratch ownership");
      retain_failed_batch(c, std::move(b));
      return -2;
    }
    b->scratch_freed = true;
    b->d_native = nullptr;
    std::lock_guard<std::mutex> lk(c->m);
    c->device_bytes -= b->scratch_bytes;
  }
  float h2d = 0, gpu = 0, hwt = 0;
  if (AV1G_HIP_CHECK(hipEventElapsedTime(&h2d, b->ev0, b->ev1)) != hipSuccess ||
      AV1G_HIP_CHECK(hipEventElapsedTime(&gpu, b->ev1, b->ev2)) != hipSuccess ||
      AV1G_HIP_CHECK(hipEventElapsedTime(&hwt, b->evh0, b->evh1)) != hipSuccess) {
    set_error(c, "input event timing failed");
    retain_failed_batch(c, std::move(b));
    return -2;
  }
  std::memset(out, 0, sizeof(*out));
  out->batch_id = b->id;
  out->n_images = (int32_t)b->metas.size();
  out->cls = b->cls;
  out->pool = b->d_pool;
  out->pool_bytes = (int64_t)b->pool_bytes;
  out->native = b->d_native;
  out->native_bytes = b->d_native ? (int64_t)b->native_bytes : 0;
  out->images = b->metas.data();
  out->stream = b->stream;
  out->h2d_ms = h2d;
  out->gpu_ms = gpu;
  out->hw_ms = hwt;
  out->n_hw = b->n_hw;
  out->coef_bytes = (int64_t)b->coef_bytes;
  out->total_pixels = b->pixels;
  std::lock_guard<std::mutex> lk(c->m);
  c->gpu_ms += gpu;
  c->h2d_ms += h2d;
  c->hw_ms += hwt;
  c->held[b->id] = std::move(b);
  return 1;
}

void ingest_release_batch(ingest_ctx *c, int64_t batch_id, void *stream) {
  struct RestoreLabel {
    std::string saved;
    ~RestoreLabel() { av1g_hip::batch.swap(saved); }
  } previous{std::move(av1g_hip::batch)};
  av1g_hip::batch = "release ingest " + std::to_string(batch_id);
  AV1G_HIP_CHECK(hipSetDevice(c->cfg.device));
  std::unique_ptr<Batch> b;
  {
    std::lock_guard<std::mutex> lk(c->m);
    auto it = c->held.find(batch_id);
    if (it == c->held.end()) return;
    b = std::move(it->second);
    c->held.erase(it);
  }
  hipStream_t s = stream ? (hipStream_t)stream : b->stream;
  size_t freed = b->pool_bytes;
  AV1G_HIP_CHECK(av1g_hip::retire(b->d_pool, s));
  if (!b->scratch_freed) {
    AV1G_HIP_CHECK(av1g_hip::retire(b->d_scratch, s));
    freed += b->scratch_bytes;
  }
  AV1G_HIP_CHECK(hipEventDestroy(b->ev0));
  AV1G_HIP_CHECK(hipEventDestroy(b->ev1));
  AV1G_HIP_CHECK(hipEventDestroy(b->ev2));
  AV1G_HIP_CHECK(hipEventDestroy(b->evh0));
  AV1G_HIP_CHECK(hipEventDestroy(b->evh1));
  std::lock_guard<std::mutex> lk(c->m);
  c->device_bytes -= freed;
  --c->inflight;
  ++c->n_released;
  c->cv_inflight.notify_all();
}

int ingest_get_fallbacks(ingest_ctx *c, ingest_fallback *out, int cap) {
  std::lock_guard<std::mutex> lk(c->m);
  int n = (int)c->fallbacks.size();
  for (int i = 0; i < std::min(n, cap); ++i) out[i] = c->fallbacks[i];
  return n;
}

void ingest_get_stats(ingest_ctx *c, ingest_stats *o) {
  std::lock_guard<std::mutex> lk(c->m);
  std::memset(o, 0, sizeof(*o));
  o->submitted = (int64_t)c->paths.size();
  o->decoded = c->n_decoded;
  o->fallbacks = (int64_t)c->fallbacks.size();
  o->batches = c->n_batches;
  o->released = c->n_released;
  o->worker_cpu_ms_read = c->cpu_read;
  o->worker_cpu_ms_decode = c->cpu_decode;
  o->worker_cpu_ms_copy = c->cpu_copy;
  o->gpu_ms = c->gpu_ms;
  o->h2d_ms = c->h2d_ms;
  o->pixels = c->pixels;
  o->coef_bytes = c->coef_bytes;
  o->pinned_peak = (int64_t)c->arena.peak();
  o->device_peak = (int64_t)c->device_peak;
  o->n_hw = c->n_hw;
  o->n_hw_failed = c->n_hw_failed;
  o->hw_ms = c->hw_ms;
  o->batcher_cpu_ms = c->batcher_cpu;
  o->hw_available = c->hw ? 1 : 0;
  o->hw_engines = 0;  // AMF does not report the engine count
}

int ingest_last_error(ingest_ctx *c, char *buf, int len) {
  std::lock_guard<std::mutex> lk(c->m);
  if (buf && len > 0) snprintf(buf, len, "%s", c->error.c_str());
  return (int)c->error.size();
}

void ingest_request_stop(ingest_ctx *c) {
  if (!c) return;
  {
    std::lock_guard<std::mutex> lk(c->m);
    c->stopping = true;
    c->cv_jobs.notify_all();
    c->cv_ready.notify_all();
    c->cv_inflight.notify_all();
    c->cv_done.notify_all();
  }
  c->arena.close();
}

void ingest_destroy(ingest_ctx *c) {
  if (!c) return;
  ingest_request_stop(c);
  for (auto &t : c->workers) t.join();
  if (c->batcher.joinable()) c->batcher.join();
  auto drained = AV1G_HIP_CHECK(hipSetDevice(c->cfg.device));
  if (drained == hipSuccess) drained = AV1G_HIP_CHECK(hipDeviceSynchronize());
  if (drained != hipSuccess) {
    // Workers have stopped, but a failed recon may still be reading held batches.
    fprintf(stderr, "ingest teardown: HIP %d, completion unknown; retaining context until device teardown\n", (int)drained);
    return;
  }
  auto dispose = [&](Batch &b) {
    b.finish_upload(c->uploads);
    if (b.d_pool) AV1G_HIP_CHECK(av1g_hip::releaseCompleted(b.d_pool));
    if (b.d_scratch && !b.scratch_freed) AV1G_HIP_CHECK(av1g_hip::releaseCompleted(b.d_scratch));
    for (auto ev : {b.ev0, b.ev1, b.ev2, b.evh0, b.evh1})
      if (ev) AV1G_HIP_CHECK(hipEventDestroy(ev));
    for (auto &it : b.items)
      if (it->chunk) c->arena.release(it->chunk, it->chunk_bytes);
  };
  for (auto &kv : c->held) dispose(*kv.second);
  for (auto &b : c->done) dispose(*b);
  for (auto &b : c->failed) dispose(*b);
  for (auto s : c->streams) AV1G_HIP_CHECK(av1g_hip::destroyStream(s));
  delete c;
}

}  // extern "C"
