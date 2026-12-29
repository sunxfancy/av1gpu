#include "../../av1core/include/av1g/hip_workspace.h"
#include "../../av1core/include/av1g/hip_check.h"
// ImageMagick-style operations on the decoded planes (imageops.h): option parsing, the --trim measurement's launch
// and the decision taken on it.

#include <hip/hip_runtime.h>
#include "imageops.h"

#include <algorithm>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {
// a number at s ("12", "12.5"; no sign, no exponent), s moved past it
bool io_num(const char *&s, double &v) {
    const char *b = s;
    while ((*s >= '0' && *s <= '9') || *s == '.') s++;
    if (s == b) return false;
    char *e = nullptr;
    v = strtod(std::string(b, s).c_str(), &e);
    return e && !*e;
}
}  // namespace

bool gp_parse_percent(const char *v, double *pct, std::string *why) {
    const char *s = v;
    double p = 0;
    if (!io_num(s, p) || (*s == '%' && *++s) || *s || p > 100) {
        if (why) *why = "expected a percentage 0..100";
        return false;
    }
    *pct = p;
    return true;
}

bool gp_parse_trim_specks(const char *v, GpTrim &t, std::string *why) {
    const char *s = v;
    double d = 0;
    const bool ok = io_num(s, d);
    const bool pct = ok && *s == '%';
    if (pct) s++;
    if (!ok || *s || !(d > 0) || (pct ? d > 10 : (d != std::floor(d) || d > 1024))) {
        if (why) *why = "expected the cell size: whole pixels N (1..1024) or N% of the shorter side (up to 10%)";
        return false;
    }
    if (pct) { t.speckPct = d; t.speckPx = 0; }
    else { t.speckPx = (int)d; t.speckPct = 0; }
    return true;
}

int gp_speck_cell(const GpTrim &t, int w, int h) {
    if (t.speckPx > 0) return t.speckPx;
    return std::max(1, (int)std::lround(std::min(w, h) * t.speckPct / 100.0));
}

bool gp_parse_fuzz(const char *v, GpTrim &t, std::string *why) {
    const char *s = v;
    double d = 0;
    if (!io_num(s, d)) {
        if (why) *why = "expected N% (percent of the largest colour distance) or N (ImageMagick Q16 units, 0..65535)";
        return false;
    }
    const bool pct = *s == '%';
    if (pct) s++;
    if (*s || (pct ? d > 100 : d > 65535)) {
        if (why) *why = pct ? "the percentage is above 100" : "expected N% or N (Q16 units, 0..65535)";
        return false;
    }
    t.fuzz = pct ? d / 100 : d / 65535;
    return true;
}

bool gp_parse_trim_margin(const char *v, GpTrim &t, std::string *why) {
    const char *s = v;
    double d = 0;
    if (!io_num(s, d) || (*s == '%' ? *(s + 1) != 0 : *s != 0) || (*s == '%' ? d > 100 : d != std::floor(d) || d > (1 << 20))) {
        if (why) *why = "expected whole pixels N or a percentage N% of the shorter side";
        return false;
    }
    if (*s == '%') { t.marginPct = d; t.marginPx = 0; }
    else { t.marginPx = (int)d; t.marginPct = 0; }
    return true;
}

bool gp_parse_trim_limits(const char *v, GpTrim &t, std::string *why) {
    const char *s = v;
    double lo = 0, hi = 0;
    bool ok = io_num(s, lo);
    if (ok && *s == '%') s++;
    ok = ok && *s == ',';
    if (ok) s++;
    ok = ok && io_num(s, hi);
    if (ok && *s == '%') s++;
    if (!ok || *s || lo > hi || hi > 100) {
        if (why) *why = "expected MIN%,MAX% with 0 <= MIN <= MAX <= 100";
        return false;
    }
    t.limitMin = lo;
    t.limitMax = hi;
    return true;
}


bool gp_parse_level(const char *v, GpTone &t, std::string *why) {
    const char *s = v;
    double n[3] = {0, 0, 1};
    bool pct[2] = {false, false};
    int k = 0;
    bool ok = true;
    for (; ok && k < 3; k++) {
        ok = io_num(s, n[k]);
        if (ok && k < 2 && *s == '%') { pct[k] = true; s++; }
        if (!*s) { k++; break; }
        ok = ok && (*s == ',' || *s == 'x');
        s++;
    }
    if (!ok || *s) {
        if (why) *why = "expected BLACK[%][,WHITE[%][,GAMMA]] (ImageMagick's -level)";
        return false;
    }
    const bool anyPct = pct[0] || pct[1];   // (ParseGeometry: one % makes both numbers percentages)
    auto frac = [&](int i) { return anyPct ? n[i] / 100 : n[i] / 65535; };
    t.black = frac(0);
    t.white = k >= 2 ? frac(1) : 1 - t.black;
    t.levelGamma = k >= 3 ? n[2] : 1;
    if (!(t.white > t.black) || t.white > 1 || !(t.levelGamma > 0)) {
        if (why) *why = "the white point must be above the black point (both 0..100%), and the gamma above 0";
        return false;
    }
    t.level = true;
    return true;
}

namespace {
// up to n numbers separated by ',' or 'x' (each optionally signed, and optionally followed by '%': pct[i]); k: how many
bool io_list(const char *v, double *n, bool *pct, int maxN, int *k) {
    const char *s = v;
    *k = 0;
    while (*k < maxN) {
        const bool neg = *s == '-';
        if (*s == '-' || *s == '+') s++;
        if (!io_num(s, n[*k])) return false;
        if (neg) n[*k] = -n[*k];
        pct[*k] = *s == '%';
        if (pct[*k]) s++;
        ++*k;
        if (!*s) return true;
        if (*s != ',' && *s != 'x') return false;
        s++;
    }
    return false;
}
}  // namespace

bool gp_parse_brightness_contrast(const char *v, GpTone &t, std::string *why) {
    double n[2] = {0, 0};
    bool pct[2];
    int k = 0;
    if (!io_list(v, n, pct, 2, &k) || std::fabs(n[0]) > 100 || std::fabs(n[1]) > 100) {
        if (why) *why = "expected BRIGHTNESS[xCONTRAST], percentages -100..100 (ImageMagick's -brightness-contrast)";
        return false;
    }
    t.bc = true;
    t.brightness = n[0];
    t.contrast = k > 1 ? n[1] : 0;
    return true;
}

bool gp_parse_sigmoidal(const char *v, GpTone &t, std::string *why) {
    double n[2] = {0, 0};
    bool pct[2] = {false, false};
    int k = 0;
    const bool ok = io_list(v, n, pct, 2, &k) && !pct[0] && n[0] >= 0 && n[0] <= 100;
    const double mid = k > 1 ? (pct[1] ? n[1] / 100 : n[1] / 65535) : 0.5;
    if (!ok || mid < 0 || mid > 1) {
        if (why) *why = "expected CONTRAST[xMID[%]] with CONTRAST 0..100 and MID 0..65535 or 0..100% (ImageMagick's -sigmoidal-contrast)";
        return false;
    }
    t.sigContrast = n[0];
    t.sigMid = mid;
    return true;
}

bool gp_parse_modulate(const char *v, GpTone &t, std::string *why) {
    double n[3] = {100, 100, 100};
    bool pct[3];
    int k = 0;
    if (!io_list(v, n, pct, 3, &k) || n[0] < 0 || n[1] < 0 || n[0] > 1000 || n[1] > 1000 || std::fabs(n[2]) > 1000) {
        if (why) *why = "expected BRIGHTNESS[,SATURATION[,HUE]] in percent, 100 = unchanged (ImageMagick's -modulate)";
        return false;
    }
    t.modulate = true;
    t.modB = n[0];
    t.modS = k > 1 ? n[1] : 100;
    t.modH = k > 2 ? n[2] : 100;
    return true;
}

GpToneMap gp_tone_map(const GpTone &t, float lo, float hi) {
    // auto-level: v -> (v - lo) / (hi - lo); level: v -> (v - B) / (W - B); composed into one scale and offset
    double s = 1, o = 0;
    if (t.autoLevel && hi > lo) { s = 1.0 / (hi - lo); o = -lo * s; }
    if (t.level) {
        const double r = 1.0 / (t.white - t.black);
        s *= r;
        o = (o - t.black) * r;
    }
    GpToneMap m{};
    m.s = (float)s;
    m.o = (float)o;
    m.e = (float)((t.level ? 1.0 / t.levelGamma : 1.0) / t.gamma);
    m.negate = t.negate;
    if (t.bc && !(t.brightness == 0 && t.contrast == 0)) {
        // ImageMagick 7.1.2's -brightness-contrast (measured): B / 100 added, then the contrast slope around the middle,
        // (v + B / 100 - 0.5) * S + 0.5, with S = 100 / (100 - C) for C >= 0 (C = 100: a step at the middle) and
        // (100 + C) / 100 below 0; clipped once, at the end
        m.bc = 1;
        m.bcS = t.contrast >= 100 ? 1e20f : (float)(t.contrast >= 0 ? 100.0 / (100.0 - t.contrast) : (100.0 + t.contrast) / 100.0);
        m.bcO = (float)(0.5 - t.brightness / 100.0);   // the pivot: (v - bcO) * bcS + 0.5
    }
    if (t.sigContrast >= 1e-12) {   // (below ImageMagick's MagickEpsilon: the identity)
        // ImageMagick's ScaledSigmoidal: (s(v) - s(0)) / (s(1) - s(0)) with s(x) = tanh(a / 2 (x - b))
        m.sigA = (float)t.sigContrast;
        m.sigB = (float)t.sigMid;
        m.sig0 = (float)std::tanh(0.5 * t.sigContrast * (0.0 - t.sigMid));
        m.sig1 = (float)std::tanh(0.5 * t.sigContrast * (1.0 - t.sigMid));
    }
    if (t.modulate && !(t.modB == 100 && t.modS == 100 && std::fmod(t.modH - 100.0, 200.0) == 0)) {
        m.mod = 1;
        m.modB = (float)(t.modB / 100.0);
        m.modS = (float)(t.modS / 100.0);
        m.modH = (float)(std::fmod(t.modH - 100.0, 200.0) / 200.0);
    }
    m.extra = m.bc || m.sigA > 0 || m.mod;
    return m;
}

int gp_parse_gray(const char *v) {
    static const char *const names[] = {"rec601luma", "rec709luma", "average", "brightness", "lightness", "rms"};
    std::string l(v);
    for (char &c : l) c = (char)tolower((unsigned char)c);
    for (int i = 0; i < 6; i++)
        if (l == names[i]) return GP_GRAY_REC601 + i;
    return GP_GRAY_NONE;
}

int gp_trim_measure(const std::vector<GpTrimFrame> &frames, const GpTrim &t, hipStream_t st, std::vector<GpTrimBox> &boxes,
                    std::string &err) {
    const size_t n = frames.size();
    boxes.assign(n, GpTrimBox{INT_MAX, INT_MAX, -1, -1, {0, 0, 0, 0}, {}});
    if (!n) return 0;
    // frames grouped by sample size (one kernel instantiation each): 8-bit first, then 10-bit
    std::vector<size_t> order;
    for (int g = 0; g < 2; g++)
        for (size_t i = 0; i < n; i++)
            if (frames[i].in10 == g) order.push_back(i);
    std::vector<GpTrimFrame> hf(n);
    std::vector<GpTrimBox> hb(boxes);
    for (size_t k = 0; k < n; k++) hf[k] = frames[order[k]];
    // --trim-specks: each frame's cells, two bytes each (ink, dense), in one allocation
    const bool specks = t.specks();
    size_t cellBytes = 0;
    if (specks)
        for (GpTrimFrame &f : hf) {
            f.cell = gp_speck_cell(t, f.w, f.h);
            f.gw = (f.w + f.cell - 1) / f.cell;
            f.gh = (f.h + f.cell - 1) / f.cell;
            cellBytes += 2 * (size_t)f.gw * f.gh;
        }
    GpTrimFrame *df = nullptr;
    GpTrimBox *db = nullptr;
    uint8_t *dc = nullptr;
    hipError_t e = AV1G_HIP_CHECK(av1g_hip::allocate((void **)&df, n * sizeof(GpTrimFrame), st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(av1g_hip::allocate((void **)&db, n * sizeof(GpTrimBox), st));
    if (e == hipSuccess && cellBytes) e = AV1G_HIP_CHECK(av1g_hip::allocate((void **)&dc, cellBytes, st));
    if (e == hipSuccess && dc) {
        size_t at = 0;
        for (GpTrimFrame &f : hf) {
            const size_t c = (size_t)f.gw * f.gh;
            f.ink = dc + at;
            f.dense = dc + at + c;
            at += 2 * c;
        }
    }
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemcpyAsync(df, hf.data(), n * sizeof(GpTrimFrame), hipMemcpyHostToDevice, st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemcpyAsync(db, hb.data(), n * sizeof(GpTrimBox), hipMemcpyHostToDevice, st));
    if (e == hipSuccess) {
        // 6 fuzz^2: ImageMagick's threshold on the summed squared RGB differences (k_imageops.cu)
        const float thr = (float)(6.0 * t.fuzz * t.fuzz);
        for (size_t k0 = 0; k0 < n;) {
            size_t k1 = k0;
            int maxH = 0, maxCells = 0;
            while (k1 < n && hf[k1].in10 == hf[k0].in10) {
                maxH = std::max(maxH, hf[k1].h);
                maxCells = std::max(maxCells, hf[k1].gw * hf[k1].gh);
                k1++;
            }
            if (specks) gp_launch_trim_specks(df + k0, (int)(k1 - k0), maxCells, thr, hf[k0].in10, st);
            gp_launch_trim_measure(df + k0, (int)(k1 - k0), maxH, thr, db + k0, hf[k0].in10, st, specks);
            k0 = k1;
        }
        e = av1g_hip::last(__FILE__, __LINE__);
    }
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemcpyAsync(hb.data(), db, n * sizeof(GpTrimBox), hipMemcpyDeviceToHost, st));
    if (df) AV1G_HIP_CHECK(av1g_hip::retire(df, st));
    if (db) AV1G_HIP_CHECK(av1g_hip::retire(db, st));
    if (dc) AV1G_HIP_CHECK(av1g_hip::retire(dc, st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(av1g_hip::synchronize(st));
    if (e != hipSuccess) {
        av1g_hip::last(__FILE__, __LINE__);
        err = std::string("HIP: ") + hipGetErrorString(e) + " (--trim)";
        return -1;
    }
    for (size_t k = 0; k < n; k++) boxes[order[k]] = hb[k];
    return 0;
}

int gp_trim_decide(const GpTrim &t, int w, int h, const GpTrimBox &b, int *kx, int *ky, int *kw, int *kh) {
    *kx = 0; *ky = 0; *kw = w; *kh = h;
    // ImageMagick's box: no pixel differing from a corner leaves that side at the far edge, so an image that is all
    // border colour has none (0x0)
    const int left = b.left == INT_MAX ? w : b.left, top = b.top == INT_MAX ? h : b.top;
    const int right = std::max(b.right, 0), bottom = std::max(b.bottom, 0);
    int bw = right - left + 1, bh = bottom - top + 1;
    // edges that meet: pixels differ from the corners, but no box holds them, as on an empty page split into two flat
    // colours (a blank page with a gradient across it crosses further, and stays blank)
    const bool crossed = b.left != INT_MAX && ((bw == 0 && bh > 0) || (bh == 0 && bw > 0));
    if ((b.right < 0 && b.bottom < 0 && b.left == INT_MAX) || bw <= 0 || bh <= 0) bw = bh = 0;
    const int cutW = w - bw, cutH = h - bh;
    auto share = [](int side, double pct) { return (int)std::floor(side * pct / 100.0 + 1e-9); };
    if (t.blankPct >= 0 && !crossed && (cutW > share(w, t.blankPct) || cutH > share(h, t.blankPct))) return GP_TRIM_BLANK;
    if (bw == 0 || (cutW == 0 && cutH == 0)) return GP_TRIM_WHOLE;
    if (t.limitMin >= 0 && !(share(w, t.limitMin) <= cutW && cutW <= share(w, t.limitMax) && share(h, t.limitMin) <= cutH &&
                             cutH <= share(h, t.limitMax)))
        return GP_TRIM_WHOLE;
    if (t.lightness >= 0) {
        float l[4];
        std::copy(b.light, b.light + 4, l);
        std::sort(l, l + 4);
        if (!(l[1] >= t.lightness)) return GP_TRIM_WHOLE;   // the second-darkest corner: 3 of 4 are at least that light
    }
    const int m = t.marginPx > 0 ? t.marginPx : share(std::min(w, h), t.marginPct);
    *kx = std::max(0, left - m);
    *ky = std::max(0, top - m);
    *kw = std::min(w, left + bw + m) - *kx;
    *kh = std::min(h, top + bh + m) - *ky;
    return *kw == w && *kh == h ? GP_TRIM_WHOLE : GP_TRIM_CUT;
}

int gp_chroma_measure(const std::vector<GpTrimFrame> &frames, hipStream_t st, std::vector<GpChroma> &out, std::string &err) {
    const size_t n = frames.size();
    out.assign(n, GpChroma{});
    if (!n) return 0;
    std::vector<size_t> order;
    order.reserve(n);
    for (int g = 0; g < 2; g++)
        for (size_t i = 0; i < n; i++)
            if (frames[i].in10 == g) order.push_back(i);
    std::vector<GpTrimFrame> hf(n);
    for (size_t k = 0; k < n; k++) hf[k] = frames[order[k]];
    const size_t histBytes = n * 256 * sizeof(unsigned long long);
    std::vector<unsigned long long> hHist(n * 256, 0);
    GpTrimFrame *df = nullptr;
    unsigned long long *dHist = nullptr;
    hipError_t e = AV1G_HIP_CHECK(av1g_hip::allocate((void **)&df, n * sizeof(GpTrimFrame), st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(av1g_hip::allocate((void **)&dHist, histBytes, st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemcpyAsync(df, hf.data(), n * sizeof(GpTrimFrame), hipMemcpyHostToDevice, st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemsetAsync(dHist, 0, histBytes, st));
    if (e == hipSuccess) {
        for (size_t k0 = 0; k0 < n;) {
            size_t k1 = k0;
            int maxH = 0;
            while (k1 < n && hf[k1].in10 == hf[k0].in10) {
                maxH = std::max(maxH, hf[k1].h);
                k1++;
            }
            gp_launch_chroma_hist(df + k0, (int)(k1 - k0), maxH, dHist + k0 * 256, hf[k0].in10, st);
            k0 = k1;
        }
        e = av1g_hip::last(__FILE__, __LINE__);
    }
    if (e == hipSuccess) e = AV1G_HIP_CHECK(hipMemcpyAsync(hHist.data(), dHist, histBytes, hipMemcpyDeviceToHost, st));
    if (df) AV1G_HIP_CHECK(av1g_hip::retire(df, st));
    if (dHist) AV1G_HIP_CHECK(av1g_hip::retire(dHist, st));
    if (e == hipSuccess) e = AV1G_HIP_CHECK(av1g_hip::synchronize(st));
    if (e != hipSuccess) {
        av1g_hip::last(__FILE__, __LINE__);
        err = std::string("HIP: ") + hipGetErrorString(e) + " (--identify-chroma)";
        return -1;
    }
    for (size_t k = 0; k < n; k++) {
        const unsigned long long *h = &hHist[k * 256];
        unsigned long long total = 0;
        int cmax = 0;
        for (int c = 0; c < 256; c++) {
            total += h[c];
            if (h[c] > 0) cmax = c;
        }
        int cp99 = 0;
        if (total > 0) {
            const unsigned long long target = (99ull * total + 99ull) / 100ull;
            unsigned long long cum = 0;
            for (int c = 0; c < 256; c++) {
                cum += h[c];
                if (cum >= target) { cp99 = c; break; }
            }
        }
        out[order[k]] = GpChroma{cp99, cmax};
    }
    return 0;
}
