#if defined(AV1GPU_USE_HIP)
#include "imageops_hip.h"
#else
// ImageMagick-style operations on the decoded planes, on the GPU, before the encode (front ends: --trim and its
// options).  Host side in imageops.cpp, kernels in k_imageops.cu.
#ifndef GP_IMAGEOPS_H
#define GP_IMAGEOPS_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <string>
#include <vector>

// --trim: ImageMagick's -trim (with -fuzz), and the conditions under which a trim is kept.
struct GpTrim {
    bool on = false;
    double fuzz = 0;            // --fuzz as a fraction of the largest colour distance (ImageMagick: 10% = 0.10)
    int marginPx = 0;           // --trim-margin N: pixels of the border kept around what the trim keeps ...
    double marginPct = 0;       // ... or N%: percent of the shorter side (floor)
    double limitMin = -1;       // --trim-limits MIN%,MAX%: a trim is kept only when it removes MIN..MAX percent of the
    double limitMax = -1;       //   width and MIN..MAX percent of the height (floor of each); -1: no limits
    double lightness = -1;      // --trim-lightness L: kept only when 3 of the 4 corners have HSL lightness >= L percent
    double blankPct = -1;       // --skip-blank P: an image whose trim removes more than P percent of its width or height
                                //   is not encoded (-1: such an image is encoded whole)
    int speckPx = 0;            // --trim-specks N: the speck filter's cells are N x N pixels (N%: percent of the shorter
    double speckPct = 0;        //   side); isolated marks of a few cells do not hold the trim out.  0: off
    bool specks() const { return speckPx > 0 || speckPct > 0; }
    bool guarded() const { return limitMin >= 0 || lightness >= 0; }
};

// What the trim measured on one frame (inside its crop window, window coordinates): the bounding box of the pixels
// that differ from the corner colours as ImageMagick's GetImageBoundingBox finds it (left / top: first pixel differing
// from the top-left corner, right: last differing from the top-right, bottom: last differing from the bottom-left, or
// from the bottom-right left of the right edge; left = INT_MAX: none differ), compared as the decoder's whole RGB
// samples, and the four corners' HSL lightness in percent (top-left, top-right, bottom-left, bottom-right).
struct GpTrimBox {
    int left, top, right, bottom;
    float light[4];
    float rgb[4][3];            // the corners' RGB (0..1), same order (--identify)
};

// What the front ends do with a frame after --trim: encode it whole, encode the trimmed crop, or skip it (blank).
enum GpTrimVerdict { GP_TRIM_WHOLE = 0, GP_TRIM_CUT = 1, GP_TRIM_BLANK = 2 };

// Option values.  fuzz: "N%" (percent of the largest distance) or "N" (ImageMagick Q16 units, 0..65535); margin: "N"
// pixels or "N%"; limits: "MIN%,MAX%" (the % signs optional); lightness and blank: a percentage 0..100.  false: *why.
bool gp_parse_fuzz(const char *v, GpTrim &t, std::string *why = nullptr);
bool gp_parse_trim_margin(const char *v, GpTrim &t, std::string *why = nullptr);
bool gp_parse_trim_limits(const char *v, GpTrim &t, std::string *why = nullptr);
bool gp_parse_percent(const char *v, double *pct, std::string *why = nullptr);
// --trim-specks: "N" pixels (1..1024) or "N%" of the shorter side (0 < N <= 10)
bool gp_parse_trim_specks(const char *v, GpTrim &t, std::string *why = nullptr);
// --trim-specks: the side of the square cells the speck filter works in, for a w x h window (pixels, at least 1)
int gp_speck_cell(const GpTrim &t, int w, int h);

// One frame for the measurement: its planes as the encoder takes them (GpFrameIn's layout), the window to measure in
// (luma pixels; the whole frame without a crop), how to read RGB from the planes, and its alpha plane (may be NULL).
struct GpTrimFrame {
    const void *p[3];
    int pitch[3];
    int mono, yuv444, in10;
    int cw, ch;                 // 4:2:0: size of the chroma planes without their padding
    int up;                     // 4:2:0: read chroma upsampled as libjpeg-turbo does (a 4:2:0 JPEG's own chroma), else
                                //   the sample covering the pixel (PNG / WebP planes: av1gpu's 2x2 mean)
    int matrix;                 // 0: BT.601 full-range YCbCr (lossy planes), 1: identity / GBR, 2: YCgCo-Re (lossless)
    float scale;                // RGB = samples / scale (255 or 1023; YCgCo-Re: 255)
    int x0, y0, w, h;           // window
    const void *alpha;
    int apitch;
    // --trim-specks (k_speck_*): the window cut into cells of cell x cell pixels, gw x gh of them (row by row); ink NULL:
    // off.  ink: bit k, the cell has a pixel that differs from corner k (k_speck_cells); bit 4 + k, that ink counts for
    // the trim (k_speck_keep).  dense: bit k, ink of corner k is dense around the cell (k_speck_dense)
    uint8_t *ink;
    uint8_t *dense;
    int cell, gw, gh;
};

// Measure frames[i] (one launch for all of them, on st, then a wait for st): boxes[i].
int gp_trim_measure(const std::vector<GpTrimFrame> &frames, const GpTrim &t, cudaStream_t st, std::vector<GpTrimBox> &boxes,
                    std::string &err);
// The verdict for a w x h window whose measurement is b, and with GP_TRIM_CUT the kept rectangle (window coordinates,
// the margin added and clipped to the window).
int gp_trim_decide(const GpTrim &t, int w, int h, const GpTrimBox &b, int *kx, int *ky, int *kw, int *kh);

// --identify-chroma: 99th-percentile and maximum RGB pixel chroma max(R, G, B) - min(R, G, B), scaled to 0..255.
struct GpChroma {
    int p99 = 0;
    int max = 0;
};
// Measure each frame's chroma histogram on st (one launch per bit depth, then a wait for st) and derive p99 / max.
int gp_chroma_measure(const std::vector<GpTrimFrame> &frames, cudaStream_t st, std::vector<GpChroma> &out, std::string &err);

// --grayscale METHOD / --colorspace Gray (= Rec709Luma): ImageMagick's -grayscale methods, on the gamma-encoded RGB.
enum GpGray { GP_GRAY_NONE = 0, GP_GRAY_REC601, GP_GRAY_REC709, GP_GRAY_AVERAGE, GP_GRAY_BRIGHTNESS, GP_GRAY_LIGHTNESS, GP_GRAY_RMS };
// "Rec601Luma", "Rec709Luma", "Average", "Brightness", "Lightness", "RMS" (any case) -> GpGray; 0: unknown
int gp_parse_gray(const char *v);

// --auto-level, --level, --gamma, --negate: ImageMagick's tone operators, per gamma-encoded RGB channel, in this order.
struct GpTone {
    bool autoLevel = false;     // stretch the image's smallest..largest R, G or B sample to 0..1 (ImageMagick: channels synced)
    bool level = false;         // --level B,W[,G]: ((v - B) / (W - B)) ^ (1 / G), fractions of the largest sample
    double black = 0, white = 1, levelGamma = 1;
    double gamma = 1;           // --gamma G: v ^ (1 / G)
    bool negate = false;        // --negate: 1 - v
    // after these, in this order:
    bool bc = false;            // --brightness-contrast BxC: ImageMagick 7.1.2's (gp_tone_map)
    double brightness = 0, contrast = 0;
    double sigContrast = 0;     // --sigmoidal-contrast CxM%: ImageMagick's scaled sigmoid of contrast C (0: off) around
    double sigMid = 0.5;        //   the mid-point M (fraction)
    bool modulate = false;      // --modulate B[,S[,H]]: lightness, saturation (percent) and hue (percent of half a turn
    double modB = 100, modS = 100, modH = 100;   // from 100) in HSL, as ImageMagick's -modulate
    bool extra() const { return bc || sigContrast > 0 || modulate; }
    bool on() const { return autoLevel || level || gamma != 1 || negate || extra(); }
};
// what the kernel applies to each channel: v = clamp(v * s + o, 0, 1) ^ e, then 1 - v with negate; then, with extra,
// clamp((v - bcO) * bcS + 0.5, 0, 1) (bc), the scaled sigmoid (sigA > 0) and the HSL modulation (mod) on the pixel
struct GpToneMap {
    float s, o, e;
    int negate;
    int extra;
    int bc;
    float bcS, bcO;
    float sigA, sigB, sig0, sig1;   // contrast, mid-point, sigmoid(0), sigmoid(1)
    int mod;
    float modB, modS, modH;          // lightness and saturation factors, hue shift in turns
};
// "B[%][,W[%]][,G]" (also x as the separator; plain numbers in Q16 units, 0..65535; W defaults to 100% - B)
bool gp_parse_level(const char *v, GpTone &t, std::string *why = nullptr);
// "B[xC]" (percent, -100..100; also with % signs or a comma)
bool gp_parse_brightness_contrast(const char *v, GpTone &t, std::string *why = nullptr);
// "C[xM[%]]" (C: 0..100 contrast; M: mid-point in Q16 units, or percent with %; default 50%)
bool gp_parse_sigmoidal(const char *v, GpTone &t, std::string *why = nullptr);
// "B[,S[,H]]" (percent; also x as the separator)
bool gp_parse_modulate(const char *v, GpTone &t, std::string *why = nullptr);
// the map for t, with --auto-level's measured range lo..hi (0..1)
GpToneMap gp_tone_map(const GpTone &t, float lo = 0.f, float hi = 1.f);

// kernels (k_imageops.cu).  in10: the frames' samples are uint16_t (all n frames of one launch alike); dBoxes must
// hold left = top = INT_MAX, right = bottom = -1 before the launch
void gp_launch_trim_measure(const GpTrimFrame *dFrames, int n, int maxH, float thr, GpTrimBox *dBoxes, int in10, cudaStream_t st,
                            bool specks = false);
// --trim-specks: the frames' cells (dFrames[i].ink / dense, see GpTrimFrame) filled, before gp_launch_trim_measure,
// which then counts a pixel's difference from corner k only where its cell keeps bit k.  maxCells: the most cells of
// any frame
void gp_launch_trim_specks(const GpTrimFrame *dFrames, int n, int maxCells, float thr, int in10, cudaStream_t st);
// the speck filter's rule (k_speck_dense / k_speck_keep): ink is dense in a cell when at least kSpeckDense of the
// (2 kSpeckReach + 1)^2 cells around it hold ink, and a cell's ink counts when a dense cell is within kSpeckReach cells
constexpr int kSpeckReach = 3;
constexpr int kSpeckDense = 6;
// --auto-level: atomicMin / atomicMax of the float bits of f's R, G, B samples in its window into dRange[0] / [1]
void gp_launch_tone_range(const GpTrimFrame &f, int *dRange, cudaStream_t st);
// m applied to f's planes (aw x ah luma samples), luma in place; the chroma read from f.p[1], f.p[2] and written to du, dv
// (with f.up they can't be the same planes: k_tone reads neighbouring samples)
void gp_launch_tone(const GpTrimFrame &f, int aw, int ah, const GpToneMap &m, void *du, void *dv, cudaStream_t st);
// f's Y plane (aw x ah samples) replaced by the gray of each pixel (window fields of f unused)
void gp_launch_gray(const GpTrimFrame &f, int aw, int ah, int method, cudaStream_t st);
// --identify-chroma: 256-bin histogram of RGB pixel chroma (0..255) for each of the n frames into dHist[i * 256 + bin]
// (dHist must be zeroed before the launch; all n frames of one launch share in10)
void gp_launch_chroma_hist(const GpTrimFrame *dFrames, int n, int maxH, unsigned long long *dHist, int in10, cudaStream_t st);

#endif

#endif
