// AVX2/FMA kernels for the hot CPU loops.
//
// They live in their own translation unit because MSVC has no per-function
// target attribute: the ISA is enabled for this file only (see CMakeLists.txt)
// and every entry point is called behind simd::available(). GCC and Clang
// compile the same code with -mavx2 -mfma, so Linux and Windows run one
// implementation while the scalar fallbacks stay the generic baseline.
#include "internal.hpp"
#include "simd.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

namespace ff {
namespace simd {

namespace {

// ---- BGR <-> planar float ------------------------------------------------

// Eight interleaved BGR pixels (24 bytes, read as 16 + 8 so no load leaves the
// row) -> three float vectors. pshufb gathers each channel into the low bytes
// of a register and cvtepu8_epi32 widens it.
inline void load_bgr8(const uint8_t* src, __m256& vb, __m256& vg, __m256& vr) {
    const __m128i mb0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mb1 = _mm_setr_epi8(2, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg1 = _mm_setr_epi8(0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr1 = _mm_setr_epi8(1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 16));
    const __m128i b8 = _mm_or_si128(_mm_shuffle_epi8(lo, mb0),
                                    _mm_slli_si128(_mm_shuffle_epi8(hi, mb1), 6));
    const __m128i g8 = _mm_or_si128(_mm_shuffle_epi8(lo, mg0),
                                    _mm_slli_si128(_mm_shuffle_epi8(hi, mg1), 5));
    const __m128i r8 = _mm_or_si128(_mm_shuffle_epi8(lo, mr0),
                                    _mm_slli_si128(_mm_shuffle_epi8(hi, mr1), 5));
    vb = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
    vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
    vr = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r8));
}

// Eight 0..255 int32 lanes -> eight packed bytes.
inline __m128i pack_byte8(__m256i v) {
    const __m256i pick = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i s = _mm256_shuffle_epi8(v, pick);
    return _mm_unpacklo_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// Rounds like lround for inputs already known to be in [0, 255]: floor plus one
// when the fraction reaches a half, so halves go away from zero. The fraction
// y - floor(y) is exact at these magnitudes, which keeps the result
// bit-identical to the scalar loop.
inline __m256i round_to_int(__m256 y) {
    const __m256 fl = _mm256_floor_ps(y);
    const __m256 fr = _mm256_sub_ps(y, fl);
    const __m256 half = _mm256_cmp_ps(fr, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const __m256 up = _mm256_and_ps(half, _mm256_set1_ps(1.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(fl, up));
}

// Eight bytes per channel -> 24 interleaved BGR bytes, written as a 16-byte
// store plus an 8-byte store: bytes 0-15 hold pixels 0-4 and the blue byte of
// pixel 5, the rest are pixels 6-7.
inline void store_bgr8(uint8_t* dst, __m128i b8, __m128i g8, __m128i r8) {
    const __m128i mb_lo =
        _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i mg_lo =
        _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i mr_lo =
        _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
    const __m128i mb_hi =
        _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg_hi =
        _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr_hi =
        _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i lo = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(b8, mb_lo), _mm_shuffle_epi8(g8, mg_lo)),
        _mm_shuffle_epi8(r8, mr_lo));
    const __m128i hi = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(b8, mb_hi), _mm_shuffle_epi8(g8, mg_hi)),
        _mm_shuffle_epi8(r8, mr_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), lo);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 16), hi);
}

// cvRound plus the clamp from saturate_cast<uint8_t>.
inline __m256i to_byte(__m256 v) {
    const __m256i i = _mm256_cvtps_epi32(v);
    return _mm256_min_epi32(_mm256_set1_epi32(255),
                            _mm256_max_epi32(_mm256_setzero_si256(), i));
}

template <int kMode>
void planes_to_bgr_impl(const float* planes, int w, int h, uint8_t* out, int stride) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 k127 = _mm256_set1_ps(127.5f);
    const __m256 k255 = _mm256_set1_ps(255.0f);

    for (int y = 0; y < h; ++y) {
        uint8_t* row = out + static_cast<size_t>(y) * stride;
        const size_t base = static_cast<size_t>(y) * w;
        int x = 0;
        for (; x + 8 <= w; x += 8) {
            __m256 r = _mm256_loadu_ps(planes + base + x);
            __m256 g = _mm256_loadu_ps(planes + plane + base + x);
            __m256 b = _mm256_loadu_ps(planes + plane * 2 + base + x);
            __m256i ir, ig, ib;
            if (kMode == 0) {
                const __m256 neg = _mm256_set1_ps(-1.0f);
                r = _mm256_min_ps(one, _mm256_max_ps(neg, r));
                g = _mm256_min_ps(one, _mm256_max_ps(neg, g));
                b = _mm256_min_ps(one, _mm256_max_ps(neg, b));
                ir = round_to_int(_mm256_mul_ps(_mm256_add_ps(r, one), k127));
                ig = round_to_int(_mm256_mul_ps(_mm256_add_ps(g, one), k127));
                ib = round_to_int(_mm256_mul_ps(_mm256_add_ps(b, one), k127));
            } else {
                r = _mm256_min_ps(k255, _mm256_max_ps(zero, _mm256_mul_ps(r, k255)));
                g = _mm256_min_ps(k255, _mm256_max_ps(zero, _mm256_mul_ps(g, k255)));
                b = _mm256_min_ps(k255, _mm256_max_ps(zero, _mm256_mul_ps(b, k255)));
                ir = _mm256_cvttps_epi32(r);
                ig = _mm256_cvttps_epi32(g);
                ib = _mm256_cvttps_epi32(b);
            }
            store_bgr8(row + static_cast<size_t>(x) * 3, pack_byte8(ib), pack_byte8(ig),
                       pack_byte8(ir));
        }
        for (; x < w; ++x) {
            uint8_t* px = row + static_cast<size_t>(x) * 3;
            if (kMode == 0) {
                const float r = std::min(1.0f, std::max(-1.0f, planes[base + x]));
                const float g = std::min(1.0f, std::max(-1.0f, planes[plane + base + x]));
                const float b = std::min(1.0f, std::max(-1.0f, planes[plane * 2 + base + x]));
                px[0] = static_cast<uint8_t>(std::lround((b + 1.0f) * 127.5f));
                px[1] = static_cast<uint8_t>(std::lround((g + 1.0f) * 127.5f));
                px[2] = static_cast<uint8_t>(std::lround((r + 1.0f) * 127.5f));
            } else {
                px[0] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, planes[plane * 2 + base + x] * 255.0f)));
                px[1] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, planes[plane + base + x] * 255.0f)));
                px[2] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, planes[base + x] * 255.0f)));
            }
        }
    }
}

// ---- Retouch blend -------------------------------------------------------

// Eight bytes as eight float alphas.
inline __m256 load8_u8_as_f32(const uint8_t* p) {
    return _mm256_cvtepi32_ps(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

inline void store8_f32_as_u8(uint8_t* p, __m256 v) {
    const __m256i iv = _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5f)));
    const __m128i lo = _mm256_castsi256_si128(iv);
    const __m128i hi = _mm256_extracti128_si256(iv, 1);
    const __m128i p16 = _mm_packus_epi32(lo, hi);
    const __m128i p8 = _mm_packus_epi16(p16, p16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), p8);
}

} // namespace

// ---- Entry points --------------------------------------------------------

void to_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h, float mean,
                  float scale, float* out) {
    const float inv = 1.0f / scale;
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    float* r_plane = out;
    float* g_plane = out + plane;
    float* b_plane = out + plane * 2;
    const __m256 mean_v = _mm256_set1_ps(mean);
    const __m256 inv_v = _mm256_set1_ps(inv);

    for (int row = 0; row < h; ++row) {
        const uint8_t* p = bgr.ptr<uint8_t>(y + row) + static_cast<size_t>(x) * 3;
        float* rr = r_plane + static_cast<size_t>(row) * w;
        float* gr = g_plane + static_cast<size_t>(row) * w;
        float* br = b_plane + static_cast<size_t>(row) * w;
        int col = 0;
        for (; col + 8 <= w; col += 8, p += 24) {
            __m256 vb, vg, vr;
            load_bgr8(p, vb, vg, vr);
            _mm256_storeu_ps(br + col, _mm256_mul_ps(_mm256_sub_ps(vb, mean_v), inv_v));
            _mm256_storeu_ps(gr + col, _mm256_mul_ps(_mm256_sub_ps(vg, mean_v), inv_v));
            _mm256_storeu_ps(rr + col, _mm256_mul_ps(_mm256_sub_ps(vr, mean_v), inv_v));
        }
        for (; col < w; ++col, p += 3) {
            const float b = p[0], g = p[1], r = p[2];
            rr[col] = (r - mean) * inv;
            gr[col] = (g - mean) * inv;
            br[col] = (b - mean) * inv;
        }
    }
}

void planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
                   int stride) {
    if (mode == 0) {
        planes_to_bgr_impl<0>(planes, w, h, out, stride);
    } else {
        planes_to_bgr_impl<1>(planes, w, h, out, stride);
    }
}

// Same blend as blend_rect_scalar, eight pixels per iteration. The mask stays a
// single float stream and the patch and canvas are read straight from their
// bytes, so no float copy of the rectangle is needed. Stage one is kept as a
// separate multiply and add (this file is built with -ffp-contract=off), while
// stage two uses one explicit FMA exactly like the scalar fallback.
void blend_rect(const float* mask, const uint8_t* patch, uint8_t* canvas, int w,
                int h, float blend, int mask_stride, int patch_stride,
                int canvas_stride) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 vblend = _mm256_set1_ps(blend);
    const __m256 vinv_blend = _mm256_set1_ps(1.0f - blend);
    const bool with_blend = blend < 0.999f;

    for (int y = 0; y < h; ++y) {
        const float* mrow = reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(mask) + static_cast<size_t>(y) * mask_stride);
        const uint8_t* prow = patch + static_cast<size_t>(y) * patch_stride;
        uint8_t* crow = canvas + static_cast<size_t>(y) * canvas_stride;
        int x = 0;
        for (; x + 8 <= w; x += 8) {
            const __m256 vm = _mm256_loadu_ps(mrow + x);
            const __m256 vinv = _mm256_sub_ps(one, vm);
            __m256 pb, pg, pr, cb, cg, cr;
            load_bgr8(prow + static_cast<size_t>(x) * 3, pb, pg, pr);
            load_bgr8(crow + static_cast<size_t>(x) * 3, cb, cg, cr);
            __m256 vb = _mm256_add_ps(_mm256_mul_ps(vm, pb), _mm256_mul_ps(vinv, cb));
            __m256 vg = _mm256_add_ps(_mm256_mul_ps(vm, pg), _mm256_mul_ps(vinv, cg));
            __m256 vr = _mm256_add_ps(_mm256_mul_ps(vm, pr), _mm256_mul_ps(vinv, cr));
            if (with_blend) {
                vb = _mm256_fmadd_ps(vb, vblend, _mm256_mul_ps(cb, vinv_blend));
                vg = _mm256_fmadd_ps(vg, vblend, _mm256_mul_ps(cg, vinv_blend));
                vr = _mm256_fmadd_ps(vr, vblend, _mm256_mul_ps(cr, vinv_blend));
            }
            store_bgr8(crow + static_cast<size_t>(x) * 3, pack_byte8(to_byte(vb)),
                       pack_byte8(to_byte(vg)), pack_byte8(to_byte(vr)));
        }
        if (x < w) {
            blend_rect_scalar(mrow + x, prow + static_cast<size_t>(x) * 3,
                              crow + static_cast<size_t>(x) * 3, w - x, 1, blend, 0, 0, 0);
        }
    }
}

// Same-size 8-bit mask blend over interleaved BGR. Eight pixels per iteration:
// the mask bytes become eight alpha floats, then three permutes expand them to
// the 24 interleaved channels (RGB of each pixel repeats its alpha).
void blend_mask_same_size(uint8_t* dst, const uint8_t* src, const uint8_t* mask,
                          int width, int height) {
    const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256i idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    const __m256i idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    const __m256i idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);

    for (int y = 0; y < height; ++y) {
        const size_t row = static_cast<size_t>(y) * width;
        uint8_t* drow = dst + row * 3;
        const uint8_t* srow = src + row * 3;
        const uint8_t* mrow = mask + row;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            const __m128i mb =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mrow + x));
            if (_mm_testz_si128(mb, mb)) continue;  // untouched area: keep dst
            const __m256 af = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mb)), inv255);
            uint8_t* d = drow + static_cast<size_t>(x) * 3;
            const uint8_t* s = srow + static_cast<size_t>(x) * 3;

            const __m256 a0 = _mm256_permutevar8x32_ps(af, idx0);
            const __m256 a1 = _mm256_permutevar8x32_ps(af, idx1);
            const __m256 a2 = _mm256_permutevar8x32_ps(af, idx2);

            const __m256 o0 = _mm256_fmadd_ps(load8_u8_as_f32(s + 0), a0,
                                              _mm256_mul_ps(load8_u8_as_f32(d + 0),
                                                           _mm256_sub_ps(one, a0)));
            const __m256 o1 = _mm256_fmadd_ps(load8_u8_as_f32(s + 8), a1,
                                              _mm256_mul_ps(load8_u8_as_f32(d + 8),
                                                           _mm256_sub_ps(one, a1)));
            const __m256 o2 = _mm256_fmadd_ps(load8_u8_as_f32(s + 16), a2,
                                              _mm256_mul_ps(load8_u8_as_f32(d + 16),
                                                           _mm256_sub_ps(one, a2)));
            store8_f32_as_u8(d + 0, o0);
            store8_f32_as_u8(d + 8, o1);
            store8_f32_as_u8(d + 16, o2);
        }
        for (; x < width; ++x) {
            const float a = static_cast<float>(mrow[x]) * (1.0f / 255.0f);
            if (a <= 0.0001f) continue;
            const float ia = 1.0f - a;
            uint8_t* d = drow + static_cast<size_t>(x) * 3;
            const uint8_t* s = srow + static_cast<size_t>(x) * 3;
            for (int c = 0; c < 3; ++c) {
                d[c] = static_cast<uint8_t>(
                    static_cast<float>(d[c]) * ia + static_cast<float>(s[c]) * a + 0.5f);
            }
        }
    }
}

// Out-of-place counterpart: eight pixels per iteration, three permutes expand
// the eight alphas to the 24 interleaved channels. Reads base instead of dst,
// so it can write a separate buffer.
void blend_row_out(uint8_t* dst, const uint8_t* base, const uint8_t* orig,
                   const uint8_t* mask, int w) {
    const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256i idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    const __m256i idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    const __m256i idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m128i mb =
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mask + x));
        const __m256 af = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mb)), inv255);
        uint8_t* d = dst + static_cast<size_t>(x) * 3;
        const uint8_t* b = base + static_cast<size_t>(x) * 3;
        const uint8_t* s = orig + static_cast<size_t>(x) * 3;
        const __m256 a0 = _mm256_permutevar8x32_ps(af, idx0);
        const __m256 a1 = _mm256_permutevar8x32_ps(af, idx1);
        const __m256 a2 = _mm256_permutevar8x32_ps(af, idx2);
        const __m256 o0 = _mm256_fmadd_ps(load8_u8_as_f32(s + 0), a0,
                                          _mm256_mul_ps(load8_u8_as_f32(b + 0),
                                                        _mm256_sub_ps(one, a0)));
        const __m256 o1 = _mm256_fmadd_ps(load8_u8_as_f32(s + 8), a1,
                                          _mm256_mul_ps(load8_u8_as_f32(b + 8),
                                                        _mm256_sub_ps(one, a1)));
        const __m256 o2 = _mm256_fmadd_ps(load8_u8_as_f32(s + 16), a2,
                                          _mm256_mul_ps(load8_u8_as_f32(b + 16),
                                                        _mm256_sub_ps(one, a2)));
        store8_f32_as_u8(d + 0, o0);
        store8_f32_as_u8(d + 8, o1);
        store8_f32_as_u8(d + 16, o2);
    }
    for (; x < w; ++x) {
        const float a = static_cast<float>(mask[x]) * (1.0f / 255.0f);
        const float ia = 1.0f - a;
        uint8_t* d = dst + static_cast<size_t>(x) * 3;
        const uint8_t* b = base + static_cast<size_t>(x) * 3;
        const uint8_t* s = orig + static_cast<size_t>(x) * 3;
        for (int c = 0; c < 3; ++c) {
            d[c] = static_cast<uint8_t>(
                static_cast<float>(b[c]) * ia + static_cast<float>(s[c]) * a + 0.5f);
        }
    }
}

} // namespace simd
} // namespace ff
