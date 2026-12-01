#include "internal.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define FF_ALIGN_X86 1
#include <immintrin.h>
#else
#define FF_ALIGN_X86 0
#endif

namespace ff {

cv::Mat wrap_bgr(const uint8_t* data, int width, int height, int stride) {
    if (stride <= 0) stride = width * 3;
    return cv::Mat(height, width, CV_8UC3, const_cast<uint8_t*>(data),
                   static_cast<size_t>(stride));
}

// ---------------------------------------------------------------------------
// Umeyama similarity fit, matching skimage.transform.SimilarityTransform
// ---------------------------------------------------------------------------

static cv::Mat umeyama(const cv::Mat& src, const cv::Mat& dst) {
    const int num = src.rows;
    const int dim = 2;

    cv::Mat src_mean, dst_mean;
    cv::reduce(src, src_mean, 0, cv::REDUCE_AVG);
    cv::reduce(dst, dst_mean, 0, cv::REDUCE_AVG);
    cv::Mat src_d = src - cv::repeat(src_mean, num, 1);
    cv::Mat dst_d = dst - cv::repeat(dst_mean, num, 1);

    cv::Mat A = (dst_d.t() * src_d) / static_cast<double>(num);

    cv::Mat d = cv::Mat::ones(dim, 1, CV_64F);
    if (cv::determinant(A) < 0.0) d.at<double>(dim - 1, 0) = -1.0;

    cv::Mat w, u, vt;
    cv::SVD::compute(A, w, u, vt);

    // Numerical rank, same idea as numpy.linalg.matrix_rank.
    const double tol = w.at<double>(0) * std::max(2, 2) * 2.220446049250313e-16;
    int rank = 0;
    for (int i = 0; i < dim; ++i)
        if (w.at<double>(i) > tol) ++rank;

    cv::Mat R = cv::Mat::eye(dim, dim, CV_64F);
    if (rank == 0) {
        return cv::Mat::zeros(2, 3, CV_64F);
    } else if (rank == dim - 1) {
        if (cv::determinant(u) * cv::determinant(vt) > 0.0) {
            R = u * vt;
        } else {
            const double s = d.at<double>(dim - 1, 0);
            d.at<double>(dim - 1, 0) = -1.0;
            R = u * cv::Mat::diag(d) * vt;
            d.at<double>(dim - 1, 0) = s;
        }
    } else {
        R = u * cv::Mat::diag(d) * vt;
    }

    const double vsum = cv::sum(src_d.mul(src_d))[0] / static_cast<double>(num);
    const double dot = w.at<double>(0) * d.at<double>(0, 0) +
                       w.at<double>(1) * d.at<double>(1, 0);
    const double scale = (vsum > 0.0) ? dot / vsum : 1.0;

    // T[:dim, dim] = dst_mean - scale * (R @ src_mean)
    cv::Mat t = dst_mean.t() - scale * (R * src_mean.t());

    cv::Mat M(2, 3, CV_64F);
    cv::Mat R2 = M(cv::Rect(0, 0, 2, 2));
    R.convertTo(R2, CV_64F, scale);
    t.copyTo(M.col(2));
    return M;
}

cv::Mat arcface_matrix(const float kps[10], int size) {
    static const double tmpl[5][2] = {
        {38.2946, 51.6963}, {73.5318, 51.5014}, {56.0252, 71.7366},
        {41.5493, 92.3655}, {70.7299, 92.2041}};

    double ratio, diff_x;
    if (size % 112 == 0) {
        ratio = static_cast<double>(size) / 112.0;
        diff_x = 0.0;
    } else {
        ratio = static_cast<double>(size) / 128.0;
        diff_x = 8.0 * ratio;
    }

    cv::Mat src(5, 2, CV_64F), dst(5, 2, CV_64F);
    for (int i = 0; i < 5; ++i) {
        src.at<double>(i, 0) = kps[i * 2 + 0];
        src.at<double>(i, 1) = kps[i * 2 + 1];
        dst.at<double>(i, 0) = tmpl[i][0] * ratio + diff_x;
        dst.at<double>(i, 1) = tmpl[i][1] * ratio;
    }
    return umeyama(src, dst);
}

cv::Mat template_matrix(const float kps[10], const float tmpl[10], int width, int height) {
    cv::Mat src(5, 2, CV_32F), dst(5, 2, CV_32F);
    for (int i = 0; i < 5; ++i) {
        src.at<float>(i, 0) = kps[i * 2 + 0];
        src.at<float>(i, 1) = kps[i * 2 + 1];
        dst.at<float>(i, 0) = tmpl[i * 2 + 0] * static_cast<float>(width);
        dst.at<float>(i, 1) = tmpl[i * 2 + 1] * static_cast<float>(height);
    }
    cv::Mat m = cv::estimateAffinePartial2D(src, dst, cv::noArray(), cv::RANSAC, 100.0);
    if (m.empty()) m = arcface_matrix(kps, std::max(width, height));
    return m;
}

cv::Mat warp_face(const cv::Mat& image, const cv::Mat& matrix, int size,
                  int interpolation, int border_mode) {
    cv::Mat out;
    cv::warpAffine(image, out, matrix, cv::Size(size, size), interpolation,
                   border_mode, cv::Scalar(0, 0, 0));
    return out;
}

namespace {

#if FF_ALIGN_X86 && (defined(__GNUC__) || defined(__clang__))

bool have_avx2_blob() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}

// BGR interleaved -> planar float NCHW, eight pixels per iteration. Two exact
// loads per block (16 + 8 bytes) avoid reading past the row: the first covers
// whole pixels 0-4 plus part of 5, the second finishes pixel 5 and covers 6-7.
// Shuffles gather each channel into one 8-byte group, widen to int32, then
// subtract and scale with separate ops so the result is bit-identical to the
// scalar loop (no FMA contraction; target("avx2") does not enable FMA).
__attribute__((target("avx2")))
void to_blob_rect_avx2(const cv::Mat& bgr, int x, int y, int w, int h,
                       float mean, float scale, float* out) {
    const float inv = 1.0f / scale;
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    float* r_plane = out;
    float* g_plane = out + plane;
    float* b_plane = out + plane * 2;
    const __m256 mean_v = _mm256_set1_ps(mean);
    const __m256 inv_v = _mm256_set1_ps(inv);

    const __m128i mb0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mb1 = _mm_setr_epi8(2, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg1 = _mm_setr_epi8(0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr1 = _mm_setr_epi8(1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    for (int row = 0; row < h; ++row) {
        const uint8_t* p = bgr.ptr<uint8_t>(y + row) + static_cast<size_t>(x) * 3;
        float* rr = r_plane + static_cast<size_t>(row) * w;
        float* gr = g_plane + static_cast<size_t>(row) * w;
        float* br = b_plane + static_cast<size_t>(row) * w;
        int col = 0;
        for (; col + 8 <= w; col += 8, p += 24) {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 16));
            const __m128i b8 = _mm_or_si128(_mm_shuffle_epi8(lo, mb0),
                                            _mm_slli_si128(_mm_shuffle_epi8(hi, mb1), 6));
            const __m128i g8 = _mm_or_si128(_mm_shuffle_epi8(lo, mg0),
                                            _mm_slli_si128(_mm_shuffle_epi8(hi, mg1), 5));
            const __m128i r8 = _mm_or_si128(_mm_shuffle_epi8(lo, mr0),
                                            _mm_slli_si128(_mm_shuffle_epi8(hi, mr1), 5));
            const __m256 vb = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8)), mean_v), inv_v);
            const __m256 vg = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8)), mean_v), inv_v);
            const __m256 vr = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r8)), mean_v), inv_v);
            _mm256_storeu_ps(br + col, vb);
            _mm256_storeu_ps(gr + col, vg);
            _mm256_storeu_ps(rr + col, vr);
        }
        for (; col < w; ++col, p += 3) {
            const float b = p[0], g = p[1], r = p[2];
            rr[col] = (r - mean) * inv;
            gr[col] = (g - mean) * inv;
            br[col] = (b - mean) * inv;
        }
    }
}

#endif  // FF_ALIGN_X86 && GCC/Clang

}  // namespace

void to_blob(const cv::Mat& bgr, float mean, float scale, std::vector<float>& out) {
    to_blob_rect(bgr, 0, 0, bgr.cols, bgr.rows, mean, scale, out);
}

void to_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h,
                  float mean, float scale, std::vector<float>& out) {
    out.resize(static_cast<size_t>(w) * h * 3);
#if FF_ALIGN_X86 && (defined(__GNUC__) || defined(__clang__))
    if (have_avx2_blob()) {
        to_blob_rect_avx2(bgr, x, y, w, h, mean, scale, out.data());
        return;
    }
#endif
    const float inv = 1.0f / scale;
    float* pr = out.data();
    float* pg = pr + static_cast<size_t>(w) * h;
    float* pb = pg + static_cast<size_t>(w) * h;
    for (int row = 0; row < h; ++row) {
        const uint8_t* p = bgr.ptr<uint8_t>(y + row) + static_cast<size_t>(x) * 3;
        for (int col = 0; col < w; ++col) {
            const float b = p[0], g = p[1], r = p[2];
            *pr++ = (r - mean) * inv;
            *pg++ = (g - mean) * inv;
            *pb++ = (b - mean) * inv;
            p += 3;
        }
    }
}

namespace {

void planes_to_bgr_scalar(int mode, const float* planes, int w, int h, uint8_t* out,
                          int stride) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (int y = 0; y < h; ++y) {
        uint8_t* row = out + static_cast<size_t>(y) * stride;
        const size_t base = static_cast<size_t>(y) * w;
        const float* pr = planes + base;
        const float* pg = planes + plane + base;
        const float* pb = planes + plane * 2 + base;
        for (int x = 0; x < w; ++x) {
            if (mode == 0) {
                // [-1, 1] with round-half-away-from-zero (GFPGAN).
                const float r = std::min(1.0f, std::max(-1.0f, pr[x]));
                const float g = std::min(1.0f, std::max(-1.0f, pg[x]));
                const float b = std::min(1.0f, std::max(-1.0f, pb[x]));
                row[x * 3 + 0] = static_cast<uint8_t>(std::lround((b + 1.0f) * 127.5f));
                row[x * 3 + 1] = static_cast<uint8_t>(std::lround((g + 1.0f) * 127.5f));
                row[x * 3 + 2] = static_cast<uint8_t>(std::lround((r + 1.0f) * 127.5f));
            } else {
                // [0, 1] scaled by 255 and truncated (Real-ESRGAN).
                row[x * 3 + 0] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, pb[x] * 255.0f)));
                row[x * 3 + 1] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, pg[x] * 255.0f)));
                row[x * 3 + 2] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, pr[x] * 255.0f)));
            }
        }
    }
}

#if FF_ALIGN_X86 && (defined(__GNUC__) || defined(__clang__))

// Eight 0..255 int32 lanes -> eight packed bytes.
__attribute__((target("avx2"), always_inline)) inline __m128i pack_byte8(__m256i v) {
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
__attribute__((target("avx2"), always_inline)) inline __m256i round_to_int(__m256 y) {
    const __m256 fl = _mm256_floor_ps(y);
    const __m256 fr = _mm256_sub_ps(y, fl);
    const __m256 half = _mm256_cmp_ps(fr, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    const __m256 up = _mm256_and_ps(half, _mm256_set1_ps(1.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(fl, up));
}

template <int kMode>
__attribute__((target("avx2")))
void planes_to_bgr_avx2(const float* planes, int w, int h, uint8_t* out, int stride) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 k127 = _mm256_set1_ps(127.5f);
    const __m256 k255 = _mm256_set1_ps(255.0f);

    // Eight pixels are 24 bytes, written as a 16-byte store plus an 8-byte
    // store: bytes 0-15 hold pixels 0-4 and the blue byte of pixel 5.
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
            const __m128i r8 = pack_byte8(ir);
            const __m128i g8 = pack_byte8(ig);
            const __m128i b8 = pack_byte8(ib);
            uint8_t* dst = row + static_cast<size_t>(x) * 3;
            const __m128i lo = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(b8, mb_lo), _mm_shuffle_epi8(g8, mg_lo)),
                _mm_shuffle_epi8(r8, mr_lo));
            const __m128i hi = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(b8, mb_hi), _mm_shuffle_epi8(g8, mg_hi)),
                _mm_shuffle_epi8(r8, mr_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), lo);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 16), hi);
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

#endif  // FF_ALIGN_X86 && GCC/Clang

}  // namespace

void planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
                   int stride) {
    if (stride <= 0) stride = w * 3;
#if FF_ALIGN_X86 && (defined(__GNUC__) || defined(__clang__))
    if (have_avx2_blob()) {
        if (mode == 0) {
            planes_to_bgr_avx2<0>(planes, w, h, out, stride);
        } else {
            planes_to_bgr_avx2<1>(planes, w, h, out, stride);
        }
        return;
    }
#endif
    planes_to_bgr_scalar(mode, planes, w, h, out, stride);
}

void l2_normalize(float* v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(v[i]) * v[i];
    const float norm = static_cast<float>(std::sqrt(sum));
    if (norm > 1e-12f) {
        const float inv = 1.0f / norm;
        for (int i = 0; i < n; ++i) v[i] *= inv;
    }
}

bool load_emap(const std::string& path, std::vector<float>& emap) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize n = f.tellg();
    if (n != static_cast<std::streamsize>(512 * 512 * sizeof(float))) return false;
    f.seekg(0);
    emap.resize(512 * 512);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(emap.data()), n));
}

}  // namespace ff
