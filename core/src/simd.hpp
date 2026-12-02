// Runtime-dispatched AVX2/FMA kernels for the hot CPU loops.
#ifndef FF_SIMD_HPP
#define FF_SIMD_HPP

#include <opencv2/core.hpp>

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace ff {
namespace simd {

// True when the CPU and the OS support the kernels below; probed once. The
// kernels are in simd_avx2.cpp, the only file compiled with the ISA enabled,
// so this must be checked before every call.
inline bool available() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    static const bool ok = [] {
        int r[4] = {0, 0, 0, 0};
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        const bool osxsave = (r[2] & (1 << 27)) != 0;
        const bool avx = (r[2] & (1 << 28)) != 0;
        const bool fma = (r[2] & (1 << 12)) != 0;
        if (!osxsave || !avx || !fma) return false;
        if ((_xgetbv(0) & 0x6) != 0x6) return false; // OS saves XMM + YMM
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 5)) != 0; // AVX2
    }();
    return ok;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
#else
    return false;
#endif
}

// BGR interleaved -> planar float NCHW, eight pixels per iteration.
void to_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h, float mean,
                  float scale, float* out);

// NCHW float planes -> interleaved BGR. Mode 0 is the GFPGAN [-1, 1] mapping
// with round-half-away-from-zero, mode 1 the Real-ESRGAN [0, 1] mapping with
// truncation.
void planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
                   int stride);

// Alpha-blends the patch into the canvas through the float mask. Also serves as
// the scalar tail of the vector kernel, which is why it is not inlined and
// lives in a generic translation unit (align.cpp).
void blend_rect_scalar(const float* mask, const uint8_t* patch, uint8_t* canvas,
                       int w, int h, float blend, int mask_stride, int patch_stride,
                       int canvas_stride);

// Same blend, out of place: reads base, writes canvas.
void blend_rect(const float* mask, const uint8_t* patch, uint8_t* canvas, int w,
                int h, float blend, int mask_stride, int patch_stride,
                int canvas_stride);

// Same-size 8-bit mask blend over interleaved BGR (Studio retouch).
void blend_mask_same_size(uint8_t* dst, const uint8_t* src, const uint8_t* mask,
                          int width, int height);

// One row of the out-of-place retouch blend; reads base, writes dst.
void blend_row_out(uint8_t* dst, const uint8_t* base, const uint8_t* orig,
                   const uint8_t* mask, int w);

} // namespace simd
} // namespace ff

#endif // FF_SIMD_HPP
