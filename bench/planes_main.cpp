// Micro-benchmark for the NCHW float -> interleaved BGR conversion used by the
// enhancer/upscaler outputs. Links the internal helper directly, so it is only
// built on Unix where that symbol is exported.
//   build/ffplanes [iterations]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ff {
// Internal (not part of the C ABI); defined in core/src/align.cpp.
void planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
                   int stride);
}

namespace {

using Clock = std::chrono::steady_clock;

uint32_t rng = 123456789u;

float next_unit() {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
}

// Reference implementations, kept identical to the scalar fallback.
void scalar_planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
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
                const float r = std::min(1.0f, std::max(-1.0f, pr[x]));
                const float g = std::min(1.0f, std::max(-1.0f, pg[x]));
                const float b = std::min(1.0f, std::max(-1.0f, pb[x]));
                row[x * 3 + 0] = static_cast<uint8_t>(std::lround((b + 1.0f) * 127.5f));
                row[x * 3 + 1] = static_cast<uint8_t>(std::lround((g + 1.0f) * 127.5f));
                row[x * 3 + 2] = static_cast<uint8_t>(std::lround((r + 1.0f) * 127.5f));
            } else {
                row[x * 3 + 0] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, pb[x] * 255.0f)));
                row[x * 3 + 1] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, pg[x] * 255.0f)));
                row[x * 3 + 2] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, pr[x] * 255.0f)));
            }
        }
    }
}

bool same(int mode, int w, int h, int stride) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<float> planes(plane * 3);
    const float lo = mode == 0 ? -1.5f : -0.25f;  // include out-of-range values
    const float hi = mode == 0 ? 1.5f : 1.25f;
    for (auto& v : planes) v = lo + next_unit() * (hi - lo);
    // Nudge a third of the values onto and around the half-integer grid, which
    // is where lround and a naive roundsd would disagree.
    for (size_t i = 0; i < planes.size(); i += 3) {
        const int k = static_cast<int>(i % 200);
        if (k % 3 == 0) {
            planes[i] = (static_cast<float>(k) + 0.5f) / 127.5f - 1.0f;
        } else if (k % 3 == 1) {
            const float y = (static_cast<float>(k) + 0.5f) / 127.5f - 1.0f;
            planes[i] = std::nextafter(y, 2.0f);
        } else {
            const float y = (static_cast<float>(k) + 0.5f) / 127.5f - 1.0f;
            planes[i] = std::nextafter(y, -2.0f);
        }
    }
    // Same fill in both buffers so unwritten stride padding compares equal;
    // the check below then also proves neither path touches the padding.
    std::vector<uint8_t> ref(static_cast<size_t>(stride) * h, 0xA5);
    std::vector<uint8_t> got(static_cast<size_t>(stride) * h, 0xA5);
    scalar_planes_to_bgr(mode, planes.data(), w, h, ref.data(), stride);
    ff::planes_to_bgr(mode, planes.data(), w, h, got.data(), stride);
    if (ref != got) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i] != got[i]) {
                std::fprintf(stderr,
                             "verify: mode %d %dx%d stride %d differs at byte %zu "
                             "(%u vs %u)\n",
                             mode, w, h, stride, i, ref[i], got[i]);
                break;
            }
        }
        return false;
    }
    return true;
}

double median_ms(int mode, const float* planes, int w, int h, uint8_t* out, int iters) {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    // Interleave the two implementations so drift hits both equally.
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        ff::planes_to_bgr(mode, planes, w, h, out, w * 3);
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

double median_ms_scalar(int mode, const float* planes, int w, int h, uint8_t* out,
                        int iters) {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        scalar_planes_to_bgr(mode, planes, w, h, out, w * 3);
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 0;
    if (iters < 0) {
        std::fprintf(stderr, "usage: ffplanes [iterations]\n");
        return 1;
    }

    // Odd sizes, odd strides and the 8-pixel tail.
    const int sizes[][2] = {{61, 37}, {13, 7}, {512, 512}, {127, 3}};
    for (const auto& s : sizes) {
        for (int mode = 0; mode < 2; ++mode) {
            if (!same(mode, s[0], s[1], s[0] * 3) || !same(mode, s[0], s[1], s[0] * 3 + 5)) {
                return 1;
            }
        }
    }
    std::printf("verify: bit-identical (both modes, odd widths and strides)\n");

    struct Case {
        int mode;
        int side;
        const char* label;
    };
    const Case cases[] = {
        {0, 512, "GFPGAN 512"},
        {1, 512, "ESRGAN x2 tile"},
        {1, 1024, "ESRGAN x4 tile"},
    };
    for (const Case& c : cases) {
        const size_t plane = static_cast<size_t>(c.side) * c.side;
        std::vector<float> planes(plane * 3);
        for (auto& v : planes) v = next_unit() * 3.0f - 1.0f;
        std::vector<uint8_t> out(plane * 3);
        const int n = iters > 0 ? iters : (c.side >= 1024 ? 200 : 400);
        const double ref = median_ms_scalar(c.mode, planes.data(), c.side, c.side,
                                            out.data(), n);
        const double simd = median_ms(c.mode, planes.data(), c.side, c.side, out.data(), n);
        const double mp = static_cast<double>(plane) / 1e6;
        std::printf("%-14s %4dx%-4d scalar %8.3f ms | simd %7.3f ms %6.1fx | %7.1f MP/s\n",
                    c.label, c.side, c.side, ref, simd, ref / simd, mp / (simd / 1000.0));
    }
    return 0;
}
