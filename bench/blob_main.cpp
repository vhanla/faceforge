// Micro-benchmark for the CPU BGR -> planar float conversion used by the
// detection/recognition preprocess. Links the internal helper directly, so it
// is only built on Unix where that symbol is exported.
//   build/ffblob [iterations]
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ff {
// Internal (not part of the C ABI); defined in core/src/align.cpp.
void to_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h, float mean,
                  float scale, std::vector<float>& out);
}

namespace {

using Clock = std::chrono::steady_clock;

uint32_t rng = 123456789u;

uint8_t next_byte() {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<uint8_t>(rng >> 24);
}

void fill(cv::Mat& img) {
    const size_t n = static_cast<size_t>(img.total()) * img.elemSize();
    for (size_t i = 0; i < n; ++i) img.data[i] = next_byte();
}

// Reference implementation, kept identical to the scalar fallback.
void scalar_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h, float mean,
                      float scale, std::vector<float>& out) {
    out.resize(static_cast<size_t>(w) * h * 3);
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

bool verify() {
    // Odd sizes plus an offset into a larger image exercise the 8-pixel loop
    // and the scalar tail without overreading a row.
    const int outer_w = 83, outer_h = 47, x = 5, y = 3, w = 61, h = 37;
    cv::Mat img(outer_h, outer_w, CV_8UC3);
    fill(img);
    std::vector<float> ref, got;
    scalar_blob_rect(img, x, y, w, h, 127.5f, 128.0f, ref);
    ff::to_blob_rect(img, x, y, w, h, 127.5f, 128.0f, got);
    if (ref.size() != got.size() ||
        std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "verify: SIMD output differs from scalar\n");
        return false;
    }
    return true;
}

template <typename Fn>
double median_ms(Fn fn, int iters, std::vector<float>& out) {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    fn(out);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        fn(out);
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 0;
    if (!verify()) return 1;
    std::printf("verify: bit-identical\n");

    const int sides[] = {112, 256, 640};
    std::vector<float> out;
    for (const int side : sides) {
        cv::Mat img(side, side, CV_8UC3);
        fill(img);
        const int n = iters > 0 ? iters : (side >= 640 ? 300 : 2000);
        const double scalar = median_ms(
            [&](std::vector<float>& o) {
                scalar_blob_rect(img, 0, 0, img.cols, img.rows, 127.5f, 128.0f, o);
            },
            n, out);
        const double simd = median_ms(
            [&](std::vector<float>& o) {
                ff::to_blob_rect(img, 0, 0, img.cols, img.rows, 127.5f, 128.0f, o);
            },
            n, out);
        const double mp = static_cast<double>(side) * side / 1e6;
        std::printf("%4dx%-4d scalar %7.3f ms | simd %7.3f ms %5.2fx | %8.0f MP/s\n",
                    side, side, scalar, simd, scalar / simd, mp / (simd / 1000.0));
    }
    return 0;
}
