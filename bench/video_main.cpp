// Micro-benchmark for video frame delivery (no models or ONNX Runtime needed).
//   build/ffvideo clip.mp4 [iterations]
//
// Compares the owning ff_video_frame (malloc + memcpy) with the borrowed
// ff_video_frame_borrow view on a cached frame, which is the per-frame cost the
// playback and analysis paths pay at 1080p/4K.
#include <faceforge.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: ffvideo <clip> [iterations]\n");
        return 1;
    }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    if (iters <= 0) {
        std::fprintf(stderr, "iterations must be positive\n");
        return 1;
    }

    char err[256] = {0};
    ff_video* video = ff_video_open(argv[1], err, static_cast<int32_t>(sizeof(err)));
    if (!video) {
        std::fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    int32_t w = 0, h = 0;
    double fps = 0.0, duration = 0.0;
    int64_t frames = 0;
    ff_video_info(video, &w, &h, &fps, &frames, &duration);
    std::printf("%s: %dx%d, %lld frames, %.2f fps\n", argv[1], w, h,
                static_cast<long long>(frames), fps);

    const int warmup = 10;
    std::vector<double> copy_ms, borrow_ms;
    copy_ms.reserve(static_cast<size_t>(iters));
    borrow_ms.reserve(static_cast<size_t>(iters));
    size_t bytes = 0;

    for (int i = 0; i < iters + warmup; ++i) {
        const auto t0 = Clock::now();
        uint8_t* data = nullptr;
        int32_t fw = 0, fh = 0, stride = 0;
        if (ff_video_frame(video, 0, &data, &fw, &fh, &stride) != FF_OK) {
            std::fprintf(stderr, "ff_video_frame failed\n");
            ff_video_close(video);
            return 2;
        }
        const auto t1 = Clock::now();
        bytes = static_cast<size_t>(stride) * static_cast<size_t>(fh);
        ff_image_free(data);
        if (i >= warmup) {
            copy_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    for (int i = 0; i < iters + warmup; ++i) {
        const auto t0 = Clock::now();
        const uint8_t* data = nullptr;
        int32_t fw = 0, fh = 0, stride = 0;
        if (ff_video_frame_borrow(video, 0, &data, &fw, &fh, &stride) != FF_OK || !data) {
            std::fprintf(stderr, "ff_video_frame_borrow failed\n");
            ff_video_close(video);
            return 3;
        }
        const auto t1 = Clock::now();
        if (i >= warmup) {
            borrow_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    ff_video_close(video);

    const double copy = median(copy_ms);
    const double borrow = median(borrow_ms);
    const double mib = static_cast<double>(bytes) / 1048576.0;
    std::printf("frame %.1f MiB | copy %.3f ms (%.0f MiB/s) | borrow %.3f ms\n", mib, copy,
                copy > 0.0 ? mib / (copy / 1000.0) : 0.0, borrow);
    return 0;
}
