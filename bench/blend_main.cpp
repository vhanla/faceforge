// Micro-benchmark for ff_blend_mask (no models or ONNX Runtime needed).
//   build/ffblend [width height iterations]
#include <faceforge.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

uint32_t rng = 123456789u;

uint32_t next_u32() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}

uint8_t next_byte() { return static_cast<uint8_t>(next_u32() >> 24); }

double median_ms(int w, int h, int mw, int mh, uint8_t* dst, const uint8_t* src,
                 const uint8_t* mask, int iters) {
    ff_blend_mask(dst, src, w, h, mask, mw, mh);  // warm up
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        ff_blend_mask(dst, src, w, h, mask, mw, mh);
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

// Differential and incremental checks. `ffblend verify` returns non-zero when
// the rectangle blend diverges from the in-place one, or when the display
// repainted incrementally under the GUI's dirty-rect mapping diverges from a
// full rebuild.
int verifyBlend() {
    long checked = 0, bad = 0;
    int shown = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int w = 1 + static_cast<int>(next_u32() % 220);
        const int h = 1 + static_cast<int>(next_u32() % 220);
        int mw = 0, mh = 0;
        const int kind = static_cast<int>(next_u32() % 3);
        if (kind == 0) {
            mw = w;
            mh = h;
        } else if (kind == 1) {
            mw = 1 + static_cast<int>(next_u32() % (w * 2 + 7));
            mh = 1 + static_cast<int>(next_u32() % (h * 2 + 7));
        } else {
            mw = std::max(1, w / 2);
            mh = std::max(1, h / 2);
        }
        std::vector<uint8_t> base(static_cast<size_t>(w) * h * 3);
        std::vector<uint8_t> orig(static_cast<size_t>(w) * h * 3);
        std::vector<uint8_t> mask(static_cast<size_t>(mw) * mh, 0);
        for (auto& b : base) b = next_byte();
        for (auto& b : orig) b = next_byte();

        // 1. Full rectangle vs the existing in-place blend.
        for (auto& b : mask) b = next_byte();
        std::vector<uint8_t> old_full = base;
        ff_blend_mask(old_full.data(), orig.data(), w, h, mask.data(), mw, mh);
        std::vector<uint8_t> new_full = base;
        ff_blend_mask_rect(new_full.data(), base.data(), orig.data(), w, h, mask.data(), mw,
                           mh, 0, 0, w, h);
        for (size_t i = 0; i < new_full.size(); ++i) {
            ++checked;
            if (new_full[i] != old_full[i]) {
                if (shown < 10) {
                    std::printf("FULL trial %d w=%d h=%d mw=%d mh=%d i=%zu got=%d want=%d\n",
                                trial, w, h, mw, mh, i, new_full[i], old_full[i]);
                    ++shown;
                }
                ++bad;
                break;
            }
        }

        // 2. Incremental repaint under the GUI dirty-rect mapping must match a
        //    full rebuild after every batch of edits.
        std::fill(mask.begin(), mask.end(), 0);
        std::vector<uint8_t> inc = base;  // full blend of an all-zero mask
        int dx = 0, dy = 0, dw = 0, dh = 0;
        for (int step = 0; step < 24; ++step) {
            const int batch = 1 + static_cast<int>(next_u32() % 4);
            for (int e = 0; e < batch; ++e) {
                const int ex = static_cast<int>(next_u32() % mw);
                const int ey = static_cast<int>(next_u32() % mh);
                const int ew = 1 + static_cast<int>(next_u32() % (mw - ex));
                const int eh = 1 + static_cast<int>(next_u32() % (mh - ey));
                for (int y = ey; y < ey + eh; ++y)
                    for (int x = ex; x < ex + ew; ++x) mask[static_cast<size_t>(y) * mw + x] = next_byte();
                if (dw <= 0) {
                    dx = ex; dy = ey; dw = ew; dh = eh;
                } else {
                    const int x1 = std::max(dx + dw, ex + ew);
                    const int y1 = std::max(dy + dh, ey + eh);
                    dx = std::min(dx, ex);
                    dy = std::min(dy, ey);
                    dw = x1 - dx;
                    dh = y1 - dy;
                }
            }
            const double sx = static_cast<double>(w) / mw;
            const double sy = static_cast<double>(h) / mh;
            const int mx = static_cast<int>(std::ceil(sx)) + 2;
            const int my = static_cast<int>(std::ceil(sy)) + 2;
            int x0 = static_cast<int>(std::floor(dx * sx)) - mx;
            int y0 = static_cast<int>(std::floor(dy * sy)) - my;
            int x1 = static_cast<int>(std::ceil((dx + dw) * sx)) + mx;
            int y1 = static_cast<int>(std::ceil((dy + dh) * sy)) + my;
            x0 = std::max(0, x0); y0 = std::max(0, y0);
            x1 = std::min(w, x1); y1 = std::min(h, y1);
            dw = 0;
            if (x1 > x0 && y1 > y0)
                ff_blend_mask_rect(inc.data(), base.data(), orig.data(), w, h, mask.data(), mw,
                                   mh, x0, y0, x1 - x0, y1 - y0);
            std::vector<uint8_t> full = base;
            ff_blend_mask_rect(full.data(), base.data(), orig.data(), w, h, mask.data(), mw,
                               mh, 0, 0, w, h);
            for (size_t i = 0; i < full.size(); ++i) {
                ++checked;
                if (inc[i] != full[i]) {
                    if (shown < 10) {
                        std::printf("INC trial %d w=%d h=%d mw=%d mh=%d step=%d i=%zu got=%d want=%d\n",
                                    trial, w, h, mw, mh, step, i, inc[i], full[i]);
                        ++shown;
                    }
                    ++bad;
                    break;
                }
            }
        }
    }
    std::printf("verify: %ld samples, %ld mismatches\n", checked, bad);
    return bad ? 1 : 0;
}
int main(int argc, char** argv) {
    int w = 1532, h = 1027, iters = 200;
    if (argc > 2) {
        w = std::atoi(argv[1]);
        h = std::atoi(argv[2]);
    }
    if (argc > 3) iters = std::atoi(argv[3]);
    if (argc > 1 && std::strcmp(argv[1], "verify") == 0) return verifyBlend();
    if (w <= 0 || h <= 0 || iters <= 0) {
        std::fprintf(stderr, "usage: ffblend [width height iterations | verify]\n");
        return 1;
    }

    std::vector<uint8_t> dst(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> src(static_cast<size_t>(w) * h * 3);
    std::vector<uint8_t> mask(static_cast<size_t>(w) * h);
    for (auto& b : dst) b = next_byte();
    for (auto& b : src) b = next_byte();
    // A soft brush blob in the middle; the rest stays untouched, like a real
    // retouch stroke.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float dx = static_cast<float>(x - w / 2) / (w * 0.25f);
            const float dy = static_cast<float>(y - h / 2) / (h * 0.25f);
            const float d = std::sqrt(dx * dx + dy * dy);
            mask[static_cast<size_t>(y) * w + x] =
                d >= 1.0f ? 0 : static_cast<uint8_t>(255.0f * (1.0f - d));
        }
    }

    const double mp = static_cast<double>(w) * h / 1e6;
    const double same = median_ms(w, h, w, h, dst.data(), src.data(), mask.data(), iters);
    std::printf("same-size %dx%d (%.2f MP): %.3f ms median, %.0f MP/s\n", w, h, mp, same,
                mp / (same / 1000.0));

    const int mw = std::max(1, w / 4), mh = std::max(1, h / 4);
    std::vector<uint8_t> small(static_cast<size_t>(mw) * mh);
    for (auto& b : small) b = next_byte();
    const double scaled =
        median_ms(w, h, mw, mh, dst.data(), src.data(), small.data(), iters);
    std::printf("scaled  %dx%d mask: %.3f ms median, %.0f MP/s\n", mw, mh, scaled,
                mp / (scaled / 1000.0));

    unsigned long long sum = 0;
    for (size_t i = 0; i < dst.size(); i += 997) sum += dst[i];
    std::printf("checksum %llu\n", sum);
    return 0;
}
