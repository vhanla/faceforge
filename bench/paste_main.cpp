// Micro-benchmark for the feathered paste used by the swapper and GFPGAN.
// Compares the current rectangle-limited implementation with the full-canvas
// algorithm it replaced, and checks that both produce identical bytes.
//   build/ffpaste [iterations]
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp> // OpenCV 5
#else
#include <opencv2/calib3d.hpp> // OpenCV 4
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace ff {
// Internal (not part of the C ABI); defined in core/src/models.cpp.
void paste_back(const cv::Mat& target, const cv::Mat& patch, const cv::Mat& matrix,
                cv::Mat& out);
void paste_soft(cv::Mat& canvas, const cv::Mat& patch, const cv::Mat& matrix,
                float blend);
}

namespace {

using Clock = std::chrono::steady_clock;

uint32_t rng = 246813579u;

double rnd(double a, double b) {
    rng = rng * 1664525u + 1013904223u;
    return a + (b - a) * (static_cast<double>(rng >> 8) / 16777216.0);
}

void fill_random(cv::Mat& m, uint8_t base) {
    for (int y = 0; y < m.rows; ++y) {
        uint8_t* row = m.ptr<uint8_t>(y);
        for (int x = 0; x < m.cols * 3; ++x) {
            row[x] = static_cast<uint8_t>(base + (x * 7 + y * 13) % 96);
        }
    }
}

// The algorithm the rectangle-limited paste replaces: warp and blend over the
// whole canvas.
void ref_paste(cv::Mat& canvas, const cv::Mat& patch, const cv::Mat& matrix, float blend) {
    cv::Mat inv;
    cv::invertAffineTransform(matrix, inv);
    cv::Mat warped_patch, warped_mask;
    cv::warpAffine(patch, warped_patch, inv, canvas.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    cv::Mat white(patch.rows, patch.cols, CV_32F, cv::Scalar(255));
    cv::warpAffine(white, warped_mask, inv, canvas.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0));
    warped_mask.setTo(255.0f, warped_mask > 20.0f);
    int minx = canvas.cols, miny = canvas.rows, maxx = 0, maxy = 0;
    for (int y = 0; y < warped_mask.rows; ++y) {
        const float* p = warped_mask.ptr<float>(y);
        for (int x = 0; x < warped_mask.cols; ++x) {
            if (p[x] == 255.0f) {
                minx = std::min(minx, x);
                maxx = std::max(maxx, x);
                miny = std::min(miny, y);
                maxy = std::max(maxy, y);
            }
        }
    }
    if (maxx < minx || maxy < miny) return;
    const int mask_size = static_cast<int>(
        std::sqrt(static_cast<double>(maxy - miny) * static_cast<double>(maxx - minx)));
    int k = std::max(mask_size / 10, 10);
    cv::Mat kernel = cv::Mat::ones(k, k, CV_8U);
    cv::erode(warped_mask, warped_mask, kernel);
    k = std::max(mask_size / 20, 5);
    const int g = 2 * k + 1;
    cv::GaussianBlur(warped_mask, warped_mask, cv::Size(g, g), 0);
    warped_mask /= 255.0f;
    cv::Mat mask3;
    cv::cvtColor(warped_mask, mask3, cv::COLOR_GRAY2BGR);
    cv::Mat canvasf, patchf;
    canvas.convertTo(canvasf, CV_32FC3);
    warped_patch.convertTo(patchf, CV_32FC3);
    cv::Mat merged = mask3.mul(patchf) + (cv::Scalar::all(1.0) - mask3).mul(canvasf);
    if (blend < 0.999f) merged = merged * blend + canvasf * (1.0f - blend);
    merged.convertTo(canvas, CV_8UC3);
}

// matrix mapping canvas -> patch for a face box of `face` pixels centred at
// (cx, cy), possibly outside the canvas.
cv::Mat face_matrix(int canvas_w, int canvas_h, int patch_side, double face, double cx,
                    double cy, double angle) {
    (void)canvas_h;
    const double s = static_cast<double>(patch_side) / face;
    cv::Mat m(2, 3, CV_64F);
    const double c = std::cos(angle), sn = std::sin(angle);
    m.at<double>(0, 0) = s * c;
    m.at<double>(0, 1) = -s * sn;
    m.at<double>(1, 0) = s * sn;
    m.at<double>(1, 1) = s * c;
    m.at<double>(0, 2) = static_cast<double>(patch_side) * 0.5 - (s * c * cx - s * sn * cy);
    m.at<double>(1, 2) = static_cast<double>(patch_side) * 0.5 - (s * sn * cx + s * c * cy);
    (void)canvas_w;
    return m;
}

bool verify() {
    const int canvases[][2] = {{640, 480}, {1024, 768}};
    int compared = 0;
    for (const auto& c : canvases) {
        cv::Mat base(c[1], c[0], CV_8UC3);
        fill_random(base, 20);
        // Faces fully inside, straddling every edge, and completely outside.
        const double positions[][2] = {
            {c[0] * 0.5, c[1] * 0.5},  {2.0, 2.0},        {c[0] - 2.0, 4.0},
            {c[0] * 0.5, 2.0},         {4.0, c[1] - 2.0}, {c[0] + 300.0, c[1] * 0.5},
            {-200.0, -150.0},          {c[0] * 0.25, c[1] * 0.75},
        };
        for (const int patch_side : {128, 512}) {
            cv::Mat patch(patch_side, patch_side, CV_8UC3);
            fill_random(patch, 120);
            for (const auto& pos : positions) {
                for (const double angle : {0.0, 0.21, -0.4}) {
                    for (const double face : {patch_side * 0.8, patch_side * 2.5}) {
                        const cv::Mat m = face_matrix(c[0], c[1], patch_side, face,
                                                      pos[0], pos[1], angle);
                        for (const float blend : {1.0f, 0.8f}) {
                            cv::Mat ref = base.clone();
                            cv::Mat got = base.clone();
                            ref_paste(ref, patch, m, blend);
                            ff::paste_soft(got, patch, m, blend);
                            if (std::memcmp(ref.data, got.data,
                                            static_cast<size_t>(ref.total()) * 3) != 0) {
                                int diff = 0;
                                for (size_t i = 0; i < ref.total() * 3; ++i) {
                                    diff += ref.data[i] != got.data[i];
                                }
                                std::fprintf(stderr,
                                             "verify: %dx%d patch %d face %.0f pos %.0f,%.0f "
                                             "angle %.2f blend %.1f -> %d differing bytes\n",
                                             c[0], c[1], patch_side, face, pos[0], pos[1],
                                             angle, blend, diff);
                                return false;
                            }
                            // paste_back must also match the full-canvas blend.
                            cv::Mat refb = base.clone();
                            cv::Mat gotb = base.clone();
                            ref_paste(refb, patch, m, 1.0f);
                            ff::paste_back(base, patch, m, gotb);
                            if (std::memcmp(refb.data, gotb.data,
                                            static_cast<size_t>(refb.total()) * 3) != 0) {
                                std::fprintf(stderr, "verify: paste_back differs\n");
                                return false;
                            }
                            ++compared;
                        }
                    }
                }
            }
        }
    }
    std::printf("verify: %d cases byte-identical to the full-canvas paste\n", compared);
    return true;
}

double median_ms(const std::function<void()>& fn, int iters) {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    fn();
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 30;
    if (iters <= 0) return 1;
    if (!verify()) return 1;

    for (const int side : {1080, 2160}) {
        const int cw = side * 16 / 9, ch = side;
        cv::Mat base(ch, cw, CV_8UC3);
        fill_random(base, 30);
        cv::Mat patch(128, 128, CV_8UC3);
        fill_random(patch, 90);
        const cv::Mat m128 = face_matrix(cw, ch, 128, 220.0, cw * 0.35, ch * 0.35, 0.1);
        cv::Mat big(512, 512, CV_8UC3);
        fill_random(big, 90);
        const cv::Mat m512 = face_matrix(cw, ch, 512, 420.0, cw * 0.4, ch * 0.4, -0.15);

        cv::Mat out;
        const double ref_back = median_ms([&] {
            cv::Mat tmp = base.clone();
            ref_paste(tmp, patch, m128, 1.0f);
            out = tmp;
        }, iters);
        const double new_back = median_ms([&] { ff::paste_back(base, patch, m128, out); }, iters);

        cv::Mat tmp2;
        const double ref_soft = median_ms([&] {
            tmp2 = base.clone();
            ref_paste(tmp2, big, m512, 0.8f);
        }, iters);
        const double new_soft = median_ms([&] {
            tmp2 = base.clone();
            ff::paste_soft(tmp2, big, m512, 0.8f);
        }, iters);

        std::printf("canvas %dx%d | paste_back 128 full %7.2f ms -> rect %6.2f ms (%5.1fx) | "
                    "paste_soft 512 full %7.2f ms -> rect %6.2f ms (%5.1fx)\n",
                    cw, ch, ref_back, new_back, ref_back / new_back, ref_soft, new_soft,
                    ref_soft / new_soft);
    }
    return 0;
}
