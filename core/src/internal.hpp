// Internal C++ helpers for the faceforge core. Not part of the public ABI.
#ifndef FF_INTERNAL_HPP
#define FF_INTERNAL_HPP

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp> // OpenCV 5
#else
#include <opencv2/calib3d.hpp> // OpenCV 4
#endif

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "faceforge.h"

namespace ff {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// ORT session wrapper
// ---------------------------------------------------------------------------

class ModelSession {
public:
    ModelSession() = default;
    ModelSession(ModelSession&&) = default;
    ModelSession& operator=(ModelSession&&) = default;

    bool open(Ort::Env& env, const std::filesystem::path& path, const ff_options& opt,
              bool use_cuda, std::string* error);
    bool valid() const { return session_ != nullptr; }

    const std::vector<std::string>& input_names() const { return input_names_; }
    const std::vector<std::string>& output_names() const { return output_names_; }
    const std::vector<std::vector<int64_t>>& input_shapes() const { return input_shapes_; }
    const std::vector<std::vector<int64_t>>& output_shapes() const { return output_shapes_; }

    // Runs with the supplied float tensors, returns outputs as float tensors.
    std::vector<Ort::Value> run(std::vector<Ort::Value>& inputs);

private:
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_, output_names_;
    std::vector<std::vector<int64_t>> input_shapes_, output_shapes_;
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

struct Engine {
    ff_options opt{};
    std::string model_dir;
    std::string error;
    std::string provider_name = "cpu";

    std::unique_ptr<Ort::Env> env;
    bool using_cuda = false;
    bool cuda_available = false;

    // Describes the CPU memory every input tensor is created over. It lives on
    // the engine rather than on a session so the inputs stay valid when a
    // failed model call releases the sessions to rebuild the GPU arena.
    Ort::MemoryInfo cpu_mem{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    // Set when a model call recovered from an allocation failure by dropping
    // the cached sessions; ff_engine_take_auto_release() hands it to the caller.
    bool auto_released = false;

    std::mutex mu;
    std::map<std::string, std::unique_ptr<ModelSession>> sessions;

    // Reusable NCHW input blob, held by the engine so the preprocess does not
    // allocate and zero a new vector on every model call. Only used inside
    // calls that already hold `mu`, and never across a second `to_blob`.
    std::vector<float> blob;

    ff_stats stats{};

    // Loads (or returns cached) session for `key` from `filename`.
    ModelSession* session(const std::string& key, const std::string& filename);

    // Unload a single session / all sessions.
    void unload(const std::string& key);
    void unload_all();

    void set_error(const std::string& msg) { error = msg; }
    void clear_error() { error.clear(); }

    // Stage timing helper.
    Clock::time_point stage_start;
    void begin_stage() { stage_start = Clock::now(); }
};

// ---------------------------------------------------------------------------
// Image / math utilities
// ---------------------------------------------------------------------------

cv::Mat wrap_bgr(const uint8_t* data, int width, int height, int stride);

// Similarity fit (Umeyama, same as skimage SimilarityTransform.estimate) that
// maps the five landmarks to the ArcFace template scaled to `size`.
cv::Mat arcface_matrix(const float kps[10], int size);

// Similarity fit to an arbitrary normalized 5-point template (x,y in 0..1).
cv::Mat template_matrix(const float kps[10], const float tmpl[10], int width, int height);

cv::Mat warp_face(const cv::Mat& image, const cv::Mat& matrix, int size,
                  int interpolation, int border_mode);

// NCHW float blob, RGB channel order, (x - mean) / std.
void to_blob(const cv::Mat& bgr, float mean, float scale, std::vector<float>& out);
void to_blob_rect(const cv::Mat& bgr, int x, int y, int w, int h,
                  float mean, float scale, std::vector<float>& out);

// Inverse: NCHW float planes -> interleaved BGR. Mode 0 maps [-1, 1] with
// round-half-away-from-zero (GFPGAN output), mode 1 maps [0, 1] scaled by 255
// and truncated (Real-ESRGAN output). `stride` <= 0 means w * 3.
void planes_to_bgr(int mode, const float* planes, int w, int h, uint8_t* out,
                   int stride = 0);

// L2 normalization in place.
void l2_normalize(float* v, int n);

// ---------------------------------------------------------------------------
// Model stages
// ---------------------------------------------------------------------------

// SCRFD
int detect_faces(Engine& e, const cv::Mat& bgr, std::vector<ff_face>& faces);

// ArcFace: 112x112 aligned crop -> normalized 512-float embedding.
int embed_face(Engine& e, const cv::Mat& bgr, const ff_face& face, float* out512);

// inswapper: returns the 128x128 BGR patch and the affine matrix used.
int swap_patch(Engine& e, const cv::Mat& bgr, const ff_face& face,
               const float* embedding, cv::Mat& fake_bgr, cv::Mat& matrix);

// Paste the aligned patch back into `target`, returning a new image.
void paste_back(const cv::Mat& target, const cv::Mat& patch, const cv::Mat& matrix,
                cv::Mat& out);

// Feathered alpha blend of `patch` into `canvas` (already a copy of the base
// image) with the given opacity. Backs paste_back and the GFPGAN paste.
void paste_soft(cv::Mat& canvas, const cv::Mat& patch, const cv::Mat& matrix,
                float blend);

// Alpha-blends the uint8 `patch` into the uint8 `canvas` through the float
// `mask` (0..1) with an overall opacity, doing the rounding like cv::convertTo
// so the bytes match the OpenCV expression it replaced. Strides are in bytes;
// 0 means the natural row size.
void blend_rect(const float* mask, const uint8_t* patch, uint8_t* canvas, int w,
                int h, float blend, int mask_stride, int patch_stride,
                int canvas_stride);

// Enhancers
int enhance_gfpgan(Engine& e, const cv::Mat& bgr, const std::vector<ff_face>& faces,
                   cv::Mat& out, ff_progress_fn cb, void* user);
int enhance_esrgan(Engine& e, const cv::Mat& bgr, int scale, cv::Mat& out,
                   ff_progress_fn cb, void* user);
// Real-ESRGAN at the model's native scale (w*scale x h*scale), no resize back.
int upscale_esrgan(Engine& e, const cv::Mat& bgr, int scale, cv::Mat& out,
                   ff_progress_fn cb, void* user);

// Re-texture the faces in `result` with the high-frequency grain of `reference`
// (faces are in reference coordinates; scaled if the sizes differ). Backs
// ff_grain_match.
int grain_match_faces(Engine& e, const cv::Mat& result, const cv::Mat& reference,
                      const std::vector<ff_face>& faces, int strength, cv::Mat& out,
                      ff_progress_fn cb, void* user);

// emap.bin: 512*512 little-endian float32, row-major.
bool load_emap(const std::string& path, std::vector<float>& emap);

}  // namespace ff

// The opaque C handle is the C++ engine itself.
struct ff_engine : ff::Engine {};

#endif  // FF_INTERNAL_HPP
