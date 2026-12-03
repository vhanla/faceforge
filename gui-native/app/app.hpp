#pragma once
// Application state and background worker for FaceForge, independent of the UI
// toolkit. Direct port of the photo-mode half of gui/src/main.zig: it owns the
// engine, the pristine base image, the identity library, the per-face swap
// patch cache, the composed result and the undo/redo history, and runs all
// inference on a single background thread so the UI never blocks.
//
// Threading contract: `poll()` drives the worker from the UI thread and joins
// it when a job finishes. While `busy()` is true the UI must not read the
// worker-owned arrays (faces, patches, identities, proc); it reads `stage()`,
// `progress()` and `statusText()` instead. `facesSnapshot()` returns a locked
// copy that is safe to read at any time.

#include "config.hpp"
#include "faces_db.hpp"
#include "ff.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace app {

constexpr int kMaxFaces = 32;
constexpr int kMaxIdentities = 256;
constexpr int kHistoryCap = 16;
constexpr float kPreviewLongSide = 640.0f;
// Auto mode waits this long after the last quality change before starting a
// job, so toggling several options produces one run instead of one per click.
constexpr int64_t kProcessDebounceNs = 350'000'000;
constexpr int kPatchLevels = 2;
constexpr int kFullLevel = 0;
constexpr int kPreviewLevel = 1;
constexpr int kThumbSize = 72;

enum class Mode { Photo, Video };
enum class Enhancer : int { None = 0, Gfpgan = 1, EsrganX2 = 2, EsrganX4 = 3 };

// Short lowercase tokens describing the active pipeline, joined with '_'
// (e.g. "gfpgan_mouth_2x"). Shared by the photo save name and the video
// export name so both read the same way. The list only covers choices that
// change the output; preview-only options are left out.
std::string pipelineTokens(Enhancer enhancer, int upscale_scale, int upscale_target_h,
                           bool restore_mouth, bool grain);
// Source stem with the tokens above removed, so re-saving an export does not
// accumulate suffixes. "imagen_gfpgan_mouth.png" yields "imagen".
std::string sourceStem(const std::string& path_or_name);
enum class Stage : uint32_t {
    Idle = 0,
    Loading,
    Detecting,
    Swapping,
    Enhancing,
    Compositing,
    Done,
};
enum class JobKind : uint32_t {
    None = 0,
    Init = 1,
    ReloadTarget = 2,
    AddIdentity = 3,
    ProcessAll = 4,
    ProcessOne = 5,
    Compose = 6,
};
enum class ExportKind { None, Save, Copy, ApplyInput };

const char* stageText(Stage s);

struct Timings {
    double detect_ms = 0;
    double embed_ms = 0;
    double swap_ms = 0;
    double enhance_ms = 0;
    double total_ms = 0;
};

// A cached 128x128 swap result plus the affine matrix that places it back in
// the working image. The metadata records exactly how the patch was produced
// so it can be reused until any of those inputs change.
struct Patch {
    ff::Image img;
    double matrix[6] = {0, 0, 0, 0, 0, 0};
    bool valid = false;
    int identity = -1;
    bool mouth = false;
    uint32_t id_gen = 0;
    int32_t proc_w = 0;
    int32_t proc_h = 0;
};

struct Thumb {
    ff::Image img;
    bool dirty = false;
};

// One selectable identity face: an ArcFace embedding plus a cropped thumbnail
// and a human-readable label ("lena.jpg #0").
//
// Faces added from a file, a detected face or a video scan are volatile: they
// live in this vector with an empty lib_id and are only written to the
// persistent library when the user saves them. The metadata fields mirror the
// library entry so a save is a straight copy.
struct Identity {
    float embedding[512] = {};
    Thumb thumb;
    std::string label;
    std::string lib_id;     // "" while volatile; the FaceDb id once saved
    std::string name;
    std::string character;
    std::string group;
    std::string subgroup;
    std::string expression;
    std::string tags;
    std::string source;
    bool favorite = false;
};

// A locked snapshot of the per-face state for the UI.
struct FacesSnapshot {
    int count = 0;
    ff_face faces[kMaxFaces]{};
    bool sel[kMaxFaces]{};
    int identity[kMaxFaces]{};   // -1 = use the default identity
    bool mouth_set[kMaxFaces]{};
    bool mouth[kMaxFaces]{};
    bool patch_valid[kMaxFaces]{};
};

// A locked snapshot of the identity library labels (the UI never touches the
// embeddings or thumbnails directly). `saved` is false for the volatile faces
// that still have to be written to the persistent library.
struct IdentitiesSnapshot {
    int count = 0;
    int default_identity = 0;
    uint32_t gen = 0;
    std::string labels[kMaxIdentities];
    bool saved[kMaxIdentities]{};
};

// An identity image decoded and waiting to be scanned by the worker.
struct PendingIdentity {
    ff::Image img;
    std::string label;
    std::string source; // original path, for the persisted library entry
};

struct App {
    App();
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    // ---- settings & paths ----
    config::Values settings;
    std::string config_path;
    bool config_enabled = false;
    bool config_dirty = false;
    // The output path was chosen by the user (typed in the field, picked in a
    // dialog or passed with --save) and must not be regenerated.
    bool save_explicit = false;
    // --save wins over target-derived names even when a new target is opened.
    bool save_path_locked = false;

    std::string model_dir = "models";
    std::string temp_dir;
    std::string export_dir;
    // Persisted "last folder" per chooser (mirrors config::Values).
    std::string target_dir;
    std::string video_dir;
    std::string identity_dir;
    std::string output_dir;
    // Directory of the persistent face library (Faces page). Defaults to a
    // "faces" folder next to the settings file when empty.
    std::string faces_dir;
    std::string target_path;
    std::string source_path;
    std::string save_path;

    // ---- options (workspace panels; not persisted) ----
    uint8_t provider = 0;
    Mode mode = Mode::Photo;
    Enhancer enhancer = Enhancer::Gfpgan;
    int upscale_scale = 0; // 0 = off, 2 or 4 = Real-ESRGAN on the composed result
    int upscale_target_h = 0; // >0 = resize the upscale to this output height
    int grain_match = 0;      // 0 = off, 100 = match the input's grain on faces
    bool restore_mouth = true;
    bool fast_preview = true;
    bool unload_after_run = false;
    bool show_overlay = true;
    bool photo_view_original = false;
    bool show_settings = false;
    bool show_about = false;
    bool check_updates = true;
    // Interface scaling: 0 follow the display DPI (default), 1 = 100% (no DPI
    // scaling), 2 = fit a fixed design resolution to the window (letterboxed).
    // Applied live by the entry point every frame; persisted in the settings.
    uint8_t ui_scale = 0;
    // How quality changes reach the worker: 0 = auto (debounced, default) and
    // 1 = confirm (only the explicit Process action runs). Persisted.
    uint8_t processing_mode = 0;
    // Persisted acrylic/translucent-window preference. It is applied when the
    // window is created, so changing it needs an application restart.
    bool acrylic = true;
    uint32_t update_interval_hours = 24;
    int64_t last_update_check = 0;

    // ---- engine ----
    ff::Engine engine;
    std::string provider_name;

    // ---- pristine base image (owned) ----
    ff::Image base;
    uint64_t base_gen = 0;
    bool base_dirty = false;

    // ---- identity library (worker-owned while busy) ----
    std::vector<Identity> identities;
    int default_identity = 0;
    uint32_t identity_gen = 0;

    // ---- composed result (published to the UI thread by poll) ----
    ff::Image result;
    uint64_t result_sig = 0;
    int32_t result_level = -1;
    bool result_dirty = false;

    // ---- Studio retouch mask (UI thread only) ----
    // The mask is base-resolution and holds the "paint the original back"
    // amount; display is the result with that mask blended in, used by the
    // canvas and by save/copy/apply.
    bool studio = false;
    bool studio_erase = true;
    float studio_size = 60.0f;
    float studio_hard = 0.6f;
    float studio_opac = 0.9f;
    bool studio_show_mask = true;
    bool studio_view_original = false;
    bool mask_used = false;
    uint32_t mask_gen = 0;
    int mask_undo_len = 0;
    int mask_redo_len = 0;
    ff::Image display;
    // Incremental display rebuild state. A full rebuild is forced through
    // invalidateView() (view_gen_); a paint stroke only marks the touched
    // rectangle in mask coordinates so updateDisplay repaints just that
    // region instead of resampling and blending the whole frame.
    bool display_full_ = true;
    int32_t dirty_x_ = 0;
    int32_t dirty_y_ = 0;
    int32_t dirty_w_ = 0;
    int32_t dirty_h_ = 0;

    // ---- working image ----
    ff::Image proc; // owned (preview) or a borrowed view of base
    int32_t proc_w = 0;
    int32_t proc_h = 0;
    int proc_level = kFullLevel;

    Timings timings;

    // ---- per-face state (worker-owned while busy; guard with mu) ----
    ff_face faces[kMaxFaces]{};
    int face_count = 0;
    bool face_sel[kMaxFaces]{};
    int face_identity[kMaxFaces]{};
    bool face_mouth_set[kMaxFaces]{};
    bool face_mouth[kMaxFaces]{};
    Thumb face_thumb[kMaxFaces];
    Patch patches[kPatchLevels][kMaxFaces];

    // ---- undo / redo of the base image ----
    std::vector<ff::Image> undo;
    std::vector<ff::Image> redo;

    // ---- UI-thread published status ----
    std::string status_text = "Ready";
    bool status_is_error = false;
    Timings timings_published;
    std::string provider_published;

    // Image clipboard payload produced by copyResult() for the platform layer.
    std::vector<uint8_t> clipboard_png;
    // Bumped every time clipboard_png changes so the entry point knows when to
    // hand it to the OS clipboard.
    uint32_t clipboard_gen = 0;

    // ------------------------------------------------------------------
    // Public operations (call from the UI thread).
    // ------------------------------------------------------------------
    void loadConfig(const std::string& path);
    void saveConfig();
    void markConfigDirty();

    void openTarget(const std::string& path);
    // Rebuilds the suggested save path from the target stem and the current
    // quality options. Does nothing once the user locked a path.
    void refreshSavePath();
    // Opens a decoded in-memory image as the target (e.g. pasted from the
    // clipboard). `label` is used for status/paths when not empty.
    void openTargetImage(ff::Image&& img, const std::string& label);
    void addIdentityFile(const std::string& path);
    void addIdentityImage(ff::Image&& img, const std::string& label,
                          const std::string& source = std::string());
    // Promotes a detected face (by index into the current snapshot) to the
    // persistent face library by scanning a padded crop of the base image. The
    // new entry is appended to the active library and the database.
    void addDetectedFaceAsIdentity(int faceIndex, const std::string& name);
    // Removes active identity `index` from the working set. The face stays in
    // the persistent library (use deleteLibraryEntry to erase it there).
    void removeActiveIdentity(int index);
    void clearIdentities();
    void selectDefaultIdentity(int index);

    // ---- persistent face library (Faces page) ----
    FaceDb& faceDb() { return face_db_; }
    const FaceDb& faceDb() const { return face_db_; }
    // Metadata of the active library entry at "index" (id empty when out of
    // range). Read instead of touching the DB vector directly.
    FaceEntry faceMeta(int index) const;
    // Updates the metadata of the active entry at "index", persists it and
    // follows the identity label. Returns false when the index is invalid.
    bool setFaceMeta(int index, const FaceEntry& meta);
    // Stable library id for the active entry at "index", or "" when invalid.
    std::string identityIdAt(int index) const;
    // Active-library index for a stable id, or -1. Used to restore the video
    // project's face references across sessions.
    int identityIndexById(const std::string& id) const;
    // Reorders the active library so index i maps to ids[i], preserving the
    // integer face ids stored in a video project. Missing ids become empty
    // placeholder slots so later indices stay valid; unreferenced faces are
    // appended at the end.
    void reorderIdentities(const std::vector<std::string>& ids);

    // ---- persistent face library (Faces page / add-from-gallery) ----
    // The library is the durable set of saved faces; the active identity set
    // above is the working subset used for swapping. They are independent: the
    // active set starts empty and is only filled by file adds, detected faces or
    // explicitly picking a library entry.
    int libraryCount() const { return face_db_.count(); }
    // Metadata copy of library entry `i` (the thumbnail stays in the DB).
    FaceEntry libraryMeta(int i) const;
    std::string libraryIdAt(int i) const;
    // Updates library entry `i`'s metadata, persists it and follows any active
    // identity that references it.
    bool setLibraryMeta(int i, const FaceEntry& meta);
    // Deletes library entry `i` and removes its active identity, if any.
    void deleteLibraryEntry(int i);
    // Adds an existing library entry to the active identity set (no-op when it
    // is already active). Returns the active index or -1 on failure.
    int addIdentityFromLibrary(int libIndex);
    // Ensures the library entry is in the active set and makes it the default.
    void setDefaultFromLibrary(int libIndex);
    // ---- explicit save of the volatile faces ----
    // Number of active identities that are not in the persistent library yet.
    int unsavedIdentityCount() const;
    // Writes active identity `index` to the library (metadata, crop and
    // embedding) and binds its id; true when it is saved afterwards.
    bool saveActiveIdentity(int index);
    // Saves every volatile active identity. Returns how many were written.
    int saveAllActiveIdentities();
    // Bumped whenever the library contents (and therefore the thumbnails)
    // change; the UI uses it to re-upload the library textures.
    uint32_t libraryGen() const { return library_gen_; }
    // Visits each library thumbnail. UI thread only (the DB is not shared with
    // the worker).
    template <typename Fn>
    void eachLibraryThumb(Fn&& fn) const {
        const auto& es = face_db_.entries();
        const int n = std::min(static_cast<int>(es.size()), kMaxIdentities);
        for (int i = 0; i < n; ++i) fn(i, es[static_cast<size_t>(i)].thumb);
    }
    // True when the detected face `i` is already represented in the library
    // (cosine similarity of the ArcFace embeddings above `threshold`).
    bool faceInLibrary(int faceIndex, float threshold = 0.5f) const;

    // Starts a full reprocess now. Clears any pending debounced work.
    void processAll();
    void processOne(int index);
    void recompose();
    // Called after a quality option changes. In auto mode it schedules one
    // reprocess once the user stops changing things; in confirm mode it only
    // marks the workspace as having unapplied changes. Never starts a job
    // directly, so toggling several checkboxes coalesces into one run.
    void requestProcess();
    // True while quality changes have not been processed yet (confirm mode).
    bool hasPendingChanges() const { return pending_changes_; }
    // Cooperative interrupt: the worker stops between faces/stages and the
    // result is left untouched. Queued work is dropped.
    void cancelJob();

    void setFaceSelected(int index, bool on);
    void toggleFace(int index);
    void setFaceIdentity(int index, int identity);
    void setFaceMouth(int index, int mode); // -1 default, 0 off, 1 on

    void saveResult(const std::string& path);
    void copyResult();
    // PNG-encodes the currently displayed image (result with the retouch mask
    // blended in). Returns false when there is nothing to encode. Used for
    // drag-out and image paste tests.
    bool encodeDisplayPng(std::vector<uint8_t>& out);
    void applyResultAsInput();
    void clearTarget();

    void undoHistory();
    void redoHistory();

    // ---- Studio retouch (call from the UI thread) ----
    // Ensures the mask matches the current base image. Returns false when the
    // base is missing or allocation fails.
    bool studioEnsureMask();
    // Drops the mask, undo/redo and the blended display image. Called whenever
    // the base changes so stale retouches cannot leak into another picture.
    void clearStudio();
    // Clears the paint but keeps the mask allocated.
    void studioReset();
    void studioBegin(float px, float py);
    void studioTo(float px, float py);
    void studioEnd();
    void maskUndo();
    void maskRedo();
    // The image the user sees and exports: result with the mask blended in,
    // or the raw result when nothing is painted. Rebuilds on demand.
    const ff::Image* displayImage();
    // Reduced straight-alpha RGBA preview of the mask (max 900 px long side),
    // or nullptr when no retouch is active. Valid until the next mask change.
    const uint8_t* maskPreviewData(int* out_w, int* out_h);
    // Marks the blended display view stale so the next displayImage() rebuilds
    // it. Call after Studio settings change.
    void invalidateView();

    // Advances the worker from the UI thread; call once per frame.
    void poll();

    // Worker-safe status reporting (touches only atomics).
    void setStage(Stage st, int permille);
    void setProgress(int permille);
    void setStatus(const std::string& text, bool is_error);

    bool busy() const { return working_.load(std::memory_order_acquire); }
    int progressPermille() const {
        return static_cast<int>(progress_value_.load(std::memory_order_relaxed));
    }
    Stage stage() const {
        return static_cast<Stage>(stage_value_.load(std::memory_order_relaxed));
    }

    // UI-thread-only views of the last published job state.
    const std::string& statusText() const { return status_text; }
    bool statusIsError() const { return status_is_error; }
    const Timings& lastTimings() const { return timings_published; }
    const std::string& providerName() const { return provider_published; }
    int undoCount() const { return static_cast<int>(undo.size()); }
    int redoCount() const { return static_cast<int>(redo.size()); }

    FacesSnapshot facesSnapshot() const;
    IdentitiesSnapshot identitiesSnapshot() const;
    // True when at least one identity is available.
    bool hasIdentities() const;
    bool undoEmpty() const { return undo.empty(); }
    bool redoEmpty() const { return redo.empty(); }

    // ---- video workspace bridge (thread-safe) ----
    // The video worker runs on its own thread but shares the engine and the
    // identity library with the photo worker; the two never run concurrently
    // (the video job refuses to start while the photo worker is busy, and
    // spawnJob refuses while a video job is active).
    int identityCount() const;
    bool identityEmbedding(int index, float out[512]) const;
    int defaultIdentity() const;
    bool videoBusy() const { return video_busy_.load(std::memory_order_acquire); }
    void setVideoBusy(bool on) { video_busy_.store(on, std::memory_order_release); }
    // Creates or reuses an engine for the video worker. Returns nullptr on
    // failure and stores the message in videoEngineError().
    ff::Engine* ensureVideoEngine(bool sequential);
    const std::string& videoEngineError() const { return video_engine_error_; }

    // Visits each identity thumbnail while holding the library lock, so the UI
    // can upload textures without racing the worker appending new identities.
    // The image pointers are valid for the duration of the call only.
    template <typename Fn>
    void eachIdentityThumb(Fn&& fn) const {
        std::lock_guard<std::mutex> lk(ident_mu_);
        const int n = std::min(static_cast<int>(identities.size()), kMaxIdentities);
        for (int i = 0; i < n; ++i) fn(i, identities[static_cast<size_t>(i)].thumb.img);
    }

private:
    // worker plumbing
    void spawnJob(JobKind kind, int arg);
    void workerMain(JobKind kind);
    bool runJob(JobKind kind);

    bool ensureEngine();
    bool prepareProc();
    bool drainPendingIdentities(bool* added);
    bool detectTarget();
    bool swapAll();
    bool swapOneFace(int index);
    bool composeResult();

    int effectiveIdentity(int index) const;
    bool effectiveMouth(int index) const;
    bool patchFresh(int index) const;
    ff_face scaledFace(int index) const;
    uint64_t composeSignature() const;

    void takePendingResult();
    void buildFaceThumbs();
    void clearResult();
    void clearPatches();
    void freeProc();
    void pushUndo(ff::Image&& img);
    void clearRedo();

    // Studio retouch internals (UI thread only).
    struct MaskEdit {
        int32_t x = 0;
        int32_t y = 0;
        int32_t w = 0;
        int32_t h = 0;
        std::vector<uint8_t> data;
    };
    void updateDisplay();
    // Union a changed mask rectangle (base/mask coordinates) into the next
    // incremental display repaint.
    void markMaskDirty(int32_t x, int32_t y, int32_t w, int32_t h);
    const ff::Image* originalFor(int32_t w, int32_t h);
    void maskStampAt(float cx, float cy, bool erase);
    std::vector<uint8_t> copyMaskRegionVec(const std::vector<uint8_t>& src, int32_t stride,
                                          int32_t x, int32_t y, int32_t w, int32_t h) const;
    void writeMaskRegion(const MaskEdit& edit);
    void pushMaskUndo(MaskEdit&& edit);
    void pushMaskRedo(MaskEdit&& edit);
    void clearMaskRedo();

    std::vector<uint8_t> mask_;
    int32_t mask_w_ = 0;
    int32_t mask_h_ = 0;
    std::vector<MaskEdit> mask_undo_;
    std::vector<MaskEdit> mask_redo_;
    std::vector<uint8_t> stroke_before_;
    bool stroke_active_ = false;
    int32_t stroke_min_x_ = 0;
    int32_t stroke_min_y_ = 0;
    int32_t stroke_max_x_ = -1;
    int32_t stroke_max_y_ = -1;
    float stroke_last_x_ = 0.0f;
    float stroke_last_y_ = 0.0f;
    uint64_t view_gen_ = 1;
    uint64_t display_gen_ = 0;
    ff::Image orig_cache_;
    int32_t orig_cache_w_ = 0;
    int32_t orig_cache_h_ = 0;
    uint64_t orig_cache_gen_ = ~0ull;
    std::vector<uint8_t> mask_preview_;
    int32_t mask_preview_w_ = 0;
    int32_t mask_preview_h_ = 0;
    uint32_t mask_preview_gen_ = ~0u;

    bool needsFullRes() const;
    void beginFullResExport(ExportKind kind, const std::string& path);
    void finishExport();

    void replaceBase(ff::Image&& img);
    void saveResultNow(const std::string& path);
    void copyNow();
    void defaultSavePathFor(const std::string& input);
    // Auto-name parts kept between option changes: source stem and folder.
    std::string save_stem_;
    std::string save_dir_;
    bool hasPendingIdentities();

    bool jobFail(const std::string& message);

    // Handoff fields shared with the worker.
    std::thread thread_;
    std::atomic<bool> working_{false};
    std::atomic<bool> job_done_{false};
    std::atomic<bool> job_ok_{false};
    std::atomic<uint32_t> job_kind_{0};
    std::atomic<uint32_t> stage_value_{0};
    std::atomic<uint32_t> progress_value_{0};

    JobKind job_kind_plain_ = JobKind::None; // written before the thread starts
    int job_arg_ = -1;
    std::string job_error_;
    std::string job_model_dir_;
    int job_provider_ = 0;
    int job_enhancer_ = 0;
    int job_upscale_scale_ = 0;
    int job_upscale_target_h_ = 0;
    int job_grain_match_ = 0;
    bool job_restore_mouth_ = false;
    bool job_fast_preview_ = false;
    bool job_unload_ = false;

    JobKind queued_job_ = JobKind::None;
    int queued_arg_ = -1;

    // Debounce state for requestProcess() (UI thread only).
    bool pending_changes_ = false;
    int64_t last_change_ns_ = 0;
    // Set by cancelJob(), polled by the worker between stages and faces.
    std::atomic<bool> cancel_{false};
    std::atomic<bool> job_cancelled_{false};
    bool cancelRequested();

    // Result handoff from the worker; taken on the UI thread in poll().
    std::vector<uint8_t> pending_result_;
    int32_t pending_w_ = 0;
    int32_t pending_h_ = 0;

    // Pending identity images queued from the UI thread.
    std::vector<PendingIdentity> pending_identities_;
    std::mutex pending_mu_;

    // Persistent face library and the active-index -> stable-id map. The map
    // holds an empty string for a volatile identity; saveActiveIdentity()
    // writes it to face_db_ and fills the id in.
    FaceDb face_db_;
    std::vector<std::string> identity_ids_;
    uint32_t library_gen_ = 1;
    // Per-face ArcFace embeddings, filled by the worker during detection so the
    // UI can tell whether a detected face is already saved in the library.
    float face_embed[kMaxFaces][512]{};

    // Guards faces/patches/flags against the UI's snapshot/toggles.
    mutable std::mutex mu_;

    // Guards the identity library against the UI's label snapshot while the
    // worker appends to it.
    mutable std::mutex ident_mu_;

    // Set while a video workspace job owns the engine.
    std::atomic<bool> video_busy_{false};
    std::string video_engine_error_;

    ExportKind pending_export_ = ExportKind::None;
    std::string export_path_;
};

} // namespace app
