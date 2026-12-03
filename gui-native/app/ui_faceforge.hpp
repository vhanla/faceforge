#pragma once
// FaceForge native screen, drawn with the vendored AMUIE immediate-mode
// widgets and bound to the UI-agnostic app layer (app.hpp). The screen owns
// only presentation state: theme, scroll offsets, view toggles, dialog
// visibility and the video workspace pointer. Everything about the pipeline
// (engine, faces, identities, result, undo) lives in app::App and is read
// through `app`; the video pipeline lives in app::Video and is read through
// `video`.
//
// Textures are owned by the caller (the backend), so the screen renders image
// ids that the entry point fills from `app`/`video` each frame:
//   base_tex    pristine input image (the "Original" view)
//   result_tex  composed/retouched output (the normal view)
//   mask_tex    Studio retouch mask preview (red overlay; base resolution)
//   face_tex[]  per-face thumbnails
//   identity_tex[] identity thumbnails
//   vid_cur_tex / vid_res_tex / vid_face_tex[]  video frame, processed frame
//                                               and sequence face crops

#include "app.hpp"

#include "core/arena.hpp"
#include "core/types.hpp"

namespace app {
class Video;
}

enum class WindowAction { None, Minimize, Maximize, Close };
enum class AppMode { Photo, Video, Faces };

struct UIState {
    app::App* app = nullptr;

    bool light_theme = false;
    // Acrylic background: translucent surfaces over a compositor-blurred
    // desktop (set by the entry point from the window/platform options).
    bool acrylic = false;
    // True after the Settings checkbox was changed, until the next launch.
    bool acrylic_pending_restart = false;
    AppMode mode = AppMode::Photo;

    // Navigation rail:
    bool sidebar_expanded = false; // false = compact icon rail (~54px), true = expanded (~148px)

    // Photo mode settings
    bool overlay = true;
    bool original = false;
    bool fit = true;
    float zoom = 1.0f;
    // Viewport pan (logical px) applied on top of the fit/zoom placement. Reset
    // by Fit / 1:1 and driven by middle-mouse dragging over the canvas.
    float pan_x = 0.0f;
    float pan_y = 0.0f;

    float left_scroll = 0.0f;  // vertical scroll of the left sidebar (logical px)
    float studio_scroll = 0.0f;

    // Video workspace: the pipeline state lives in app::Video (owned by the
    // entry point); the screen only keeps presentation state.
    app::Video* video = nullptr;
    float video_left_scroll = 0.0f;
    float video_right_scroll = 0.0f;
    char video_path[512] = "";

    // Requests handled by the entry point (which owns the platform window):
    // 0 none, 1 paste image as target, 2 paste image as identity,
    // 3 paste video (unsupported).
    int paste_request = 0;

    // Canvas drag-out: the photo canvas publishes the displayed image rect and
    // whether dragging the result out is allowed (false in Studio).
    Rect canvas_drag_rect = {};
    bool canvas_drag_ready = false;

    // Video canvas textures, filled by the entry point each frame.
    uint64_t vid_cur_tex = 0;
    int vid_cur_tex_w = 0;
    int vid_cur_tex_h = 0;
    uint64_t vid_res_tex = 0;
    int vid_res_tex_w = 0;
    int vid_res_tex_h = 0;
    uint64_t vid_face_tex[8] = {};

    // ---- Faces page (persistent face library manager) ----
    // Backing data is rebuilt once per frame from app::App::faceMeta; the panel
    // functions read this vector instead of hitting the DB per lookup.
    std::vector<app::FaceEntry> faces_items;
    int faces_sel = -1;               // selected library index, or -1
    int faces_sel_seen = -2;          // reload the editor when the selection changes
    char faces_search[96] = "";       // fuzzy filter text
    int faces_group_filter = -1;      // -1 = all groups, else index into group list
    std::vector<std::string> faces_groups;
    // Cascading filters: the subgroup list follows the chosen group, the
    // expressions follow both and the tag chips follow all three.
    int faces_subgroup_filter = -1;
    std::vector<std::string> faces_subgroups;
    int faces_expression_filter = -1;
    std::vector<std::string> faces_expressions;
    int faces_tag_filter = -1;
    std::vector<std::string> faces_tags;
    // Grid grouping: 0 none, 1 group, 2 subgroup, 3 character, 4 expression,
    // 5 first tag.
    int faces_group_by = 0;
    // Saving a video project that references volatile identities.
    bool show_project_save_modal = false;
    bool project_save_then_quit = false;
    // Searchable identity picker. picker_mode: 0 closed, 1 photo face row,
    // 2 video face row, 3 default identity, 4 add from the face library.
    // picker_face is the row index.
    int picker_mode = 0;
    int picker_face = -1;
    char picker_search[96] = "";
    float picker_scroll = 0.0f;

    // Detected-face context menu (photo right sidebar): which row was
    // right-clicked, or -1.
    int faces_ctx_row = -1;

    // Editor buffers, copied from the selected entry.
    char face_name[64] = "";
    char face_character[64] = "";
    char face_group[64] = "";
    char face_subgroup[64] = "";
    char face_expression[64] = "";
    char face_tags[128] = "";

    // Dialogs / Modals
    bool show_settings = false;
    bool show_about = false;
    // Quit confirmation (Ctrl+Q, titlebar Close or window-manager close). The
    // entry point decides whether to prompt and fills the reason flags; the
    // screen draws the dialog and records the choice.
    bool show_quit_modal = false;
    bool quit_has_job = false;
    bool quit_has_unsaved = false;
    bool quit_confirmed = false;

    WindowAction window_action = WindowAction::None;
    bool header_drag = false;
    bool size_grip_hovered = false;
    bool size_grip_drag = false;

    char output_path[512] = "";
    char models_dir[512] = "models";
    int provider_index = 0; // 0 auto, 1 cuda, 2 cpu

    // Per-face context menu target (index, or -1).
    int face_menu_target = -1;

    // Canvas / thumbnail textures, filled by the entry point each frame.
    uint64_t base_tex = 0;
    int base_tex_w = 0;
    int base_tex_h = 0;
    uint64_t result_tex = 0;
    int result_tex_w = 0;
    int result_tex_h = 0;

    // Studio retouch mask overlay (straight-alpha RGBA, base resolution), owned by
    // the entry point. `mask_gen` from app::App drives uploads so the preview stays
    // in sync with the mask on the UI thread.
    uint64_t mask_tex = 0;
    int mask_tex_w = 0;
    int mask_tex_h = 0;
    uint32_t mask_gen_seen = 0;
    uint64_t face_tex[app::kMaxFaces] = {};
    uint64_t identity_tex[app::kMaxIdentities] = {};
    uint32_t identity_gen_seen = 0;
    // Library (persistent DB) thumbnails for the Faces page and the
    // add-from-gallery palette, indexed by library order.
    uint64_t library_tex[app::kMaxIdentities] = {};
    uint32_t library_gen_seen = 0;

    // Set for one frame by the entry point when it wants the Output field to
    // adopt a new default path (e.g. after opening a target).
    bool sync_output_path = false;

    // Statistics panel: process RSS, resampled about once per second (the core
    // query also touches NVML on CUDA builds, so it is not a per-frame call).
    float rss_mb = 0.0f;
    double rss_sample_t = -1.0;
};

void faceforge_draw(Arena* frame, UIContext* ui, UIState* state);
