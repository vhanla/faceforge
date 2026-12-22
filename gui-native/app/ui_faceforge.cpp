// FaceForge native screen (see ui_faceforge.hpp).
//
// This began as the AMUIE demo mockup and is now the real application screen:
// the photo workspace is driven by the UI-agnostic app layer (app::App) and the
// video workspace by app::Video. The draw pass never blocks on inference: both
// run their jobs on background worker threads and publish status, faces,
// frames and results, which this file reads through thread-safe snapshots.

#include "ui_faceforge.hpp"

#include "video.hpp"

#include "platform/window.hpp"

#include "core/font.hpp"
#include "core/theme.hpp"
#include "widgets/ui_widgets.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Injected by the CMake project (gui-native/CMakeLists.txt); packaging overrides
// it with the release version, a plain build keeps the development default.
#ifndef FACEFORGE_VERSION
#define FACEFORGE_VERSION "0.0.0-dev"
#endif

namespace {

constexpr float kDesignW = 1532.0f;
constexpr float kDesignH = 1027.0f;

// Stable id for the detected-face context menu.
constexpr uint64_t kFaceCtxMenuId = 0xfacec7u;

// Format into the frame arena. RenderCommands store a raw `const char*` that the
// backend consumes only after the whole UI pass (and this function) has returned,
// so a stack buffer would dangle and render as garbage. Arena memory lives until
// the frame is dispatched.
char* arena_fmt(Arena* a, const char* fmt, ...) {
    constexpr size_t kCap = 256;
    char* buf = static_cast<char*>(a->alloc(kCap, 1));
    if (!buf) return const_cast<char*>("");
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, kCap, fmt, args);
    va_end(args);
    return buf;
}


// ---- file chooser folders --------------------------------------------------
// Each native file dialog keeps its own last folder (persisted with the
// settings) so, for example, adding identities does not reopen in the folder
// last used for a video or a target. The platform choosers only take an initial
// path, so the app has to remember this itself.

std::string file_name(const std::string& path) {
    const size_t idx = path.find_last_of("/\\");
    return idx == std::string::npos ? path : path.substr(idx + 1);
}

// Start folder for an open chooser: the folder remembered for that dialog, or
// the folder of the current value. A trailing separator marks it as a folder
// for the platform chooser (Windows needs it; GTK/Qt accept it too). An empty
// result makes the chooser use its own default.
std::string chooser_start(const std::string& remembered, const std::string& value) {
    const std::string dir = !remembered.empty() ? remembered : config::dirName(value);
    if (dir.empty()) return "";
    if (dir.back() == '/' || dir.back() == '\\') return dir;
    return dir + config::separator();
}

// Start for a save chooser: the remembered folder plus a file name, keeping the
// current name when there is one.
std::string save_start(const std::string& remembered, const std::string& current,
                       const char* fallback_name) {
    std::string name = file_name(current);
    if (name.empty()) name = fallback_name;
    if (!remembered.empty()) return config::join(remembered, name);
    return current.empty() ? std::string(fallback_name) : current;
}

// Store the folder of a just-picked file for its chooser.
void remember_folder(std::string& dir, const std::string& chosen) {
    const std::string d = config::dirName(chosen);
    if (!d.empty()) dir = d;
}

void choose_identity_file(app::App* app) {
    if (!app) return;
    const std::string start = chooser_start(app->identity_dir, "");
    const std::string p = platform::open_file_dialog(
        "Add identity image", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff", start.c_str());
    if (p.empty()) return;
    remember_folder(app->identity_dir, p);
    app->markConfigDirty();
    app->addIdentityFile(p);
}

void choose_target_file(app::App* app, UIState* state) {
    if (!app) return;
    const std::string start = chooser_start(app->target_dir, app->target_path);
    const std::string p = platform::open_file_dialog(
        "Open target image", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff", start.c_str());
    if (p.empty()) return;
    remember_folder(app->target_dir, p);
    app->markConfigDirty();
    app->openTarget(p);
    state->sync_output_path = true;
}

void choose_video_file(app::App* app, UIState* state) {
    app::Video* v = state->video;
    if (!app || !v) return;
    const std::string start = chooser_start(app->video_dir, state->video_path);
    const std::string p = platform::open_file_dialog(
        "Open video", "*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.mpg *.mpeg", start.c_str());
    if (p.empty()) return;
    remember_folder(app->video_dir, p);
    app->markConfigDirty();
    v->openPath(p);
    std::snprintf(state->video_path, sizeof(state->video_path), "%s", p.c_str());
}

void choose_output_file(app::App* app, UIState* state, bool save_now) {
    if (!app) return;
    const std::string start = save_start(app->output_dir, state->output_path, "output.png");
    const std::string p = platform::save_file_dialog(
        save_now ? "Save result image" : "Choose output file",
        "*.png *.jpg *.jpeg *.webp *.bmp", start.c_str(), "output.png");
    if (p.empty()) return;
    remember_folder(app->output_dir, p);
    app->markConfigDirty();
    std::snprintf(state->output_path, sizeof(state->output_path), "%s", p.c_str());
    app->save_path = p;
    app->save_explicit = true;
    if (save_now) app->saveResult(p);
}


// Icon codepoints baked by tools/gen_assets.py.
enum Icon : uint32_t {
    ICON_USER = 0xE001,
    ICON_SPARKLES = 0xE002,
    ICON_CLOCK = 0xE003,
    ICON_PANELS = 0xE004,
    ICON_CHART = 0xE005,
    ICON_SAVE = 0xE006,
    ICON_COPY = 0xE007,
    ICON_PLAY = 0xE008,
    ICON_TRASH = 0xE009,
    ICON_CHEVRON = 0xE00A,
    ICON_IMAGE_PLUS = 0xE00B,
    ICON_SETTINGS = 0xE00C,
    ICON_INFO = 0xE00D,
    ICON_PLUS = 0xE00E,
    ICON_X = 0xE00F,
    ICON_MINUS = 0xE010,
    ICON_SQUARE = 0xE011,
    ICON_EXTERNAL = 0xE012,
    ICON_UNDO = 0xE013,
    ICON_REDO = 0xE014,
    ICON_FOLDER = 0xE015,
    ICON_SCAN_FACE = 0xE016,
    ICON_CHECK = 0xE017,
    ICON_IMAGE = 0xE018,
    ICON_CLIPBOARD = 0xE019,
    ICON_ROTATE_CCW = 0xE01B,
    ICON_MONITOR = 0xE01E,
    ICON_LOGO = 0xE01F,
    ICON_SLIDERS = 0xE020,
    ICON_HISTORY = 0xE021,
    ICON_BOX = 0xE022,
    ICON_FOLDER_CLOSED = 0xE023,
    ICON_PHOTO = 0xE024,
    ICON_USER_FILLED = 0xE030,
    ICON_SLIDERS_FILLED = 0xE031,
    ICON_HISTORY_FILLED = 0xE032,
    ICON_BOX_FILLED = 0xE033,
    ICON_FOLDER_FILLED = 0xE034,
    ICON_CHART_BARS = 0xE035,
    ICON_SETTINGS_FILLED = 0xE036,
    ICON_SCAN_FACE_FILLED = 0xE037,
    ICON_SCAN_PERSON = 0xE107,
    ICON_IMAGE_HERO = 0xE106,
    ICON_SCAN_LARGE = 0xE103,
    ICON_USER_LARGE = 0xE104,
    ICON_PLAY_FILLED = 0xE105,
    ICON_SCAN_FACE_LARGE = 0xE101,
};

// Demo-local tones measured from the reference screenshot.
constexpr Color kToolbarBtn{0x25, 0x28, 0x2e, 0xff};
constexpr Color kToolbarText{0xee, 0xf0, 0xf2, 0xff};
constexpr Color kControlText{0xf0, 0xf2, 0xf4, 0xff};
constexpr Color kFacesCard{0x22, 0x24, 0x2a, 0xff};

inline bool demo_dark(const Theme& t) {
    return static_cast<int>(t.bg_app.r) + t.bg_app.g + t.bg_app.b < 384;
}
inline Color tone_toolbar_btn(const Theme& t) {
    return demo_dark(t) ? kToolbarBtn : t.bg_control;
}
inline Color tone_toolbar_text(const Theme& t) {
    return demo_dark(t) ? kToolbarText : t.text;
}
inline Color tone_control_text(const Theme& t) {
    return demo_dark(t) ? kControlText : t.text;
}
inline Color tone_faces_card(const Theme& t) {
    return demo_dark(t) ? kFacesCard : t.bg_raised;
}

struct Layout {
    float w;
    float h;
    float header_h = 64.0f;
    float toolbar_h = 57.0f;
    float status_h = 26.0f;
    float rail_w = 54.0f;
    float left_x = 54.0f;
    float left_w = 288.0f;
    float right_w = 255.0f;
    float right_x = 1267.0f;
    float canvas_x = 352.0f;
    float canvas_y = 196.0f;
    float canvas_w = 900.0f;
    float canvas_h = 740.0f;
    bool show_right = true;
};

inline Layout compute_layout(const UIContext* ctx, const UIState* state) {
    Layout L;
    L.w = ctx->screen_w > 0.0f ? ctx->screen_w : kDesignW;
    L.h = ctx->screen_h > 0.0f ? ctx->screen_h : kDesignH;
    const Theme& t = *ctx->theme;

    L.rail_w = state->sidebar_expanded ? 148.0f : 54.0f;
    L.left_x = L.rail_w;
    L.left_w = 288.0f;

    L.show_right = L.w >= (t.bp_sidebar_collapsed + L.rail_w);
    if (!L.show_right) {
        L.right_w = 0.0f;
        L.right_x = L.w;
    } else {
        L.right_x = L.w - 265.0f;
    }

    L.canvas_x = L.left_x + L.left_w + 10.0f;
    L.canvas_y = 124.0f + 68.0f; // 192.0f
    const float right_edge = L.show_right ? L.right_x - 19.0f : L.w - 19.0f;
    L.canvas_w = right_edge - L.canvas_x;
    L.canvas_h = L.h - L.status_h - 10.0f - L.canvas_y;
    if (L.canvas_w < 120.0f) L.canvas_w = 120.0f;
    if (L.canvas_h < 120.0f) L.canvas_h = 120.0f;
    return L;
}

void section_header(Arena* a, UIContext* ctx, const Theme& t, float left_x, float top,
                    uint32_t icon, const char* label) {
    ui_icon(a, ctx, left_x + 20.0f, top, icon, t.accent, 24.5f);
    ui_text_bold(a, ctx, left_x + 55.5f, top - 0.5f, label, t.text, 15.0f);
}

bool toolbar_text_button(Arena* a, UIContext* ctx, Rect r, const char* label) {
    const Theme& t = *ctx->theme;
    const uint64_t id = ui_get_id(ctx, label, static_cast<uint64_t>(r.x * 1000.0f + r.y));
    const UIInteraction inter = ui_process_interaction(ctx, id, r);
    const Color bg = ui_hover_color(tone_toolbar_btn(t), inter.hovered, inter.pressed);
    ui_rect(a, ctx, r, bg, 7.0f);
    ui_text_bold(a, ctx, r.x + (r.w - text_width(label, 14.0f, 1)) * 0.5f,
                 r.y + (r.h - font_line_height(14.0f)) * 0.5f - 0.7f,
                 label, inter.hovered ? color_lighten(tone_toolbar_text(t), 12) : tone_toolbar_text(t), 14.0f);
    return inter.clicked;
}

bool pill(Arena* a, UIContext* ctx, const Theme& t, Rect r, const char* label,
          bool active) {
    const uint64_t id = ui_get_id(ctx, label, static_cast<uint64_t>(r.x * 1000.0f + r.y));
    const UIInteraction inter = ui_process_interaction(ctx, id, r);
    const Color bg = active ? t.accent : ui_hover_color(t.bg_control, inter.hovered, inter.pressed);
    ui_rect(a, ctx, r, bg, 10.0f);
    if (active) ui_text_center(a, ctx, r, label, t.on_accent, 14.2f, 1);
    else ui_text_center(a, ctx, r, label, t.text, 14.2f, 1);
    return inter.clicked;
}

app::App* app_of(UIState* state) { return state->app; }

// ---------------------------------------------------------------------------
// 1. Navigation Rail (Collapsible Sidebar Menu)
// ---------------------------------------------------------------------------
void nav_sidebar(Arena* a, UIContext* ctx, UIState* state, float rail_w) {
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float status_h = 26.0f;
    const float rail_h = H - 64.0f - status_h;

    ui_rect(a, ctx, Rect{0, 64, rail_w, rail_h}, t.bg_header);
    ui_separator(a, ctx, rail_w - 1.0f, 64, 1.0f, color_alpha(t.border, 0xc0));

    const Rect toggle_r = state->sidebar_expanded
                              ? Rect{rail_w - 42.0f, 72.0f, 34.0f, 32.0f}
                              : Rect{9.0f, 72.0f, 36.0f, 32.0f};
    if (ui_icon_button(a, ctx, toggle_r, ICON_PANELS, t.text_muted, t.bg_control_hover, 6.0f, 17.0f)) {
        state->sidebar_expanded = !state->sidebar_expanded;
    }

    auto draw_rail_item = [&](float y, uint32_t icon, const char* label, bool active) -> bool {
        const Rect r = state->sidebar_expanded
                           ? Rect{8.0f, y, rail_w - 16.0f, 40.0f}
                           : Rect{7.0f, y, 40.0f, 40.0f};
        const uint64_t id = ui_get_id(ctx, label, (uint64_t)icon ^ (uint64_t)(r.x * 1000.0f + r.y));
        const UIInteraction in = ui_process_interaction(ctx, id, r);

        const Color bg = active ? t.accent : (in.hovered ? t.bg_control_hover : Color{0, 0, 0, 0});
        if (bg.a > 0) {
            ui_rect(a, ctx, r, in.pressed ? color_darken(bg, 15) : bg, 8.0f);
        }
        if (active) {
            ui_rect(a, ctx, Rect{0, y + 6.0f, 3.5f, 28.0f}, t.accent, 2.0f);
        }

        const Color fg = active ? t.on_accent : (in.hovered ? t.text : color_mix(t.text_muted, t.text, 0.35f));
        if (state->sidebar_expanded) {
            ui_icon(a, ctx, r.x + 12.0f, r.y + 10.0f, icon, fg, 20.0f);
            ui_text_bold(a, ctx, r.x + 40.0f, r.y + 11.0f, label, fg, 14.0f);
        } else {
            ui_icon_center(a, ctx, r, icon, fg, 20.0f);
        }
        return in.clicked;
    };

    if (draw_rail_item(116.0f, ICON_PHOTO, "Photo", state->mode == AppMode::Photo)) {
        state->mode = AppMode::Photo;
        state->fit = true;
        state->zoom = 1.0f;
        state->pan_x = 0.0f;
        state->pan_y = 0.0f;
    }
    if (draw_rail_item(162.0f, ICON_PLAY_FILLED, "Video", state->mode == AppMode::Video)) {
        state->mode = AppMode::Video;
        state->fit = true;
        state->zoom = 1.0f;
        state->pan_x = 0.0f;
        state->pan_y = 0.0f;
    }

    const float bot_y = 64.0f + rail_h - 10.0f;

    // Faces sits just above Settings in the bottom group.
    if (draw_rail_item(bot_y - 128.0f, ICON_SCAN_PERSON, "Faces", state->mode == AppMode::Faces)) {
        state->mode = AppMode::Faces;
        state->show_settings = false;
        state->show_about = false;
    }

    ui_separator(a, ctx, 8.0f, bot_y - 94.0f, rail_w - 16.0f, color_alpha(t.border, 0x80));

    if (draw_rail_item(bot_y - 84.0f, ICON_SETTINGS_FILLED, "Settings", state->show_settings)) {
        state->show_settings = !state->show_settings;
        if (state->show_settings) state->show_about = false;
    }
    if (draw_rail_item(bot_y - 40.0f, ICON_INFO, "About", state->show_about)) {
        state->show_about = !state->show_about;
        if (state->show_about) state->show_settings = false;
    }
}

// ---------------------------------------------------------------------------
// 2. Header
// ---------------------------------------------------------------------------
void header(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    ui_rect(a, ctx, Rect{0, 0, W, 64}, t.bg_header);
    ui_separator(a, ctx, 0, 63.5f, W, color_alpha(t.border, 0x90));

    ui_icon_gradient(a, ctx, 19.0f, 13.8f, ICON_LOGO, Color{0x41, 0x76, 0xee, 0xff},
                     Color{0xb3, 0x2e, 0xf2, 0xff}, 32.0f);
    ui_text_bold(a, ctx, 67.0f, 18.0f, "FaceForge", t.text, 15.0f);
    ui_text(a, ctx, 152.0f, 21.0f, "restore \xC2\xB7 swap \xC2\xB7 enhance", t.text_dim, 12.0f);

    const Rect btn_close{W - 48.0f, 15, 32, 28};
    const Rect btn_max{W - 108.0f, 15, 32, 28};
    const Rect btn_min{W - 168.0f, 15, 32, 28};

    const bool over_buttons =
        ui_hovered(ctx, btn_min) || ui_hovered(ctx, btn_max) || ui_hovered(ctx, btn_close);

    if (ui_icon_button(a, ctx, btn_min, ICON_MINUS, t.text, t.bg_control_hover, 6.0f, 17.0f))
        state->window_action = WindowAction::Minimize;
    if (ui_icon_button(a, ctx, btn_max, ICON_SQUARE, t.text, t.bg_control_hover, 6.0f, 15.0f))
        state->window_action = WindowAction::Maximize;
    if (ui_icon_button(a, ctx, btn_close, ICON_X, t.text, t.danger, 6.0f, 22.0f))
        state->window_action = WindowAction::Close;

    state->header_drag = !over_buttons && ui_hovered(ctx, Rect{0, 0, W - 170.0f, 64});
}

// ---------------------------------------------------------------------------
// 3. Top Toolbar
// ---------------------------------------------------------------------------
void toolbar(Arena* a, UIContext* ctx, UIState* state, float rail_w) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float tool_w = W - rail_w;

    if (state->mode == AppMode::Faces) {
        ui_rect(a, ctx, Rect{rail_w, 65, tool_w, 56}, t.bg_toolbar);
        ui_rect(a, ctx, Rect{rail_w, 64, tool_w, 1}, color_darken(t.bg_toolbar, 3));
        ui_rect(a, ctx, Rect{rail_w, 121, tool_w, 1}, Color{0x1a, 0x1c, 0x21, 0xff});
        section_header(a, ctx, t, rail_w + 8.0f, 83.0f, ICON_SCAN_PERSON, "Face library");
        ui_text(a, ctx, rail_w + 220.0f, 88.0f,
                "Reusable identities grouped by franchise, character and expression",
                t.text_dim, 12.5f);
        return;
    }

    ui_rect(a, ctx, Rect{rail_w, 65, tool_w, 56}, t.bg_toolbar);
    ui_rect(a, ctx, Rect{rail_w, 64, tool_w, 1}, color_darken(t.bg_toolbar, 3));
    ui_rect(a, ctx, Rect{rail_w, 121, tool_w, 1}, Color{0x1a, 0x1c, 0x21, 0xff});
    ui_rect(a, ctx, Rect{rail_w, 122, tool_w, 2}, Color{0x12, 0x13, 0x17, 0xff});

    app::App* app = app_of(state);
    const bool busy = app && app->busy();

    const float start_x = rail_w + 14.0f;
    float cur_x = start_x;

    static const char* kPhotoLabels[] = {"Open target...", "Paste target",
                                         "Add identity...", "Paste identity"};
    static const char* kVideoLabels[] = {"Open video...", "Paste video",
                                         "Add identity...", "Paste identity"};
    static const float kToolbarW[] = {114.0f, 106.0f, 114.0f, 112.0f};
    const bool video = state->mode == AppMode::Video;
    const char* const* labels = video ? kVideoLabels : kPhotoLabels;
    const float right_limit = W - 20.0f;
    for (int i = 0; i < 4; ++i) {
        if (cur_x + kToolbarW[i] > right_limit) break;
        const Rect r{cur_x, 74, kToolbarW[i], 40};
        if (toolbar_text_button(a, ctx, r, labels[i])) {
            if (!app) {
            } else if (video) {
                if (i == 0) {
                    choose_video_file(app, state);
                } else if (i == 1) {
                    state->paste_request = 3;
                } else if (i == 2) {
                    choose_identity_file(app);
                } else {
                    state->paste_request = 2;
                }
            } else if (i == 0) {
                choose_target_file(app, state);
            } else if (i == 1) {
                state->paste_request = 1;
            } else if (i == 2) {
                choose_identity_file(app);
            } else {
                state->paste_request = 2;
            }
        }
        cur_x += kToolbarW[i] + 8.0f;
    }

    const Rect readout{W - 200.0f, 74, 180, 40};
    if (readout.x >= cur_x + 130.0f) {
        const char* txt;
        if (app && !app->providerName().empty()) {
            txt = arena_fmt(a, "Engine %s", app->providerName().c_str());
        } else if (busy && app) {
            txt = arena_fmt(a, "%s %d%%", app::stageText(app->stage()),
                            app->progressPermille() / 10);
        } else {
            txt = "Engine idle";
        }
        ui_text_right(a, ctx, readout, txt, t.text_dim, 12.0f);
    }
}

// ---------------------------------------------------------------------------
// 4. Photo Mode: Left Sidebar, Center Canvas, Right Sidebar
// ---------------------------------------------------------------------------
void photo_left_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float x = L.left_x;
    const float w = L.left_w;
    const float view_y = 124.0f;
    const float view_bottom = H - L.status_h;

    ui_rect(a, ctx, Rect{x, view_y, w, view_bottom - view_y}, t.bg_panel);
    ui_separator(a, ctx, x + w - 0.5f, view_y, 1.0f, t.border);

    app::App* app = app_of(state);
    app::IdentitiesSnapshot ids;
    if (app) ids = app->identitiesSnapshot();

    const float footer_h = 68.0f;
    const float scroll_view_bottom = view_bottom - footer_h;
    // The expanded Studio panel adds ~250 px of controls plus the shifted Output
    // section, so give the scroll range room for it.
    const bool studio_open = app && app->studio;
    const float content_bottom = studio_open ? 1298.0f : 838.0f;
    const float max_scroll = std::max(0.0f, content_bottom - (scroll_view_bottom - view_y));
    state->left_scroll = std::clamp(state->left_scroll, 0.0f, max_scroll);
    const float oy = view_y + 12.0f - state->left_scroll;

    ui_clip(a, ctx, Rect{x, view_y, w, scroll_view_bottom - view_y});

    // Identities
    section_header(a, ctx, t, x, oy, ICON_USER_FILLED, "Identities");
    if (ids.count == 0) {
        ui_text(a, ctx, x + 21.0f, oy + 36.0f, "No identities yet.", t.text, 14.4f);
        ui_text(a, ctx, x + 21.0f, oy + 61.0f, "Add a file or pick a saved face.", t.text_dim,
                13.5f);
    } else {
        // Up to five identity chips; the default gets an accent ring.
        const float chip = 44.0f;
        const float gap = 7.0f;
        const int max_chips = 5;
        for (int i = 0; i < ids.count && i < max_chips; ++i) {
            const Rect cr{x + 21.0f + static_cast<float>(i) * (chip + gap), oy + 34.0f, chip, chip};
            const uint64_t cid = ui_hash_int(static_cast<uint64_t>(i), 0x1d3e);
            const UIInteraction in = ui_process_interaction(ctx, cid, cr);
            if (state->identity_tex[i] != 0) {
                ui_image(a, ctx, cr, state->identity_tex[i], Color{0xff, 0xff, 0xff, 0xff});
            } else {
                ui_rect(a, ctx, cr, t.bg_raised, 6.0f);
                ui_icon_center(a, ctx, cr, ICON_USER_FILLED, t.text_muted, 20.0f);
            }
            const bool is_default = i == ids.default_identity;
            const Color ring = is_default ? t.accent
                                          : (in.hovered ? t.text_muted : color_alpha(t.border, 0xc0));
            ui_rect_border(a, ctx, cr, ring, 6.0f, is_default ? 2.5f : 1.0f);
            bool save_clicked = false;
            if (!ids.saved[i]) {
                const Rect dot{cr.x + 3.0f, cr.y + 3.0f, 9.0f, 9.0f};
                ui_rect(a, ctx, dot, Color{0xe6, 0xa8, 0x3a, 0xff}, 4.5f);
                const Rect sv{cr.x + 2.0f, cr.y + cr.h - 15.0f, 13.0f, 13.0f};
                const UIInteraction sin = ui_process_interaction(
                    ctx, ui_hash_int(static_cast<uint64_t>(i), 0x1d40), sv);
                ui_rect(a, ctx, sv, sin.hovered ? t.accent : color_alpha(t.bg_window, 0xd8),
                        6.0f);
                ui_icon_center(a, ctx, sv, ICON_CHECK, sin.hovered ? t.on_accent : t.text, 8.0f);
                save_clicked = sin.clicked;
            }
            if (save_clicked && app) {
                app->saveActiveIdentity(i);
            } else if (in.clicked && app) {
                app->selectDefaultIdentity(i);
            }
        }
        if (ids.count > max_chips) {
            ui_text(a, ctx, x + 21.0f + static_cast<float>(max_chips) * (chip + gap), oy + 48.0f,
                    arena_fmt(a, "+%d", ids.count - max_chips), t.text_dim, 13.0f);
        }
        const int di = std::clamp(ids.default_identity, 0, ids.count - 1);
        ui_text(a, ctx, x + 21.0f, oy + 82.0f,
                ui_text_ellipsized(a, arena_fmt(a, "Default: %s", ids.labels[di].c_str()),
                                   12.5f, 0, 245.0f),
                t.text_dim, 12.5f);
    }

    const Rect ident_area{x + 21.0f, oy + 30.0f, 245.0f, 105.0f};
    const uint64_t ident_menu_id = ui_hash_str("identities_ctx_menu");
    ui_context_menu_area(ctx, ident_menu_id, ident_area);

    static const MenuItem kIdentMenuItems[] = {
        { .label = "Add identity from gallery", .icon = ICON_SCAN_PERSON },
        { .label = "Add identity...", .icon = ICON_PLUS },
        { .label = "Paste identity", .icon = ICON_CLIPBOARD, .shortcut = "Ctrl+V" },
        { .separator = true },
        { .label = "Clear all", .icon = ICON_TRASH }
    };
    const int ident_pick = ui_context_menu(a, ctx, ident_menu_id, kIdentMenuItems, 5, &t);
    if (app) {
        if (ident_pick == 0) {
            state->picker_mode = 4;
            state->picker_face = -1;
            state->picker_search[0] = 0;
            state->picker_scroll = 0.0f;
        } else if (ident_pick == 1) {
            choose_identity_file(app);
        } else if (ident_pick == 2) {
            state->paste_request = 2;
        } else if (ident_pick == 4) {
            app->clearIdentities();
        }
    }

    if (ui_button_icon_text(a, ctx, Rect{x + 21.0f, oy + 100.0f, 133.0f, 42.0f}, ICON_PLUS, "Add...",
                            t.accent_dim, 8.0f, 18.0f, 14.0f, true)) {
        if (app) {
            choose_identity_file(app);
        }
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 163.0f, oy + 100.0f, 103.0f, 42.0f}, ICON_TRASH, "Clear",
                            t.bg_control, 8.0f, 18.0f, 13.5f, true, tone_control_text(t))) {
        if (app) app->clearIdentities();
    }

    // Quality
    float qy = oy + 168.0f;
    section_header(a, ctx, t, x, qy, ICON_SLIDERS_FILLED, "Quality");
    ui_text(a, ctx, x + 22.0f, qy + 38.0f, "Restore", t.text, 13.5f, 2);

    // Face restoration. Real-ESRGAN x2/x4 used to live here too, but the core
    // resizes its output straight back to the input size, so they added nothing;
    // a real upscaler is a separate feature (see docs/upscaling.md).
    static const char* kEnhancers[] = {
        "None",
        "GFPGAN 1.4"
    };
    const Rect combo{x + 109.0f, qy + 32.0f, 157.0f, 32.0f};
    int enhancer_index = app ? std::clamp(static_cast<int>(app->enhancer), 0, 1) : 0;
    if (ui_combo(a, ctx, combo, kEnhancers, 2, &enhancer_index, &t)) {
        if (app) {
            app->enhancer = static_cast<app::Enhancer>(enhancer_index);
            app->requestProcess();
        }
    }

    bool restore = app ? app->restore_mouth : true;
    bool grain = app ? (app->grain_match > 0) : false;
    bool fast = app ? app->fast_preview : true;
    bool unload = app ? app->unload_after_run : false;
    ui_checkbox(a, ctx, x + 24.0f, qy + 75.0f, "Restore mouths from original", &restore, &t);
    ui_checkbox(a, ctx, x + 24.0f, qy + 103.0f, "Match input grain", &grain, &t);
    ui_checkbox(a, ctx, x + 24.0f, qy + 131.0f, "Fast preview (downscaled)", &fast, &t);
    ui_checkbox(a, ctx, x + 24.0f, qy + 159.0f, "Unload models between runs", &unload, &t);
    if (app) {
        if (restore != app->restore_mouth) {
            app->restore_mouth = restore;
            app->requestProcess();
        }
        if (grain != (app->grain_match > 0)) {
            app->grain_match = grain ? 100 : 0;
            app->requestProcess();
        }
        if (fast != app->fast_preview) {
            app->fast_preview = fast;
            app->requestProcess();
        }
        if (unload != app->unload_after_run) { app->unload_after_run = unload; app->markConfigDirty(); }
    }

    // Real-ESRGAN upscale of the composed result. Kept out of the enhancer
    // combo on purpose: restoring faces and enlarging the frame are different
    // operations (see docs/upscaling.md). Presets only appear when they would
    // actually enlarge the input, so the list stays short.
    const float uy = qy + 196.0f;
    ui_text(a, ctx, x + 22.0f, uy + 6.0f, "Upscale", t.text, 13.5f, 2);
    const char* up_labels[8];
    int up_scales[8];
    int up_targets[8];
    int up_count = 0;
    up_labels[up_count] = "Off"; up_scales[up_count] = 0; up_targets[up_count] = 0; ++up_count;
    up_labels[up_count] = "2x"; up_scales[up_count] = 2; up_targets[up_count] = 0; ++up_count;
    up_labels[up_count] = "4x"; up_scales[up_count] = 4; up_targets[up_count] = 0; ++up_count;
    const int in_h = app ? app->base.height : 0;
    const float in_ar =
        (app && app->base.height > 0)
            ? static_cast<float>(app->base.width) / static_cast<float>(app->base.height)
            : 0.0f;
    if (in_h > 0 && std::fabs(in_ar - 16.0f / 9.0f) < 0.02f) {
        static const struct {
            const char* label;
            int h;
        } kPresets[] = {{"1080p", 1080}, {"1440p", 1440}, {"4K", 2160}};
        for (const auto& p : kPresets) {
            if (p.h > in_h && up_count < 8) {
                up_labels[up_count] = p.label;
                up_scales[up_count] = 0;
                up_targets[up_count] = p.h;
                ++up_count;
            }
        }
    }
    int up_idx = 0;
    bool up_matched = false;
    if (app) {
        for (int i = 0; i < up_count; ++i) {
            if (app->upscale_scale == up_scales[i] &&
                app->upscale_target_h == up_targets[i]) {
                up_idx = i;
                up_matched = true;
            }
        }
        // A preset can become invalid when a different input is loaded (e.g. 4K
        // chosen, then a smaller-than-4K image opened). Fall back to Off so the
        // shown selection always matches the state the worker will use.
        if (!up_matched) {
            app->upscale_scale = 0;
            app->upscale_target_h = 0;
            up_idx = 0;
        }
    }
    if (ui_combo(a, ctx, Rect{x + 109.0f, uy, 157.0f, 32.0f}, up_labels, up_count, &up_idx,
                 &t)) {
        if (app) {
            app->upscale_scale = up_scales[up_idx];
            app->upscale_target_h = up_targets[up_idx];
            app->requestProcess();
        }
    }

    // Cost and fallback note: one short line instead of a panel of options. It
    // shows the predicted output size, flags a CPU run (Real-ESRGAN is slow
    // without CUDA) and turns red when the result is large enough to be
    // painful (the model cost grows with the number of pixels and tiles).
    if (app && app->base.valid()) {
        const bool up_on = app->upscale_scale > 0 || app->upscale_target_h > 0;
        const int bw = app->base.width;
        const int bh = app->base.height;
        if (up_on && bw > 0 && bh > 0) {
            int ow = 0;
            int oh = 0;
            if (app->upscale_target_h > 0) {
                oh = app->upscale_target_h;
                ow = static_cast<int>(std::lround(static_cast<double>(oh) * bw / bh));
            } else {
                ow = bw * app->upscale_scale;
                oh = bh * app->upscale_scale;
            }
            const double mp = static_cast<double>(ow) * oh / 1e6;
            const bool cpu = !app->providerName().empty() && app->providerName() != "cuda";
            const bool huge = static_cast<int64_t>(ow) * oh > 16000000;
            char tail[48] = "";
            if (cpu) std::snprintf(tail, sizeof(tail), " \xC2\xB7 CPU (slow)");
            if (huge) {
                ui_text(a, ctx, x + 24.0f, uy + 38.0f,
                        arena_fmt(a, "-> %dx%d (%.1f MP) \xC2\xB7 very large%s", ow, oh, mp,
                                  tail),
                        t.danger, 11.5f, 2);
            } else {
                ui_text(a, ctx, x + 24.0f, uy + 38.0f,
                        arena_fmt(a, "-> %dx%d (%.1f MP)%s", ow, oh, mp, tail), t.text_dim,
                        11.5f, 2);
            }
        } else {
            ui_text(a, ctx, x + 24.0f, uy + 38.0f, "Native size", t.text_dim, 11.5f, 2);
        }
    }

    // Studio
    float sy = qy + 278.0f;
    section_header(a, ctx, t, x, sy, ICON_BOX_FILLED, "Studio");

    if (studio_open) {
        const float b = 245.0f;
        const Rect close_r{x + 21.0f, sy + 30.0f, b * 0.52f, 36.0f};
        if (ui_button_icon_text(a, ctx, close_r, ICON_X, "Close", t.bg_control, 7.0f, 14.0f,
                                14.0f, true, tone_control_text(t))) {
            // Leaving Studio keeps the retouch: the mask is part of the edit, so
            // it must stay applied on the canvas and on export. Only the editing
            // UI (overlay, brush) goes away.
            if (app) { app->studio = false; app->invalidateView(); }
        }
        const Rect clear_r{x + 21.0f + b * 0.52f, sy + 30.0f, b * 0.46f, 36.0f};
        if (ui_button_icon_text(a, ctx, clear_r, ICON_TRASH, "Clear retouch", t.bg_control, 7.0f,
                                14.0f, 13.0f, true, tone_control_text(t))) {
            if (app) { app->studioReset(); }
        }

        // Erase / Restore mode.
        const float cy = sy + 110.0f;
        ui_text(a, ctx, x + 21.0f, cy + 4.0f, "Mode", t.text, 13.5f, 2);
        const float bx = x + 21.0f;
        const Color mode_col = tone_control_text(t);
        const uint64_t er_id = ui_hash_str("studio_erase");
        const UIInteraction er_in =
            ui_process_interaction(ctx, er_id, Rect{bx, cy + 4.0f, 56.0f, 30.0f});
        if (er_in.clicked) {
            if (app) { app->studio_erase = true; app->invalidateView(); }
        }
        ui_rect(a, ctx, Rect{bx, cy + 4.0f, 56.0f, 30.0f},
                er_in.hovered || er_in.pressed ? t.accent : t.bg_control, 6.0f);
        ui_text_center(a, ctx, Rect{bx, cy + 4.0f, 56.0f, 30.0f}, "Erase",
                       (er_in.hovered || er_in.pressed) ? t.on_accent : mode_col, 13.0f, 1);
        const uint64_t re_id = ui_hash_str("studio_restore");
        const UIInteraction re_in = ui_process_interaction(ctx, re_id,
                                                           Rect{bx + 58.0f, cy + 4.0f, 68.0f, 30.0f});
        if (re_in.clicked) {
            if (app) { app->studio_erase = false; app->invalidateView(); }
        }
        ui_rect(a, ctx, Rect{bx + 58.0f, cy + 4.0f, 68.0f, 30.0f},
                re_in.hovered || re_in.pressed ? t.accent : t.bg_control, 6.0f);
        ui_text_center(a, ctx, Rect{bx + 58.0f, cy + 4.0f, 68.0f, 30.0f}, "Restore",
                       (re_in.hovered || re_in.pressed) ? t.on_accent : mode_col, 13.0f, 1);
        ui_rect_border(a, ctx, Rect{bx, cy + 4.0f, 128.0f, 30.0f}, t.border, 6.0f, 1.0f);

        // Size, hardness, opacity sliders.
        const float s = sy + 182.0f;
        ui_text(a, ctx, x + 21.0f, s + 4.0f, "Brush size", t.text, 13.5f, 2);
        const Rect size_r{bx, s + 26.0f, 210.0f, 24.0f};
        if (app) {
            const bool changed = ui_slider(a, ctx, size_r, &app->studio_size, 2.0f, 200.0f, &t);
            if (changed) app->invalidateView();
        }
        ui_text(a, ctx, bx + 220.0f, s + 28.0f, arena_fmt(a, "%.0f px", app ? app->studio_size : 60.0f),
                t.text_dim, 12.5f);

        const float h = sy + 222.0f;
        ui_text(a, ctx, x + 21.0f, h + 4.0f, "Hardness", t.text, 13.5f, 2);
        const Rect hard_r{bx, h + 26.0f, 210.0f, 24.0f};
        if (app) {
            const bool changed = ui_slider(a, ctx, hard_r, &app->studio_hard, 0.0f, 1.0f, &t);
            if (changed) app->invalidateView();
        }
        ui_text(a, ctx, bx + 220.0f, h + 28.0f, arena_fmt(a, "%.2f", app ? app->studio_hard : 0.6f),
                t.text_dim, 12.5f);

        const float o = sy + 262.0f;
        ui_text(a, ctx, x + 21.0f, o + 4.0f, "Opacity", t.text, 13.5f, 2);
        const Rect op_r{bx, o + 26.0f, 210.0f, 24.0f};
        if (app) {
            const bool changed = ui_slider(a, ctx, op_r, &app->studio_opac, 0.01f, 1.0f, &t);
            if (changed) app->invalidateView();
        }
        ui_text(a, ctx, bx + 220.0f, o + 28.0f, arena_fmt(a, "%.2f", app ? app->studio_opac : 0.9f),
                t.text_dim, 12.5f);

        // View options.
        const float v = sy + 302.0f;
        ui_text(a, ctx, x + 21.0f, v + 4.0f, "View", t.text, 13.5f, 2);
        if (app) {
            if (ui_checkbox(a, ctx, bx, v + 26.0f, "Show retouch mask", &app->studio_show_mask, &t)) {
                app->invalidateView();
            }
            if (ui_checkbox(a, ctx, bx, v + 56.0f, "View original", &app->studio_view_original, &t)) {
                app->invalidateView();
            }
        }

        // Undo / redo + stroke counts.
        const float u = sy + 392.0f;
        ui_text(a, ctx, x + 21.0f, u + 4.0f, "Retouch history", t.text, 13.5f, 2);
        const Rect ub{bx, u + 26.0f, 98.0f, 34.0f};
        if (ui_button_icon_text(a, ctx, ub, ICON_UNDO, "Undo", t.bg_control, 7.0f, 13.0f, 13.0f, true,
                                tone_control_text(t), Color{}, 7.0f)) {
            if (app) app->maskUndo();
        }
        if (ui_button_icon_text(a, ctx, Rect{bx + 102.0f, u + 26.0f, 98.0f, 34.0f}, ICON_REDO, "Redo",
                                t.bg_control, 7.0f, 13.0f, 13.0f, true, tone_control_text(t),
                                Color{}, 7.0f)) {
            if (app) app->maskRedo();
        }
        ui_text(a, ctx, bx, u + 66.0f,
                arena_fmt(a, "undone %d  \xC2\xB7  undone later %d", app ? app->mask_undo_len : 0,
                          app ? app->mask_redo_len : 0),
                t.text_dim, 12.0f);
    } else {
        if (ui_button_icon_text(a, ctx, Rect{x + 21.0f, sy + 30.0f, 245.0f, 36.0f}, ICON_SCAN_FACE_FILLED,
                                "Open Studio", t.bg_control, 7.0f, 16.0f, 14.0f, true,
                                tone_control_text(t))) {
            if (app) {
                app->studio = true;
                app->studioEnsureMask();
            }
        }
        ui_text(a, ctx, x + 21.0f, sy + 70.0f, "Paint the original back over the result.",
                t.text_muted, 13.0f);
        ui_text(a, ctx, x + 21.0f, sy + 87.0f, "Erase added hair, blemishes, halos...", t.text_dim,
                13.0f);
    }

    // Output (shifted down when the Studio panel is open).
    float oy2 = studio_open ? sy + 500.0f : sy + 120.0f;
    section_header(a, ctx, t, x, oy2, ICON_FOLDER_FILLED, "Output");
    const UITextEditResult ed = ui_text_edit(a, ctx, Rect{x + 21.0f, oy2 + 26.0f, 213.0f, 32.0f},
                                             state->output_path, sizeof(state->output_path), &t,
                                             "output.png", 0x0f01);
    if (app && (ed == UITextEditResult::Changed || ed == UITextEditResult::Submitted)) {
        app->save_path = state->output_path;
        app->save_explicit = true;
    }
    const Rect fld_r{x + 234.0f, oy2 + 26.0f, 32.0f, 32.0f};
    if (ui_icon_button(a, ctx, fld_r, ICON_FOLDER_FILLED, t.text, t.bg_control_hover, 6.0f, 20.0f)) {
        if (app) {
            choose_output_file(app, state, false);
        }
    }

    if (ui_button_icon_text(a, ctx, Rect{x + 21.0f, oy2 + 69.0f, 141.0f, 37.0f}, ICON_SAVE, "Save as...",
                            t.bg_control, 7.0f, 18.0f, 14.0f, true, tone_control_text(t))) {
        if (app) {
            choose_output_file(app, state, true);
        }
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 173.0f, oy2 + 69.0f, 93.0f, 37.0f}, ICON_COPY, "Copy",
                            t.bg_control, 7.0f, 18.0f, 14.0f, true, tone_control_text(t))) {
        if (app) app->copyResult();
    }
    // While a job runs the same slot interrupts it; otherwise it starts the
    // pending run, highlighted when confirm mode has left changes unapplied.
    {
        const Rect run_r{x + 21.0f, oy2 + 112.0f, 149.0f, 38.0f};
        const bool job_busy = app && app->busy();
        const bool pending = app && app->hasPendingChanges();
        if (job_busy) {
            if (ui_button_icon_text(a, ctx, run_r, ICON_X, "Stop", t.danger, 7.0f, 18.0f,
                                    14.0f, true, t.on_accent)) {
                if (app) app->cancelJob();
            }
        } else if (ui_button_icon_text(a, ctx, run_r, ICON_PLAY_FILLED,
                                       pending ? "Process changes" : "Process all",
                                       pending ? t.accent_dim : t.bg_control, 7.0f, 18.0f,
                                       13.5f, true,
                                       pending ? t.on_accent : tone_control_text(t), t.accent)) {
            if (app) app->processAll();
        }
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 182.0f, oy2 + 112.0f, 84.0f, 38.0f}, ICON_TRASH, "Clear",
                            t.bg_control, 7.0f, 18.0f, 14.0f, true, tone_control_text(t))) {
        if (app) app->clearTarget();
    }

    // Pinned footer
    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, H});
    ui_rect(a, ctx, Rect{x, scroll_view_bottom, w, footer_h}, t.bg_panel);
    ui_separator(a, ctx, x, scroll_view_bottom, w, color_alpha(t.border, 0x90));

    const bool have_target = app && app->base.valid();
    const Color dot = have_target ? t.accent : t.text_muted;
    ui_rect(a, ctx, Rect{x + 20.0f, scroll_view_bottom + 16.0f, 16.0f, 16.0f}, dot, 8.0f);
    if (have_target) {
        ui_icon(a, ctx, x + 22.0f, scroll_view_bottom + 18.0f, ICON_CHECK, t.on_accent, 12.0f);
    } else {
        ui_rect(a, ctx, Rect{x + 26.5f, scroll_view_bottom + 19.5f, 3.0f, 3.0f}, t.on_accent, 1.5f);
        ui_rect(a, ctx, Rect{x + 26.5f, scroll_view_bottom + 24.0f, 3.0f, 5.5f}, t.on_accent, 1.5f);
    }
    if (have_target) {
        ui_text(a, ctx, x + 44.0f, scroll_view_bottom + 16.0f,
                ui_text_ellipsized(a, app ? app->target_path.c_str() : "", 13.5f, 2, w - 64.0f),
                t.text_muted, 13.5f);
    } else {
        ui_text(a, ctx, x + 44.0f, scroll_view_bottom + 16.0f, "Load a target image first", t.text_muted, 13.5f);
    }
}

void photo_center_panel(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    app::App* app = app_of(state);
    const float dx = L.canvas_x - (L.left_x + L.left_w + 10.0f);
    const float row_right = L.canvas_x + L.canvas_w;
    auto row_fits = [&](float px, float pw) { return px + pw <= row_right + 0.5f; };
    state->canvas_drag_ready = false;

    const float top_ctrl_y = 144.0f;
    ui_checkbox(a, ctx, L.canvas_x + 1.0f, top_ctrl_y + 6.0f, "Overlay", &state->overlay, &t);
    if (row_fits(L.canvas_x + 100.0f, 92.0f)) {
        ui_checkbox(a, ctx, L.canvas_x + 100.0f, top_ctrl_y + 6.0f, "Original", &state->original, &t);
    }

    if (row_fits(L.canvas_x + 200.0f, 39.0f)) {
        const Rect fit{L.canvas_x + 200.0f, top_ctrl_y, 39.0f, 34.0f};
        if (ui_button_icon_text(a, ctx, fit, 0, "Fit", t.bg_control, 6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
            state->fit = true;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        }
    }
    if (row_fits(L.canvas_x + 245.0f, 40.0f)) {
        const Rect one{L.canvas_x + 245.0f, top_ctrl_y, 40.0f, 34.0f};
        if (ui_button_icon_text(a, ctx, one, 0, "1:1", color_alpha(t.bg_control, 0x80), 6.0f, 0.0f, 13.0f, true, color_mix(t.text_muted, t.text, 0.6f))) {
            state->fit = false;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        }
    }
    if (row_fits(L.canvas_x + 300.0f, 70.0f)) {
        ui_text(a, ctx, L.canvas_x + 300.0f, top_ctrl_y + 8.0f,
                arena_fmt(a, "zoom %d%%", static_cast<int>(state->zoom * 100.0f)),
                t.text, 13.9f, 2);
    }
    if (L.canvas_w >= 850.0f) {
        ui_text(a, ctx, L.canvas_x + 400.0f + dx, top_ctrl_y + 9.0f,
                "click face = toggle \xC2\xB7 right-click = menu \xC2\xB7 wheel = zoom",
                t.text_dim, 12.5f);
    }

    const Rect canvas{L.canvas_x, L.canvas_y, L.canvas_w, L.canvas_h};
    ui_dashed_rect(a, ctx, canvas, color_alpha(t.border, 0xd0), 5.0f, 4.0f);

    // Image canvas.
    const bool studio = app ? app->studio : false;

    // The right-click canvas menu is disabled while Studio painting owns the
    // right button (it toggles the brush).
    const uint64_t canvas_menu_id = ui_hash_str("canvas_ctx_menu");
    if (!studio) {
        ui_context_menu_area(ctx, canvas_menu_id, canvas);

        static const MenuItem kCanvasMenuItems[] = {
            { .label = "Paste target", .icon = ICON_CLIPBOARD, .shortcut = "Ctrl+V" },
            { .label = "Open target...", .icon = ICON_IMAGE_PLUS, .shortcut = "Ctrl+O" },
            { .separator = true },
            { .label = "Reset View / Fit", .icon = ICON_ROTATE_CCW },
            { .label = "1:1 Pixel View", .icon = ICON_MONITOR },
            { .separator = true },
            { .label = "Clear Canvas", .icon = ICON_TRASH }
        };
        const int menu_pick = ui_context_menu(a, ctx, canvas_menu_id, kCanvasMenuItems, 7, &t);
        if (menu_pick == 0) {
            state->paste_request = 1;
        } else if (menu_pick == 1) {
            if (app) {
                choose_target_file(app, state);
            }
        } else if (menu_pick == 3) {
            state->fit = true;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        } else if (menu_pick == 4) {
            state->fit = false;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        } else if (menu_pick == 6) {
            if (app) app->clearTarget();
        }
    }

    // In Studio the result texture already carries the retouch blend (the entry
    // point uploads displayImage()), so it is the normal view; "View original"
    // and the top "Original" checkbox swap in the base. Outside Studio the usual
    // result / base fallback applies.
    const bool have_base = app && app->base.valid();
    const bool show_original = state->original || state->result_tex == 0;
    uint64_t tex;
    if (studio) {
        tex = (state->original || (app && app->studio_view_original)) ? state->base_tex
                                                                      : state->result_tex;
    } else {
        tex = show_original ? state->base_tex : state->result_tex;
    }

    if (tex != 0 && have_base) {
        // The displayed texture can be larger than the base when the result was
        // upscaled, so size the drawn rect and fit/zoom from the view image and
        // map base-space overlays (faces, brush) through view_sx/view_sy.
        const bool show_result = tex == state->result_tex && app->result.valid() &&
                                 app->result.width > 0 && app->result.height > 0;
        const int32_t view_w = show_result ? app->result.width : app->base.width;
        const int32_t view_h = show_result ? app->result.height : app->base.height;
        const float view_sx = static_cast<float>(view_w) / static_cast<float>(app->base.width);
        const float view_sy = static_cast<float>(view_h) / static_cast<float>(app->base.height);
        const float ref_w = static_cast<float>(view_w);
        const float ref_h = static_cast<float>(view_h);
        const float pad = 8.0f;
        const float avail_w = canvas.w - pad * 2.0f;
        const float avail_h = canvas.h - pad * 2.0f;
        const float fit_scale = std::min(avail_w / ref_w, avail_h / ref_h);
        const bool over_canvas = ctx->mouse_x >= canvas.x && ctx->mouse_x <= canvas.x + canvas.w &&
                                 ctx->mouse_y >= canvas.y && ctx->mouse_y <= canvas.y + canvas.h;

        // Viewport navigation (disabled in Studio, where the left button paints
        // and the canvas maps 1:1 to the base image): wheel zooms anchored at
        // the cursor and the middle button pans.
        if (!studio) {
            static bool pan_drag = false;
            static float pan_last_x = 0.0f, pan_last_y = 0.0f;
            if (over_canvas && ctx->mouse_middle_down) {
                if (!pan_drag) {
                    pan_drag = true;
                    pan_last_x = ctx->mouse_x;
                    pan_last_y = ctx->mouse_y;
                } else {
                    state->pan_x += ctx->mouse_x - pan_last_x;
                    state->pan_y += ctx->mouse_y - pan_last_y;
                    pan_last_x = ctx->mouse_x;
                    pan_last_y = ctx->mouse_y;
                }
            } else if (!ctx->mouse_middle_down) {
                pan_drag = false;
            }

            if (over_canvas && ctx->scroll_delta != 0.0f) {
                const float cur = state->fit ? fit_scale : state->zoom;
                const float next = std::clamp(cur * std::pow(1.12f, ctx->scroll_delta),
                                              fit_scale * 0.1f,
                                              std::max(1.0f, fit_scale * 24.0f));
                const float cur_dst_x = canvas.x + (canvas.w - ref_w * cur) * 0.5f + state->pan_x;
                const float cur_dst_y = canvas.y + (canvas.h - ref_h * cur) * 0.5f + state->pan_y;
                const float ix = (ctx->mouse_x - cur_dst_x) / cur;
                const float iy = (ctx->mouse_y - cur_dst_y) / cur;
                state->pan_x = ctx->mouse_x - ix * next - canvas.x - (canvas.w - ref_w * next) * 0.5f;
                state->pan_y = ctx->mouse_y - iy * next - canvas.y - (canvas.h - ref_h * next) * 0.5f;
                state->zoom = next;
                state->fit = false;
            }
        }

        float scale = fit_scale;
        if (!state->fit) scale = state->zoom;
        const float iw = ref_w * scale;
        const float ih = ref_h * scale;
        const Rect dst{canvas.x + (canvas.w - iw) * 0.5f + state->pan_x,
                       canvas.y + (canvas.h - ih) * 0.5f + state->pan_y, iw, ih};

        // Studio painting: capture mouse state on the canvas, map screen -> base
        // pixels, and paint into the mask on left drag; right-click toggles the
        // Erase / Restore brush mode. The mapping goes through `dst` (the drawn
        // image rect), not the whole canvas, otherwise strokes land offset by the
        // letterboxing margins.
        static bool paint_drag = false;
        static float paint_last_x = 0.0f;
        static float paint_last_y = 0.0f;
        if (studio && dst.w > 0.0f && dst.h > 0.0f) {
            const bool mouse_in = ctx->mouse_x >= dst.x && ctx->mouse_x <= dst.x + dst.w &&
                                  ctx->mouse_y >= dst.y && ctx->mouse_y <= dst.y + dst.h;
            const bool is_left_down = ctx->mouse_left_down || paint_drag;
            const bool is_left_released = ctx->mouse_left_released;

            // Toggle brush mode on the right-click edge (not while dragging left).
            if (ctx->mouse_right_clicked && !paint_drag && mouse_in) {
                if (app) {
                    app->studio_erase = !app->studio_erase;
                    app->invalidateView();
                }
            }

            if (is_left_down && !paint_drag && mouse_in) {
                paint_drag = true;
                paint_last_x = 0.0f;
                paint_last_y = 0.0f;
            }
            if (is_left_released && paint_drag) {
                if (app) app->studioEnd();
                paint_drag = false;
                paint_last_x = 0.0f;
                paint_last_y = 0.0f;
            }
            if (paint_drag && mouse_in && app && app->base.valid()) {
                const float ref_w = static_cast<float>(app->base.width);
                const float ref_h = static_cast<float>(app->base.height);
                const float px = (ctx->mouse_x - dst.x) * (ref_w / dst.w);
                const float py = (ctx->mouse_y - dst.y) * (ref_h / dst.h);
                if (paint_last_x != 0.0f || paint_last_y != 0.0f) {
                    app->studioTo(px, py);
                } else {
                    app->studioBegin(px, py);
                }
                paint_last_x = px;
                paint_last_y = py;
            }
            if (!mouse_in && paint_drag) {
                if (app) app->studioEnd();
                paint_drag = false;
            }
        }

        // Clip the (possibly zoomed) image and its overlays to the canvas so
        // they never paint over the sidebars.
        ui_clip(a, ctx, canvas);
        ui_image(a, ctx, dst, tex, Color{0xff, 0xff, 0xff, 0xff});
        ui_rect_border(a, ctx, dst, t.border, 4.0f, 1.0f);

        // Drag-out: publish the displayed image rect so the entry point can
        // start an OS drag of the result. Studio disables it.
        state->canvas_drag_rect = dst;
        state->canvas_drag_ready = !studio;

        // Studio red mask overlay (straight alpha, uploaded base-resolution).
        // It covers the same base area as the image, so it aligns with `dst`.
        if (studio && app && app->studio_show_mask && state->mask_tex != 0 &&
            state->mask_tex_w > 0 && state->mask_tex_h > 0) {
            ui_image(a, ctx, dst, state->mask_tex, Color{0xff, 0xff, 0xff, 0xff});
        }

        // Brush cursor in Studio mode: a circle the size of the painted stamp,
        // centred on the pointer (the stamp itself is centred there), with the
        // brush diameter in base pixels next to it.
        if (studio) {
            const bool mouse_in = ctx->mouse_x >= dst.x && ctx->mouse_x <= dst.x + dst.w &&
                                  ctx->mouse_y >= dst.y && ctx->mouse_y <= dst.y + dst.h;
            if (mouse_in) {
                const float brush = app ? app->studio_size : 60.0f;
                const float r = brush * view_sx * scale;
                ui_rect_border(a, ctx,
                               Rect{ctx->mouse_x - r * 0.5f, ctx->mouse_y - r * 0.5f, r, r},
                               app && app->studio_erase ? t.accent : t.on_accent, r * 0.5f, 1.5f);
                ui_text(a, ctx, ctx->mouse_x + r * 0.5f + 4.0f, ctx->mouse_y,
                        arena_fmt(a, "%.0f", brush), t.text, 12.0f);
            }
        }

        // Face overlay + click-to-toggle (disabled in Studio).
        if (!studio && state->overlay && !show_original && app) {
            app::FacesSnapshot snap = app->facesSnapshot();
            for (int i = 0; i < snap.count; ++i) {
                const float bx = dst.x + snap.faces[i].bbox[0] * view_sx * scale;
                const float by = dst.y + snap.faces[i].bbox[1] * view_sy * scale;
                const float bw = (snap.faces[i].bbox[2] - snap.faces[i].bbox[0]) * view_sx * scale;
                const float bh = (snap.faces[i].bbox[3] - snap.faces[i].bbox[1]) * view_sy * scale;
                const Rect fr{bx, by, bw, bh};
                const Color box_col = snap.sel[i] ? Color{0x34, 0xd3, 0x99, 0xff}
                                                  : Color{0x8b, 0x95, 0xa5, 0xff};
                ui_rect_border(a, ctx, fr, box_col, 3.0f, 2.0f);
                const uint64_t fid = ui_hash_int(static_cast<uint64_t>(i), 0xf00d);
                const UIInteraction fin = ui_process_interaction(ctx, fid, fr);
                if (fin.clicked) app->toggleFace(i);
                const Rect badge{fr.x, fr.y - 18.0f, 66.0f, 16.0f};
                ui_rect(a, ctx, badge, Color{0x0f, 0x17, 0x2a, 0xe0}, 3.0f);
                ui_text(a, ctx, badge.x + 6.0f, badge.y + 2.0f,
                        arena_fmt(a, "Face %d", i + 1), box_col, 10.5f, 2);
            }
        }
        ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});
        return;
    }

    // Hero Empty-State
    const float cx = canvas.x + canvas.w * 0.5f;
    float k = 1.0f;
    if (canvas.h < 300.0f) k = std::min(k, canvas.h / 300.0f);
    if (canvas.w < 520.0f) k = std::min(k, canvas.w / 520.0f);
    k = std::clamp(k, 0.4f, 1.0f);

    const float icon_size = 98.0f * k;
    const float group_h = 164.0f * k;
    float group_y = canvas.y + canvas.h * 0.5f - 124.5f * k;
    const float group_lo = canvas.y + 4.0f;
    const float group_hi = canvas.y + canvas.h - group_h - 4.0f;
    if (group_y < group_lo) group_y = group_lo;
    if (group_hi >= group_lo && group_y > group_hi) group_y = group_hi;

    ui_icon(a, ctx, cx - 48.0f * k, group_y, ICON_IMAGE_HERO,
            Color{0x92, 0x98, 0xa7, 0xff}, icon_size);

    const float badge = 49.0f * k;
    const float badge_x = cx + 18.5f * k;
    const float badge_y = group_y + 56.5f * k;
    ui_rect(a, ctx, Rect{badge_x, badge_y, badge, badge}, t.accent, badge * 0.5f);
    ui_rect(a, ctx, Rect{badge_x + 14.25f * k, badge_y + 22.5f * k, 21.0f * k, 4.0f * k}, t.on_accent, 2.0f * k);
    ui_rect(a, ctx, Rect{badge_x + 22.75f * k, badge_y + 14.0f * k, 4.0f * k, 21.0f * k}, t.on_accent, 2.0f * k);

    const float caption_size = std::max(13.0f, 19.0f * k);
    const float caption_y = group_y + 133.5f * k;
    if (caption_y + font_line_height(caption_size) <= canvas.y + canvas.h - 2.0f) {
        const char* drop = L.canvas_w >= 850.0f
                               ? "Drop an image, paste from the clipboard, or open a file to begin."
                               : "Drop an image to begin.";
        const float drop_w = text_width(drop, caption_size);
        ui_text(a, ctx, cx - drop_w * 0.5f, caption_y, drop, t.text, caption_size);
    }
}

void photo_right_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    if (!L.show_right) return;
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float rx = L.right_x;
    const float w = L.right_w;

    app::App* app = app_of(state);
    app::FacesSnapshot snap;
    app::IdentitiesSnapshot ids;
    if (app) {
        snap = app->facesSnapshot();
        ids = app->identitiesSnapshot();
    }

    const float stats_h = 225.0f;
    const float history_h = 150.0f;
    const float bottom = H - L.status_h - 16.0f;
    const float stats_y = bottom - stats_h;
    // The workspace History lives on the right, above Statistics, so it is never
    // confused with the Retouch history inside the Studio panel.
    const float history_y = stats_y - 11.0f - history_h;
    const float card_y = 124.0f;
    const float card_h = std::max(180.0f, history_y - 11.0f - card_y);
    const float inner_y = card_y + 110.0f;
    const float inner_h = std::max(80.0f, card_y + card_h - 2.0f - inner_y);

    ui_rect(a, ctx, Rect{rx, card_y, w, card_h}, t.bg_panel, 10.0f);
    ui_rect(a, ctx, Rect{rx + 4.0f, inner_y, w - 8.0f, inner_h}, tone_faces_card(t), 8.0f);
    ui_rect_border(a, ctx, Rect{rx, card_y, w, card_h}, t.border, 10.0f, 1.0f);

    ui_icon(a, ctx, rx + 17.0f, card_y + 17.0f, ICON_SCAN_FACE_FILLED, t.accent, 22.0f);
    ui_text_bold(a, ctx, rx + 38.0f, card_y + 15.0f, "Detected faces", t.text, 17.5f);

    if (pill(a, ctx, t, Rect{rx + 15.0f, card_y + 60.0f, 70.0f, 37.0f}, "All",
             snap.count > 0 && [&] {
                 for (int i = 0; i < snap.count; ++i) if (!snap.sel[i]) return false;
                 return true;
             }())) {
        if (app) for (int i = 0; i < snap.count; ++i) app->setFaceSelected(i, true);
    }
    if (pill(a, ctx, t, Rect{rx + 93.0f, card_y + 60.0f, 70.0f, 37.0f}, "None",
             snap.count > 0 && [&] {
                 for (int i = 0; i < snap.count; ++i) if (snap.sel[i]) return false;
                 return true;
             }())) {
        if (app) for (int i = 0; i < snap.count; ++i) app->setFaceSelected(i, false);
    }
    ui_text_right(a, ctx, Rect{rx + 173.0f, card_y + 60.0f, 67.0f, 37.0f},
                  arena_fmt(a, "%d found", snap.count), t.text, 14.2f, 1);

    // Face list (scroll is approximated by clipping the inner card).
    ui_clip(a, ctx, Rect{rx + 4.0f, inner_y, w - 8.0f, inner_h});
    if (snap.count == 0) {
        const float list_cy = inner_y + inner_h * 0.5f;
        ui_icon_center(a, ctx, Rect{rx + 101.0f, list_cy - 59.0f, 58.0f, 58.0f},
                       ICON_SCAN_PERSON, Color{0x8b, 0x95, 0xa5, 0xff}, 58.0f);
        ui_text_center(a, ctx, Rect{rx, list_cy + 8.0f, w, 26.0f}, "No faces detected yet.",
                       t.text_muted, 14.3f);
    } else {
        float ry = inner_y + 8.0f;
        const float row_h = 54.0f;
        for (int i = 0; i < snap.count && ry + row_h <= inner_y + inner_h; ++i) {
            const Rect row{rx + 8.0f, ry, w - 16.0f, row_h - 6.0f};
            const Rect cr{row.x + 48.0f, row.y + 24.0f, row.w - 52.0f, 22.0f};
            const float mouth_w = 22.0f + 7.0f + text_width("Mouth", t.font_sm + 0.9f, 2);
            const Rect mouth_r{row.x + 92.0f, row.y + 1.0f, mouth_w, 22.0f};
            // Child widgets (combo, mouth toggle) are processed before the row so
            // they can capture the click; the row interaction only sees clicks on
            // the remaining body.
            const bool over_child = ui_hovered(ctx, cr) || ui_hovered(ctx, mouth_r);
            const uint64_t rid = ui_hash_int(static_cast<uint64_t>(i), 0xface);
            const UIInteraction rin = over_child ? UIInteraction{}
                                                 : ui_process_interaction(ctx, rid, row);
            const Color rbg = snap.sel[i] ? color_alpha(t.accent, 0x30)
                                          : (rin.hovered ? t.bg_control_hover : Color{0, 0, 0, 0});
            if (rbg.a > 0) ui_rect(a, ctx, row, rbg, 6.0f);

            const Rect th{row.x + 3.0f, row.y + 3.0f, 38.0f, 38.0f};
            if (state->face_tex[i] != 0) {
                ui_image(a, ctx, th, state->face_tex[i], Color{0xff, 0xff, 0xff, 0xff});
            } else {
                ui_rect(a, ctx, th, t.bg_raised, 4.0f);
                ui_icon_center(a, ctx, th, ICON_USER_FILLED, t.text_muted, 16.0f);
            }
            ui_rect_border(a, ctx, th, snap.sel[i] ? t.accent : t.border, 4.0f,
                           snap.sel[i] ? 2.0f : 1.0f);
            ui_text_bold(a, ctx, row.x + 48.0f, row.y + 3.0f,
                         arena_fmt(a, "Face %d", i + 1), t.text, 12.5f);

            // Per-face mouth-restore override, defaulting to the global option.
            bool mouth = snap.mouth_set[i] ? snap.mouth[i] : (app ? app->restore_mouth : true);
            if (ui_checkbox(a, ctx, mouth_r.x, mouth_r.y, "Mouth", &mouth, &t) && app) {
                app->setFaceMouth(i, mouth == app->restore_mouth ? -1 : (mouth ? 1 : 0));
            }

            const char* cur = "Default";
            if (!snap.sel[i]) cur = "Skip face";
            else if (snap.identity[i] >= 0 && snap.identity[i] < ids.count)
                cur = ids.labels[snap.identity[i]].c_str();
            {
                const uint64_t pid = ui_hash_int(static_cast<uint64_t>(i), 0xc0b0);
                const UIInteraction pick = ui_process_interaction(ctx, pid, cr);
                ui_rect(a, ctx, cr, ui_hover_color(t.bg_control, pick.hovered, pick.pressed), 4.0f);
                ui_icon(a, ctx, cr.x + 5.0f, cr.y + 4.0f, ICON_USER_FILLED, t.text_muted, 14.0f);
                ui_text(a, ctx, cr.x + 23.0f, cr.y + 4.0f,
                        ui_text_ellipsized(a, cur, 11.5f, 0, cr.w - 42.0f),
                        tone_control_text(t), 11.5f);
                ui_icon(a, ctx, cr.x + cr.w - 15.0f, cr.y + 5.0f, ICON_CHEVRON, t.text_muted,
                        12.0f);
                if (pick.clicked) {
                    state->picker_mode = 1;
                    state->picker_face = i;
                    state->picker_search[0] = 0;
                    state->picker_scroll = 0.0f;
                }
            }

            // Clicking the row body (not the combo/mouth controls) toggles it.
            if (rin.clicked && app) app->toggleFace(i);
            // Right-click opens the library context menu for this face.
            const uint64_t rmid = ui_hash_int(static_cast<uint64_t>(i), 0xfacecd);
            if (ui_right_clicked(ctx, rmid, row)) {
                state->faces_ctx_row = i;
                ui_open_context_menu(ctx, kFaceCtxMenuId, ctx->mouse_x, ctx->mouse_y);
            }
            ry += row_h;
        }
    }
    // Restore full-screen clip for the statistics card below.
    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});

    // Context menu for a detected face: promote it to the persistent library or
    // route it to a specific identity.
    MenuItem face_ctx_items[3] = {
        { .label = "Add as identity (unsaved)", .icon = ICON_PLUS },
        { .label = "Use default identity", .icon = ICON_USER_FILLED },
        { .label = "Skip this face", .icon = ICON_X },
    };
    // Promoting a face that is already saved would just create a duplicate, so
    // disable the action and say why (matched by embedding).
    bool face_in_library = false;
    if (app && state->faces_ctx_row >= 0 && state->faces_ctx_row < snap.count &&
        ctx->active_popup_id == kFaceCtxMenuId) {
        face_in_library = app->faceInLibrary(state->faces_ctx_row);
    }
    if (face_in_library) {
        face_ctx_items[0].label = "Already an identity";
        face_ctx_items[0].disabled = true;
    }
    const int face_ctx_pick =
        ui_context_menu(a, ctx, kFaceCtxMenuId, face_ctx_items, 3, &t);
    if (face_ctx_pick >= 0 && app && state->faces_ctx_row >= 0 &&
        state->faces_ctx_row < snap.count) {
        const int fr = state->faces_ctx_row;
        if (face_ctx_pick == 0) {
            app->addDetectedFaceAsIdentity(fr, std::string());
        } else if (face_ctx_pick == 1) {
            app->setFaceSelected(fr, true);
            app->setFaceIdentity(fr, -1);
        } else if (face_ctx_pick == 2) {
            app->setFaceSelected(fr, false);
        }
        state->faces_ctx_row = -1;
    }

    // History (workspace-wide undo/redo and "apply as input").
    ui_panel(a, ctx, Rect{rx, history_y, w, history_h}, t.bg_panel, t.border, 10.0f);
    ui_icon(a, ctx, rx + 16.0f, history_y + 14.0f, ICON_HISTORY_FILLED, t.accent, 22.0f);
    ui_text_bold(a, ctx, rx + 46.0f, history_y + 16.0f, "History", t.text, 15.5f);
    if (ui_button_icon_text(a, ctx, Rect{rx + 17.0f, history_y + 46.0f, w - 34.0f, 34.0f}, 0,
                            "Apply as input", t.bg_control, 7.0f, 0.0f, 14.0f, true,
                            tone_control_text(t))) {
        if (app) app->applyResultAsInput();
    }
    const float hb_w = (w - 34.0f - 8.0f) * 0.5f;
    if (ui_button_icon_text(a, ctx, Rect{rx + 17.0f, history_y + 88.0f, hb_w, 34.0f}, ICON_UNDO,
                            "Undo", t.bg_control, 7.0f, 13.0f, 13.0f, true, tone_control_text(t),
                            Color{}, 7.0f)) {
        if (app) app->undoHistory();
    }
    if (ui_button_icon_text(a, ctx, Rect{rx + 17.0f + hb_w + 8.0f, history_y + 88.0f, hb_w, 34.0f},
                            ICON_REDO, "Redo", t.bg_control, 7.0f, 13.0f, 13.0f, true,
                            tone_control_text(t), Color{}, 7.0f)) {
        if (app) app->redoHistory();
    }
    ui_text(a, ctx, rx + 17.0f, history_y + 126.0f,
            arena_fmt(a, "undo %d  \xC2\xB7  redo %d", app ? app->undoCount() : 0,
                      app ? app->redoCount() : 0),
            t.text_dim, 12.5f);

    // Statistics
    ui_panel(a, ctx, Rect{rx, stats_y, w, stats_h}, t.bg_panel, t.border, 10.0f);
    ui_icon(a, ctx, rx + 16.0f, stats_y + 14.0f, ICON_CHART_BARS, t.accent, 27.0f);
    ui_text_bold(a, ctx, rx + 48.0f, stats_y + 18.0f, "Statistics", t.text, 15.0f);

    // Process memory (RSS). Sampled at most once a second: the core call also
    // queries NVML when present, which is unnecessary work every frame.
    if (state->rss_sample_t < 0.0 ||
        static_cast<double>(ctx->time_seconds) - state->rss_sample_t >= 1.0) {
        state->rss_mb = ff::memoryInfo().rss_mb;
        state->rss_sample_t = static_cast<double>(ctx->time_seconds);
    }

    const char* labels[] = {"detect", "embed", "swap", "enhance", "total", "memory"};
    const app::Timings tm = app ? app->lastTimings() : app::Timings{};
    const double vals[] = {tm.detect_ms, tm.embed_ms, tm.swap_ms, tm.enhance_ms, tm.total_ms};
    const Color stat_label = color_mix(t.text, t.text_muted, 0.35f);
    for (int i = 0; i < 6; ++i) {
        const float y = stats_y + 51.0f + static_cast<float>(i) * 22.0f;
        ui_text_in_rect(a, ctx, Rect{rx + 19.0f, y, 160.0f, 22.0f}, labels[i],
                        stat_label, 13.5f, 2);
        const char* value =
            i == 5 ? arena_fmt(a, state->rss_mb >= 1024.0f ? "%.1f GB" : "%.0f MB",
                               state->rss_mb >= 1024.0f ? state->rss_mb / 1024.0f
                                                        : state->rss_mb)
                   : arena_fmt(a, "%.1f ms", vals[i]);
        ui_text_right(a, ctx, Rect{rx + 17.0f, y, 160.0f, 22.0f}, value, t.text, 13.5f, 2);
    }

    ui_separator(a, ctx, rx + 17.0f, stats_y + 187.0f, 160.0f, color_alpha(t.border, 0xa0));
    ui_text_bold(a, ctx, rx + 17.0f, stats_y + 191.0f,
                 (app && app->fast_preview) ? "fast preview" : "full resolution",
                 t.accent, 14.1f);
}

// ---------------------------------------------------------------------------
// 5. Video Mode: Left Sidebar, Center Canvas & Scrubber, Right Sidebar
// ---------------------------------------------------------------------------
Color face_color(int i) {
    static const Color palette[8] = {
        {0x5f, 0xd4, 0x8f, 0xff}, {0x5a, 0xa9, 0xf0, 0xff}, {0xf0, 0xc0, 0x5a, 0xff},
        {0xe0, 0x86, 0xd0, 0xff}, {0x6f, 0xd8, 0xd8, 0xff}, {0xf0, 0x8a, 0x6a, 0xff},
        {0xb0, 0x9a, 0xf0, 0xff}, {0xc7, 0xcd, 0xd6, 0xff},
    };
    return palette[((i % 8) + 8) % 8];
}

const char* video_timecode(Arena* a, double fps, int64_t frame) {
    const double sec = fps > 0.0 ? static_cast<double>(frame) / fps : 0.0;
    const int m = static_cast<int>(sec) / 60;
    const int s = static_cast<int>(sec) % 60;
    const int ms = static_cast<int>((sec - std::floor(sec)) * 1000.0);
    return arena_fmt(a, "%02d:%02d.%03d", m, s, ms);
}

// Suggested export name: source stem plus the active pipeline, audio/chunks
// and a marker for range exports, e.g. "clip_gfpgan_mouth_audio_range.mp4".
std::string video_export_name(const app::App* app, const app::Video* v, bool range) {
    std::string stem = app::sourceStem(v->name());
    if (stem.empty()) stem = "clip";
    std::string name = stem;
    if (app) {
        const std::string tokens = app::pipelineTokens(app->enhancer, 0, 0,
                                                       app->restore_mouth, v->grain_match);
        if (!tokens.empty()) name += "_" + tokens;
    }
    if (v->export_audio) name += "_audio";
    if (v->export_chunks) name += "_chunks";
    if (range) name += "_range";
    return name + ".mp4";
}

// Save dialogs reopen in the remembered export folder, or next to the source
// clip when no export folder is configured.
std::string video_export_start(const app::App* app, const app::Video* v,
                               const std::string& name) {
    std::string dir = app ? app->export_dir : std::string();
    if (dir.empty()) dir = config::dirName(v->path());
    return dir.empty() ? name : config::join(dir, name);
}

void video_left_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float x = L.left_x;
    const float w = L.left_w;
    const float view_y = 124.0f;
    const float view_bottom = H - L.status_h;

    ui_rect(a, ctx, Rect{x, view_y, w, view_bottom - view_y}, t.bg_panel);
    ui_separator(a, ctx, x + w - 0.5f, view_y, 1.0f, t.border);

    app::Video* v = state->video;
    app::App* app = state->app;

    if (!v || !v->isOpen()) {
        ui_clip(a, ctx, Rect{x, view_y, w, view_bottom - view_y});
        section_header(a, ctx, t, x, view_y + 18.0f, ICON_PLAY_FILLED, "Video workspace");
        ui_text(a, ctx, x + 21.0f, view_y + 54.0f, "No video loaded.", t.text, 14.4f);
        ui_text(a, ctx, x + 21.0f, view_y + 79.0f, "Open a clip to begin.", t.text_dim, 13.0f);
        if (ui_button_icon_text(a, ctx, Rect{x + 21.0f, view_y + 108.0f, 180.0f, 40.0f}, ICON_PLAY_FILLED,
                                "Open video...", t.accent_dim, 8.0f, 18.0f, 14.0f, true)) {
            choose_video_file(app, state);
        }
        ui_text(a, ctx, x + 21.0f, view_y + 170.0f, "Tip: drop a video anywhere in the window.",
                t.text_dim, 12.0f);
        ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, H});
        return;
    }

    const float content_h = 820.0f;
    const float max_scroll = std::max(0.0f, content_h - (view_bottom - view_y));
    state->video_left_scroll = std::clamp(state->video_left_scroll, 0.0f, max_scroll);
    const float oy = view_y + 8.0f - state->video_left_scroll;

    ui_clip(a, ctx, Rect{x, view_y, w, view_bottom - view_y});

    // ---- file card ----
    const Rect file_card{x + 10.0f, oy, w - 20.0f, 76.0f};
    ui_rect(a, ctx, file_card, t.bg_raised, 6.0f);
    ui_rect_border(a, ctx, file_card, t.border, 6.0f, 1.0f);
    ui_text(a, ctx, file_card.x + 10.0f, file_card.y + 8.0f,
            ui_text_ellipsized(a, v->name().c_str(), 13.0f, 2, file_card.w - 68.0f),
            t.text, 13.0f, 2);
    if (ui_button_icon_text(a, ctx, Rect{file_card.x + file_card.w - 52.0f, file_card.y + 6.0f, 44.0f, 22.0f},
                            0, "Close", t.bg_control, 4.0f, 0.0f, 11.5f, false, t.text_muted)) {
        v->close_requested = true;
        v->cancel();
    }
    const ff::Video::Info& info = v->info();
    ui_text(a, ctx, file_card.x + 10.0f, file_card.y + 30.0f,
            arena_fmt(a, "%dx%d \xC2\xB7 %.2f fps \xC2\xB7 %s", info.width, info.height, info.fps,
                      info.frames > 0 ? "indexed" : "streamed"),
            t.text_muted, 12.0f);
    if (info.frames > 0) {
        ui_text(a, ctx, file_card.x + 10.0f, file_card.y + 50.0f,
                arena_fmt(a, "%lld frames \xC2\xB7 %s", static_cast<long long>(info.frames),
                          video_timecode(a, info.fps, info.frames)),
                t.text_dim, 12.0f);
    }

    float cur_y = oy + 88.0f;

    // ---- analysis ----
    section_header(a, ctx, t, x, cur_y, ICON_CHART_BARS, "Analysis range");
    cur_y += 32.0f;
    ui_text(a, ctx, x + 16.0f, cur_y + 4.0f,
            arena_fmt(a, "in %lld \xC2\xB7 out %lld", static_cast<long long>(v->in_frame),
                      static_cast<long long>(v->out_frame)),
            t.text, 13.5f, 2);
    if (ui_button_icon_text(a, ctx, Rect{x + w - 124.0f, cur_y, 52.0f, 26.0f}, 0, "Set in",
                            t.bg_control, 5.0f, 0.0f, 12.0f, false, tone_control_text(t))) {
        v->in_frame = v->cur;
        if (v->out_frame < v->in_frame) v->out_frame = v->in_frame;
    }
    if (ui_button_icon_text(a, ctx, Rect{x + w - 66.0f, cur_y, 56.0f, 26.0f}, 0, "Set out",
                            t.bg_control, 5.0f, 0.0f, 12.0f, false, tone_control_text(t))) {
        v->out_frame = v->cur;
        if (v->in_frame > v->out_frame) v->in_frame = v->out_frame;
    }
    cur_y += 32.0f;

    float chunk = v->chunk_f;
    if (ui_slider(a, ctx, Rect{x + 16.0f, cur_y, w - 32.0f, 18.0f}, &chunk, 30.0f, 3000.0f, &t,
                  ui_hash_str("vid_chunk"))) {
        v->chunk_f = std::round(chunk / 30.0f) * 30.0f;
    }
    int chunk_idx = 0, chunk_count = 1;
    int64_t chunk_start = 0, chunk_end = 0;
    v->chunkInfo(v->cur, &chunk_start, &chunk_end, &chunk_idx, &chunk_count);
    ui_text(a, ctx, x + 16.0f, cur_y + 18.0f,
            ui_text_ellipsized(a,
                               arena_fmt(a, "Chunk %d/%d \xC2\xB7 %lld-%lld", chunk_idx + 1,
                                         chunk_count, static_cast<long long>(chunk_start),
                                         static_cast<long long>(chunk_end)),
                               12.0f, 0, w - 152.0f),
            t.text_muted, 12.0f);
    if (ui_button_icon_text(a, ctx, Rect{x + w - 124.0f, cur_y + 12.0f, 52.0f, 24.0f}, 0, "Prev",
                            t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
        v->stepChunk(-1);
    }
    if (ui_button_icon_text(a, ctx, Rect{x + w - 66.0f, cur_y + 12.0f, 52.0f, 24.0f}, 0, "Next",
                            t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
        v->stepChunk(1);
    }
    cur_y += 42.0f;
    float stride = v->stride_f;
    if (ui_slider(a, ctx, Rect{x + 16.0f, cur_y, w - 32.0f, 18.0f}, &stride, 1.0f, 30.0f, &t,
                  ui_hash_str("vid_stride"))) {
        v->stride_f = std::round(stride);
    }
    ui_text(a, ctx, x + 16.0f, cur_y + 18.0f,
            arena_fmt(a, "Sample every %d", static_cast<int>(std::llround(v->stride_f))),
            t.text_muted, 12.0f);
    cur_y += 42.0f;

    if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 150.0f, 30.0f}, 0, "Analyze range",
                            t.accent_dim, 6.0f, 0.0f, 12.5f, true, t.on_accent)) {
        v->startAnalyze();
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 168.0f, cur_y, 106.0f, 30.0f}, 0, "Clear",
                            t.bg_control, 6.0f, 0.0f, 12.0f, false, tone_control_text(t))) {
        v->clearAnalysis();
    }
    cur_y += 36.0f;
    if (v->job != app::VideoJob::None) {
        if (v->paused()) {
            if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 130.0f, 30.0f}, 0,
                                    "Resume", t.accent, 6.0f, 0.0f, 12.0f, true, t.on_accent)) {
                v->resume();
            }
        } else {
            if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 130.0f, 30.0f}, 0,
                                    "Pause", t.bg_control, 6.0f, 0.0f, 12.0f, false,
                                    tone_control_text(t))) {
                v->pause();
            }
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 148.0f, cur_y, 130.0f, 30.0f}, 0, "Stop",
                                Color{0xb4, 0x3a, 0x34, 0xff}, 6.0f, 0.0f, 12.0f, true,
                                Color{0xff, 0xff, 0xff, 0xff})) {
            v->cancel();
        }
        cur_y += 36.0f;
    }
    cur_y += 4.0f;

    int chunk_done = 0, chunk_total = 1;
    v->chunkStats(&chunk_done, &chunk_total);
    if (v->job == app::VideoJob::Analyze) {
        ui_progress(a, ctx, Rect{x + 14.0f, cur_y, w - 28.0f, 8.0f},
                    static_cast<float>(v->progress) / 1000.0f, t.bg_control, t.accent);
        cur_y += 14.0f;
        ui_text(a, ctx, x + 16.0f, cur_y,
                arena_fmt(a, "analyzing %u/%u chunks", v->job_done_frames, v->job_total_frames),
                t.text_muted, 12.0f);
    } else {
        ui_text(a, ctx, x + 16.0f, cur_y,
                arena_fmt(a, "%d samples \xC2\xB7 %d/%d chunks analyzed", v->sampleCount(), chunk_done,
                          chunk_total),
                t.text_dim, 12.0f);
    }
    cur_y += 26.0f;

    ui_separator(a, ctx, x + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    // ---- sequences ----
    section_header(a, ctx, t, x, cur_y, ICON_HISTORY_FILLED, "Sequences");
    cur_y += 28.0f;
    ui_text(a, ctx, x + 16.0f, cur_y, "Grouped by face count and position.", t.text_muted, 12.0f);
    cur_y += 20.0f;

    const int nseg = v->segmentCount();
    if (nseg == 0) {
        ui_text(a, ctx, x + 16.0f, cur_y, "No sequences yet \xC2\xB7 analyze a range.", t.text_dim, 12.0f);
        cur_y += 22.0f;
    } else {
        const float list_h = std::min(180.0f, static_cast<float>(nseg) * 26.0f + 8.0f);
        ui_rect(a, ctx, Rect{x + 12.0f, cur_y, w - 24.0f, list_h}, color_alpha(t.bg_raised, 0x80), 6.0f);
        ui_clip(a, ctx, Rect{x + 12.0f, cur_y, w - 24.0f, list_h});
        float ry = cur_y + 4.0f;
        for (int i = 0; i < nseg && ry + 26.0f <= cur_y + list_h; ++i) {
            const app::VidSegment seg = v->segment(i);
            const Rect row{x + 14.0f, ry, w - 28.0f, 24.0f};
            const uint64_t rid = ui_hash_int(static_cast<uint64_t>(i), 0x5e90);
            const UIInteraction rin = ui_process_interaction(ctx, rid, row);
            const bool sel = i == v->sel_seg;
            const Color rbg = sel ? Color{0x2f, 0x5a, 0xa8, 0xff}
                                  : (rin.hovered ? t.bg_control_hover : Color{0x27, 0x2b, 0x32, 0xff});
            ui_rect(a, ctx, row, rbg, 4.0f);
            ui_text(a, ctx, row.x + 8.0f, row.y + 4.0f,
                    arena_fmt(a, "#%d  %lld-%lld", i + 1, static_cast<long long>(seg.start),
                              static_cast<long long>(seg.end)),
                    t.text, 12.0f, 1);
            ui_text(a, ctx, row.x + 120.0f, row.y + 4.0f,
                    arena_fmt(a, "%d face(s)", static_cast<int>(seg.count)), t.text_muted, 12.0f);
            const int nedits = v->editsInRange(seg.start, seg.end);
            if (nedits > 0) {
                ui_text(a, ctx, row.x + 190.0f, row.y + 4.0f, arena_fmt(a, "[%d edit(s)]", nedits),
                        Color{0xe0, 0xa0, 0x4a, 0xff}, 11.5f);
            }
            if (rin.clicked) {
                v->sel_seg = i;
                v->seekTo(seg.start);
                v->selectSegmentAt(seg.start);
            }
            ry += 26.0f;
        }
        ui_clip(a, ctx, Rect{x, view_y, w, view_bottom - view_y});
        cur_y += list_h + 6.0f;
    }

    ui_separator(a, ctx, x + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    // ---- assign identities ----
    if (v->sel_seg >= 0 && v->sel_seg < nseg) {
        const app::VidSegment seg = v->segment(v->sel_seg);
        section_header(a, ctx, t, x, cur_y, ICON_USER_FILLED, "Assign identities");
        cur_y += 28.0f;
        ui_text(a, ctx, x + 16.0f, cur_y,
                arena_fmt(a, "Sequence %lld-%lld \xC2\xB7 %d face(s)", static_cast<long long>(seg.start),
                          static_cast<long long>(seg.end), static_cast<int>(seg.count)),
                t.text, 12.5f);
        cur_y += 24.0f;

        app::IdentitiesSnapshot ids;
        if (app) ids = app->identitiesSnapshot();
        const int nid = ids.count;

        if (nid == 0) {
            ui_text(a, ctx, x + 16.0f, cur_y, "No identities loaded.", t.text_muted, 12.5f);
            cur_y += 22.0f;
            ui_text(a, ctx, x + 16.0f, cur_y, "Detected faces are restored instead of swapped.",
                    t.text_dim, 12.0f);
            cur_y += 24.0f;
        } else {
        for (int k = 0; k < seg.count && k < app::kVideoMaxFaces; ++k) {
            const Rect row{x + 14.0f, cur_y, w - 28.0f, 46.0f};
            const Rect th{row.x, row.y, 42.0f, 42.0f};
            if (state->vid_face_tex[k] != 0) {
                ui_image(a, ctx, th, state->vid_face_tex[k], Color{0xff, 0xff, 0xff, 0xff});
            } else {
                ui_rect(a, ctx, th, t.bg_raised, 4.0f);
                ui_icon_center(a, ctx, th, ICON_USER_FILLED, t.text_muted, 18.0f);
            }
            ui_rect_border(a, ctx, th, face_color(k), 4.0f, 2.0f);
            ui_text(a, ctx, row.x + 50.0f, row.y + 3.0f, arena_fmt(a, "Face %d", k + 1),
                    face_color(k), 11.5f, 1);

            const char* cur = "Default";
            if (v->seg_ids[k] == app::kVideoSkipId) cur = "Skip face";
            else if (v->seg_ids[k] >= 0 && v->seg_ids[k] < nid)
                cur = ids.labels[v->seg_ids[k]].c_str();
            const Rect cr{row.x + 50.0f, row.y + 18.0f, row.w - 54.0f, 26.0f};
            const uint64_t pid = ui_hash_int(static_cast<uint64_t>(k), 0x1d70);
            const UIInteraction pick = ui_process_interaction(ctx, pid, cr);
            ui_rect(a, ctx, cr, ui_hover_color(t.bg_control, pick.hovered, pick.pressed), 4.0f);
            ui_icon(a, ctx, cr.x + 5.0f, cr.y + 5.0f, ICON_USER_FILLED, t.text_muted, 14.0f);
            ui_text(a, ctx, cr.x + 23.0f, cr.y + 5.0f,
                    ui_text_ellipsized(a, cur, 11.5f, 0, cr.w - 42.0f), tone_control_text(t),
                    11.5f);
            ui_icon(a, ctx, cr.x + cr.w - 15.0f, cr.y + 6.0f, ICON_CHEVRON, t.text_muted, 12.0f);
            if (pick.clicked) {
                state->picker_mode = 2;
                state->picker_face = k;
                state->picker_search[0] = 0;
                state->picker_scroll = 0.0f;
            }
            cur_y += 50.0f;
        }

        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 125.0f, 28.0f}, 0, "All: default",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->setAllSegDefault();
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 143.0f, cur_y, 111.0f, 28.0f}, 0, "All: skip",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->setAllSegSkip();
        }
        cur_y += 34.0f;
        const float bw = (w - 28.0f) / 3.0f;
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, bw - 2.0f, 30.0f}, 0, "Apply",
                                t.accent_dim, 5.0f, 0.0f, 12.0f, true, t.on_accent)) {
            v->applyAssignment();
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f + bw, cur_y, bw - 2.0f, 30.0f}, 0, "Forward",
                                t.bg_control, 5.0f, 0.0f, 12.0f, false, tone_control_text(t))) {
            v->propagateForward();
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f + bw * 2.0f, cur_y, bw - 2.0f, 30.0f}, 0,
                                "This frame", t.bg_control, 5.0f, 0.0f, 12.0f, false,
                                tone_control_text(t))) {
            v->applyToFrame();
        }
        cur_y += 36.0f;
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 140.0f, 28.0f}, 0, "Clear override",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->clearFrameOverride();
        }
        cur_y += 34.0f;
        }
    } else {
        section_header(a, ctx, t, x, cur_y, ICON_USER_FILLED, "Assign identities");
        cur_y += 28.0f;
        ui_text(a, ctx, x + 16.0f, cur_y, "Select a sequence above.", t.text_muted, 12.0f);
        cur_y += 24.0f;
    }

    ui_separator(a, ctx, x + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    // ---- studio ----
    section_header(a, ctx, t, x, cur_y, ICON_BOX_FILLED, "Studio (per-frame retouch)");
    cur_y += 30.0f;
    {
        bool studio = v->studio;
        if (ui_checkbox(a, ctx, x + 16.0f, cur_y, "Paint retouch on this frame", &studio, &t)) {
            v->studio = studio;
            v->stroke_active = false;
        }
    }
    cur_y += 34.0f;
    if (v->studio) {
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 116.0f, 28.0f}, 0, "Erase",
                                v->studio_erase ? Color{0x7a, 0x33, 0x30, 0xff} : t.bg_control, 5.0f,
                                0.0f, 12.0f, false,
                                v->studio_erase ? Color{0xff, 0xd2, 0xcc, 0xff} : tone_control_text(t))) {
            v->studio_erase = true;
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 136.0f, cur_y, 118.0f, 28.0f}, 0, "Restore",
                                !v->studio_erase ? Color{0x25, 0x5c, 0x39, 0xff} : t.bg_control, 5.0f,
                                0.0f, 12.0f, false,
                                !v->studio_erase ? Color{0xd3, 0xff, 0xe2, 0xff} : tone_control_text(t))) {
            v->studio_erase = false;
        }
        cur_y += 34.0f;
        float sz = v->studio_size;
        if (ui_slider(a, ctx, Rect{x + 16.0f, cur_y, w - 32.0f, 16.0f}, &sz, 2.0f, 300.0f, &t,
                      ui_hash_str("vid_brush_size"))) {
            v->studio_size = sz;
        }
        ui_text(a, ctx, x + 16.0f, cur_y + 16.0f,
                arena_fmt(a, "Size %d", static_cast<int>(v->studio_size)), t.text_muted, 12.0f);
        cur_y += 38.0f;
        float hard = v->studio_hard * 100.0f;
        if (ui_slider(a, ctx, Rect{x + 16.0f, cur_y, w - 32.0f, 16.0f}, &hard, 0.0f, 100.0f, &t,
                      ui_hash_str("vid_brush_hard"))) {
            v->studio_hard = hard / 100.0f;
        }
        ui_text(a, ctx, x + 16.0f, cur_y + 16.0f,
                arena_fmt(a, "Hard %d%%", static_cast<int>(v->studio_hard * 100.0f)), t.text_muted,
                12.0f);
        cur_y += 38.0f;
        float opac = v->studio_opac * 100.0f;
        if (ui_slider(a, ctx, Rect{x + 16.0f, cur_y, w - 32.0f, 16.0f}, &opac, 5.0f, 100.0f, &t,
                      ui_hash_str("vid_brush_opac"))) {
            v->studio_opac = opac / 100.0f;
        }
        ui_text(a, ctx, x + 16.0f, cur_y + 16.0f,
                arena_fmt(a, "Opacity %d%%", static_cast<int>(v->studio_opac * 100.0f)), t.text_muted,
                12.0f);
        cur_y += 38.0f;
        {
            bool vo = v->studio_view_original;
            ui_checkbox(a, ctx, x + 16.0f, cur_y, "View original", &vo, &t);
            v->studio_view_original = vo;
        }
        cur_y += 30.0f;
        const app::Video::EditInfo ei = v->currentEditInfo();
        if (ei.strokes > 0) {
            ui_text(a, ctx, x + 16.0f, cur_y,
                    arena_fmt(a, "frame %lld: %d stroke(s)%s", static_cast<long long>(v->cur),
                              ei.strokes, ei.bypassed ? " \xC2\xB7 bypassed" : ""),
                    Color{0xe0, 0xa0, 0x4a, 0xff}, 12.0f);
            cur_y += 22.0f;
            bool byp = ei.bypassed;
            if (ui_checkbox(a, ctx, x + 16.0f, cur_y, "Bypass this edit", &byp, &t)) {
                v->setCurrentBypass(byp);
            }
            cur_y += 30.0f;
        } else {
            ui_text(a, ctx, x + 16.0f, cur_y, arena_fmt(a, "frame %lld: no edit yet",
                                                        static_cast<long long>(v->cur)),
                    t.text_muted, 12.0f);
            cur_y += 24.0f;
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 122.0f, 28.0f}, 0, "Undo stroke",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->undoStroke();
            v->res_dirty = true;
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 140.0f, cur_y, 114.0f, 28.0f}, 0, "Delete edit",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->deleteCurrentEdit();
            v->res_dirty = true;
        }
        cur_y += 34.0f;
        if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 150.0f, 28.0f}, 0, "Copy to similar",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->copy_conflicts = v->countCopyConflicts();
            if (v->copy_conflicts > 0) {
                v->copy_pending = true;
            } else {
                v->copyToSimilar(true);
                v->res_dirty = true;
            }
        }
        if (ui_button_icon_text(a, ctx, Rect{x + 168.0f, cur_y, 86.0f, 28.0f}, 0, "Clear",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->clearAllEdits();
            v->res_dirty = true;
        }
        cur_y += 34.0f;
        if (v->copy_pending) {
            ui_text(a, ctx, x + 16.0f, cur_y,
                    arena_fmt(a, "%d target frame(s) already edited", v->copy_conflicts),
                    Color{0xe0, 0xa0, 0x4a, 0xff}, 12.0f);
            cur_y += 22.0f;
            if (ui_button_icon_text(a, ctx, Rect{x + 12.0f, cur_y, 92.0f, 28.0f}, 0, "Overwrite",
                                    t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
                v->copyToSimilar(true);
                v->res_dirty = true;
                v->copy_pending = false;
            }
            if (ui_button_icon_text(a, ctx, Rect{x + 110.0f, cur_y, 92.0f, 28.0f}, 0, "Skip edited",
                                    t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
                v->copyToSimilar(false);
                v->res_dirty = true;
                v->copy_pending = false;
            }
            if (ui_button_icon_text(a, ctx, Rect{x + 208.0f, cur_y, 46.0f, 28.0f}, 0, "No",
                                    t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
                v->copy_pending = false;
            }
            cur_y += 34.0f;
        }
    }

    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});
}

void video_center_panel(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    const float x = L.canvas_x;
    const float top = 124.0f;
    const float w = L.canvas_w;
    const float h = L.h - L.status_h - top;

    ui_rect(a, ctx, Rect{x, top, w, h}, Color{0x0e, 0x10, 0x14, 0xff}, 8.0f);
    ui_rect_border(a, ctx, Rect{x, top, w, h}, t.border, 8.0f, 1.0f);

    app::Video* v = state->video;
    if (!v || !v->isOpen()) {
        ui_icon_center(a, ctx, Rect{x, top, w, h - 120.0f}, ICON_PLAY, Color{0x3a, 0x40, 0x4c, 0xff}, 64.0f);
        ui_text_center(a, ctx, Rect{x, top + h * 0.5f + 30.0f, w, 24.0f}, "Load a video to begin.",
                       t.text_muted, 14.0f);
        return;
    }

    const float transport_h = 74.0f;
    const float timeline_h = 52.0f;
    const float view_h = std::max(120.0f, h - transport_h - timeline_h);
    const Rect view_r{x, top, w, view_h};

    const bool show_result = state->vid_res_tex != 0 && !v->show_original;
    uint64_t tex = show_result ? state->vid_res_tex : state->vid_cur_tex;
    int tex_w = show_result ? state->vid_res_tex_w : state->vid_cur_tex_w;
    int tex_h = show_result ? state->vid_res_tex_h : state->vid_cur_tex_h;
    if (v->studio && !v->studio_view_original && state->vid_res_tex != 0) {
        tex = state->vid_res_tex;
        tex_w = state->vid_res_tex_w;
        tex_h = state->vid_res_tex_h;
    }

    Rect drawn{0, 0, 0, 0};
    if (tex != 0 && tex_w > 0 && tex_h > 0) {
        const float ref_w = static_cast<float>(tex_w);
        const float ref_h = static_cast<float>(tex_h);
        const float fit_scale = std::min((view_r.w - 16.0f) / ref_w, (view_r.h - 16.0f) / ref_h);
        const bool over_view = ctx->mouse_x >= view_r.x && ctx->mouse_x <= view_r.x + view_r.w &&
                               ctx->mouse_y >= view_r.y && ctx->mouse_y <= view_r.y + view_r.h;

        // Wheel zoom anchored at the cursor and middle-button pan.
        static bool vid_pan_drag = false;
        static float vid_pan_last_x = 0.0f, vid_pan_last_y = 0.0f;
        if (over_view && ctx->mouse_middle_down) {
            if (!vid_pan_drag) {
                vid_pan_drag = true;
                vid_pan_last_x = ctx->mouse_x;
                vid_pan_last_y = ctx->mouse_y;
            } else {
                state->pan_x += ctx->mouse_x - vid_pan_last_x;
                state->pan_y += ctx->mouse_y - vid_pan_last_y;
                vid_pan_last_x = ctx->mouse_x;
                vid_pan_last_y = ctx->mouse_y;
            }
        } else if (!ctx->mouse_middle_down) {
            vid_pan_drag = false;
        }
        if (over_view && ctx->scroll_delta != 0.0f) {
            const float cur = state->fit ? fit_scale : state->zoom;
            const float next = std::clamp(cur * std::pow(1.12f, ctx->scroll_delta),
                                          fit_scale * 0.1f,
                                          std::max(1.0f, fit_scale * 24.0f));
            const float cur_dst_x = view_r.x + (view_r.w - ref_w * cur) * 0.5f + state->pan_x;
            const float cur_dst_y = view_r.y + (view_r.h - ref_h * cur) * 0.5f + state->pan_y;
            const float ix = (ctx->mouse_x - cur_dst_x) / cur;
            const float iy = (ctx->mouse_y - cur_dst_y) / cur;
            state->pan_x = ctx->mouse_x - ix * next - view_r.x - (view_r.w - ref_w * next) * 0.5f;
            state->pan_y = ctx->mouse_y - iy * next - view_r.y - (view_r.h - ref_h * next) * 0.5f;
            state->zoom = next;
            state->fit = false;
        }

        const float scale = state->fit ? fit_scale : state->zoom;
        const float iw = ref_w * scale;
        const float ih = ref_h * scale;
        drawn = Rect{view_r.x + (view_r.w - iw) * 0.5f + state->pan_x,
                     view_r.y + (view_r.h - ih) * 0.5f + state->pan_y, iw, ih};
        // Keep the zoomed frame and its overlays inside the viewport.
        ui_clip(a, ctx, view_r);
        ui_image(a, ctx, drawn, tex, Color{0xff, 0xff, 0xff, 0xff});
        ui_rect_border(a, ctx, drawn, color_alpha(t.border, 0xd0), 2.0f, 1.0f);

        if (v->show_boxes && !v->studio && v->info().width > 0) {
            float boxes[app::kVideoMaxFaces][4] = {};
            const int count = v->boxesForFrame(v->cur, boxes);
            if (count > 0) {
                int32_t ids[app::kVideoMaxFaces];
                v->idsForFrame(v->cur, count, ids);
                const float sx = drawn.w / static_cast<float>(v->info().width);
                const float sy = drawn.h / static_cast<float>(v->info().height);
                for (int k = 0; k < count; ++k) {
                    const Color col = ids[k] == app::kVideoSkipId ? Color{0x8b, 0x95, 0xa5, 0xff}
                                                                  : face_color(k);
                    ui_rect_border(a, ctx,
                                   Rect{drawn.x + boxes[k][0] * sx, drawn.y + boxes[k][1] * sy,
                                        boxes[k][2] * sx, boxes[k][3] * sy},
                                   col, 2.0f, 2.0f);
                }
            }
        }

        // View controls (Fit / 1:1), mirroring the photo canvas.
        const float cw = 40.0f;
        const float ch = 30.0f;
        const Rect one{view_r.x + view_r.w - 12.0f - cw, view_r.y + 8.0f, cw, ch};
        const Rect fit{one.x - cw - 6.0f, view_r.y + 8.0f, cw, ch};
        if (ui_button_icon_text(a, ctx, fit, 0, "Fit", t.bg_control, 6.0f, 0.0f, 13.0f,
                                true, tone_control_text(t))) {
            state->fit = true;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        }
        if (ui_button_icon_text(a, ctx, one, 0, "1:1", color_alpha(t.bg_control, 0x80), 6.0f,
                                0.0f, 13.0f, true, color_mix(t.text_muted, t.text, 0.6f))) {
            state->fit = false;
            state->zoom = 1.0f;
            state->pan_x = 0.0f;
            state->pan_y = 0.0f;
        }
        const int zoom_pct =
            static_cast<int>((state->fit ? fit_scale : state->zoom) * 100.0f + 0.5f);
        ui_text_right(a, ctx,
                      Rect{fit.x - 88.0f, view_r.y + 8.0f, 82.0f, ch},
                      arena_fmt(a, "zoom %d%%", zoom_pct), t.text, 13.0f, 2);
    } else {
        ui_text_center(a, ctx, view_r, "Decoding frame...", t.text_muted, 13.0f);
    }

    // Studio painting.
    if (v->studio && drawn.w > 0.0f && v->info().width > 0) {
        const uint64_t sid = ui_hash_str("video_canvas");
        const UIInteraction in = ui_process_interaction(ctx, sid, drawn, UIBehavior{.draggable = true});
        const float src_w = static_cast<float>(v->info().width);
        const float src_h = static_cast<float>(v->info().height);
        auto src_coords = [&](float* ox, float* oy) {
            *ox = (ctx->mouse_x - drawn.x) * (src_w / drawn.w);
            *oy = (ctx->mouse_y - drawn.y) * (src_h / drawn.h);
        };
        float mx = 0, my = 0;
        src_coords(&mx, &my);
        if (in.down) v->studioBegin(mx, my);
        else if (v->stroke_active && ctx->mouse_left_down) v->studioTo(mx, my);
        if (v->stroke_active && !ctx->mouse_left_down) v->studioEnd();
        if (ui_right_clicked(ctx, sid, drawn)) v->studio_erase = !v->studio_erase;
        // Brush cursor.
        const float cursor_r = std::max(3.0f, v->studio_size * 0.5f * (drawn.w / src_w));
        ui_rect_border(a, ctx, Rect{ctx->mouse_x - cursor_r, ctx->mouse_y - cursor_r, cursor_r * 2.0f,
                                    cursor_r * 2.0f},
                       v->studio_erase ? Color{0xff, 0x9a, 0x9a, 0xc0} : Color{0x9a, 0xff, 0xb4, 0xc0},
                       cursor_r, 1.5f);
    }

    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});

    // Transport.
    const float ty = top + view_h;
    const Rect trans_r{x, ty, w, transport_h};
    ui_rect(a, ctx, trans_r, t.bg_raised, 0.0f);
    ui_separator(a, ctx, trans_r.x, trans_r.y, trans_r.w, t.border);
    const float row1_y = trans_r.y + 8.0f;
    const float btn_w = 34.0f;
    const float btn_h = 28.0f;
    if (ui_button_icon_text(a, ctx, Rect{x + 14.0f, row1_y, btn_w, btn_h}, 0, "|<", t.bg_control, 5.0f,
                            0.0f, 12.0f, true, tone_control_text(t))) {
        v->seekTo(v->in_frame);
        v->selectSegmentAt(v->cur);
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 52.0f, row1_y, btn_w, btn_h}, 0, "<", t.bg_control, 5.0f,
                            0.0f, 12.0f, true, tone_control_text(t))) {
        v->stepBy(-1);
    }
    const bool playing = v->playing();
    if (ui_button_icon_text(a, ctx, Rect{x + 90.0f, row1_y, 66.0f, btn_h}, playing ? 0u : static_cast<uint32_t>(ICON_PLAY_FILLED),
                            playing ? "Pause" : "Play", playing ? t.accent_dim : t.bg_control, 5.0f,
                            14.0f, 12.5f, true, playing ? t.on_accent : tone_control_text(t))) {
        v->togglePlayback();
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 160.0f, row1_y, btn_w, btn_h}, 0, ">", t.bg_control, 5.0f,
                            0.0f, 12.0f, true, tone_control_text(t))) {
        v->stepBy(1);
    }
    if (ui_button_icon_text(a, ctx, Rect{x + 198.0f, row1_y, btn_w, btn_h}, 0, ">|", t.bg_control, 5.0f,
                            0.0f, 12.0f, true, tone_control_text(t))) {
        v->seekTo(v->out_frame);
        v->selectSegmentAt(v->cur);
    }
    if (w >= 640.0f) {
        float cb_x = x + 248.0f;
        bool seq = v->play_sequence;
        ui_checkbox(a, ctx, cb_x, row1_y + 3.0f, "Sequence", &seq, &t);
        v->play_sequence = seq;
        cb_x += 88.0f;
        bool loop = v->loop_play;
        ui_checkbox(a, ctx, cb_x, row1_y + 3.0f, "Loop", &loop, &t);
        v->loop_play = loop;
        if (w >= 810.0f) {
            cb_x += 66.0f;
            bool orig = v->show_original;
            ui_checkbox(a, ctx, cb_x, row1_y + 3.0f, "Original", &orig, &t);
            v->show_original = orig;
            cb_x += 80.0f;
            bool boxes = v->show_boxes;
            ui_checkbox(a, ctx, cb_x, row1_y + 3.0f, "Boxes", &boxes, &t);
            v->show_boxes = boxes;
        }
    }
    if (w >= 520.0f) {
        ui_text_right(a, ctx, Rect{x + w - 268.0f, row1_y + 4.0f, 254.0f, 20.0f},
                      arena_fmt(a, "%s \xC2\xB7 frame %lld \xC2\xB7 %u/%u",
                                video_timecode(a, v->info().fps, v->cur),
                                static_cast<long long>(v->cur), v->job_done_frames,
                                v->job_total_frames),
                      t.text, 12.0f, 1);
    }

    // Timeline.
    const Rect track_r{x + 14.0f, ty + 40.0f, w - 28.0f, 18.0f};
    ui_rect(a, ctx, track_r, Color{0x14, 0x16, 0x1c, 0xff}, 4.0f);
    ui_rect_border(a, ctx, track_r, t.border, 4.0f, 1.0f);
    const int64_t total = v->info().frames > 0 ? v->info().frames : std::max<int64_t>(1, v->out_frame + 1);
    auto xfor = [&](int64_t frame) {
        return track_r.x + (static_cast<float>(frame) / static_cast<float>(total)) * track_r.w;
    };
    const int nseg = v->segmentCount();
    for (int i = 0; i < nseg; ++i) {
        const app::VidSegment seg = v->segment(i);
        const float x0 = xfor(seg.start);
        const float x1 = xfor(seg.end + 1);
        const bool sel = i == v->sel_seg;
        const Color col = sel ? Color{0x4c, 0x8b, 0xf5, 0xff} : Color{0x3c, 0x7a, 0x5c, 0xff};
        ui_rect(a, ctx, Rect{x0, track_r.y + track_r.h - (4.0f + seg.count * 2.0f) - 2.0f,
                             std::max(1.0f, x1 - x0), 4.0f + seg.count * 2.0f},
                col, 2.0f);
    }
    const float in_x = xfor(v->in_frame);
    const float out_x = xfor(v->out_frame);
    ui_rect(a, ctx, Rect{in_x, track_r.y, 2.0f, track_r.h}, Color{0x6f, 0xd8, 0x8f, 0xff});
    ui_rect(a, ctx, Rect{out_x - 2.0f, track_r.y, 2.0f, track_r.h}, Color{0xf0, 0x8a, 0x6a, 0xff});
    const float play_x = xfor(v->cur);
    ui_rect(a, ctx, Rect{play_x - 1.0f, track_r.y - 2.0f, 3.0f, track_r.h + 4.0f},
            Color{0xff, 0xd0, 0x5a, 0xff});

    const uint64_t track_id = ui_hash_str("video_timeline");
    const UIInteraction track_in = ui_process_interaction(ctx, track_id, track_r, UIBehavior{.draggable = true});
    if (track_in.dragging || track_in.clicked) {
        const float norm = std::clamp((ctx->mouse_x - track_r.x) / track_r.w, 0.0f, 1.0f);
        v->scrubbing = true;
        v->seekTo(static_cast<int64_t>(norm * static_cast<float>(total)));
        v->selectSegmentAt(v->cur);
    }
    if (v->scrubbing && !ctx->mouse_left_down) v->scrubbing = false;

    // Assignment legend.
    float ly = top + h - 0.0f;
    (void)ly;
    float boxes[app::kVideoMaxFaces][4] = {};
    const int lcount = v->boxesForFrame(v->cur, boxes);
    if (lcount > 0) {
        int32_t ids[app::kVideoMaxFaces];
        v->idsForFrame(v->cur, lcount, ids);
        const int nid = state->app ? state->app->identityCount() : 0;
        const bool restore_only = nid == 0;
        const int def = state->app ? state->app->defaultIdentity() : 0;
        ui_text(a, ctx, x + 16.0f, trans_r.y - 20.0f, "faces:", t.text_dim, 12.0f);
        float fx = x + 64.0f;
        const float fx_max = x + w - 16.0f;
        for (int k = 0; k < lcount && k < 3; ++k) {
            const bool skipped = !restore_only && ids[k] == app::kVideoSkipId;
            const int id = ids[k] >= 0 ? ids[k] : def;
            const char* label = "default";
            app::IdentitiesSnapshot idsnap;
            if (state->app) {
                idsnap = state->app->identitiesSnapshot();
                if (id >= 0 && id < idsnap.count) label = idsnap.labels[id].c_str();
            }
            const char* entry = arena_fmt(a, "%d:%s", k + 1,
                                          skipped ? "unchanged"
                                                  : (restore_only ? "restore" : label));
            const float ew = text_width(entry, 12.0f, 2);
            if (fx + ew > fx_max) break;
            ui_text(a, ctx, fx, trans_r.y - 20.0f, entry,
                    skipped ? t.text_muted : face_color(k), 12.0f);
            fx += ew + 14.0f;
        }
    }
}

void video_right_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    if (!L.show_right) return;
    const Theme& t = *ctx->theme;
    const float rx = L.right_x;
    const float w = L.right_w;
    const float view_y = 124.0f;
    const float view_bottom = ctx->screen_h - L.status_h;

    ui_rect(a, ctx, Rect{rx, view_y, w, view_bottom - view_y}, t.bg_panel);
    ui_separator(a, ctx, rx, view_y, 1.0f, t.border);

    app::Video* v = state->video;
    app::App* app = state->app;

    // The right sidebar carries the identity library, cache, process and export
    // sections; allow scrolling when they do not fit.
    const float content_h = 1206.0f;
    const float max_scroll = std::max(0.0f, content_h - (view_bottom - view_y));
    state->video_right_scroll = std::clamp(state->video_right_scroll, 0.0f, max_scroll);
    ui_clip(a, ctx, Rect{rx, view_y, w, view_bottom - view_y});

    float cur_y = view_y + 12.0f - state->video_right_scroll;
    section_header(a, ctx, t, rx, cur_y, ICON_USER_FILLED, "Identity library");
    cur_y += 32.0f;

    app::IdentitiesSnapshot ids;
    if (app) ids = app->identitiesSnapshot();
    if (ids.count == 0) {
        ui_text(a, ctx, rx + 16.0f, cur_y, "No identities yet.", t.text_muted, 12.5f);
        cur_y += 24.0f;
    } else {
        const float chip = 40.0f, gap = 6.0f;
        const int max_chips = 5;
        for (int i = 0; i < ids.count && i < max_chips; ++i) {
            const Rect cr{rx + 14.0f + i * (chip + gap), cur_y, chip, chip};
            const uint64_t del_id = ui_hash_int(static_cast<uint64_t>(i), 0x1d3f);
            const Rect del{cr.x + chip - 15.0f, cr.y + chip - 15.0f, 14.0f, 14.0f};
            const UIInteraction del_in = ui_process_interaction(ctx, del_id, del);

            const uint64_t cid = ui_hash_int(static_cast<uint64_t>(i), 0x1d3e);
            const UIInteraction in = ui_process_interaction(ctx, cid, cr);

            if (state->identity_tex[i] != 0) {
                ui_image(a, ctx, cr, state->identity_tex[i], Color{0xff, 0xff, 0xff, 0xff});
            } else {
                ui_rect(a, ctx, cr, t.bg_raised, 6.0f);
                ui_icon_center(a, ctx, cr, ICON_USER_FILLED, t.text_muted, 20.0f);
            }
            const bool is_default = i == ids.default_identity;
            const Color ring = is_default ? t.accent
                                          : (in.hovered ? t.text_muted : color_alpha(t.border, 0xc0));
            ui_rect_border(a, ctx, cr, ring, 6.0f, is_default ? 2.5f : 1.0f);

            bool save_clicked = false;
            if (!ids.saved[i]) {
                const Rect dot{cr.x + 3.0f, cr.y + 3.0f, 9.0f, 9.0f};
                ui_rect(a, ctx, dot, Color{0xe6, 0xa8, 0x3a, 0xff}, 4.5f);
                const Rect sv{cr.x + 2.0f, cr.y + cr.h - 15.0f, 13.0f, 13.0f};
                const UIInteraction sin = ui_process_interaction(
                    ctx, ui_hash_int(static_cast<uint64_t>(i), 0x1d40), sv);
                ui_rect(a, ctx, sv, sin.hovered ? t.accent : color_alpha(t.bg_window, 0xd8),
                        6.0f);
                ui_icon_center(a, ctx, sv, ICON_CHECK, sin.hovered ? t.on_accent : t.text, 8.0f);
                save_clicked = sin.clicked;
            }

            ui_rect(a, ctx, del, del_in.hovered ? Color{0xb4, 0x3a, 0x34, 0xff}
                                               : color_alpha(t.bg_window, 0xd0), 7.0f);
            ui_icon_center(a, ctx, del, ICON_TRASH,
                           del_in.hovered ? Color{0xff, 0xff, 0xff, 0xff} : t.text_muted, 9.0f);
            if (del_in.clicked && app) {
                app->removeActiveIdentity(i);
                break;
            }
            if (save_clicked && app) {
                app->saveActiveIdentity(i);
            } else if (in.clicked && app) {
                app->selectDefaultIdentity(i);
            }
        }
        if (ids.count > max_chips) {
            ui_text(a, ctx, rx + 14.0f + static_cast<float>(max_chips) * (chip + gap), cur_y + 12.0f,
                    arena_fmt(a, "+%d", ids.count - max_chips), t.text_dim, 12.0f);
        }
        cur_y += chip + 8.0f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, w - 24.0f, 28.0f}, ICON_TRASH,
                                "Clear all identities", t.bg_control, 5.0f, 14.0f, 11.5f, false,
                                tone_control_text(t))) {
            if (app) app->clearIdentities();
        }
        cur_y += 34.0f;
    }
    if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, w - 24.0f, 28.0f}, ICON_SCAN_PERSON,
                            "Add from gallery", t.bg_control, 5.0f, 14.0f, 11.5f, false,
                            tone_control_text(t))) {
        state->picker_mode = 4;
        state->picker_face = -1;
        state->picker_search[0] = 0;
        state->picker_scroll = 0.0f;
    }
    cur_y += 34.0f;
    ui_separator(a, ctx, rx + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    section_header(a, ctx, t, rx, cur_y, ICON_CLOCK, "Cache");
    cur_y += 30.0f;
    if (v && v->isOpen()) {
        ui_text(a, ctx, rx + 14.0f, cur_y,
                arena_fmt(a, "frame %lld: %s", static_cast<long long>(v->cur),
                          v->frameCachedHigh(v->cur) ? "high"
                                                     : (v->frameCachedLow(v->cur) ? "low" : "none")),
                t.text_muted, 12.5f);
        cur_y += 22.0f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, w - 24.0f, 30.0f}, 0,
                                "Forget this frame's cache", t.bg_control, 5.0f, 0.0f, 12.0f, false,
                                tone_control_text(t))) {
            v->forgetFrameCache();
        }
        cur_y += 36.0f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, w - 24.0f, 30.0f}, ICON_SAVE,
                                "Save project", t.bg_control, 5.0f, 14.0f, 12.0f, false,
                                tone_control_text(t))) {
            if (app && app->unsavedIdentityCount() > 0) {
                state->show_project_save_modal = true;
                state->project_save_then_quit = false;
            } else {
                v->saveProject();
            }
        }
        cur_y += 36.0f;
    } else {
        ui_text(a, ctx, rx + 14.0f, cur_y, "No cached frames.", t.text_muted, 12.5f);
        cur_y += 22.0f;
    }

    ui_separator(a, ctx, rx + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    // ---- process & cache ----
    section_header(a, ctx, t, rx, cur_y, ICON_SLIDERS_FILLED, "Process & cache");
    cur_y += 30.0f;
    const bool restore_only = !app || app->identityCount() == 0;
    {
        bool low = v->low_quality;
        if (ui_checkbox(a, ctx, rx + 16.0f, cur_y, "Low quality", &low, &t)) v->low_quality = low;
        bool uc = v->process_use_cache;
        if (ui_checkbox(a, ctx, rx + 122.0f, cur_y, "Use cache", &uc, &t)) v->process_use_cache = uc;
    }
    cur_y += 26.0f;
    {
        bool mouth = app ? app->restore_mouth : true;
        if (ui_checkbox(a, ctx, rx + 16.0f, cur_y, "Restore mouths", &mouth, &t)) {
            if (app) app->restore_mouth = mouth;
        }
        if (restore_only) {
            ui_text(a, ctx, rx + 122.0f, cur_y + 3.0f, "Restore only", t.text_dim, 12.0f);
        } else {
            bool dskip = v->default_skip;
            if (ui_checkbox(a, ctx, rx + 122.0f, cur_y, "Skip unassigned", &dskip, &t)) {
                v->default_skip = dskip;
                v->selectSegmentAt(v->cur);
            }
        }
    }
    cur_y += 28.0f;
    {
        bool grain = v->grain_match;
        if (ui_checkbox(a, ctx, rx + 16.0f, cur_y, "Match input grain", &grain, &t)) {
            v->grain_match = grain;
        }
        ui_text(a, ctx, rx + 160.0f, cur_y + 3.0f, "full res only", t.text_dim, 11.5f);
    }
    cur_y += 28.0f;
    if (v->low_quality) {
        ui_text(a, ctx, rx + 16.0f, cur_y, "Fast 640 px pass \xC2\xB7 enhancer off", t.text_dim, 12.0f);
    } else if (app && app->enhancer == app::Enhancer::None) {
        ui_text(a, ctx, rx + 16.0f, cur_y, "Full res \xC2\xB7 enhancer: none", t.text_dim, 12.0f);
    } else if (v->enhancer_failed) {
        ui_text(a, ctx, rx + 16.0f, cur_y, "Full res \xC2\xB7 enhancer failed for this clip",
                Color{0xe0, 0xa0, 0x4a, 0xff}, 12.0f);
    } else if (restore_only) {
        ui_text(a, ctx, rx + 16.0f, cur_y, "Full res \xC2\xB7 restore-only \xC2\xB7 enhancer on",
                t.text_dim, 12.0f);
    } else {
        ui_text(a, ctx, rx + 16.0f, cur_y, "Full res \xC2\xB7 enhancer on", t.text_dim, 12.0f);
    }
    cur_y += 24.0f;
    {
        const float b2 = (w - 28.0f) * 0.5f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, b2, 32.0f}, 0, "Process frame",
                                t.bg_control, 6.0f, 0.0f, 12.5f, true, tone_control_text(t))) {
            v->startProcessFrame();
        }
        if (ui_button_icon_text(a, ctx, Rect{rx + 16.0f + b2, cur_y, b2, 32.0f}, 0, "Process seq",
                                t.bg_control, 6.0f, 0.0f, 12.5f, true, tone_control_text(t))) {
            v->startProcessSequence();
        }
        cur_y += 38.0f;
    }
    {
        int chunk_idx = 0, chunk_count = 1;
        int64_t chunk_start = 0, chunk_end = 0;
        v->chunkInfo(v->cur, &chunk_start, &chunk_end, &chunk_idx, &chunk_count);
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, w - 24.0f, 32.0f}, ICON_PLAY_FILLED,
                                arena_fmt(a, "Process chunk %d/%d", chunk_idx + 1, chunk_count),
                                t.bg_control_hover, 6.0f, 16.0f, 12.5f, true,
                                tone_control_text(t))) {
            v->startProcessChunk();
        }
    }
    cur_y += 38.0f;
    if (v->job == app::VideoJob::Process) {
        const Rect b{Rect{rx + 12.0f, cur_y, 64.0f, 30.0f}};
        if (v->paused()) {
            if (ui_button_icon_text(a, ctx, b, 0, "Resume", t.accent, 6.0f, 0.0f, 12.0f,
                                    true, t.on_accent)) {
                v->resume();
            }
        } else {
            if (ui_button_icon_text(a, ctx, b, 0, "Pause", t.bg_control, 6.0f, 0.0f, 12.0f,
                                    false, tone_control_text(t))) {
                v->pause();
            }
            if (ui_button_icon_text(a, ctx, Rect{rx + 86.0f, cur_y, 60.0f, 30.0f}, 0,
                                    "Stop", Color{0xb4, 0x3a, 0x34, 0xff}, 6.0f, 0.0f, 12.0f,
                                    true, Color{0xff, 0xff, 0xff, 0xff})) {
                v->cancel();
            }
        }
        if (v->paused()) {
            ui_text(a, ctx, rx + 152.0f, cur_y + 8.0f, "paused", t.text_dim, 11.5f);
        }
        cur_y += 38.0f;
        ui_progress(a, ctx, Rect{rx + 14.0f, cur_y, w - 28.0f, 8.0f},
                    static_cast<float>(v->progress) / 1000.0f, t.bg_control, t.accent);
        cur_y += 14.0f;
        ui_text(a, ctx, rx + 16.0f, cur_y,
                arena_fmt(a, "processing %u/%u", v->job_done_frames, v->job_total_frames),
                t.text_muted, 12.0f);
        cur_y += 24.0f;
    }

    ui_separator(a, ctx, rx + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    // ---- export ----
    section_header(a, ctx, t, rx, cur_y, ICON_SAVE, "Export");
    cur_y += 30.0f;
    {
        bool audio = v->export_audio;
        if (ui_checkbox(a, ctx, rx + 16.0f, cur_y, "Audio", &audio, &t)) v->export_audio = audio;
        bool chunks = v->export_chunks;
        if (ui_checkbox(a, ctx, rx + 110.0f, cur_y, "Split chunks", &chunks, &t)) v->export_chunks = chunks;
    }
    cur_y += 30.0f;
    {
        const float b2 = (w - 28.0f) * 0.5f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, b2, 34.0f}, 0, "Export range",
                                t.bg_control, 6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
            const std::string def = video_export_name(app, v, true);
            const std::string start = video_export_start(app, v, def);
            const std::string p = platform::save_file_dialog("Export range", "*.mp4", start.c_str(), def.c_str());
            if (!p.empty()) {
                if (app) {
                    remember_folder(app->export_dir, p);
                    app->markConfigDirty();
                }
                v->startExportTo(p, v->in_frame, v->out_frame, v->export_audio, v->export_chunks);
            }
        }
        if (ui_button_icon_text(a, ctx, Rect{rx + 16.0f + b2, cur_y, b2, 34.0f}, 0, "Export all",
                                t.bg_control, 6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
            const int64_t last = v->info().frames > 0 ? v->info().frames - 1 : v->out_frame;
            const std::string def = video_export_name(app, v, false);
            const std::string start = video_export_start(app, v, def);
            const std::string p = platform::save_file_dialog("Export all", "*.mp4", start.c_str(), def.c_str());
            if (!p.empty()) {
                if (app) {
                    remember_folder(app->export_dir, p);
                    app->markConfigDirty();
                }
                v->startExportTo(p, 0, last, v->export_audio, v->export_chunks);
            }
        }
    }
    cur_y += 40.0f;
    if (v->job == app::VideoJob::Encode) {
        ui_progress(a, ctx, Rect{rx + 14.0f, cur_y, w - 28.0f, 8.0f},
                    static_cast<float>(v->progress) / 1000.0f, t.bg_control, t.accent);
        cur_y += 14.0f;
        ui_text(a, ctx, rx + 16.0f, cur_y,
                arena_fmt(a, "encoding %u/%u", v->job_done_frames, v->job_total_frames), t.text_muted,
                12.0f);
        cur_y += 22.0f;
        if (ui_button_icon_text(a, ctx, Rect{rx + 12.0f, cur_y, 130.0f, 28.0f}, 0, "Cancel export",
                                t.bg_control, 5.0f, 0.0f, 11.5f, false, tone_control_text(t))) {
            v->cancel();
        }
        cur_y += 34.0f;
    }
    ui_text(a, ctx, rx + 16.0f, cur_y, "Export runs at source resolution.", t.text_dim, 11.5f);
    cur_y += 24.0f;

    ui_separator(a, ctx, rx + 14.0f, cur_y, w - 28.0f, color_alpha(t.border, 0x80));
    cur_y += 12.0f;

    section_header(a, ctx, t, rx, cur_y, ICON_INFO, "Shortcuts");
    cur_y += 30.0f;
    auto shortcut_row = [&](const char* key, const char* desc) {
        ui_rect(a, ctx, Rect{rx + 14.0f, cur_y, 44.0f, 20.0f}, t.bg_raised, 4.0f);
        ui_rect_border(a, ctx, Rect{rx + 14.0f, cur_y, 44.0f, 20.0f}, t.border, 4.0f, 1.0f);
        ui_text_center(a, ctx, Rect{rx + 14.0f, cur_y, 44.0f, 20.0f}, key, t.accent, 11.0f, 1);
        ui_text(a, ctx, rx + 66.0f, cur_y + 2.0f, desc, t.text_muted, 12.0f);
        cur_y += 26.0f;
    };
    shortcut_row("Space", "Play / Pause");
    shortcut_row("< / >", "Step frame");
    shortcut_row("I / O", "Set in / out");

    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});
}

// ---------------------------------------------------------------------------
// 6. Status Bar & Size Grip
// ---------------------------------------------------------------------------
void status_bar(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;
    const float bar_h = 26.0f;
    const Rect bar{0.0f, H - bar_h, W, bar_h};

    ui_rect(a, ctx, bar, t.bg_header);
    ui_separator(a, ctx, 0.0f, bar.y, W, color_alpha(t.border, 0x90));

    const char* mode_badge = state->mode == AppMode::Photo
                                 ? "PHOTO MODE"
                                 : (state->mode == AppMode::Video ? "VIDEO MODE" : "FACES");
    const float badge_w = text_width(mode_badge, 10.5f, 1) + 16.0f;
    const bool show_badge = W >= 700.0f;
    const bool show_right = W >= 940.0f;

    float msg_max = W - 26.0f - 10.0f;
    if (show_badge) msg_max = std::min(msg_max, (W - badge_w) * 0.5f - 40.0f);
    if (show_right) msg_max = std::min(msg_max, W - 250.0f - 40.0f);

    app::App* app = app_of(state);
    app::Video* vid = state->mode == AppMode::Video ? state->video : nullptr;
    const bool vbusy = vid && vid->active();
    const bool busy = vbusy || (app && app->busy());
    const bool err = vid ? vid->status_err : (app && app->statusIsError());
    const Color dot = busy ? t.accent : (err ? t.danger : Color{0x34, 0xd3, 0x99, 0xff});
    ui_rect(a, ctx, Rect{12.0f, bar.y + 9.0f, 8.0f, 8.0f}, dot, 4.0f);

    const char* msg;
    if (vid) {
        msg = vid->status.empty() ? "Ready" : vid->status.c_str();
        if (vbusy) {
            msg = arena_fmt(a, "%s \xC2\xB7 %d%%", msg, static_cast<int>(vid->progress) / 10);
        }
    } else {
        msg = app ? app->statusText().c_str() : "Ready";
        if (busy && app) {
            msg = arena_fmt(a, "%s \xC2\xB7 %s \xC2\xB7 %d%%", app->statusText().c_str(),
                            app::stageText(app->stage()), app->progressPermille() / 10);
        } else if (app && app->processing_mode == 1 && app->hasPendingChanges()) {
            msg = "Unapplied changes - press Process";
        }
    }
    ui_text(a, ctx, 26.0f, bar.y + 6.0f,
            ui_text_ellipsized(a, msg, 12.0f, 0, msg_max),
            err ? t.danger
                : ((!busy && app && app->processing_mode == 1 && app->hasPendingChanges())
                       ? t.accent
                       : t.text_muted),
            12.0f);

    if (show_badge) {
        const Rect badge_r{(W - badge_w) * 0.5f, bar.y + 4.0f, badge_w, 18.0f};
        ui_rect(a, ctx, badge_r, color_alpha(t.bg_control, 0xb0), 4.0f);
        ui_rect_border(a, ctx, badge_r, color_alpha(t.border, 0x70), 4.0f, 1.0f);
        ui_text_center(a, ctx, badge_r, mode_badge, t.accent, 10.5f, 1);
    }

    if (show_right) {
        const char* right = "F2 Theme";
        if (vid && vid->isOpen()) {
            right = arena_fmt(a, "%dx%d \xC2\xB7 %.2f fps \xC2\xB7 F2 Theme", vid->info().width,
                              vid->info().height, vid->info().fps);
        } else if (app && app->result.valid()) {
            // Show the result size: it can be larger than the base after an
            // upscale, and that is the image the user is looking at.
            right = arena_fmt(a, "%dx%d \xC2\xB7 F2 Theme", app->result.width, app->result.height);
        } else if (app && app->base.valid()) {
            right = arena_fmt(a, "%dx%d \xC2\xB7 F2 Theme", app->base.width, app->base.height);
        }
        ui_text(a, ctx, W - 250.0f, bar.y + 5.0f, right, t.text_dim, 11.5f);
    }

    const Rect grip_area{W - 20.0f, H - 20.0f, 20.0f, 20.0f};
    state->size_grip_hovered = ui_hovered(ctx, grip_area);

    const uint64_t grip_id = ui_hash_str("window_size_grip");
    const UIInteraction grip_in = ui_process_interaction(ctx, grip_id, grip_area,
                                                        UIBehavior{ .trigger = UIClickTrigger::OnDown, .draggable = true });
    state->size_grip_drag = grip_in.dragging;

    const Color grip_col = (state->size_grip_hovered || state->size_grip_drag)
                               ? t.accent
                               : color_alpha(t.text_muted, 0x90);

    const float gx = W - 4.0f;
    const float gy = H - 4.0f;
    ui_rect(a, ctx, Rect{gx - 10.0f, gy - 2.0f, 2.0f, 2.0f}, grip_col);
    ui_rect(a, ctx, Rect{gx - 6.0f,  gy - 2.0f, 2.0f, 2.0f}, grip_col);
    ui_rect(a, ctx, Rect{gx - 2.0f,  gy - 2.0f, 2.0f, 2.0f}, grip_col);
    ui_rect(a, ctx, Rect{gx - 6.0f,  gy - 6.0f, 2.0f, 2.0f}, grip_col);
    ui_rect(a, ctx, Rect{gx - 2.0f,  gy - 6.0f, 2.0f, 2.0f}, grip_col);
    ui_rect(a, ctx, Rect{gx - 2.0f,  gy - 10.0f, 2.0f, 2.0f}, grip_col);
}

// ---------------------------------------------------------------------------
// 7. Modals: Settings & About
// ---------------------------------------------------------------------------
void settings_modal(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;

    ctx->in_popup_layer = true;

    ui_rect(a, ctx, Rect{0, 0, W, H}, Color{0, 0, 0, 0x85});

    const float modal_w = 440.0f;
    const float modal_h = 502.0f;
    const Rect modal{(W - modal_w) * 0.5f, (H - modal_h) * 0.5f, modal_w, modal_h};

    ui_rect(a, ctx, modal, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, modal, t.border_strong, 10.0f, 1.0f);

    ui_icon(a, ctx, modal.x + 16.0f, modal.y + 16.0f, ICON_SETTINGS_FILLED, t.accent, 20.0f);
    ui_text_bold(a, ctx, modal.x + 44.0f, modal.y + 17.0f, "Settings", t.text, 16.0f);

    if (ui_icon_button(a, ctx, Rect{modal.x + modal.w - 38.0f, modal.y + 12.0f, 28.0f, 28.0f},
                       ICON_X, t.text_muted, t.danger, 6.0f, 16.0f)) {
        state->show_settings = false;
    }

    ui_separator(a, ctx, modal.x + 12.0f, modal.y + 48.0f, modal.w - 24.0f, t.border);

    float row_y = modal.y + 64.0f;

    ui_text(a, ctx, modal.x + 20.0f, row_y + 4.0f, "Application theme", t.text, 14.0f, 2);
    const char* theme_lbl = state->light_theme ? "Light theme" : "Dark theme";
    if (ui_button_icon_text(a, ctx, Rect{modal.x + modal.w - 140.0f, row_y, 120.0f, 32.0f},
                            0, theme_lbl, t.bg_control, 6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
        state->light_theme = !state->light_theme;
    }
    row_y += 46.0f;

    // Interface scaling. Follow the display DPI by default; 100% disables DPI
    // scaling, and Fit renders the fixed design resolution scaled into the
    // window (letterboxed), like watching a video render on a canvas.
    ui_text(a, ctx, modal.x + 20.0f, row_y + 4.0f, "Interface scaling", t.text, 14.0f, 2);
    static const char* kScaleModes[] = {"High DPI (auto)", "100% (no scaling)",
                                        "Fit to window"};
    int scale_idx = state->app ? state->app->ui_scale : 0;
    const Rect scale_combo{modal.x + modal.w - 224.0f, row_y, 204.0f, 32.0f};
    if (ui_combo(a, ctx, scale_combo, kScaleModes, 3, &scale_idx, &t)) {
        if (state->app) {
            state->app->ui_scale = static_cast<uint8_t>(std::clamp(scale_idx, 0, 2));
            state->app->markConfigDirty();
        }
    }
    row_y += 46.0f;

    // How quality changes reach the worker. Auto debounces them; Confirm only
    // marks them pending so the Process action decides when to spend the GPU.
    ui_text(a, ctx, modal.x + 20.0f, row_y + 4.0f, "Processing", t.text, 14.0f, 2);
    static const char* kProcessingModes[] = {"Auto (after a pause)", "Confirm manually"};
    int mode_idx = state->app ? std::clamp(static_cast<int>(state->app->processing_mode), 0, 1) : 0;
    const Rect mode_combo{modal.x + modal.w - 224.0f, row_y, 204.0f, 32.0f};
    if (ui_combo(a, ctx, mode_combo, kProcessingModes, 2, &mode_idx, &t)) {
        if (state->app) {
            state->app->processing_mode = static_cast<uint8_t>(mode_idx);
            state->app->markConfigDirty();
            // Switching back to auto should not strand pending changes.
            if (mode_idx == 0 && state->app->hasPendingChanges()) {
                state->app->requestProcess();
            }
        }
    }
    row_y += 30.0f;
    ui_text(a, ctx, modal.x + 40.0f, row_y,
            mode_idx == 0 ? "Quality changes apply once you stop adjusting them"
                          : "Quality changes wait for the Process button",
            t.text_dim, 12.0f, 2);
    row_y += 30.0f;

    ui_text(a, ctx, modal.x + 20.0f, row_y + 4.0f, "Compute device", t.text, 14.0f, 2);
    static const char* kDevices[] = {"Auto (GPU first)", "CUDA", "CPU"};
    int dev_idx = state->app ? state->app->provider : 0;
    const Rect dev_combo{modal.x + modal.w - 190.0f, row_y, 170.0f, 32.0f};
    if (ui_combo(a, ctx, dev_combo, kDevices, 3, &dev_idx, &t)) {
        state->provider_index = dev_idx;
        if (state->app) {
            state->app->provider = static_cast<uint8_t>(dev_idx);
            state->app->markConfigDirty();
        }
    }
    row_y += 46.0f;

    ui_text(a, ctx, modal.x + 20.0f, row_y + 4.0f, "Models folder", t.text, 14.0f, 2);
    const UITextEditResult me = ui_text_edit(a, ctx, Rect{modal.x + modal.w - 224.0f, row_y, 204.0f, 32.0f},
                                             state->models_dir, sizeof(state->models_dir), &t,
                                             "models", 0x0f03);
    if (state->app && (me == UITextEditResult::Changed || me == UITextEditResult::Submitted)) {
        state->app->model_dir = state->models_dir;
        state->app->markConfigDirty();
    }
    row_y += 42.0f;

    bool unload = state->app ? state->app->unload_after_run : false;
    ui_checkbox(a, ctx, modal.x + 20.0f, row_y, "Unload models between runs", &unload, &t);
    if (state->app && unload != state->app->unload_after_run) {
        state->app->unload_after_run = unload;
        state->app->markConfigDirty();
    }
    row_y += 30.0f;

    bool check_updates = state->app ? state->app->check_updates : true;
    ui_checkbox(a, ctx, modal.x + 20.0f, row_y, "Check GitHub releases", &check_updates, &t);
    if (state->app && check_updates != state->app->check_updates) {
        state->app->check_updates = check_updates;
        state->app->markConfigDirty();
    }
    row_y += 34.0f;

    // Acrylic background: the window is created before settings load, so this
    // preference only takes effect on the next launch.
    bool acrylic = state->app ? state->app->acrylic : state->acrylic;
    ui_checkbox(a, ctx, modal.x + 20.0f, row_y, "Acrylic background", &acrylic, &t);
    if (state->app && acrylic != state->app->acrylic) {
        state->app->acrylic = acrylic;
        state->app->markConfigDirty();
        state->acrylic_pending_restart = (acrylic != state->acrylic);
    }
    row_y += 24.0f;
    const char* acrylic_note = state->acrylic_pending_restart
                                   ? "Restart FaceForge to apply"
                                   : (!platform::acrylic_available()
                                          ? "Not available on this desktop"
                                          : "Translucent window with blurred desktop");
    ui_text(a, ctx, modal.x + 40.0f, row_y, acrylic_note,
            state->acrylic_pending_restart ? t.accent : t.text_dim, 12.0f, 2);
    row_y += 26.0f;

    if (state->app) {
        ui_text(a, ctx, modal.x + 20.0f, row_y,
                arena_fmt(a, "Active engine: %s",
                          state->app->providerName().empty() ? "not loaded"
                                                             : state->app->providerName().c_str()),
                t.text_muted, 12.5f, 2);
    }

    if (ui_button_icon_text(a, ctx, Rect{modal.x + modal.w - 100.0f, modal.y + modal.h - 44.0f, 82.0f, 32.0f},
                            0, "Done", t.accent, 6.0f, 0.0f, 13.0f, true, t.on_accent)) {
        if (state->app) state->app->saveConfig();
        state->show_settings = false;
    }

    ctx->in_popup_layer = false;
}

void about_modal(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;

    ctx->in_popup_layer = true;

    ui_rect(a, ctx, Rect{0, 0, W, H}, Color{0, 0, 0, 0x85});

    const float modal_w = 460.0f;
    const float modal_h = 300.0f;
    const Rect modal{(W - modal_w) * 0.5f, (H - modal_h) * 0.5f, modal_w, modal_h};

    ui_rect(a, ctx, modal, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, modal, t.border_strong, 10.0f, 1.0f);

    if (ui_icon_button(a, ctx, Rect{modal.x + modal.w - 38.0f, modal.y + 12.0f, 28.0f, 28.0f},
                       ICON_X, t.text_muted, t.danger, 6.0f, 16.0f)) {
        state->show_about = false;
    }

    ui_icon_gradient(a, ctx, modal.x + 24.0f, modal.y + 24.0f, ICON_LOGO,
                     Color{0x41, 0x76, 0xee, 0xff}, Color{0xb3, 0x2e, 0xf2, 0xff}, 42.0f);
    ui_text_bold(a, ctx, modal.x + 80.0f, modal.y + 24.0f, "FaceForge", t.text, 18.0f);
    ui_text(a, ctx, modal.x + 80.0f, modal.y + 48.0f, "restore \xC2\xB7 swap \xC2\xB7 enhance",
            t.accent, 13.0f, 2);
    ui_separator(a, ctx, modal.x + 20.0f, modal.y + 82.0f, modal.w - 40.0f, t.border);

    float ty = modal.y + 100.0f;
    ui_text(a, ctx, modal.x + 24.0f, ty, "Native C++ UI on the FaceForge core (C ABI)", t.text, 13.5f);
    ty += 24.0f;
    ui_text(a, ctx, modal.x + 24.0f, ty, "ONNX Runtime/OpenCV pipeline, unchanged core", t.text, 13.5f);
    ty += 24.0f;
    ui_text(a, ctx, modal.x + 24.0f, ty, "Immediate-mode widgets, arena allocated", t.text, 13.5f);
    ty += 24.0f;
    ui_text(a, ctx, modal.x + 24.0f, ty, "https://github.com/vhanla/faceforge", t.accent, 13.0f, 2);

    ui_text(a, ctx, modal.x + 24.0f, modal.y + modal.h - 34.0f,
            "Version " FACEFORGE_VERSION, t.text_dim, 12.5f);
    if (ui_button_icon_text(a, ctx, Rect{modal.x + modal.w - 100.0f, modal.y + modal.h - 44.0f, 82.0f, 32.0f},
                            0, "OK", t.accent, 6.0f, 0.0f, 13.0f, true, t.on_accent)) {
        state->show_about = false;
    }

    ctx->in_popup_layer = false;
}

void quit_modal(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;

    ctx->in_popup_layer = true;
    ui_rect(a, ctx, Rect{0, 0, W, H}, Color{0, 0, 0, 0x85});

    const bool can_save = state->quit_has_unsaved && state->video && state->video->isOpen();

    const float modal_w = 480.0f;
    const float modal_h = 202.0f;
    const Rect modal{(W - modal_w) * 0.5f, (H - modal_h) * 0.5f, modal_w, modal_h};

    ui_rect(a, ctx, modal, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, modal, t.border_strong, 10.0f, 1.0f);

    ui_icon_gradient(a, ctx, modal.x + 22.0f, modal.y + 22.0f, ICON_INFO, t.danger, t.danger,
                     34.0f);
    ui_text_bold(a, ctx, modal.x + 68.0f, modal.y + 24.0f, "Quit FaceForge?", t.text, 18.0f);

    ui_text(a, ctx, modal.x + 24.0f, modal.y + 68.0f, "This work will be lost if you quit:",
            t.text_muted, 13.5f);
    float ry = modal.y + 94.0f;
    if (state->quit_has_job) {
        ui_text(a, ctx, modal.x + 34.0f, ry, "\xC2\xB7 A job is still running", t.text, 13.0f);
        ry += 22.0f;
    }
    if (state->quit_has_unsaved) {
        ui_text(a, ctx, modal.x + 34.0f, ry, "\xC2\xB7 The video project has unsaved changes", t.text,
                13.0f);
    }

    const float by = modal.y + modal.h - 46.0f;
    const float gap = 8.0f;
    const float quit_w = 172.0f;
    const float save_w = 168.0f;
    const float cancel_w = 88.0f;

    float x = modal.x + modal.w - 16.0f - quit_w;
    if (ui_button_icon_text(a, ctx, Rect{x, by, quit_w, 34.0f}, 0, "Quit without saving", t.danger,
                            6.0f, 0.0f, 13.0f, true, t.on_accent)) {
        state->show_quit_modal = false;
        state->quit_confirmed = true;
    }
    if (can_save) {
        x -= gap + save_w;
        if (ui_button_icon_text(a, ctx, Rect{x, by, save_w, 34.0f}, 0, "Save project and quit",
                                t.accent, 6.0f, 0.0f, 13.0f, true, t.on_accent)) {
            app::App* app = app_of(state);
            if (app && app->unsavedIdentityCount() > 0) {
                state->show_quit_modal = false;
                state->show_project_save_modal = true;
                state->project_save_then_quit = true;
            } else {
                state->video->saveProject();
                state->show_quit_modal = false;
                state->quit_confirmed = true;
            }
        }
    }
    x -= gap + cancel_w;
    if (ui_button_icon_text(a, ctx, Rect{x, by, cancel_w, 34.0f}, 0, "Cancel", t.bg_control, 6.0f,
                            0.0f, 13.0f, true, tone_control_text(t))) {
        state->show_quit_modal = false;
        state->quit_confirmed = false;
    }

    ctx->in_popup_layer = false;
}

// Offered when a video project is saved while some active identities are still
// volatile: they only exist in memory and the project would store empty ids.
void project_save_modal(Arena* a, UIContext* ctx, UIState* state) {
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;
    app::App* app = app_of(state);
    const int unsaved = app ? app->unsavedIdentityCount() : 0;

    ctx->in_popup_layer = true;
    ui_rect(a, ctx, Rect{0, 0, W, H}, Color{0, 0, 0, 0x85});

    const float modal_w = 500.0f;
    const float modal_h = 206.0f;
    const Rect modal{(W - modal_w) * 0.5f, (H - modal_h) * 0.5f, modal_w, modal_h};
    ui_rect(a, ctx, modal, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, modal, t.border_strong, 10.0f, 1.0f);

    ui_icon_gradient(a, ctx, modal.x + 22.0f, modal.y + 22.0f, ICON_INFO, t.accent, t.accent,
                     34.0f);
    ui_text_bold(a, ctx, modal.x + 68.0f, modal.y + 24.0f, "Save the volatile faces?", t.text,
                 18.0f);
    ui_text(a, ctx, modal.x + 24.0f, modal.y + 68.0f,
            arena_fmt(a, "%d face(s) in the active set are not in the library.", unsaved),
            t.text_muted, 13.5f);
    ui_text(a, ctx, modal.x + 24.0f, modal.y + 92.0f,
            "They will be lost when this project is reopened unless you save them now.",
            t.text_muted, 13.5f);

    const float by = modal.y + modal.h - 46.0f;
    const float gap = 8.0f;
    const float cancel_w = 88.0f;
    const float only_w = 156.0f;
    const float save_w = 196.0f;
    float x = modal.x + modal.w - 16.0f - save_w;
    if (ui_button_icon_text(a, ctx, Rect{x, by, save_w, 34.0f}, ICON_SAVE,
                            "Save faces and project", t.accent, 6.0f, 14.0f, 13.0f, true,
                            t.on_accent)) {
        if (app) app->saveAllActiveIdentities();
        if (state->video) state->video->saveProject();
        state->show_project_save_modal = false;
        if (state->project_save_then_quit) state->quit_confirmed = true;
        state->project_save_then_quit = false;
    }
    x -= gap + only_w;
    if (ui_button_icon_text(a, ctx, Rect{x, by, only_w, 34.0f}, 0, "Save project only",
                            t.bg_control, 6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
        if (state->video) state->video->saveProject();
        state->show_project_save_modal = false;
        if (state->project_save_then_quit) state->quit_confirmed = true;
        state->project_save_then_quit = false;
    }
    x -= gap + cancel_w;
    if (ui_button_icon_text(a, ctx, Rect{x, by, cancel_w, 34.0f}, 0, "Cancel", t.bg_control,
                            6.0f, 0.0f, 13.0f, true, tone_control_text(t))) {
        state->show_project_save_modal = false;
        state->project_save_then_quit = false;
    }

    ctx->in_popup_layer = false;
}

} // namespace

// ---------------------------------------------------------------------------
// Faces page (persistent face library manager)
// ---------------------------------------------------------------------------

// Case-insensitive subsequence match ("iron" matches "Iron Man", "mk50" matches
// "Iron Man (Mk 50)"). Empty query matches everything.
bool faces_fuzzy(const char* hay, const char* needle) {
    if (!needle || !*needle) return true;
    if (!hay) return false;
    const char* h = hay;
    for (const char* n = needle; *n; ++n) {
        const char nc = static_cast<char>(std::tolower(static_cast<unsigned char>(*n)));
        if (nc == ' ') continue;
        while (*h && static_cast<char>(std::tolower(static_cast<unsigned char>(*h))) != nc) ++h;
        if (!*h) return false;
        ++h;
    }
    return true;
}

bool faces_matches(const app::FaceEntry& e, const char* q) {
    if (!q || !*q) return true;
    return faces_fuzzy(e.name.c_str(), q) || faces_fuzzy(e.character.c_str(), q) ||
           faces_fuzzy(e.group.c_str(), q) || faces_fuzzy(e.subgroup.c_str(), q) ||
           faces_fuzzy(e.expression.c_str(), q) || faces_fuzzy(e.tags.c_str(), q);
}

// Rank a fuzzy match: higher is better, 0 means no match. A contiguous
// substring beats a scattered subsequence and a prefix beats an interior match,
// which keeps the gallery ordering stable and useful while typing.
int faces_fuzzy_score(const char* hay, const char* needle) {
    if (!hay) return 0;
    if (!needle || !*needle) return 1;
    std::string h, n;
    for (const char* p = hay; *p; ++p) {
        h.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    for (const char* p = needle; *p; ++p) {
        if (*p == ' ') continue;
        n.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (n.empty()) return 1;
    const size_t pos = h.find(n);
    if (pos != std::string::npos) return pos == 0 ? 400 : (pos <= 2 ? 300 : 200);
    size_t hi = 0;
    for (char c : n) {
        while (hi < h.size() && h[hi] != c) ++hi;
        if (hi >= h.size()) return 0;
        ++hi;
    }
    return 10;
}

int faces_score(const app::FaceEntry& e, const char* q) {
    if (!q || !*q) return 1;
    int best = 0;
    for (const std::string* f :
         {&e.name, &e.character, &e.group, &e.subgroup, &e.expression, &e.tags}) {
        best = std::max(best, faces_fuzzy_score(f->c_str(), q));
    }
    return best;
}

// ---- tags and cascading filters -------------------------------------------

// Splits a comma-separated tag list into trimmed, non-empty tags.
void faces_split_tags(const std::string& csv, std::vector<std::string>& out) {
    out.clear();
    size_t start = 0;
    while (start <= csv.size()) {
        size_t comma = csv.find(',', start);
        if (comma == std::string::npos) comma = csv.size();
        const std::string raw = csv.substr(start, comma - start);
        const size_t b = raw.find_first_not_of(" \t");
        const size_t e = raw.find_last_not_of(" \t");
        if (b != std::string::npos) out.push_back(raw.substr(b, e - b + 1));
        if (comma == csv.size()) break;
        start = comma + 1;
    }
}

bool faces_tag_equal(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

bool faces_has_tag(const std::string& csv, const std::string& tag) {
    std::vector<std::string> tags;
    faces_split_tags(csv, tags);
    for (const std::string& t : tags) {
        if (faces_tag_equal(t, tag)) return true;
    }
    return false;
}

int faces_cmp_ci(const std::string& a, const std::string& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const int ca = std::tolower(static_cast<unsigned char>(a[i]));
        const int cb = std::tolower(static_cast<unsigned char>(b[i]));
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (a.size() == b.size()) return 0;
    return a.size() < b.size() ? -1 : 1;
}

// True when the entry passes the cascading filters and the search box.
bool faces_visible(const UIState* st, const app::FaceEntry& e) {
    auto has = [](const std::vector<std::string>& v, int i) {
        return i >= 0 && i < static_cast<int>(v.size());
    };
    if (has(st->faces_groups, st->faces_group_filter) &&
        e.group != st->faces_groups[static_cast<size_t>(st->faces_group_filter)])
        return false;
    if (has(st->faces_subgroups, st->faces_subgroup_filter) &&
        e.subgroup != st->faces_subgroups[static_cast<size_t>(st->faces_subgroup_filter)])
        return false;
    if (has(st->faces_expressions, st->faces_expression_filter) &&
        e.expression != st->faces_expressions[static_cast<size_t>(st->faces_expression_filter)])
        return false;
    if (has(st->faces_tags, st->faces_tag_filter) &&
        !faces_has_tag(e.tags, st->faces_tags[static_cast<size_t>(st->faces_tag_filter)]))
        return false;
    return faces_matches(e, st->faces_search);
}

// Key used by the "Group by" view (0 = ungrouped).
std::string faces_group_key(const app::FaceEntry& e, int mode) {
    switch (mode) {
        case 1: return e.group;
        case 2: return e.subgroup;
        case 3: return e.character;
        case 4: return e.expression;
        case 5: {
            std::vector<std::string> tags;
            faces_split_tags(e.tags, tags);
            return tags.empty() ? std::string() : tags.front();
        }
        default: return std::string();
    }
}
void faces_reload_editor(UIState* state) {
    state->faces_sel_seen = state->faces_sel;
    const app::FaceEntry* e = nullptr;
    if (state->faces_sel >= 0 && state->faces_sel < static_cast<int>(state->faces_items.size()))
        e = &state->faces_items[static_cast<size_t>(state->faces_sel)];
    auto copy = [](char* dst, size_t cap, const std::string& src) {
        std::snprintf(dst, cap, "%s", src.c_str());
    };
    copy(state->face_name, sizeof(state->face_name), e ? e->name : std::string());
    copy(state->face_character, sizeof(state->face_character), e ? e->character : std::string());
    copy(state->face_group, sizeof(state->face_group), e ? e->group : std::string());
    copy(state->face_subgroup, sizeof(state->face_subgroup), e ? e->subgroup : std::string());
    copy(state->face_expression, sizeof(state->face_expression), e ? e->expression : std::string());
    copy(state->face_tags, sizeof(state->face_tags), e ? e->tags : std::string());
}

void faces_left_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float x = L.left_x;
    const float w = L.left_w;
    const float top = 124.0f;
    const float bottom = H - L.status_h - 12.0f;

    ui_rect(a, ctx, Rect{x, top, w, bottom - top}, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, Rect{x, top, w, bottom - top}, t.border, 10.0f, 1.0f);

    section_header(a, ctx, t, x, top + 14.0f, ICON_SCAN_PERSON, "Face library");
    ui_text(a, ctx, x + 55.5f, top + 22.0f,
            arena_fmt(a, "%d face(s)", static_cast<int>(state->faces_items.size())), t.text_dim,
            11.5f);

    const UITextEditResult se =
        ui_text_edit(a, ctx, Rect{x + 14.0f, top + 44.0f, w - 28.0f, 32.0f}, state->faces_search,
                     sizeof(state->faces_search), &t, "Search name, group, expression...", 0xface01);
    (void)se;

    // Cascading filters: group, the subgroups it contains, the expressions
    // left by both, and a chip row with the remaining tags.
    auto combo = [&](float cy, std::vector<std::string>& items, const char* all_label,
                     int* filter, uint64_t id) {
        std::vector<std::string> store;
        store.reserve(items.size() + 1);
        store.push_back(all_label);
        for (const std::string& s : items) store.push_back(s);
        std::vector<const char*> ptrs;
        ptrs.reserve(store.size());
        for (const std::string& s : store) ptrs.push_back(s.c_str());
        int sel = *filter + 1;
        if (ui_combo(a, ctx, Rect{x + 14.0f, cy, w - 28.0f, 28.0f}, ptrs.data(),
                     static_cast<int>(ptrs.size()), &sel, &t)) {
            *filter = sel - 1;
        }
        (void)id;
    };

    const int group_before = state->faces_group_filter;
    combo(top + 80.0f, state->faces_groups, "All groups", &state->faces_group_filter, 0xface02);
    if (state->faces_group_filter != group_before) {
        state->faces_subgroup_filter = -1;
        state->faces_expression_filter = -1;
        state->faces_tag_filter = -1;
    }
    const int sub_before = state->faces_subgroup_filter;
    combo(top + 112.0f, state->faces_subgroups, "All subgroups", &state->faces_subgroup_filter,
          0xface03);
    if (state->faces_subgroup_filter != sub_before) {
        state->faces_expression_filter = -1;
        state->faces_tag_filter = -1;
    }
    const int expr_before = state->faces_expression_filter;
    combo(top + 144.0f, state->faces_expressions, "Any expression",
          &state->faces_expression_filter, 0xface04);
    if (state->faces_expression_filter != expr_before) state->faces_tag_filter = -1;

    float tag_y = top + 178.0f;
    if (!state->faces_tags.empty()) {
        ui_text(a, ctx, x + 14.0f, tag_y, "Tags", t.text_dim, 11.0f);
        tag_y += 15.0f;
        float cx = x + 14.0f;
        const float right = x + w - 14.0f;
        for (int i = 0; i < static_cast<int>(state->faces_tags.size()); ++i) {
            const std::string& tag = state->faces_tags[static_cast<size_t>(i)];
            const float tw = std::min(130.0f, 18.0f + 6.2f * static_cast<float>(tag.size()));
            if (cx + tw > right) {
                cx = x + 14.0f;
                tag_y += 23.0f;
            }
            if (tag_y > top + 250.0f) break;
            const Rect cr{cx, tag_y, tw, 20.0f};
            const UIInteraction in =
                ui_process_interaction(ctx, ui_hash_int(static_cast<uint64_t>(i), 0xface22), cr);
            const bool on = state->faces_tag_filter == i;
            ui_rect(a, ctx, cr,
                    on ? color_alpha(t.accent, 0x45)
                       : (in.hovered ? t.bg_control_hover : t.bg_control),
                    10.0f);
            ui_rect_border(a, ctx, cr, on ? t.accent : t.border, 10.0f, 1.0f);
            ui_text_center(a, ctx, cr, tag.c_str(), on ? t.text : t.text_dim, 10.5f);
            if (in.clicked) state->faces_tag_filter = on ? -1 : i;
            cx += tw + 6.0f;
        }
        tag_y += 26.0f;
    }

    const float list_y = tag_y + 4.0f;
    const float list_h = std::max(0.0f, bottom - list_y - 10.0f);
    ui_clip(a, ctx, Rect{x + 4.0f, list_y, w - 8.0f, list_h});
    if (state->faces_items.empty()) {
        ui_text(a, ctx, x + 16.0f, list_y + 8.0f, "No faces in the library yet.", t.text_muted,
                12.5f);
        ui_text(a, ctx, x + 16.0f, list_y + 28.0f,
                "Add from a file; it stays unsaved until you save it.", t.text_dim, 11.5f);
    } else {
        float ry = list_y;
        for (int i = 0; i < static_cast<int>(state->faces_items.size()); ++i) {
            const app::FaceEntry& e = state->faces_items[static_cast<size_t>(i)];
            if (!faces_visible(state, e)) continue;
            const Rect row{x + 8.0f, ry, w - 16.0f, 46.0f};
            if (ry + row.h > list_y + list_h) break;
            const uint64_t rid = ui_hash_int(static_cast<uint64_t>(i), 0xfac1);
            const UIInteraction in = ui_process_interaction(ctx, rid, row);
            const bool sel = i == state->faces_sel;
            const Color bg = sel ? color_alpha(t.accent, 0x30)
                                 : (in.hovered ? t.bg_control_hover : Color{0, 0, 0, 0});
            if (bg.a > 0) ui_rect(a, ctx, row, bg, 6.0f);
            const Rect th{row.x + 3.0f, row.y + 3.0f, 40.0f, 40.0f};
            if (i < app::kMaxIdentities && state->library_tex[i] != 0)
                ui_image(a, ctx, th, state->library_tex[i], Color{0xff, 0xff, 0xff, 0xff});
            else {
                ui_rect(a, ctx, th, t.bg_raised, 4.0f);
                ui_icon_center(a, ctx, th, ICON_USER_FILLED, t.text_muted, 18.0f);
            }
            ui_rect_border(a, ctx, th, sel ? t.accent : t.border, 4.0f, sel ? 2.0f : 1.0f);
            const char* nm = e.name.empty() ? e.id.c_str() : e.name.c_str();
            ui_text_bold(a, ctx, row.x + 50.0f, row.y + 4.0f, nm, t.text, 12.5f);
            const std::string sub = e.subgroup.empty()
                                        ? e.group
                                        : (e.group.empty() ? e.subgroup
                                                           : e.group + " / " + e.subgroup);
            ui_text(a, ctx, row.x + 50.0f, row.y + 22.0f,
                    sub.empty() ? e.expression.c_str()
                                : arena_fmt(a, "%s %s", sub.c_str(), e.expression.c_str()),
                    t.text_dim, 11.0f);
            if (in.clicked) {
                state->faces_sel = i;
                faces_reload_editor(state);
            }
            ry += 50.0f;
        }
    }
    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});
}
void faces_center_panel(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float x0 = L.left_x + L.left_w;
    const float x1 = L.show_right ? L.right_x : L.w;
    const float top = 124.0f;
    const float bottom = H - L.status_h - 12.0f;

    app::App* app = app_of(state);
    ui_rect(a, ctx, Rect{x0, top, x1 - x0, bottom - top}, t.bg_app, 10.0f);

    const Rect add{x0 + 16.0f, top + 14.0f, 180.0f, 32.0f};
    if (ui_button_icon_text(a, ctx, add, ICON_IMAGE_PLUS, "Add face from file...", t.accent,
                            6.0f, 15.0f, 12.5f, true, t.on_accent)) {
        if (app) choose_identity_file(app);
    }

    static const char* kGroupBy[] = {"Ungrouped", "Group", "Subgroup", "Character",
                                     "Expression", "Tag"};
    int gby = state->faces_group_by;
    const float gb_w = 168.0f;
    if (ui_combo(a, ctx, Rect{x1 - 16.0f - gb_w, top + 16.0f, gb_w, 28.0f}, kGroupBy, 6, &gby,
                 &t)) {
        state->faces_group_by = gby;
    }

    int shown = 0;
    for (const app::FaceEntry& e : state->faces_items) {
        if (faces_visible(state, e)) ++shown;
    }
    ui_text(a, ctx, x0 + 210.0f, top + 20.0f, arena_fmt(a, "%d shown", shown), t.text_dim,
            12.0f);

    float grid_y = top + 58.0f;

    // Volatile faces live only in the active identity set: one thumbnail per
    // unsaved face with its own save button, plus a save-all shortcut.
    const int unsaved = app ? app->unsavedIdentityCount() : 0;
    app::IdentitiesSnapshot ids;
    if (app) ids = app->identitiesSnapshot();
    if (unsaved > 0) {
        const Rect strip{x0 + 12.0f, grid_y, x1 - x0 - 24.0f, 64.0f};
        ui_rect(a, ctx, strip, color_alpha(t.accent, 0x14), 8.0f);
        ui_rect_border(a, ctx, strip, color_alpha(t.accent, 0x70), 8.0f, 1.0f);
        ui_text_bold(a, ctx, strip.x + 10.0f, strip.y + 7.0f,
                     arena_fmt(a, "Unsaved faces (%d)", unsaved), t.text, 12.5f);
        float ix = strip.x + 10.0f;
        for (int i = 0; i < ids.count && i < app::kMaxIdentities; ++i) {
            if (ids.saved[i]) continue;
            const Rect th{ix, strip.y + 22.0f, 34.0f, 34.0f};
            if (state->identity_tex[i] != 0) {
                ui_image(a, ctx, th, state->identity_tex[i], Color{0xff, 0xff, 0xff, 0xff});
            } else {
                ui_rect(a, ctx, th, t.bg_raised, 5.0f);
                ui_icon_center(a, ctx, th, ICON_USER_FILLED, t.text_muted, 16.0f);
            }
            ui_rect_border(a, ctx, th, color_alpha(t.accent, 0xc0), 5.0f, 1.0f);
            const Rect sv{th.x + 22.0f, th.y + 22.0f, 13.0f, 13.0f};
            const UIInteraction sin =
                ui_process_interaction(ctx, ui_hash_int(static_cast<uint64_t>(i), 0xface30), sv);
            ui_rect(a, ctx, sv, sin.hovered ? t.accent : color_alpha(t.bg_window, 0xd8), 6.0f);
            ui_icon_center(a, ctx, sv, ICON_CHECK, sin.hovered ? t.on_accent : t.text, 8.0f);
            if (sin.clicked && app) app->saveActiveIdentity(i);
            ix += 40.0f;
            if (ix > x1 - 170.0f) break;
        }
        const Rect all{x1 - 28.0f - 118.0f, strip.y + 16.0f, 118.0f, 30.0f};
        if (ui_button_icon_text(a, ctx, all, ICON_SAVE, "Save all", t.accent, 5.0f, 13.0f,
                                11.5f, true, t.on_accent)) {
            if (app) app->saveAllActiveIdentities();
        }
        grid_y += 76.0f;
    }

    ui_clip(a, ctx, Rect{x0 + 8.0f, grid_y, x1 - x0 - 16.0f, bottom - grid_y - 8.0f});

    std::vector<int> order;
    order.reserve(state->faces_items.size());
    for (int i = 0; i < static_cast<int>(state->faces_items.size()); ++i) {
        if (faces_visible(state, state->faces_items[static_cast<size_t>(i)])) order.push_back(i);
    }

    if (state->faces_items.empty()) {
        ui_icon_center(a, ctx,
                       Rect{(x0 + x1) * 0.5f - 40.0f, (grid_y + bottom) * 0.5f - 60.0f, 80.0f,
                            80.0f},
                       ICON_SCAN_PERSON, Color{0x8b, 0x95, 0xa5, 0xff}, 80.0f);
        ui_text_center(a, ctx, Rect{x0, (grid_y + bottom) * 0.5f + 30.0f, x1 - x0, 24.0f},
                       "The library is empty. Add faces from files or from detected faces.",
                       t.text_muted, 13.5f);
    } else if (order.empty()) {
        ui_text_center(a, ctx, Rect{x0, (grid_y + bottom) * 0.5f, x1 - x0, 24.0f},
                       "No faces match the filters.", t.text_muted, 13.5f);
    } else {
        if (state->faces_group_by > 0) {
            const int mode = state->faces_group_by;
            std::stable_sort(order.begin(), order.end(), [&](int ia, int ib) {
                const app::FaceEntry& ea = state->faces_items[static_cast<size_t>(ia)];
                const app::FaceEntry& eb = state->faces_items[static_cast<size_t>(ib)];
                const int c = faces_cmp_ci(faces_group_key(ea, mode), faces_group_key(eb, mode));
                if (c != 0) return c < 0;
                const int n = faces_cmp_ci(ea.name, eb.name);
                if (n != 0) return n < 0;
                return ia < ib;
            });
        }
        const float cell = 108.0f, gap = 12.0f;
        const int cols = std::max(1, static_cast<int>((x1 - x0 - 32.0f) / (cell + gap)));
        float gy = grid_y;
        int col = 0;
        bool first = true;
        std::string last_key;
        for (int idx : order) {
            const app::FaceEntry& e = state->faces_items[static_cast<size_t>(idx)];
            if (state->faces_group_by > 0) {
                const std::string key = faces_group_key(e, state->faces_group_by);
                if (first || key != last_key) {
                    if (col != 0) {
                        col = 0;
                        gy += cell + 18.0f + gap;
                    }
                    // The header outlives this iteration in the renderer's text
                    // batch, so the string has to live in the frame arena.
                    const char* shown_key = arena_fmt(a, "%s", key.empty() ? "(none)" : key.c_str());
                    ui_text_bold(a, ctx, x0 + 14.0f, gy + 1.0f,
                                 ui_text_ellipsized(a, shown_key, 13.0f, 0, x1 - x0 - 40.0f),
                                 t.text, 13.0f);
                    ui_separator(a, ctx, x0 + 14.0f, gy + 19.0f, x1 - x0 - 28.0f,
                                 color_alpha(t.border, 0x90));
                    gy += 26.0f;
                    last_key = key;
                    first = false;
                }
            }
            const float gx = x0 + 12.0f + col * (cell + gap);
            const Rect tile{gx, gy, cell, cell + 18.0f};
            if (gy + tile.h > bottom - 4.0f) break;
            const uint64_t tid = ui_hash_int(static_cast<uint64_t>(idx), 0xfac2);
            const UIInteraction in = ui_process_interaction(ctx, tid, tile);
            const bool sel = idx == state->faces_sel;
            if (in.hovered) ui_rect(a, ctx, tile, t.bg_control_hover, 8.0f);
            const Rect im{gx + 6.0f, gy + 6.0f, cell - 12.0f, cell - 12.0f};
            if (idx < app::kMaxIdentities && state->library_tex[idx] != 0)
                ui_image(a, ctx, im, state->library_tex[idx], Color{0xff, 0xff, 0xff, 0xff});
            else {
                ui_rect(a, ctx, im, t.bg_raised, 6.0f);
                ui_icon_center(a, ctx, im, ICON_USER_FILLED, t.text_muted, 28.0f);
            }
            ui_rect_border(a, ctx, im, sel ? t.accent : (in.hovered ? t.text_muted : t.border), 6.0f,
                           sel ? 2.5f : 1.0f);
            const char* nm = e.name.empty() ? e.id.c_str() : e.name.c_str();
            ui_text_center(a, ctx, Rect{gx, gy + cell - 12.0f, cell, 16.0f},
                           ui_text_ellipsized(a, nm, 11.5f, 0, cell - 8.0f), t.text, 11.5f);
            if (e.favorite) {
                ui_icon(a, ctx, gx + 6.0f, gy + 6.0f, ICON_CHECK, t.accent, 14.0f);
            }
            if (in.clicked) {
                state->faces_sel = idx;
                faces_reload_editor(state);
            }
            if (++col >= cols) {
                col = 0;
                gy += cell + 18.0f + gap;
            }
        }
    }
    ui_clip(a, ctx, Rect{0, 0, ctx->screen_w, ctx->screen_h});
}
void faces_right_sidebar(Arena* a, UIContext* ctx, UIState* state, const Layout& L) {
    if (!L.show_right) return;
    const Theme& t = *ctx->theme;
    const float H = ctx->screen_h;
    const float x = L.right_x;
    const float w = L.right_w;
    const float top = 124.0f;
    const float bottom = H - L.status_h - 12.0f;

    app::App* app = app_of(state);
    ui_rect(a, ctx, Rect{x, top, w, bottom - top}, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, Rect{x, top, w, bottom - top}, t.border, 10.0f, 1.0f);

    section_header(a, ctx, t, x, top + 14.0f, ICON_USER_FILLED, "Face details");
    ui_separator(a, ctx, x + 14.0f, top + 44.0f, w - 28.0f, color_alpha(t.border, 0x90));

    if (state->faces_sel < 0 ||
        state->faces_sel >= static_cast<int>(state->faces_items.size())) {
        ui_text(a, ctx, x + 16.0f, top + 60.0f, "Select a face to edit.", t.text_muted, 13.0f);
        return;
    }

    const int sel = state->faces_sel;
    float ry = top + 58.0f;
    auto field = [&](const char* label, char* buf, size_t cap, uint64_t id) {
        ui_text(a, ctx, x + 16.0f, ry, label, t.text_dim, 11.5f);
        ui_text_edit(a, ctx, Rect{x + 14.0f, ry + 15.0f, w - 28.0f, 30.0f}, buf, cap, &t,
                     label, id);
        ry += 52.0f;
    };
    field("Name", state->face_name, sizeof(state->face_name), 0xface10);
    field("Character", state->face_character, sizeof(state->face_character), 0xface11);
    field("Group", state->face_group, sizeof(state->face_group), 0xface12);
    field("Subgroup", state->face_subgroup, sizeof(state->face_subgroup), 0xface13);
    field("Expression", state->face_expression, sizeof(state->face_expression), 0xface14);
    field("Tags", state->face_tags, sizeof(state->face_tags), 0xface15);

    if (ui_button_icon_text(a, ctx, Rect{x + 14.0f, ry, w - 28.0f, 32.0f}, ICON_CHECK,
                            "Save changes", t.accent, 6.0f, 15.0f, 12.5f, true, t.on_accent)) {
        if (app) {
            app::FaceEntry meta;
            meta.name = state->face_name;
            meta.character = state->face_character;
            meta.group = state->face_group;
            meta.subgroup = state->face_subgroup;
            meta.expression = state->face_expression;
            meta.tags = state->face_tags;
            app->setLibraryMeta(sel, meta);
        }
    }
    ry += 40.0f;
    if (ui_button_icon_text(a, ctx, Rect{x + 14.0f, ry, w - 28.0f, 30.0f}, ICON_USER_FILLED,
                            "Add to identities", t.bg_control, 6.0f, 14.0f, 12.0f, false,
                            tone_control_text(t))) {
        if (app) app->addIdentityFromLibrary(sel);
    }
    ry += 38.0f;
    if (ui_button_icon_text(a, ctx, Rect{x + 14.0f, ry, w - 28.0f, 30.0f}, 0,
                            "Set as default identity", t.bg_control, 6.0f, 0.0f, 12.0f, false,
                            tone_control_text(t))) {
        if (app) app->setDefaultFromLibrary(sel);
    }
    ry += 38.0f;
    if (ui_button_icon_text(a, ctx, Rect{x + 14.0f, ry, w - 28.0f, 30.0f}, ICON_TRASH,
                            "Remove from library", t.danger, 6.0f, 14.0f, 12.0f, true,
                            t.on_accent)) {
        if (app) {
            app->deleteLibraryEntry(sel);
            state->faces_sel = -1;
            state->faces_sel_seen = -2;
        }
    }

    (void)bottom;
}

void identity_picker(Arena* a, UIContext* ctx, UIState* state) {
    if (state->picker_mode == 0) return;
    app::App* app = app_of(state);
    if (!app) {
        state->picker_mode = 0;
        return;
    }
    const Theme& t = *ctx->theme;
    const float W = ctx->screen_w;
    const float H = ctx->screen_h;
    const bool gallery = state->picker_mode == 4;

    ctx->in_popup_layer = true;
    ui_rect(a, ctx, Rect{0, 0, W, H}, Color{0, 0, 0, 0x85});

    const float mw = 500.0f;
    const float mh = std::min(560.0f, H - 80.0f);
    const Rect modal{(W - mw) * 0.5f, (H - mh) * 0.5f, mw, mh};
    ui_rect(a, ctx, modal, t.bg_panel, 10.0f);
    ui_rect_border(a, ctx, modal, t.border_strong, 10.0f, 1.0f);

    ui_icon(a, ctx, modal.x + 18.0f, modal.y + 15.0f,
            gallery ? ICON_SCAN_PERSON : ICON_USER_FILLED, t.accent, 20.0f);
    const char* title = gallery                       ? "Add identity from gallery"
                        : state->picker_mode == 3     ? "Choose default identity"
                                                      : "Choose identity";
    ui_text_bold(a, ctx, modal.x + 46.0f, modal.y + 16.0f, title, t.text, 16.0f);
    if (ui_icon_button(a, ctx, Rect{modal.x + modal.w - 38.0f, modal.y + 11.0f, 28.0f, 28.0f},
                       ICON_X, t.text_muted, t.danger, 6.0f, 16.0f)) {
        state->picker_mode = 0;
        ctx->in_popup_layer = false;
        return;
    }

    ui_text_edit(a, ctx, Rect{modal.x + 16.0f, modal.y + 52.0f, modal.w - 32.0f, 34.0f},
                 state->picker_search, sizeof(state->picker_search), &t,
                 gallery ? "Search the face library..." : "Search name, group, character...",
                 0xfac3);

    app::IdentitiesSnapshot ids = app->identitiesSnapshot();

    auto choose = [&](int idx, bool is_default, bool is_skip) {
        if (state->picker_mode == 1) {
            if (is_skip) {
                app->setFaceSelected(state->picker_face, false);
            } else {
                app->setFaceSelected(state->picker_face, true);
                app->setFaceIdentity(state->picker_face, is_default ? -1 : idx);
            }
        } else if (state->picker_mode == 2 && state->video) {
            if (is_skip) state->video->setSegId(state->picker_face, app::kVideoSkipId);
            else state->video->setSegId(state->picker_face, is_default ? -1 : idx);
        } else if (state->picker_mode == 3) {
            app->selectDefaultIdentity(idx < 0 ? 0 : idx);
        } else if (state->picker_mode == 4) {
            if (idx >= 0) app->addIdentityFromLibrary(idx);
        }
        state->picker_mode = 0;
    };

    const float list_y = modal.y + 98.0f;
    const float list_h = modal.h - (list_y - modal.y) - 14.0f;
    const float list_bottom = list_y + list_h;

    // The assignment modifiers stay pinned; the identity/library list scrolls
    // underneath them (the gallery can be much longer than the modal).
    float ry = list_y;
    if (!gallery && state->picker_mode != 3) {
        const Rect row{modal.x + 14.0f, ry, modal.w - 28.0f, 42.0f};
        const UIInteraction in = ui_process_interaction(ctx, ui_hash_int(1, 0xfac4), row);
        if (in.hovered) ui_rect(a, ctx, row, t.bg_control_hover, 6.0f);
        ui_icon_center(a, ctx, Rect{row.x + 4.0f, row.y + 4.0f, 34.0f, 34.0f}, ICON_USER_FILLED,
                       t.text_muted, 20.0f);
        ui_text_bold(a, ctx, row.x + 48.0f, row.y + 11.0f, "Use default identity", t.text, 13.0f);
        if (in.clicked) choose(-1, true, false);
        ry += 46.0f;
        const Rect row2{modal.x + 14.0f, ry, modal.w - 28.0f, 42.0f};
        const UIInteraction in2 = ui_process_interaction(ctx, ui_hash_int(2, 0xfac4), row2);
        if (in2.hovered) ui_rect(a, ctx, row2, t.bg_control_hover, 6.0f);
        ui_icon_center(a, ctx, Rect{row2.x + 4.0f, row2.y + 4.0f, 34.0f, 34.0f}, ICON_X,
                       t.text_muted, 18.0f);
        ui_text_bold(a, ctx, row2.x + 48.0f, row2.y + 11.0f, "Skip face", t.text, 13.0f);
        if (in2.clicked) choose(-1, false, true);
        ry += 48.0f;
    }
    const float scroll_top = gallery || state->picker_mode == 3 ? list_y : ry;

    // Active identities for the assignment picker; library entries (favorites
    // first, then most recent, ranked by the fuzzy score) for the gallery.
    std::vector<int> order;
    if (gallery) {
        struct RankedRow {
            int idx;
            int score;
            bool favorite;
            int64_t seq;
        };
        std::vector<RankedRow> ranked;
        for (int i = 0; i < app->libraryCount(); ++i) {
            const app::FaceEntry meta = app->libraryMeta(i);
            const int score = faces_score(meta, state->picker_search);
            if (score <= 0) continue;
            ranked.push_back(RankedRow{i, score, meta.favorite, meta.seq});
        }
        std::sort(ranked.begin(), ranked.end(), [](const RankedRow& x, const RankedRow& y) {
            if (x.favorite != y.favorite) return x.favorite;
            if (x.score != y.score) return x.score > y.score;
            return x.seq > y.seq;
        });
        order.reserve(ranked.size());
        for (const RankedRow& r : ranked) order.push_back(r.idx);
    } else {
        for (int i = 0; i < ids.count; ++i) {
            if (!faces_fuzzy(ids.labels[i].c_str(), state->picker_search)) continue;
            order.push_back(i);
        }
    }

    const float scroll_h = std::max(0.0f, list_bottom - scroll_top);
    const float max_scroll =
        std::max(0.0f, static_cast<float>(order.size()) * 46.0f - scroll_h);
    state->picker_scroll = std::clamp(state->picker_scroll, 0.0f, max_scroll);
    if (ctx->scroll_delta != 0.0f && ctx->mouse_x >= modal.x &&
        ctx->mouse_x <= modal.x + modal.w && ctx->mouse_y >= scroll_top &&
        ctx->mouse_y <= list_bottom) {
        state->picker_scroll =
            std::clamp(state->picker_scroll - ctx->scroll_delta * 46.0f, 0.0f, max_scroll);
        ctx->scroll_delta = 0.0f;
    }

    ui_clip(a, ctx, Rect{modal.x + 8.0f, scroll_top, modal.w - 16.0f, scroll_h});
    ry = scroll_top - state->picker_scroll;
    for (int row_i = 0; row_i < static_cast<int>(order.size()); ++row_i) {
        const int i = order[static_cast<size_t>(row_i)];
        const Rect row{modal.x + 14.0f, ry, modal.w - 28.0f, 44.0f};
        if (ry + row.h <= scroll_top) {
            ry += 46.0f;
            continue;
        }
        if (ry >= list_bottom) break;

        std::string label;
        std::string sub;
        uint64_t tex = 0;
        bool in_active = false;
        if (gallery) {
            const app::FaceEntry meta = app->libraryMeta(i);
            label = meta.name.empty() ? meta.id : meta.name;
            sub = meta.subgroup.empty()
                      ? meta.group
                      : (meta.group.empty() ? meta.subgroup : meta.group + " / " + meta.subgroup);
            if (!meta.expression.empty()) sub = sub.empty() ? meta.expression : sub + " " + meta.expression;
            tex = (i >= 0 && i < app::kMaxIdentities) ? state->library_tex[i] : 0;
            in_active = app->identityIndexById(meta.id) >= 0;
            if (in_active) sub = sub.empty() ? "in identities" : sub + "  -  in identities";
        } else {
            label = ids.labels[i];
            const app::FaceEntry meta = app->faceMeta(i);
            sub = meta.subgroup.empty()
                      ? meta.group
                      : (meta.group.empty() ? meta.subgroup : meta.group + " / " + meta.subgroup);
            if (!meta.expression.empty()) sub = sub.empty() ? meta.expression : sub + " " + meta.expression;
            tex = (i >= 0 && i < app::kMaxIdentities) ? state->identity_tex[i] : 0;
        }

        const UIInteraction in = ui_process_interaction(
            ctx, ui_hash_int(static_cast<uint64_t>(i), gallery ? 0xfac7 : 0xfac5), row);
        if (in.hovered) ui_rect(a, ctx, row, t.bg_control_hover, 6.0f);
        const Rect th{row.x + 3.0f, row.y + 3.0f, 38.0f, 38.0f};
        if (tex != 0) {
            ui_image(a, ctx, th, tex, Color{0xff, 0xff, 0xff, 0xff});
        } else {
            ui_rect(a, ctx, th, t.bg_raised, 4.0f);
            ui_icon_center(a, ctx, th, ICON_USER_FILLED, t.text_muted, 18.0f);
        }
        ui_text_bold(a, ctx, row.x + 50.0f, row.y + 6.0f, arena_fmt(a, "%s", label.c_str()),
                     t.text, 12.5f);
        if (!sub.empty()) {
            ui_text(a, ctx, row.x + 50.0f, row.y + 24.0f, arena_fmt(a, "%s", sub.c_str()),
                    t.text_dim, 10.5f);
        }
        if (in_active) {
            ui_icon(a, ctx, row.x + row.w - 22.0f, row.y + 15.0f, ICON_CHECK, t.accent, 14.0f);
        }
        if (in.clicked) choose(i, false, false);
        ry += 46.0f;
    }
    ui_clip(a, ctx, Rect{0, 0, W, H});
    if (order.empty()) {
        const char* msg = (gallery && app->libraryCount() == 0) ? "The face library is empty."
                                                                : "No matching faces.";
        ui_text(a, ctx, modal.x + 24.0f, scroll_top + 6.0f, msg, t.text_muted, 12.5f);
    }
    ctx->in_popup_layer = false;
}

void faceforge_draw(Arena* frame, UIContext* ui, UIState* state) {
    state->window_action = WindowAction::None;

    if (ui->theme == nullptr) ui->theme = &theme_faceforge();
    if (ui->screen_w <= 0.0f) ui->screen_w = kDesignW;
    if (ui->screen_h <= 0.0f) ui->screen_h = kDesignH;

    // Adopt a new default output path after opening a target, but never while
    // the user is typing in the field.
    if (state->sync_output_path) {
        state->sync_output_path = false;
        if (state->app) {
            std::snprintf(state->output_path, sizeof(state->output_path), "%s",
                          state->app->save_path.c_str());
        }
    }
    // Follow the suggested name while it is still automatic. Editing the field
    // sets save_explicit, so a user-chosen path is never overwritten here.
    if (state->app && !state->app->save_explicit && !state->app->save_path.empty()) {
        std::snprintf(state->output_path, sizeof(state->output_path), "%s",
                      state->app->save_path.c_str());
    }

    const Theme& t = *ui->theme;
    const float W = ui->screen_w;
    const float H = ui->screen_h;
    ui_rect(frame, ui, Rect{0, 0, W, H}, t.bg_app);

    const Layout L = compute_layout(ui, state);

    if (ui->scroll_delta != 0.0f && ui->mouse_y >= 124.0f && ui->mouse_y < H - L.status_h) {
        if (ui->mouse_x >= L.left_x && ui->mouse_x < L.left_x + L.left_w) {
            if (state->mode == AppMode::Photo) {
                state->left_scroll -= ui->scroll_delta * 42.0f;
            } else {
                state->video_left_scroll -= ui->scroll_delta * 42.0f;
            }
        } else if (state->mode == AppMode::Video && L.show_right && ui->mouse_x >= L.right_x &&
                   ui->mouse_x < L.right_x + L.right_w) {
            state->video_right_scroll -= ui->scroll_delta * 42.0f;
        }
        // The canvas zoom is handled inside the center panels, where the image
        // layout is known, so a single wheel tick zooms at the cursor.
    }

    // Faces page: rebuild the metadata view once per frame and refresh the
    // group list used by the filter. The thumbnails come from library_tex,
    // which the entry point uploads for the active library each frame.
    if (state->mode == AppMode::Faces && state->app) {
        state->faces_items.clear();
        const int n = state->app->libraryCount();
        for (int i = 0; i < n; ++i) state->faces_items.push_back(state->app->libraryMeta(i));

        // Cascading filter lists: every group, then the subgroups of the
        // chosen group, the expressions left by both and the tags of those.
        auto collect = [](std::vector<std::string>& dst, const std::string& v) {
            if (v.empty()) return;
            for (const std::string& have : dst) {
                if (faces_tag_equal(have, v)) return;
            }
            dst.push_back(v);
        };
        auto sort_ci = [](std::vector<std::string>& v) {
            std::sort(v.begin(), v.end(), [](const std::string& a, const std::string& b) {
                return faces_cmp_ci(a, b) < 0;
            });
        };

        state->faces_groups.clear();
        for (const app::FaceEntry& e : state->faces_items) collect(state->faces_groups, e.group);
        sort_ci(state->faces_groups);
        if (state->faces_group_filter >= static_cast<int>(state->faces_groups.size()))
            state->faces_group_filter = -1;
        const int gf = state->faces_group_filter;
        const std::string want_group =
            gf >= 0 ? state->faces_groups[static_cast<size_t>(gf)] : std::string();

        state->faces_subgroups.clear();
        for (const app::FaceEntry& e : state->faces_items) {
            if (gf >= 0 && e.group != want_group) continue;
            collect(state->faces_subgroups, e.subgroup);
        }
        sort_ci(state->faces_subgroups);
        if (state->faces_subgroup_filter >= static_cast<int>(state->faces_subgroups.size()))
            state->faces_subgroup_filter = -1;
        const int sf = state->faces_subgroup_filter;
        const std::string want_sub =
            sf >= 0 ? state->faces_subgroups[static_cast<size_t>(sf)] : std::string();

        state->faces_expressions.clear();
        for (const app::FaceEntry& e : state->faces_items) {
            if (gf >= 0 && e.group != want_group) continue;
            if (sf >= 0 && e.subgroup != want_sub) continue;
            collect(state->faces_expressions, e.expression);
        }
        sort_ci(state->faces_expressions);
        if (state->faces_expression_filter >= static_cast<int>(state->faces_expressions.size()))
            state->faces_expression_filter = -1;

        state->faces_tags.clear();
        for (const app::FaceEntry& e : state->faces_items) {
            if (gf >= 0 && e.group != want_group) continue;
            if (sf >= 0 && e.subgroup != want_sub) continue;
            std::vector<std::string> tags;
            faces_split_tags(e.tags, tags);
            for (const std::string& tag : tags) collect(state->faces_tags, tag);
        }
        sort_ci(state->faces_tags);
        if (state->faces_tag_filter >= static_cast<int>(state->faces_tags.size()))
            state->faces_tag_filter = -1;

        if (state->faces_sel >= static_cast<int>(state->faces_items.size())) {
            state->faces_sel = -1;
        }
        if (state->faces_sel_seen != state->faces_sel) faces_reload_editor(state);
    }

    nav_sidebar(frame, ui, state, L.rail_w);
    header(frame, ui, state);
    toolbar(frame, ui, state, L.rail_w);

    if (state->mode == AppMode::Photo) {
        photo_left_sidebar(frame, ui, state, L);
        photo_center_panel(frame, ui, state, L);
        photo_right_sidebar(frame, ui, state, L);
    } else if (state->mode == AppMode::Video) {
        video_left_sidebar(frame, ui, state, L);
        video_center_panel(frame, ui, state, L);
        video_right_sidebar(frame, ui, state, L);
    } else {
        faces_left_sidebar(frame, ui, state, L);
        faces_center_panel(frame, ui, state, L);
        faces_right_sidebar(frame, ui, state, L);
    }

    status_bar(frame, ui, state);

    if (state->show_settings) settings_modal(frame, ui, state);
    if (state->show_about) about_modal(frame, ui, state);
    if (state->show_quit_modal) quit_modal(frame, ui, state);
    if (state->show_project_save_modal) project_save_modal(frame, ui, state);
    identity_picker(frame, ui, state);

    ui_clip(frame, ui, Rect{0, 0, W, H});
    ui_rect_rounded_inverse(frame, ui, Rect{0.0f, 0.0f, W, H}, t.bg_window, 6.0f);
    ui_rect_border(frame, ui, Rect{0.0f, 0.0f, W, H},
                   color_lighten(t.border, 4), 6.0f, 1.0f);
}
