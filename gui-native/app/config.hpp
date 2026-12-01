#pragma once
// Persistent application settings. Direct port of gui/src/config.zig.
//
// Only rarely-modified options live here: execution provider, the folders for
// models, temporary files and exports, and update-check preferences.
// Precedence at startup is CLI > environment > config file > defaults.

#include <cstdint>
#include <string>

namespace config {

constexpr uint32_t kFileVersion = 1;

struct Values {
    uint8_t provider = 0; // 0 auto, 1 cuda, 2 cpu
    std::string models_dir = "models";
    std::string temp_dir;
    std::string export_dir;
    // Last folder used by each native file chooser, so a dialog reopens where
    // the user left it instead of sharing one global folder.
    std::string target_dir;
    std::string video_dir;
    std::string identity_dir;
    std::string output_dir;
    // Directory of the persistent face library (Faces page); empty means the
    // default "faces" folder next to this settings file.
    std::string faces_dir;
    // Interface scaling: 0 = follow the display DPI (default), 1 = 100% with no
    // DPI scaling, 2 = fit a fixed design resolution to the window (letterboxed
    // like a video render shown on a canvas).
    uint8_t ui_scale = 0;
    // How quality changes reach the worker: 0 = auto, applying them after a
    // short debounce so a burst of toggles becomes one job; 1 = confirm, where
    // the workspace only marks changes as pending until the user starts it.
    uint8_t processing_mode = 0;
    bool unload_after_run = false;
    bool check_updates = true;
    // Translucent, compositor-blurred window (acrylic). Only read at startup,
    // because the window is created before the rest of the settings apply.
    bool acrylic = true;
    uint32_t update_interval_hours = 24;
    int64_t last_update_check = 0;
};

const char* separator();
// Join two path fragments, avoiding a doubled separator when `a` already ends
// with one.
std::string join(const std::string& a, const std::string& b);
// Directory part of `path`, or "" when it has none.
std::string dirName(const std::string& path);

// Platform-specific location of the settings file. Reads the environment.
std::string defaultPath();
// Same, but with explicit environment values (used by tests).
std::string defaultPath(const char* appdata, const char* userprofile, const char* xdg,
                        const char* home, bool windows);

// Read the JSON file. Returns false when it is missing, unreadable or corrupt;
// the caller keeps the defaults in that case.
bool load(const std::string& path, Values& out);
// Write the settings file, creating its directory when needed.
bool save(const std::string& path, const Values& v);

const char* providerName(uint8_t value);
uint8_t providerFromName(const std::string& name);

// "1.2.3" / "v1.2.3" (and pre-release suffixes) to a comparable triple.
bool parseVersion(const std::string& text, uint32_t out[3]);
bool versionNewer(const std::string& candidate, const std::string& current);

} // namespace config
