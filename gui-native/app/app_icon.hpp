#pragma once
// PNG bytes of the FaceForge application icon, generated at configure time from
// packaging/icons/faceforge.png (see gui-native/CMakeLists.txt). The entry point
// decodes it once and hands the pixels to the window manager so the task bar and
// Alt+Tab show the FaceForge mark even when the app runs from a data directory
// (AppImage) instead of the source tree.

#include <cstddef>

extern const unsigned char kAppIconPng[];
extern const size_t kAppIconPngSize;
