#pragma once
// App-layer window chrome for the borderless FaceForge window.
//
// The window is created undecorated, so the OS gives it no title bar and no
// resize borders. Dragging the title only moved the window by hand and only a
// 20x20 corner grip resized it. This module restores real window behaviour
// without touching the vendored AMUIE engine:
//
//   Windows  subclass the window procedure and answer WM_NCCALCSIZE (drop the
//            frame) and WM_NCHITTEST (HTCAPTION over the custom header, HT* on
//            the borders), which brings back Aero Snap, Snap Layouts, the
//            standard resize cursors and double-click maximize.
//   X11      ask the window manager to run the move/resize through the
//            _NET_WM_MOVERESIZE client message, so edge snapping and the WM
//            cursor work as for any other window.
//   Wayland  no protocol for a client-driven move; the caller keeps the manual
//            glfwSetWindowPos fallback and the corner grip.
//
// The caller feeds physical-pixel geometry and press events; this module owns
// only the native calls and the resize cursors.

#include <cstdint>

namespace chrome {

// Which edges of the window a point is within. Combine as a bitmask.
enum Edge : int {
    kEdgeNone = 0,
    kEdgeLeft = 1 << 0,
    kEdgeRight = 1 << 1,
    kEdgeTop = 1 << 2,
    kEdgeBottom = 1 << 3,
};

// Width, in physical pixels, of the resizable border around the window.
constexpr float kResizeBorder = 7.0f;

// Call once after the window and its GL context exist (the GL context is used
// to recover the native window handle).
void init();

// Sets the window icon from straight-alpha RGBA pixels. The window is created
// before the app has an icon and the vendored engine does not wrap this, so the
// entry point decodes the embedded PNG and calls this once after init(). On
// Linux it writes _NET_WM_ICON directly (task bar, Alt+Tab, window rules); on
// Windows it goes through glfwSetWindowIcon.
void set_icon(const uint8_t* rgba, int width, int height);

// True when the platform runs the window move/resize itself (Windows via
// WM_NCHITTEST, X11 via _NET_WM_MOVERESIZE). When false the caller must keep
// the manual drag/resize path.
bool native_chrome();

// Windows: the caption strip, in physical client pixels. Points inside it move
// the window and snap. A no-op elsewhere.
void set_caption_region(float x, float y, float w, float h);

// Resize edges for a physical-pixel point in an `fb_w` x `fb_h` client area,
// when it lies within `border` pixels of an edge.
int edge_at(float x, float y, float fb_w, float fb_h, float border);

// Sets the hover cursor matching `edges` (arrow for kEdgeNone). No-op on
// Windows, where the OS picks the non-client cursor from the hit test.
void apply_cursor(int edges);

// Starts a native move (caption drag). Call once per press on the caption.
// No-op on Windows, where HTCAPTION already moves the window.
void begin_move();

// Starts a native resize from `edges`. Call once per press on a border.
// No-op on Windows.
void begin_resize(int edges);

// X11 has no non-client double-click event, so the caller feeds caption presses
// here (time in seconds plus the press point); returns true on the second click
// of a double-click. Always false on Windows, which handles it natively.
bool caption_double_click(double time_seconds, float x, float y);

} // namespace chrome
