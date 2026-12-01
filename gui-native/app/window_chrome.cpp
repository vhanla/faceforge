#include "window_chrome.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <windowsx.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
#define GLFW_EXPOSE_NATIVE_X11
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#endif

#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

// glfwGetPlatform / GLFW_PLATFORM_* / the directional resize cursors exist from
// GLFW 3.4; the 3.3 distro package does not have them. Mirror the engine check.
#if defined(GLFW_VERSION_MAJOR) && (GLFW_VERSION_MAJOR > 3 || \
    (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 4))
#define CHROME_GLFW_HAS_PLATFORM 1
#else
#define CHROME_GLFW_HAS_PLATFORM 0
#endif

namespace chrome {
namespace {

GLFWwindow* g_window = nullptr;

// Hover cursors, created once in init().
GLFWcursor* g_cursor_arrow = nullptr;
GLFWcursor* g_cursor_h = nullptr;
GLFWcursor* g_cursor_v = nullptr;
GLFWcursor* g_cursor_nwse = nullptr;
GLFWcursor* g_cursor_nesw = nullptr;

#if defined(_WIN32)
WNDPROC g_old_proc = nullptr;
HWND g_hwnd = nullptr;
float g_cap_x = 0.0f, g_cap_y = 0.0f, g_cap_w = 0.0f, g_cap_h = 0.0f;
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
Display* g_display = nullptr;
::Window g_xid = 0;
#endif

// X11 double-click tracking for the caption.
double g_click_time = -1.0;
float g_click_x = 0.0f, g_click_y = 0.0f;

// ---- platform detection ----------------------------------------------------

bool is_native() {
#if defined(_WIN32)
    return true;
#elif defined(__linux__)
#if CHROME_GLFW_HAS_PLATFORM
    return glfwGetPlatform() == GLFW_PLATFORM_X11;
#else
    // GLFW 3.3 has no runtime platform query and no Wayland backend at all
    // (3.4 added it), so an existing window is X11 whenever DISPLAY is set.
    // Do not test WAYLAND_DISPLAY here: on a Wayland desktop the app still runs
    // through XWayland, and the distro GLFW 3.3 reports no platform, which used
    // to disable the native move/resize path in the AppImage.
    return std::getenv("DISPLAY") != nullptr;
#endif
#else
    return false;
#endif
}

#if defined(__linux__) && defined(AMUIE_HAVE_X11)
int edge_direction(int edges) {
    const bool left = (edges & kEdgeLeft) != 0;
    const bool right = (edges & kEdgeRight) != 0;
    const bool top = (edges & kEdgeTop) != 0;
    const bool bottom = (edges & kEdgeBottom) != 0;
    // Corners first: the single-edge tests below would otherwise win.
    if (top && left) return 0;
    if (top && right) return 2;
    if (bottom && right) return 4;
    if (bottom && left) return 6;
    if (top) return 1;
    if (right) return 3;
    if (bottom) return 5;
    if (left) return 7;
    return 8; // move
}
#endif

#if defined(__linux__) && defined(AMUIE_HAVE_X11)
void x11_moveresize(int direction) {
    if (!g_display || !g_xid) return;
    const Atom atom = XInternAtom(g_display, "_NET_WM_MOVERESIZE", False);
    if (atom == None) return;
    ::Window root = DefaultRootWindow(g_display);
    ::Window child = 0;
    int root_x = 0, root_y = 0, win_x = 0, win_y = 0;
    unsigned int mask = 0;
    XQueryPointer(g_display, g_xid, &root, &child, &root_x, &root_y, &win_x, &win_y, &mask);
    XEvent ev{};
    ev.xclient.type = ClientMessage;
    ev.xclient.window = g_xid;
    ev.xclient.message_type = atom;
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = root_x;
    ev.xclient.data.l[1] = root_y;
    ev.xclient.data.l[2] = direction;
    ev.xclient.data.l[3] = 1; // left mouse button
    ev.xclient.data.l[4] = 1; // _NET_WM_MOVERESIZE_MOVE source: application
    XSendEvent(g_display, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
    XFlush(g_display);
}
#endif

#if defined(_WIN32)
LRESULT CALLBACK chrome_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_NCCALCSIZE:
            // Drop the non-client frame: the client area covers the whole
            // window, so the app draws its own title bar while the window keeps
            // WS_THICKFRAME (and with it snapping and resize borders).
            if (wp) return 0;
            break;
        case WM_NCHITTEST: {
            // SM_CXSIZEBORDER does not exist: the resize border is the sizing
            // frame plus the padded border Windows 10 draws around it.
            int border = GetSystemMetrics(SM_CXSIZEFRAME);
#ifdef SM_CXPADDEDBORDER
            border += GetSystemMetrics(SM_CXPADDEDBORDER);
#endif
            border = std::max(4, border);
            POINT p{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            ScreenToClient(hwnd, &p);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            const float w = static_cast<float>(rc.right - rc.left);
            const float h = static_cast<float>(rc.bottom - rc.top);
            const float x = static_cast<float>(p.x - rc.left);
            const float y = static_cast<float>(p.y - rc.top);
            const bool left = x < border;
            const bool right = x >= w - border;
            const bool top = y < border;
            const bool bottom = y >= h - border;
            if (top && left) return HTTOPLEFT;
            if (top && right) return HTTOPRIGHT;
            if (bottom && left) return HTBOTTOMLEFT;
            if (bottom && right) return HTBOTTOMRIGHT;
            if (left) return HTLEFT;
            if (right) return HTRIGHT;
            if (top) return HTTOP;
            if (bottom) return HTBOTTOM;
            const bool cap = x >= g_cap_x && x < g_cap_x + g_cap_w &&
                             y >= g_cap_y && y < g_cap_y + g_cap_h;
            return cap ? HTCAPTION : HTCLIENT;
        }
        case WM_GETMINMAXINFO: {
            // With the frame gone, a maximized window would span the whole
            // monitor; clamp it back to the work area.
            HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            MONITORINFO mi{};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfo(mon, &mi)) {
                MINMAXINFO* mmi = reinterpret_cast<MINMAXINFO*>(lp);
                const RECT& wa = mi.rcWork;
                const RECT& mo = mi.rcMonitor;
                mmi->ptMaxPosition.x = wa.left - mo.left;
                mmi->ptMaxPosition.y = wa.top - mo.top;
                mmi->ptMaxSize.x = wa.right - wa.left;
                mmi->ptMaxSize.y = wa.bottom - wa.top;
                mmi->ptMaxTrackSize.x = wa.right - wa.left;
                mmi->ptMaxTrackSize.y = wa.bottom - wa.top;
            }
            return 0;
        }
        default:
            break;
    }
    return CallWindowProc(g_old_proc, hwnd, msg, wp, lp);
}
#endif

} // namespace

void init() {
    g_window = glfwGetCurrentContext();
    if (!g_window) return;

#if defined(_WIN32)
    g_hwnd = glfwGetWin32Window(g_window);
    if (g_hwnd) {
        // GLFW creates undecorated windows without a frame; add the sizing
        // frame and maximize box back so snapping and Snap Layouts work.
        LONG_PTR style = GetWindowLongPtrW(g_hwnd, GWL_STYLE);
        style |= WS_THICKFRAME | WS_MAXIMIZEBOX | WS_MINIMIZEBOX | WS_SYSMENU;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, style);
        g_old_proc = reinterpret_cast<WNDPROC>(
            SetWindowLongPtrW(g_hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(chrome_proc)));
        SetWindowPos(g_hwnd, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED |
                         SWP_NOACTIVATE);
    }
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (is_native()) {
        g_display = glfwGetX11Display();
        g_xid = glfwGetX11Window(g_window);
    }
#endif

    // Hover cursors for the app-driven edge resizing (X11). Windows uses the
    // OS non-client cursors, so they stay unused there.
    g_cursor_arrow = glfwCreateStandardCursor(GLFW_ARROW_CURSOR);
    g_cursor_h = glfwCreateStandardCursor(GLFW_HRESIZE_CURSOR);
    g_cursor_v = glfwCreateStandardCursor(GLFW_VRESIZE_CURSOR);
#if CHROME_GLFW_HAS_PLATFORM
    g_cursor_nwse = glfwCreateStandardCursor(GLFW_RESIZE_NWSE_CURSOR);
    g_cursor_nesw = glfwCreateStandardCursor(GLFW_RESIZE_NESW_CURSOR);
#else
    g_cursor_nwse = g_cursor_h;
    g_cursor_nesw = g_cursor_h;
#endif
}

bool native_chrome() { return is_native(); }

void set_icon(const uint8_t* rgba, int width, int height) {
    if (!rgba || width <= 0 || height <= 0) return;
#if defined(_WIN32)
    GLFWwindow* window = glfwGetCurrentContext();
    if (!window) return;
    GLFWimage image;
    image.width = width;
    image.height = height;
    image.pixels = const_cast<unsigned char*>(rgba);
    glfwSetWindowIcon(window, 1, &image);
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (!g_display || !g_xid) return;
    // _NET_WM_ICON is a CARDINAL array of width, height and ARGB pixels. Xlib
    // takes an array of longs for format 32 on LP64, so build that directly.
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<unsigned long> data(pixels + 2);
    data[0] = static_cast<unsigned long>(width);
    data[1] = static_cast<unsigned long>(height);
    for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = rgba + i * 4;
        data[i + 2] = (static_cast<unsigned long>(p[3]) << 24) |
                      (static_cast<unsigned long>(p[0]) << 16) |
                      (static_cast<unsigned long>(p[1]) << 8) |
                      static_cast<unsigned long>(p[2]);
    }
    const Atom atom = XInternAtom(g_display, "_NET_WM_ICON", False);
    if (atom == None) return;
    XChangeProperty(g_display, g_xid, atom, XA_CARDINAL, 32, PropModeReplace,
                    reinterpret_cast<const unsigned char*>(data.data()),
                    static_cast<int>(data.size()));
    XFlush(g_display);
#else
    (void)width;
    (void)height;
    (void)rgba;
#endif
}

void set_caption_region(float x, float y, float w, float h) {
#if defined(_WIN32)
    g_cap_x = x;
    g_cap_y = y;
    g_cap_w = w;
    g_cap_h = h;
#else
    (void)x;
    (void)y;
    (void)w;
    (void)h;
#endif
}

int edge_at(float x, float y, float fb_w, float fb_h, float border) {
    int edges = kEdgeNone;
    if (x < border) edges |= kEdgeLeft;
    if (x >= fb_w - border) edges |= kEdgeRight;
    if (y < border) edges |= kEdgeTop;
    if (y >= fb_h - border) edges |= kEdgeBottom;
    return edges;
}

void apply_cursor(int edges) {
#if defined(_WIN32)
    // The OS sets the non-client cursor from our WM_NCHITTEST result.
    (void)edges;
    return;
#else
    if (!g_window || !native_chrome()) return;
    GLFWcursor* cur = g_cursor_arrow;
    switch (edges) {
        case kEdgeLeft:
        case kEdgeRight: cur = g_cursor_h; break;
        case kEdgeTop:
        case kEdgeBottom: cur = g_cursor_v; break;
        case kEdgeLeft | kEdgeTop:
        case kEdgeRight | kEdgeBottom: cur = g_cursor_nwse; break;
        case kEdgeRight | kEdgeTop:
        case kEdgeLeft | kEdgeBottom: cur = g_cursor_nesw; break;
        default: break;
    }
    glfwSetCursor(g_window, cur);
#endif
}

void begin_move() {
#if defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (native_chrome()) x11_moveresize(8);
#endif
}

void begin_resize(int edges) {
#if defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (native_chrome() && edges != kEdgeNone) x11_moveresize(edge_direction(edges));
#else
    (void)edges;
#endif
}

bool caption_double_click(double time_seconds, float x, float y) {
    if (!native_chrome()) return false;
#if defined(_WIN32)
    (void)time_seconds;
    (void)x;
    (void)y;
    return false; // handled by the non-client hit test
#else
    const bool near = std::fabs(x - g_click_x) < 6.0f && std::fabs(y - g_click_y) < 6.0f;
    const bool quick = g_click_time >= 0.0 && (time_seconds - g_click_time) < 0.40;
    const bool dbl = quick && near;
    // Restart the window on a hit so a triple click does not chain.
    g_click_time = dbl ? -1.0 : time_seconds;
    g_click_x = x;
    g_click_y = y;
    return dbl;
#endif
}

} // namespace chrome
