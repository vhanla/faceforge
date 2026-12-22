# Changelog

All notable changes to FaceForge are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Released versions match the git tags (`vX.Y.Z`).

## [Unreleased]

### Added

- Video processing works without identities. With an empty identity set the
  Video workspace switches to restore-only mode: Process, chunk jobs and Export
  run the selected enhancer (and optional grain match on enhanced faces) on
  every detected face without swapping, and the sidebar marks the clip as
  restore-only instead of requiring an identity image. Identity assignments and
  *Skip unassigned* are ignored in this mode. `FACEFORGE_VIDEOTEST` runs
  without identities too.

## [0.7.0] - 2026-12-03

### Added

- Faces added from a file, a detected face or a video scan are now volatile:
  they stay in the working identity set with an amber badge until saved
  explicitly from the Faces page *Unsaved* strip, the sidebar chip or *Save
  all*, which writes the JSON entry and crop. Saving a video project that
  references volatile faces offers to save them first.
- The Faces page filters cascade (group, then subgroup, then expression),
  tags appear as clickable filter chips, and *Group by* renders the grid
  with group, subgroup, character, expression or first-tag headers.
- Automatic model release when memory runs out. If a CUDA allocation fails
  mid-job the engine unloads every session and retries the step, and the GUI
  reports "Ready - released models to free memory" so the recovery is visible.
  Only a real release is reported: with unload-on-finish enabled every run
  frees the models anyway. The C ABI adds `ff_engine_take_auto_release`
  (`FF_ABI_VERSION` 10).
- The native GUI builds and runs on Windows (MSVC + Ninja). It ships as a
  windows-subsystem binary (no console on launch), embeds the application icon
  and a Windows 10/11 manifest, and its file and folder dialogs call the wide
  Win32 API so accented paths load correctly.

### Fixed

- The Linux packages now ship AppStream metadata and name the desktop entry
  and its metadata after the reverse-DNS app id, so software centers can list
  FaceForge and the AppImage build no longer reports missing metadata.
- The Linux and Windows dependency scripts now fetch ONNX Runtime from NuGet
  when the GitHub release asset is unavailable, which had been failing every
  CI run.
- Video analysis no longer rewrites the whole project file on every chunk. The
  JSON grows with the sample list, so the old code was O(n^2) and held the data
  lock while building it, stalling the UI on long clips; it now persists every
  20 chunks, with the worker and `poll()` writing the final state.
- The Windows video build copies the OpenCV videoio backend DLLs
  (ffmpeg/msmf) next to `opencv_world`, without which no video file could be
  opened.
- The Windows build compiles again: the borderless window chrome used
  `SM_CXSIZEBORDER`, which does not exist in the Win32 API, so every MSVC
  build failed. The resize border now uses `SM_CXSIZEFRAME` plus
  `SM_CXPADDEDBORDER`.
- The AppImage no longer ships a build-machine rpath on the core library
  (`/src/third_party/onnxruntime/lib` plus empty entries that resolve to the
  current directory); it is `$ORIGIN` alone, as in the deb and the tarball.

### Changed

- One AVX2 translation unit for every compiler. The kernels were
  `__attribute__((target("avx2,fma")))`, which only GCC and Clang compile, so
  the Windows build silently ran the scalar fallbacks everywhere; all five now
  live in `simd_avx2.cpp` behind a runtime probe and MSVC gets the same fast
  paths (GFPGAN 512 conversion 17.4 ms -> 0.31 ms).
- The feathered paste is applied in place. It only rewrites the patch
  rectangle, so `ff_process`, `ff_swap_face` and `ff_paste_patch` (which now
  accepts `out == canvas`) no longer copy the whole frame per face, and the GUI
  photo and video paths paste into the same buffer; the video renderer also
  reuses its full-frame scratch buffers and lets the enhancer output trade
  buffers instead of copying back. Output bytes are unchanged.
- Studio retouch is now incremental: a new out-of-place `ff_blend_mask_rect`
  writes only the rectangle that changed, into a persistent display buffer, so
  painting a stroke no longer clones the result nor resamples and blends the
  whole frame. About 0.17 ms per 160x160 stroke instead of roughly 6 ms plus a
  3.7 MiB clone at 1080p over a 4000x3000 mask. The C ABI adds
  `ff_blend_mask_rect` (`FF_ABI_VERSION` 9); `ffblend verify` diffs both the
  rectangle blend and the incremental repaint against the full paths byte for
  byte.
- The swapper and GFPGAN paste (feathered mask blend) now runs inside the
  patch's destination rectangle, and the blend itself is a single
  runtime-dispatched AVX2 kernel instead of the OpenCV float expression, with
  identical output: about 21-27x faster per face at 1080p (74 ms to ~3 ms) and
  42-52x at 4K for the swapper, and 10x at 1080p for the 512-pixel GFPGAN paste.
  The kernel reproduces OpenCV's exact arithmetic, including the FMA that
  `addWeighted` emits, so `align.cpp` builds with `-ffp-contract=off` to keep
  the compiler from fusing earlier products. Adds a models-free `ffpaste`
  benchmark that diffs the old full-canvas algorithm against the new one.
- The enhancer/upscaler output conversion (float planes to BGR) has a
  runtime-dispatched AVX2 kernel with bit-identical output: about 11x faster for
  GFPGAN faces (3.5 ms to 0.3 ms at 512x512) and 11-30x for Real-ESRGAN tiles,
  with the scalar loops kept as a fallback. Adds a models-free `ffplanes`
  benchmark.
- The BGR to planar float preprocess (`to_blob_rect`) has a runtime-dispatched
  AVX2 kernel that converts eight pixels per iteration; 2-3x faster on
  cache-resident blobs and about 1.2x on the 640x640 detection input, with
  bit-identical output and the scalar loop kept as a fallback. The model input
  blob is also reused instead of allocating and zeroing a fresh vector on every
  call (0.3 ms at 640x640). Adds a models-free `ffblob` benchmark.

- Video playback and sequence analysis borrow decoded frames instead of
  copying each one: about 0.9 ms per 1080p frame and 4 ms per 4K frame.
  The C ABI adds `ff_video_frame_borrow` (`FF_ABI_VERSION` 8); owning
  callers keep using `ff_video_frame`.

## [0.6.1] - 2026-12-01

### Added

- Save and export dialogs suggest a name built from the target name and the
  active options, such as `portrait_gfpgan_mouth_2x.png`, so results from
  different settings no longer overwrite each other. Reopening a generated file
  as the target drops the old option tokens instead of piling up suffixes.
  Pasted images start from `pasted`, and video exports append `_audio`,
  `_chunks` and `_range` when those options are on.

## [0.6.0] - 2026-12-01

### Added

- **Processing mode** in Settings. *Auto* (default) applies quality changes once
  you stop adjusting them: the changes are debounced so several toggles become a
  single pass instead of one job per click. *Confirm* leaves the changes pending
  until you start them, and the Output action reads *Process changes*.
- The same action becomes *Stop* while a job runs and interrupts it between
  faces or stages, keeping the current result. Pending/queued work is dropped.
- The C ABI adds `ff_image_decode_rgba`, which keeps the alpha channel
  (`FF_ABI_VERSION` 7).

### Fixed

- Window chrome works in the AppImage again: the distro GLFW 3.3 has no runtime
  platform query, and the fallback wrongly assumed Wayland whenever
  `WAYLAND_DISPLAY` was set, which disabled native drag, resize and
  double-click on a Wayland desktop (the app runs through XWayland).
- The window now publishes the FaceForge icon (`_NET_WM_ICON` on X11,
  `WM_SETICON` on Windows) from an embedded PNG, so Alt+Tab and the task bar no
  longer fall back to a generic X11 icon.

## [0.5.0] - 2026-11-30

### Added

- The **About** dialog shows the running version, baked in at build time
  (`-DFACEFORGE_VERSION` / `FACEFORGE_VERSION`); release packages report their
  tag.
- Persistent face library behind the new **Faces** page: reusable identities
  with name, character, group/subgroup, expression, tags and favorite flag,
  stored as a JSON index plus PNG crops under a `faces/` folder and loaded on
  startup.
- Searchable identity picker (type-ahead over the working set) for photo and
  video face assignments, replacing the old dropdown.
- **Add identity from gallery**: a command-palette style picker that reuses a
  saved library entry in the photo or video working set, ordered favorites first
  then most recent, with fuzzy type-ahead search and a scrollable list.
- Right-click a detected face to add it to the library; the action is disabled
  (shown as *Already in face library*) when the face is already saved, matched by
  its ArcFace embedding.
- Video projects record the face-library order they were saved with, so face
  assignments resolve to the same entries across sessions.
- Each file dialog remembers its own last folder, persisted in the settings.
- Quit confirmation when a job is running or the video project has unsaved
  changes; `Ctrl+Q`, the titlebar Close button and the window manager invoke it,
  while `Esc` only closes dialogs or stops playback.
- High-DPI aware UI with a selectable interface scale: follow the display DPI
  (default, re-detected when it changes), 100% with no DPI scaling, or fit the
  fixed design resolution to the window (letterboxed, like a video render on a
  canvas). Set in Settings or with `--ui-scale`, persisted as `ui_scale`.
- Borderless window chrome: drag the custom title bar to move the window,
  double-click it to maximize or restore, and resize from any edge or corner
  with the matching cursor. Windows keeps the native sizing frame and answers
  `WM_NCCALCSIZE`/`WM_NCHITTEST`, so Aero Snap, Snap Layouts and the resize
  cursors work; X11 hands the move/resize to the window manager through
  `_NET_WM_MOVERESIZE` (edge snapping included). Wayland keeps the manual
  fallback and the corner grip.

### Changed

- The persistent face library (the **Faces** page) is now separate from the
  photo/video identity working set. The working set starts empty on startup and
  is filled explicitly from a file, a detected face or *Add identity from
  gallery*; deleting an identity from the photo or video panel no longer erases
  it from the persistent library. Video projects still materialize the faces
  they reference when restored.
- `main` ships the native C++ UI (AMUIE widgets over GLFW/OpenGL); the Zig +
  DVUI UI is archived on the `legacy-zig` branch.
- Build with two CMake projects (`build/` for the core, `build-native/` for the
  UI). Zig is no longer required.
- Video mode has its own optional *Match input grain* control.
- Grain matching blurs only the padded face regions and can update a frame in
  place, roughly halving its cost.

## [0.1.0] - 2026-11-04

### Added

- Photo editor: SCRFD detection, ArcFace identity embeddings and
  `inswapper_128` face swap with per-face identity, mouth and swap controls.
- Identity library, per-face hot updates from cached 128x128 patches, two-level
  patch cache and fast preview.
- Enhancers: GFPGAN 1.4 and Real-ESRGAN x2/x4, on top of a CPU/CUDA ONNX
  Runtime engine with a 4 GB-oriented memory profile.
- Studio retouch layer for both the still editor and the video workspace.
- Video workspace: chunked analysis, sequences, low/high-quality caching and
  ffmpeg export with audio mux and split chunks.
- Zig + DVUI desktop UI behind a stable C ABI (`core/include/faceforge.h`).
- Linux and Windows CPU builds in CI, plus release packaging.

[Unreleased]: https://github.com/vhanla/faceforge/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/vhanla/faceforge/releases/tag/v0.7.0
[0.1.0]: https://github.com/vhanla/faceforge/releases/tag/v0.1.0
