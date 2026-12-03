# CPU optimization notes

This page records the feasibility analysis behind the CPU fast paths in the
core, the measured effect on the development machine and the ideas that are
deliberately left for newer hardware. The packaged build remains generic: hot
loops probe the CPU once at runtime and fall back to scalar code, so binaries
still run on any x86-64 machine.

## Development machine

- Intel Core i5-4590 (Haswell), 4 cores / 4 threads, 3.3 GHz (3.7 GHz turbo).
- 128 KiB L1d and 1 MiB L2 per core, 6 MiB shared L3, dual-channel DDR3.
- ISA: SSE4.2, AVX, AVX2, FMA3, BMI1/BMI2, F16C. **No AVX-512.**
- Reference build: GCC 16, CMake 4, generic flags (`-O3`, no `-march`).

Inference (ONNX Runtime, CUDA) dominates wall time on this machine, so the
targets here are the loops the app itself runs on the UI thread and the CPU
pre/post-processing around inference.

## What changed

### `ff_blend_mask` (Studio retouch)

The same-size mask blend runs every time a brush stroke invalidates the
display. It is a classic read-modify-write over three byte streams (dst, original
and mask), which measured **2.94 ms** for a 1532x1027 frame in the scalar build.
The mask is mostly zero outside the painted area, so the vector path checks
eight mask bytes at once and skips untouched blocks entirely.

- AVX2/FMA kernel: eight pixels per iteration. The eight mask bytes become
  eight alpha floats, three constant permutes expand them to the 24 interleaved
  channels, and FMA blends two vectors per group.
- Runtime dispatch via `simd::available()` (see "One AVX2 translation unit"
  below), scalar fallback otherwise.
- The non-same-size path (downscaled preview mask) now resamples the mask once
  with OpenCV and reuses the same kernel instead of doing a float bilinear
  sample per destination pixel.

Measured on the reference machine (1532x1027, ~20% of the frame painted):

| path | before | after | speedup |
| --- | ---: | ---: | ---: |
| same-size | 2.94 ms | 0.58 ms | 5.1x |
| scaled mask (4x down) | 30.4 ms | 2.97 ms | 10.2x |

The vector output is bit-identical to the scalar formula. Mask alpha is a
multiple of 1/255, so the blended value can never land close enough to `.5` for
FMA rounding to change the rounded byte; a differential test over random sizes
reports zero mismatches.

Reproduce the numbers without models or ONNX Runtime:

```bash
cmake --build build -j            # builds build/ffblend
build/ffblend 1532 1027 500       # same-size and 4x downscaled mask
```

### `emap` projection (ArcFace -> inswapper latent)

The 512x512 `emap.bin` projection walked the matrix column by column, touching
every other cache line (2 KiB stride) for a 1 MiB working set. Iterating rows
instead and accumulating keep the summation order per output unchanged, so the
result stays bit-identical while the matrix is streamed once.

Measured: **0.172 ms -> 0.089 ms** per face.

### Video decode prefetch

Playback used to decode every frame on the UI thread the moment it was needed:
`ff_video_frame` seeked the `cv::VideoCapture`, read, converted and copied, all
inside the frame the GUI was about to draw. That blocked the UI for the full
decode (4-6 ms at 1080p, ~17-22 ms at 4K on this machine) and made it compete
with inference on the same cores.

Each `ff_video` handle now runs a decode worker with a small ordered window of
`cv::Mat` frames:

- The worker decodes forward from the last requested frame and keeps up to
  96 MiB (clamped to 2..12 frames, so 1080p keeps ~12 and 4K keeps ~4) ready.
  A sequential reader pops frames the worker already finished.
- Backward requests and forward jumps beyond twice the window reset the
  capture instead of decoding every frame in between, which keeps scrubbing
  responsive.
- The worker hands the caller a refcounted shallow copy of the Mat and releases
  the lock, so the single caller-owned `malloc`+`memcpy` no longer stalls new
  decodes.
- OpenCV 5 opens the FFmpeg backend with `CAP_PROP_N_THREADS = min(hw-1, 8)`;
  OpenCV 4 keeps the backend default. Pacing the calls at 30 fps, direct
  decode+copy measured 2.77 ms median per call at 1080p versus 2.30 ms with
  prefetch; at 4K both stay dominated by the ~9.8 ms copy. The win is less the
  raw average than moving the decode (and its seeks) off the UI thread and
  overlapping it with analysis inference, at the cost of at most ~96 MiB per
  decoder.

`ensureFaceThumbs()` in the GUI skips its seek while playing, so the thumbnail
strip cannot pull the playback decoder away from its window.

### Borrowed video frames

The prefetch window removed the decode stall, but every frame still arrived as
a fresh `malloc` plus full-frame `memcpy` (`ff_video_frame`). Playback and
sequence analysis read the pixels immediately and then ask for the next frame,
so that copy was pure overhead: **0.9 ms at 1080p and about 4 ms
(3.5-5.2 observed) at 4K** per frame on the reference machine.

`ff_video_frame_borrow` (C ABI 8) returns a pointer into the decode cache
instead. The handle keeps the last served Mat alive, so the pixels survive cache
eviction, and the buffer stays valid until the next frame call on the same
handle or `ff_video_close`. The GUI uses it only where that lifetime is obvious:
playback and the analysis loop. Thumbnail generation and export still use the
owning `ff_video_frame`, because they may hold the image while decoding again.

Measured with the models-free benchmark:

| frame | owning copy | borrowed view |
| --- | ---: | ---: |
| 1920x1080 (5.9 MiB) | 0.913 ms | ~0 ms |
| 3840x2160 (23.7 MiB) | 3.5-5.2 ms | ~0 ms |

Reproduce it on any clip (the benchmark requests frame 0 repeatedly so decode
time is excluded and only delivery is measured):

```bash
cmake --build build -j
build/ffvideo clip.mp4 200
```

Reproduce the decode-prefetch numbers with a throwaway loop: plain `cv::VideoCapture::read` plus
a `memcpy` per frame versus `ff_video_frame` on the same file, both paced to the
container frame rate with `sleep_for(1000/fps)` between calls and the first
frame dropped as warm-up. The ad-hoc benchmarks used for this note live outside
the repository.

### BGR -> planar float blob (`to_blob_rect`)

`to_blob_rect` is the preprocess of every model call: it turns a BGR crop into
the planar float NCHW tensor ONNX Runtime consumes. The 640x640 detection
input, the 112x112 ArcFace input and the 256x256 inswapper/GFPGAN inputs all go
through it, as `(r - mean) / scale` per channel.

The AVX2 kernel converts eight pixels per iteration. Two exact loads (16 + 8
bytes) cover the 24 input bytes and never read past the row, `pshufb` gathers
each channel into one 8-byte group, and `vpmovzxbd` + `vcvtdq2ps` widen to
float before the subtract and multiply. Subtract and multiply are kept as
separate operations because `target("avx2")` does not enable FMA: the output is
bit-identical to the scalar loop, which the benchmark asserts before timing.

Measured with `taskset -c 2` on the reference machine (medians; the machine
was running a browser and an editor, so the range covers several runs):

| blob | scalar | AVX2 | speedup |
| --- | ---: | ---: | ---: |
| 112x112 | 0.022 ms | 0.006-0.007 ms | 3.2-3.4x |
| 256x256 | 0.125-0.130 ms | 0.080-0.084 ms | 1.55x |
| 640x640 | 0.93-1.07 ms | 0.68-0.94 ms | 1.25-1.4x (median 1.33x) |

The large case is not compute-bound. Holding the width at 640 and growing the
output shows where the memory system takes over (nanoseconds per pixel):

| output | scalar | AVX2 | speedup |
| --- | ---: | ---: | ---: |
| 30 KiB (4 rows) | 1.66 | 0.72 | 2.3x |
| 120 KiB (16 rows) | 1.89 | 1.15 | 1.6x |
| 480 KiB (64 rows) | 1.97 | 1.29 | 1.5x |
| 1.9 MiB (256 rows) | 2.11 | 1.35 | 1.6x |
| 4.9 MiB (640 rows) | 2.4-2.6 | 1.8-2.2 | 1.2-1.4x |

The 640x640 blob is 4.9 MiB and its source another 1.2 MiB, so it cycles
through the 6 MiB L3 and the kernel ends up bounded by the write stream (a
`memset` of the same buffer measures about 16 GB/s here). Non-temporal stores
were tried to skip the read-for-ownership traffic and measured neutral: the
three interleaved plane streams exhaust Haswell's write-combining buffers and
fall back to partial-line writes, so the code stayed with normal stores.

In absolute terms this saves ~0.15 ms on the detection blob and a few tens of
microseconds on the face crops, against a model call measured in hundreds of
milliseconds. It is kept because the code is small and pays for itself whenever
the models run on a faster backend (CPU EP, small inputs, future hardware).

The bigger cost was next to the kernel: every model call built a fresh
`std::vector<float>`, and `resize` value-initialises it. At 640x640 that is
**0.32 ms of malloc plus zeroing** before a byte is written, versus ~0 ms when
the storage is reused. The blob now lives on the engine (`Engine::blob`) and is
only touched inside calls that already hold the engine lock; ONNX Runtime
wraps it without copying and the synchronous `run` finishes before the next
call reuses it.

CPU detection of `assets/target_t1.jpg` (1280x886, six faces) measures 368 ms
median here, so the preprocess work above is noise in comparison. It matters
for the GPU paths, where the models finish sooner and 0.3 ms per call is a
larger share of the frame.

Reproduce it, including the bit-identical check:

```bash
cmake --build build -j            # builds build/ffblob
build/ffblob 500                  # scalar vs dispatched, three blob sizes
```

### Enhancer/upscaler output conversion

The model outputs arrive as three float planes and were converted to BGR with a
per-pixel scalar loop. GFPGAN's version used `std::lround`; the portable build
has no SSE4.1, so GCC could not turn that into `roundsd` and every pixel paid
a libm call. Measured at **3.5-3.9 ms per 512x512 face**, which is a real cost
in video, where it is paid once per face per frame.

`planes_to_bgr()` dispatches to an AVX2 kernel that converts eight pixels per
iteration:

- GFPGAN output ([-1, 1]): clamp, scale by 127.5 and round half away from
  zero. The rounding is `floor(y)` plus one when the fraction reaches 0.5;
  `y - floor(y)` is exact at these magnitudes, so the result matches
  `lround` bit for bit (a plain `cvtps_epi32` would round halves to even and
  differ).
- Real-ESRGAN output ([0, 1]): scale by 255, clamp and truncate, which is
  exactly what the scalar cast did. The inswapper's 128x128 fake output is
  converted the same way (it is the same kind of network output).
- The three channel vectors are packed to bytes with `pshufb`, then merged
  into the interleaved row as a 16-byte store plus an 8-byte store (eight
  pixels are 24 bytes).

| output | scalar | AVX2 | speedup |
| --- | ---: | ---: | ---: |
| GFPGAN 512x512 | 3.45-3.90 ms | 0.31-0.32 ms | 11x |
| ESRGAN x2, 512x512 tile | 5.11-5.61 ms | 0.17 ms | 30x |
| ESRGAN x4, 1024x1024 tile | 23.0-23.8 ms | 1.9-2.3 ms | 11x |

The 1024x1024 case is mostly bandwidth again (12 MiB in, 3 MiB out). Unlike the
blob kernel, this one is not memory-bound at face sizes: the scalar version was
spending its time in the rounding, so the win is an order of magnitude.

The benchmark asserts bit-identical output for both modes, including values
placed exactly on, just below and just above half-integer boundaries, odd
widths and padded strides:

```bash
cmake --build build -j            # builds build/ffplanes
build/ffplanes 400
```

The video export used for the end-to-end check is byte-identical before and
after the change (`md5sum` of the exported mp4), which covers the GFPGAN path
through the GUI.

### Feathered paste (swapper and GFPGAN)

Both the swapper's `paste_back` and GFPGAN's `paste_soft` warp the patch back
with the face matrix, feather a white mask warped with the same matrix and
alpha-blend the two. The blend ran over the whole canvas: a `convertTo` of the
frame to `CV_32FC3`, the warps and mask morphology at frame size, three float
multiplies per pixel and a `convertTo` back. Every pixel outside the patch's
destination rectangle ends up bit-identical to its original value, so all of
that work was wasted. At 1080p a single face cost **~74 ms** in the swapper and
**~100 ms** in the 512-pixel GFPGAN paste; in video it is paid once per face per
frame.

`paste_feathered()` projects the four patch corners through the inverse matrix,
grows the bounding box by a tenth of the quad side and clips it to the canvas,
then does the warps, the erode, the `GaussianBlur` and the float blend inside
that rectangle only. The margin covers the feather: its radius is
`sqrt(bbox area) / 20` at most, half the margin. The matrix is shifted by the
rectangle origin, which is exact because `warpAffine` maps the destination
through the inverse, so a destination translation composes on the left whatever
the rotation.

The swapper's old `paste_back` also warped a "fake diff" plane (and a mask of
it) that no code read; it is gone.

| case | canvas | full canvas | rectangle | speedup |
| --- | --- | ---: | ---: | ---: |
| `paste_back`, 128 patch | 1920x1080 | 78.8-79.3 ms | 2.97-3.06 ms | ~26x |
| `paste_back`, 128 patch | 3840x2160 | 306-307 ms | 6.8-7.0 ms | 44-45x |
| `paste_soft` 0.8, 512 patch | 1920x1080 | 106.1-106.4 ms | 9.9-10.0 ms | 10.6x |
| `paste_soft` 0.8, 512 patch | 3840x2160 | 407-410 ms | 13.4-14.1 ms | 29-31x |

The 4K ranges are the spread over the repeated runs on a machine with a browser
and an editor competing for the memory bus. The large-canvas case wins most
because the rectangle size depends on the face, not on the frame: six faces of
swapper pasting on a 1080p frame fall from ~0.45 s to under 20 ms.

#### Fused feathered blend

Inside the rectangle the blend still used OpenCV: `cvtColor` to expand the mask
to three float channels, two `convertTo` calls for the patch and canvas copies,
three elementwise `mul`/`add` passes and a `convertTo` back. `blend_rect()`
reads the single-channel float mask and the raw patch and canvas bytes and
writes the canvas bytes in one pass, scalar or AVX2 (eight pixels per
iteration), so the float copy of the rectangle and the intermediate Mats
disappear. The `rectangle` column above already uses it.

The bytes match OpenCV exactly. Stage one is `mask*patch + (1-mask)*canvas`
with two rounded float products and a rounded add (`Mat::mul` plus `+`). Stage
two is `merged*blend + canvas*(1-blend)`, which OpenCV evaluates through
`addWeighted` and, on an FMA CPU, as `fma(merged, blend, canvas*(1-blend))`;
the kernel issues exactly that one `vfmadd` and the scalar fallback calls
`std::fmaf`, which is correctly rounded, so both agree bit for bit. The final
byte is `cvRound`, as in `saturate_cast<uchar>`. Getting the last bit right
needed `align.cpp` to build with `-ffp-contract=off`: without it GCC fuses the
two stage-one products into an FMA and the tie cases round the other way. An
explicit `_mm256_fmadd_ps` is unaffected, so `FF_NATIVE_BUILD`, which enables
FMA for every translation unit, now produces the same bytes as the generic
build.

`ffpaste` diffs the fused blend against the OpenCV expression over random
rectangles, masks biased towards exact 0.5 and pixel values chosen to land on
half-integer results, and reports zero mismatches for both the AVX2 kernel and
the scalar fallback.

`build/ffpaste` checks the rectangle version against a copy of the old
full-canvas algorithm over 384 combinations (two canvases, two patch sizes,
faces inside, straddling every edge and fully outside, rotations and two blend
levels) and asserts byte-identical output; it then times both:

```bash
cmake --build build -j            # builds build/ffpaste
build/ffpaste 30
```

The end-to-end checks are byte-identical too: the GUI video export has the same
`md5sum` as before the change, `ffbench --stage swap` writes the same
`bench/results/last_swap.png` (that also covers the inswapper plane conversion
above), and a full `ffbench --stage full --enhancer gfpgan` run writes the same
`bench/results/last_full.png`, which drives the GFPGAN paste through the models.

#### Pasting without a second full-frame copy

The feathered blend only ever rewrites the patch's destination rectangle, but
every caller used to route it through a new full-frame Mat and copy that back:

- `ff_process` cloned the canvas once per face (`paste_back(swapped, ...)`
  copied the whole image, then the next face overwrote the previous Mat).
- `ff_swap_face` and `ff_paste_patch` built a full-size result Mat and then
  copied it row by row into the caller's buffer.
- The GUI photo composer and the video renderer ping-ponged two full-frame
  buffers so the out-of-place paste had somewhere to write.

Two small changes remove all of it:

- `paste_soft` (the feathered blend) is now called directly on the canvas, in
  place. Its mask is zero outside the rectangle and it reads only the patch and
  the destination pixels, so updating the canvas in place is exactly equivalent
  to updating a copy.
- `ff_paste_patch` accepts `out_bgr == canvas_bgr` and skips its copy in that
  case; out-of-place callers keep the previous behaviour. The GUI photo and video
  paths now pass the same buffer, and the video renderer also keeps its
  full-frame scratch buffers (`scratch_`, `ebuf_`) as members, so a processed
  frame no longer allocates and zeroes two fresh buffers and the enhancer output
  trades buffers instead of being copied back.

Measured on the Windows machine: a 6-face 1080p photo job drops six full-frame
copies (about 37 MiB of read-modify-write), and the video export drops one copy
per face per frame plus two allocations per frame. A standalone oracle that
diffs the in-place paste against the out-of-place paste over a padded canvas
reports `inplace_diff=0`, and the full-frame outputs are unchanged:
`bench/results/last_full.png`, `last_swap.png`, and the oracle's
`oracle_paste.png`, `oracle_swapface.png` and `oracle_process.png` keep their
MD5s. The cached JPEGs of a 6-face test clip are byte-identical before and after
the video change.

### Studio retouch: rectangle blend and incremental display

`ff_blend_mask` above made the per-stroke blend cheap, but the whole display was
still rebuilt on every painted frame: `result.clone()` (a 3.7 MiB copy at 1080p),
a full-mask `cv::resize` and a full-frame blend. A brush stroke only touches a
small region, so the work is now limited to it.

- `ff_blend_mask_rect(dst, base, original, ..., x, y, w, h)` is an out-of-place
  variant: it reads `base` and writes `dst`, so the editor keeps a persistent
  display buffer and never clones the result. Only the rectangle is written.
- The mask is resampled with a byte-exact reimplementation of OpenCV's
  `INTER_LINEAR` for 8-bit data (half-pixel mapping, 11-bit fixed-point
  coefficients, integer H/V passes and the same edge handling). Sampling a
  rectangle is therefore identical to resizing the whole mask.
- `App::updateDisplay` tracks the touched mask rectangle (`markMaskDirty`) and
  repaints only the mapped display region; a full rebuild happens only when the
  result or the geometry changes.

Measured on the reference machine (1280x960 display, 4000x3000 mask, one
160x160 brush rectangle):

| path | time |
| --- | ---: |
| old: clone + full `ff_blend_mask` | ~6.0 ms blend, plus the clone |
| full rebuild with `ff_blend_mask_rect` | 5.5 ms |
| incremental 160x160 repaint | 0.17 ms |

`build/ffblend verify` checks that the rectangle blend matches the in-place one
byte for byte over random geometries and mask resolutions, and that the
incremental repaint under the GUI dirty-rect mapping matches a full rebuild
after every batch of edits (hundreds of millions of samples, zero mismatches).

```bash
cmake --build build -j
build/ffblend verify
```
### One AVX2 translation unit for every compiler

The vector kernels used to be `__attribute__((target("avx2,fma")))` functions,
which only GCC and Clang can compile. MSVC has no per-function target attribute,
so the Windows build silently ran the scalar fallbacks everywhere: `ffblob`
reported `simd == scalar` and GFPGAN's 512x512 conversion took **17.4 ms**
instead of 0.31 ms.

The five kernels (`to_blob_rect`, `planes_to_bgr`, `blend_rect`, `blend_row_out`,
`blend_mask_same_size`) now live in `core/src/simd_avx2.cpp`, the only file
compiled with the ISA enabled (MSVC: `/arch:AVX2 /fp:precise`; GCC and Clang:
`-mavx2 -mfma -ffp-contract=off`). `core/src/simd.hpp` holds the declarations and
the runtime probe: `__builtin_cpu_supports("avx2")` and `("fma")` on GCC/Clang,
`__cpuid` plus `_xgetbv` on MSVC. Every entry point is called behind
`simd::available()` and the scalar fallbacks stay in `align.cpp` and `engine.cpp`,
so a packaged binary still runs on a CPU without AVX2 and both platforms compile
one implementation instead of an attribute-tagged copy.

Measured on the Windows machine (same i5-4590 as the reference machine, MSVC
14.51, generic build). Both benchmarks print `bit-identical` before timing, and a
differential check of `blend_rect` against the scalar path over 1440 geometries
(widths 1-40, both blend levels, padded strides) reports zero differing bytes:

| kernel | case | scalar | AVX2 | speedup |
| --- | --- | ---: | ---: | ---: |
| `to_blob_rect` | 112x112 | 0.022 ms | 0.007 ms | 3.1x |
| `to_blob_rect` | 640x640 | 0.90 ms | 0.36 ms | 2.5x |
| `to_blob_rect` | 256x256 | 0.12 ms | 0.05 ms | 2.4x |
| `planes_to_bgr` (GFPGAN) | 512x512 | 17.4 ms | 0.31 ms | 56x |
| `planes_to_bgr` (ESRGAN x2) | 512x512 | 1.14 ms | 0.16 ms | 6.9x |
| `planes_to_bgr` (ESRGAN x4) | 1024x1024 | 4.7 ms | 1.45 ms | 3.3x |

The scalar plane conversion is several times slower under MSVC than under GCC
(17.4 ms versus 3.5-3.9 ms on the same CPU), which is the same rounding work
the AVX2 kernel removes.

Windows-only work that has to stay:

- Every SIMD kernel lives in `core/src/simd_avx2.cpp` and is reached through
  `simd::available()`. MSVC has no per-function target attribute, so a new
  `__attribute__((target(...)))` kernel elsewhere would silently fall back to
  scalar on Windows.
- The GUI is a `WIN32_EXECUTABLE` (no console on launch) with `faceforge.rc`
  (icon) and a Windows 10/11 compatibility + Common Controls manifest; that
  manifest is what makes GLFW request per-monitor v2 DPI.
- `comdlg32` only has a UTF-16 API, so `amuie/platform/window.cpp` converts the
  UI's UTF-8 paths with `MultiByteToWideChar` before the file dialogs.
- The Windows CMake copies the `opencv_videoio_*` backend DLLs next to
  `opencv_world`; without them no video file opens.
- A failed CUDA allocation unloads every session and retries the step once
  (`ff_engine_take_auto_release`), because the models barely fit in 4 GB.
- Local and CI Windows builds both go through `scripts/build.ps1`; CI only
  changes `-OpenCVDir`, `-Version` and the ORT flavor from `fetch_deps.ps1`.

### Loops examined and left alone

- Per-row `memcpy` paths are already handled by the C library.
- The `emap` projection is a 512x512 float matmul accumulated in double, but it
  measures **0.10 ms** per face (it is cache-resident and 512-wide), so an AVX2
  FMA version would save a few microseconds against 100+ ms of GPU work.
- `l2_normalize` runs on 512 floats (a few microseconds) and `restore_mouth`
  blends a 128x128 patch with OpenCV; both are already below the noise floor of
  a job.

## Builds

`FF_NATIVE_BUILD=ON` adds `-march=native -mtune=native` (MSVC: `/arch:AVX2`)
for local benchmarking:

```bash
cmake -S . -B build -DFF_NATIVE_BUILD=ON
```

Packaged builds must stay OFF so they remain portable: the kernels themselves
are always compiled with the ISA in `simd_avx2.cpp` and selected at runtime, so
the generic build already gets them on AVX2-class CPUs.

## GPU inference is the floor

Measured on this machine: inference is ~95% of a job and the CUDA provider is
already at its floor for the GTX 1650, so the CPU work above (and everything
else in this file) is chasing the remaining few percent. A standalone probe into
ONNX Runtime 1.26 (CUDA 12) confirmed that none of the usual levers help here.
Per-model times (batch 1, warm, median): inswapper 104 ms, GFPGAN-512 159 ms,
det_10g 640 17.5 ms, ArcFace 112 12.6 ms, ESRGAN x2 512 867 ms, ESRGAN x4 256
864 ms. A full 6-face `ffbench --stage full --enhancer gfpgan` is 1650 ms, of
which the CPU side is only ~86 ms: detect ~4.5 ms, embed ~0.4 ms, swap
~6.3 ms/face and enhance ~7.3 ms/face, the rest of each stage being GPU.

Tried and rejected (all within noise or slower):

- `cudnn_conv_algo_search=EXHAUSTIVE` and `cudnn_conv_use_max_workspace=1`:
  no gain, more VRAM.
- `enable_cuda_graph=1`: inswapper's dynamic input shape prevents capture.
- `do_copy_in_default_stream=0`: no gain; the default (1) is already correct.
- `ORT_PARALLEL` and explicit intra/inter-op thread counts: slower
  (165 ms versus 157 ms for inswapper).
- Face batching: inswapper and GFPGAN are fixed batch 1, so faces cannot be
  batched; ESRGAN is dynamic but is not used per-face.

The settings this build ships (SEQUENTIAL execution, HEURISTIC conv search,
`kSameAsRequested` arena, `do_copy_in_default_stream=1`, CUDA graph off) are the
best measured combination on this card. On newer hardware with tensor cores the
picture can change (TF32/FP16 IO, TensorRT EP, CUDA graphs, larger batches), but
none of that applies to a 4 GB Turing card.

## TODO for newer hardware

The dispatch pattern makes it cheap to add wider paths later. Keep the generic
build as the baseline and select kernels at runtime.

- **AVX-512 (Skylake-X and later)**: wider blend and blob-conversion kernels,
  and 512-bit emap accumulation. The current i5 has none of it, so it cannot be
  tested here.
- **Quantized ISAs (VNNI, AVX512-BF16, AMX, AVX512-FP16)**: only useful with
  int8/bf16 models. This build ships FP32 ONNX and has no plan to quantize, so
  these are dropped rather than kept as a stale TODO.
- **Fused resize + letterbox + blob**: the detection input is currently
  resized into a 640x640 BGR image and then converted by `to_blob_rect`. Fusing
  the bilinear resize into the conversion would drop that intermediate 1.2 MiB
  pass; only worth it once the same AVX2 kernel is extended with the sampling
  weights (the conversion itself is memory-bound at that size).
- **Hybrid CPUs (Alder Lake+ P/E cores)**: pin ONNX Runtime worker threads to
  P-cores or let ORT 1.31+ thread-affinity options handle it; verify that the
  UI thread is not scheduled on an E-core.
- **Newer ONNX Runtime execution providers**: XNNPACK, ACL/ArmNN, OpenVINO,
  DirectML, QNN, WebGPU. The shipped ORT is the stock 1.31.1 `gpu_cuda13` build
  (this dev machine pins 1.26.0 `gpu_cuda12` to match its CUDA 12 runtime), but
  the provider selection already goes through `ff_options`, so adding one is a
  localized change in `core/src/ort_session.cpp` for any version.
- **GPU side**: see "GPU inference is the floor" above. CUDA graphs, TensorRT
  EP, FP16 IO and arena reuse are the next levers, but the measured provider
  options give nothing on the 4 GB Turing card, so they wait for newer hardware.

## GUI-side TODO

- The first two items here (incremental mask resampling and a clone-free
  blend) are done; see the Studio retouch section above.
- Consider tiling the blend with non-temporal stores if profiling on a newer
  machine shows the write stream is the limit. At 1080p the display almost
  fits in the 6 MiB L3 and the incremental path already writes only the brush
  region, so this stays premature.
