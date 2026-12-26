# Vulkan replay: draws, passes, present, debug

## Source paths

- Context and replay loop: `src/video_core/renderer_vulkan/nvn/nvn_context.cpp`,
  `nvn_context.h`, `nvn_exec.cpp`, `nvn_impl.h`, `nvn_submit_policy.h`,
  `nvn_command_stream.cpp`, `nvn_command_stream.h`, `nvn_features.h`
- Draws and pass state: `nvn_draw.cpp`, `nvn_draw.h`, `nvn_draw_clear.cpp`,
  `nvn_draw_descriptors.cpp`, `nvn_draw_indirect.cpp`,
  `nvn_draw_mesh.cpp`, `nvn_draw_resources.cpp`, `nvn_draw_shadow.cpp`,
  `nvn_draw_plan.h`, `nvn_pass_state.h`, `nvn_vertex_stage.h`,
  `nvn_vertex_stage_gpu.*`, `nvn_mesh_indirect.*`, `nvn_quad_indirect.*`,
  `nvn_alias_gpu.*`, `nvn_bindless.*`
- Sync and hazards: `nvn_barrier.h`, `nvn_barrier_track.h`, `nvn_gpu_writes.h`,
  `nvn_condition_prefetch.h`, `nvn_line_guard.*`, `nvn_counter*`
- Present and scaling: `src/core/hle/nvn/present_pacing.h`,
  `src/video_core/renderer_vulkan/nvn/nvn_screenshot.*`,
  `nvn_present_chain.*`, `nvn_rescale.*`, `nvn_upscale.cpp`, `nvn_fsr3_gpu.*`,
  `nvn_game_dlss.*`, `nvn_camera_motion.*`, `nvn_viewport.h`,
  `nvn_draw_probe.cpp`
- Debug, profile and discovery: `nvn_debug.*`, `nvn_debug_capture.*`,
  `nvn_debug_requests.cpp`, `nvn_draw_debug.cpp`, `nvn_draw_log.cpp`,
  `nvn_diag_textures.*`, `nvn_discovery_writer.*`, `nvn_gpu_profile.*`,
  `nvn_costsplit.*`, `nvn_pathdiff.cpp`, `nvn_vtxcov.*`, `DESIGN.md`
- Renderer ownership and sink hookup:
  `src/video_core/renderer_vulkan/renderer_vulkan.cpp`,
  `renderer_vulkan.h`, `src/video_core/renderer_vulkan/nvn/nvn_impl.h`

## Behavior and risk

`Vulkan::Nvn::Context` implements the `VideoCommon::Nvn::Sink` contract over
Vulkan. Replay, encode and completion threads own host resources; guest calls
only enqueue records under the sink mutex. Draw replay manages render-pass
boundaries, dynamic state, bindings, descriptors, barriers, indirect reports,
counters, render conditions and present ordering. `nvn_sync_diet` changes pass
boundary syncs; candidate switches such as `EDEN_NX2_TRY_BARRIER_MERGE` and
`EDEN_NX2_TRY_DISPATCH_ORDER` exercise alternative ordering and must not be
treated as default behavior.

High-risk areas are stream scheduling and wait release, queue/FIFO ordering,
pass boundary synchronization and barrier merging, image layout transitions,
sample/depth write tracking, buffer/format aliasing, masked clears, 3D and
block views, indirect/predicate reading, present crop/aspect, rescale target
handling, and shutdown/device-loss behavior. Replay tests that need a GPU call
`SKIP("no Vulkan device")` and capability-specific tests skip for the missing
feature. Pure state/planning/layout tests run on CPU.

## Tests, tags, and files

- `src/tests/nvn/draw.cpp`: `[nvn]` masked and depth/stencil clears, target
  switches, merged barriers, inline uniform updates, 3D slice targets, window
  origin viewport/winding, block views of compressed textures. GPU cases skip
  without a Vulkan device or native BC4 images.
- `src/tests/nvn/barrier_track.cpp`: `[nvn][barrier]` CPU-only barrier tracker
  and pass-read tracker cases: read/write conflicts, disjoint and adjacent
  ranges, bucket collisions, barrier reset, write-back chains, copy-in
  snapshot hazards, range limits, malformed accesses, `BarrierMergeMask` and
  indexed pass-read growth and reset.
- `src/tests/nvn/pass_state.cpp`: `[nvn][pass_state]` plus `[nvn]`,
  `[descriptor-template]`, `[nvn-uniform]`; pass state, descriptor elision,
  feedback scratch, vertex/index staging, draw plan collisions and barrier
  ordering.
- `src/tests/nvn/gpu_conversions.cpp`: `[nvn][gpu-conversion]` plus
  `[mesh-indirect]`, `[quad-indirect]`, `[vertex-stage]`, `[alias-transfer]`;
  GPU conversions compared with CPU references for mesh and quad indirect
  arguments, generated quad indices, staged vertex copies and alias scatter and
  gather. Uses the shared fixture; cases skip without push descriptors or
  8-bit storage access.
- `src/tests/nvn/condition_prefetch.cpp`: `[nvn]` predicate invalidation and
  index correctness.
- `src/tests/nvn/indirect.cpp`: `[nvn]` occlusion query accumulation,
  cumulative reports, counter rings, GPU/CPU render conditions, ClearColor
  under conditional render, skipped indirect draws and in-pass timestamps.
  Some cases skip without host query reset or `VK_EXT_conditional_rendering`.
- `src/tests/nvn/present_pacing.cpp`: `[nvn][present]` and `[nvn]` Auto cap,
  fixed cap, video rate, speed limit, frame depth, MKW adaptive present and
  early submit candidates. `EDEN_NX2_MAX_FRAMES_IN_FLIGHT` parsing is tested.
- `src/tests/nvn/screenshot.cpp`: `[nvn][screenshot]` and `[nvn]` present
  rectangle and layout, resize/DPI/window fit, crop sampling, linear blit,
  pixel conversion, HDR tone mapping, readback failure and renderer claim.
- `src/tests/nvn/rescale.cpp`: `[nvn][rescale]` and `[nvn]`, `[dlaa]`,
  nominal-scale tags; eligibility, pass scaling, copies, twin storage, shader
  words and recompiler behavior, plus CPU checks of `Fsr3Gpu` pyramid levels,
  size support, pre-exposure clamping and idle history drops.
- `src/tests/nvn/draw_debug.cpp`: `[nvn]` fallback reason names, TGA dump,
  float/packed decode and thumbnail statistics.
- `src/tests/nvn/upscale.cpp`: `[nvn][upscale]` and `[nvn]`. Rectangle
  clipping, DLAA stage promotion, NDSR dispatch and compute-chain rules;
  `EvaluateDlss` 1:1 copy with sub-rectangle placement and untouched border,
  FSR1 quadrant upscale against a CPU reference, clipped input rectangles,
  empty rectangle rejection, NDSR sRGB decode against a CPU linearization
  reference and the movie tensor network upscale. GPU cases use the shared
  fixture and skip without a Vulkan device.
- `src/tests/nvn/camera_motion.cpp`: `[nvn][camera_motion]` jitter, history
  and previous positions of the camera motion used by replaced upscalers.
- `src/tests/nvn/condition_lookahead.cpp`: `[nvn]` look-ahead for render
  conditions: waits, large writes, record limits and malformed records.
- `src/tests/nvn/handle_storage_memo.cpp`: `[nvn]` per-draw memo of resolved
  handle tables and draw plan entries.
- `src/tests/nvn/pending_write_index.cpp`: `[nvn]` pending GPU write index,
  written words and small pending writes, compared with a plain list.
- `src/tests/nvn/frame_gen.cpp`: `[nvn][frame-gen]` and `[nvn]`. Frame
  generation support gate, type names, warning dedup, storage gating and the
  `PresentFrameGen` attach/process/submit/no-op generation contract. The GPU
  cases use the shared fixture and skip without a Vulkan device.
- `src/tests/nvn/present_chain.cpp`: `[nvn][present-chain]`. Request and
  sRGB rules, FXAA and SMAA passes over the crop, flipped and sRGB pictures,
  resizes and anti-aliasing changes while presents are in flight, and the
  `HAS_RESHADE` post-processing chain. GPU cases use the shared fixture and
  skip `no Vulkan device`.
- `src/tests/nvn/game_dlss.cpp`: `[nvn][game-dlss]` and `[nvn]`. Request
  defaults, DLSS fallback copy and FSR1 upscale through `EvaluateDlss` on both
  devices; the Streamline `Evaluate`/`FreeViewport` case skips on Linux where
  `nvn_game_dlss.cpp` is not compiled.
- `src/tests/nvn/gpu_profile.cpp`: `[nvn]` names, tag ordering, timestamp
  readback, modes, ops/frame stamping and dispatch work scaling. GPU cases skip
  without timestamps and host query reset.
- `src/tests/nvn/costsplit.cpp`: `[nvn][costsplit]` and `[nvn]` parsing,
  predicates, count/vram modes, tally and recorder logs.
- `src/tests/nvn/timestamps.cpp`: `[nvn][timestamps]` mode names, tick
  conversion and report semantics.
- `src/tests/nvn/compute_vulkan.cpp` contains draw/pass/present-adjacent cases
  tagged `[nvn]` such as attachment load, lookahead, base instance, no-target
  clip, depth target readability, dynamic state, async skip and bindless cases.
  It is indexed under the compute feature too.
- `src/tests/nvn/vulkan.cpp` covers the context-level clear/copy, queue event
  ordering, timeout, CPU signal, device loss, context churn and write-back
  paths; see the memory/textures feature for its pool/texture cases.

## Runnable commands

```sh
ninja -C build -j"$(nproc)" tests
./build/bin/tests "[nvn][pass_state]"
./build/bin/tests "[nvn][present]"
./build/bin/tests "[nvn][screenshot]"
./build/bin/tests "[nvn][rescale]"
./build/bin/tests "[nvn][costsplit]"
./build/bin/tests "[nvn][timestamps]"
./build/bin/tests "[nvn][upscale]"
./build/bin/tests "[nvn][frame-gen]"
./build/bin/tests "[nvn][game-dlss]"
./build/bin/tests "[nvn][gpu-conversion]"
./build/bin/tests "[nvn]"
```

List a focused test before running:
`./build/bin/tests --list-tests "[nvn][present]"`.

## Fixtures and prerequisites

Pure planning, layout, pacing, screenshot arithmetic, rescale math, timestamp
math, profile-state, frame-generation gate and DLSS request-default tests run
without a GPU. The upscale, frame-generation pipeline and DLSS fallback GPU
cases use the shared fixture in `src/tests/nvn/vulkan_fixture.*`. `draw.cpp`, `indirect.cpp` and
`gpu_conversions.cpp` (and `vulkan.cpp` under the memory feature) use the shared fixture in
`src/tests/nvn/vulkan_fixture.*`: select a device with `EDEN_TEST_VK_DEVICE`
(index, case-insensitive `deviceName` substring or `vendor:0x...`), require a
device with `EDEN_TEST_REQUIRE_GPU=1`, and write a device report with
`EDEN_TEST_VK_REPORT`. The fixture options carry `nvn_hle`, `graphics_path` and
`nvn_pipeline_library`; host-import sections opt into `.nvn_hle = true`. GPU
cases skip with `SKIP("no Vulkan device")` when device creation fails.
`gpu_conversions.cpp` needs `VK_KHR_push_descriptor` with three
descriptors for mesh and vertex staging, two for quad and alias transfers, and
`storageBuffer8BitAccess` for the alias transfer. Additional prerequisites in this area: host query reset for in-pass queries and
timestamps, `VK_EXT_conditional_rendering` for GPU conditions, native BC4
images for block view checks, and device support for indirect/dispatch paths.
Some tests read or set candidate environment flags; run the focused test and
inspect its source before adding flags.

## OS and platform notes

The headless instance uses no window system, so desktop runs do not need an
X11/Wayland surface for these tests. macOS uses MoltenVK, which lacks the
mesh-shader extension and may gate other features; expect evaluate/skip
outcomes to differ from native Vulkan desktops. Windows release builds should
use `clang-cl` from Visual Studio LLVM per `docs/Build.mdx`. Android does not
build the desktop test target. `vulkan.cpp` has `_WIN32` branches for host
import and memory probes.

## GPU, vendor, and capability notes

- NVIDIA proprietary and NVK: broad Vulkan support, but verify host query
  reset, sparse residency and extension availability from the run log.
- AMD proprietary and RADV: capability and driver behavior vary by version;
  tasks that need conditional rendering or pipeline library can skip.
- Intel proprietary and Mesa: timestamps/query reset and dynamic state
  availability vary by driver; check logs for skip reasons.
- Apple/Metal through MoltenVK: no `VK_EXT_mesh_shader`; geometry/task-mesh
  paths take the supported fallback or skip. Other extension gates depend on
  MoltenVK and the macOS device.
- Software Vulkan: useful for CPU-side and simple GPU cases if extensions are
  exposed; timestamp, sparse, BCn and bindless cases commonly skip.
- Expected skip strings include `SKIP("no Vulkan device")`,
  `SKIP("the device has no native BC4 images to read the blocks of")`,
  `SKIP("the device cannot do timestamps or host query reset")`,
  `SKIP("no host query reset: occlusion queries span whole render passes")`,
  `SKIP("VK_EXT_conditional_rendering is not available")`, and the push
  descriptor or 8-bit storage skip messages in `gpu_conversions.cpp`.

The CPU cases in `src/tests/nvn/draw.cpp` check the layer count that
`ViewLayerCount` calculates for single-cube views (six faces, inside the
available layers). They do not create a view or bind a descriptor. Run them
with `[nvn]`.

## Coverage status

| Module | Status | Missing | Next test |
| --- | --- | --- | --- |
| `nvn_upscale.cpp` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD Ryzen 7 9800X3D RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | FSR1, 1:1 copy, clipping, NDSR sRGB decode and movie network pass; the `bilinear (FSR unavailable)` fallback is not forced and DLSS evaluation needs `EGLANTINE_STREAMLINE` | Add a driver/input that refuses FSR to reach the bilinear fallback; evaluate Streamline DLSS on a Windows build |
| `nvn_frame_gen.*` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD Ryzen 7 9800X3D RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | Current `Attach`, `Process`, `GenerateInto`, `RenderSubmitStart/End` are no-op stubs; tests prove the gate, warning dedup and zero extra frames | Add GPU generated-frame readback when a frame generation implementation lands |
| `nvn_game_dlss.*` | `cpu-only` for the request defaults and `skipped` for Streamline `Evaluate`/`FreeViewport` on both devices; the DLSS fallback through `EvaluateDlss` is `verified` on both | `nvn_game_dlss.cpp` compiles only with `ENABLE_NVIDIA_DLSS` (Windows x86_64 with clang-cl or MSVC, `EGLANTINE_STREAMLINE`); Linux skips both Streamline calls with that reason | Run `[nvn][game-dlss]` on a Windows Streamline build and check mode/preset selection and fallback |
| `nvn_mesh_indirect.*` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | `MeshIndirectGpu::Convert` compares 1D and 3D commands, zero and maximum groups, offsets, strides and a seeded bulk table against a CPU reference | `-`; `Convert` returns early for `draws == 0` (#1071) |
| `nvn_quad_indirect.*` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | `QuadIndirectGpu` generated index buffer and `Convert` compare zero, partial and maximum-clamped counts and seeded bulk commands against a CPU reference | `-` |
| `nvn_vertex_stage_gpu.*` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | `VertexStageGpu::Copy` compares unaligned regions, non-zero source and task offsets, first task, zero count and a task table past 65,535 against the CPU staging reference | `-` |
| `nvn_alias_gpu.*` | `verified` on NVIDIA GeForce RTX 4070 SUPER (NVIDIA 620.85.02) and AMD RADV RAPHAEL_MENDOCINO (Mesa 26.3.2) | `AliasTransferGpu` scatter and gather compare block-linear, pitch-linear, clipped, slow-path bpp and tile-aligned pieces against a CPU reference and CPU `SwizzleTexture` | `-` |
| `nvn_pathdiff.cpp`, `nvn_diag_textures.*`, `nvn_draw_log.cpp` | `gap` | Diagnostic paths run only in live sessions | Parse/format units where they have pure logic; otherwise record as diagnostic-only |
| Draws, clears, passes, indirect, present, screenshot, rescale | `verified` on RTX 4070 SUPER and RADV RAPHAEL_MENDOCINO; `skipped` where the capability is missing | `draw.cpp` and `indirect.cpp` use the shared fixture and `EDEN_TEST_VK_DEVICE`; only `vulkan_fixture.cpp` enumerates devices | Run every device with `nvn-verify.py all-devices` after GPU test changes |

## Known gaps

- `DESIGN.md` lists open items including unverified 16-bit packed format bit
  orders and layer/region behavior; keep production and test status separate.
- No recorded cross-vendor result table exists in the repository for this
  feature; a local passing run is not evidence for another driver.
- Device-loss and timeout tests verify bounded behavior, not full game
  recovery. Live visual checks need the bounded lab workflow.
- Candidate switches are not defaults and their tests do not prove the default
  path's safety.

## Evidence

Record `test.log`, `command.txt`, `environment.txt`, `exit-code`, the Catch2
summary and every SKIP line, plus `device-report.json` when the shared fixture
runs. For a draw or present change include the focused test names that ran on
the GPU, the device/driver lines from `vulkaninfo` or the log, and whether
BC4/query/timestamp/conditional capabilities were present. Do not claim a
skipped GPU case passed. Evidence stays outside the checkout; run
`nvn-verify.py all-devices` to capture every local device.
