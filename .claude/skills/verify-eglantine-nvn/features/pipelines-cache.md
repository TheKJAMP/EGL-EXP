# Pipeline cache state, disk cache, and GPL

## Source paths

- `src/video_core/renderer_vulkan/nvn/nvn_pipeline_cache.cpp`, `.h`
- `nvn_pipeline_cache_disk.cpp`
- `nvn_pipeline_disk.cpp`, `.h`
- `nvn_pipeline_state.cpp`, `.h`
- `nvn_pipeline_vk.cpp`
- `nvn_pipeline_gpl.cpp`
- `nvn_pipeline_impl.h`
- `nvn_pipeline_log.cpp`
- `nvn_pipeline_discovery.h`
- `nvn_program_warmup.cpp`, `.h`
- `nvn_recipe_schedule.*`
- `nvn_input_use.*`
- `nvn_descriptor_template.h`, `nvn_pass_state.h` (shared with draw replay)
- `nvn_shader_refresh` integration in `nvn_context.cpp`, `nvn_draw_resources.cpp`
- Disk cache naming and cleanup in `src/video_core/renderer_vulkan/vk_pipeline_cache.cpp`
  and game-list cache removal paths

## Behavior and risk

The pipeline cache keys graphics and compute pipelines by stage content,
fixed state, render pass state, vertex input mode and device profile. It
manages translation to SPIR-V and Vulkan pipelines, render passes, descriptor
and pipeline layouts, graphics pipeline library parts, disk cache format and
preload, asynchronous workers, shader refresh generations and reusable
pipelines. Risks include unstable keys (sharing pipelines with different
controls, layouts or state), mismatched disk cache identities across vertex
input modes or profiles, reading/writing corrupt cache files, dangling
pipelines during refresh, incorrect GPL linking or fallback, worker shutdown
races, and driver crashes from cache access timing. A wrong key usually shows
up as wrong rendering or state bleeding, not a test crash.

## Tests, tags, and files

- `src/tests/nvn/pipeline_cache.cpp` with `[nvn][tessellation]` checks paired patch stages and winding changes on Vulkan devices with `IsTessellationSupported()`.
- `src/tests/nvn/pipeline_cache.cpp`: mostly `[nvn]` with focused tags
  `[nvn][pipeline-lookahead]`, `[shader-refresh]`,
  `[nvn-mkw-preload-order]`, `[nvn-preload-demand]`, `[nvn-query-bank]`,
  `[nvn-shader-parts]`, `[portable-discovery]`, `[shader-cache-transition]`,
  `[vtxhle]`, `[pipeline-lookahead]`. Covers program/stage hashing, draw skip
  eligibility, descriptor layout serialization, compute cache identity,
  pipeline lookup/build, disk format and profile identity, vertex input
  static/dynamic modes, GPL parts and linking, preload order, shader refresh,
  portable discovery, cache transition and title cache cleanup.
- `src/tests/nvn/compile_claims.cpp`: `[nvn][compile-claims]` one driver compile
  per shader in flight, and the priority raise when another caller waits.
- `src/tests/nvn/input_use.cpp`: `[nvn]` types that a program reads its vertex
  inputs as, and corrections for missing inputs.
- `src/tests/nvn/draw_debug.cpp`: `[nvn]` fallback reason names and debug dump
  behavior related to pipeline/resource fallback reporting.
- `src/tests/nvn/pipeline_cache.cpp` contains GPU-backed sections that skip
  with `SKIP("no Vulkan device")`; GPL cases additionally skip with
  `SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library")`,
  `SKIP("no VK_EXT_graphics_pipeline_library with fast linking")` and
  vertex input dynamic state with `SKIP("no VK_EXT_vertex_input_dynamic_state")`.
- Some cases inspect dynamic state availability such as polygon mode, depth
  clamp, provoking vertex and extended dynamic state 2/3, and only assert the
  available branches.

## Runnable commands

```sh
ninja -C build -j"$(nproc)" tests
./build/bin/tests "[nvn][tessellation]"
./build/bin/tests "[nvn][pipeline-lookahead]"
./build/bin/tests "[nvn][shader-refresh]"
./build/bin/tests "[nvn][portable-discovery]"
./build/bin/tests "[nvn][nvn-preload-demand]"
./build/bin/tests "[nvn][nvn-shader-parts]"
./build/bin/tests "[nvn][nvn-query-bank]"
./build/bin/tests "[nvn][nvn-mkw-preload-order]"
./build/bin/tests "[nvn][shader-cache-transition]"
./build/bin/tests "[nvn][vtxhle]"
./build/bin/tests "[nvn]"
```

The test process isolates its default shader cache under a private temporary
directory and clears `EDEN_NX2_NVN_CACHE_DIR`. Tests that pass an explicit cache
directory use that directory and clean up only what they own.

## Fixtures and prerequisites

Pure key, layout, hash, state conversion and format tests run on CPU. Vulkan
device cases create a headless instance and skip on failure. Additional gates:
`VK_EXT_graphics_pipeline_library`, fast linking, `VK_EXT_vertex_input_dynamic_state`,
and optional dynamic state 3 features. Pipeline cache failures are often
driver-specific; record the device and driver with any failure. Some tests use
`ContextOptions` with short refresh intervals to avoid waiting for the UI's 60
second refresh period.

## OS and platform notes

Disk cache paths and cleanup are platform filesystem paths; tests use temporary
or explicit directories rather than the user's profile. Windows release builds
use `clang-cl` per `docs/Build.mdx`. Windows CI/release notes in
`docs/user/GpuTroubleshooting.mdx` document Intel's proprietary driver cache
write timing; that is a runtime behavior, not a unit-test claim. Android app
builds do not run the desktop tests target. macOS/MoltenVK may lack GPL or
other dynamic state extensions and skip those cases.

## GPU, vendor, and capability notes

- Vulkan devices with `VK_EXT_graphics_pipeline_library`: run GPL part and link
  tests; devices without it skip.
- `VK_EXT_vertex_input_dynamic_state`: selects dynamic vertex input mode in
  the cache; driver workarounds can disable the extension for normal builds
  while the HLE keeps the feature when `EDEN_NX2_NVN_HLE` is set, producing
  Static mode. Both modes have separate disk identity expectations.
- Extended dynamic state 2/3, provoking vertex last and other dynamic state
  capabilities select optional branches; a pass on one driver is not proof of
  the missing branch on another.
- NVIDIA, AMD and Intel drivers differ in pipeline build cost and GPL behavior;
  the repository has no per-vendor pass table for this suite.

## Coverage status

| Item | Status | Detail |
| --- | --- | --- |
| Patch pipelines | `verified` on an RX 9070 XT with RADV (Mesa 26.3.2) only | `[nvn][tessellation]`; skips without Vulkan tessellation |
| Pipeline keys, state, disk cache, GPL, shader refresh | `verified` on RTX 4070 SUPER and RADV RAPHAEL_MENDOCINO; `skipped` without GPL or dynamic state | All GPU pipeline tests use the shared device fixture and `EDEN_TEST_VK_DEVICE`; GPL cases opt into `.nvn_hle = true, .nvn_pipeline_library = true` |
| `GPL: the emulated GPU path ignores nvn_pipeline_library` | `verified` on RTX 4070 SUPER and RADV RAPHAEL_MENDOCINO | Uses the fixture explicit `.graphics_path = Emulated` with `.nvn_pipeline_library = true`, which clears `EDEN_NX2_NVN_HLE` for the device and restores it; passes in a plain `[nvn]` run and with `EDEN_NX2_NVN_HLE=1` | None |
| `nvn_pipeline_log.*` | `gap` | No test reads the pipeline log output |

## Known gaps

- GPU pipeline tests use the shared device fixture and skip on missing
  capabilities; no automated cross-vendor matrix is stored in this checkout.
- Shader refresh tests use shortened intervals and do not prove long-running
  60-second UI refresh behavior in a game.
- Disk cache corruption coverage is limited to tested paths; external cache
  files are not a trusted input.
- `nvn_shader_refresh` is off by default; tests enabling it cover the
  opt-in path, not default behavior.
- The driver pipeline cache can interact with vendor-specific bugs documented
  in `docs/DriverBugs.mdx`; none of those are proven by a local CPU test run.

## Evidence

Save the focused tag log, summary, SKIP lines and device/driver info. For a
cache key or disk format change include the CPU key/serialization test names
and at least one headless GPU build test when a capable device is available.
Report skipped GPL/dynamic-state cases explicitly. Keep evidence outside the
repository.
