# SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_executable(tests
    main.cpp
    audio_core/effect_restore.cpp
    audio_core/opus_mailbox.cpp
    audio_core/output_underrun.cpp
    audio_core/renderer_hold.cpp
    audio_core/sink_restore.cpp
    common/test_shader_cache_isolation.cpp
    formal/explorer.h
    formal/frame_handoff.cpp
    visual/frame_check.cpp
    visual/frame_check.h
    visual/frame_check_tests.cpp
    core/nx2_frame_interval.cpp
    core/nx2_video_ready.cpp
    core/kernel_finish_termination.cpp
    core/kernel_light_lock.cpp
    core/kernel_object_list.cpp
    core/vfs_vector.cpp
    video_core/upload_batch.cpp
    video_core/free_frame_queue.cpp
    video_core/end_renderpass_barriers.cpp
    video_core/download_coalesce.cpp
    video_core/astc_decode_pool.cpp
    video_core/texture_swizzle.cpp
    video_core/disabled_color_aliases.cpp
    core/nx2_oot_time.cpp
    core/address_space.cpp
    video_core/unbacked_image_policy.cpp
    core/builtin_patches.cpp
    core/gpu_dirty_memory_manager.cpp
    video_core/macro_dma_forward.cpp
    video_core/gpu_timestamp.cpp
    video_core/maxwell_fast_method.cpp
    video_core/semaphore_waiters.cpp
    video_core/engine_upload.cpp
    video_core/split_write_tracker.cpp
    video_core/list_writer_trace.cpp
    video_core/list_copy_demand.cpp
    video_core/buffer_dependency_trace.cpp
    video_core/nx2_written_pages.cpp
    video_core/frame_dump_schedule.cpp
    video_core/resource_trace.cpp
    video_core/raiders_ink_bake.cpp
    core/nx2_debug_server.cpp
    core/system_test_context.h
    video_core/ampere_logged_numeric.cpp
    video_core/pipeline_optimization.cpp
    video_core/geometry_outputs.cpp
    video_core/spirv_screen_linear.cpp
    video_core/depth_clamp_clip.cpp
    video_core/spirv_nan_safe_min_max.cpp
    video_core/spirv_atomic_retry.cpp
    video_core/spirv_storage_alignment.cpp
    video_core/spirv_ssbo_aliasing.cpp
    video_core/spirv_fragment_shuffle.cpp
    video_core/mesh_fallback.cpp
    video_core/spirv_software_matrix.cpp
    core/nx_archive.cpp
    frontend_common/nx_archive.cpp
    common/bit_field.cpp
    common/savestate_archive.cpp
    common/cityhash.cpp
    common/container_hash.cpp
    common/cpu_backend_settings.cpp
    common/cpu_layout.cpp
    common/event.cpp
    common/fibers.cpp
    common/frame_stats.cpp
    common/game_presets.cpp
    common/settings_restart.cpp
    common/host_memory.cpp
    common/page_table.cpp
    common/progress_counter.cpp
    common/param_package.cpp
    common/profile_migration.cpp
    frontend_common/profile_import.cpp
    common/log_ring.cpp
    common/range_map.cpp
    common/range_set_subtract.cpp
    common/ring_buffer.cpp
    common/scratch_buffer.cpp
    common/slot_vector.cpp
    common/undefined_fix.cpp
    common/thread_worker.cpp
    common/unique_function.cpp
    common/zstd_compression.cpp
    input_common/switch2_native.cpp
    core/core_timing.cpp
    core/host_wait_margin.cpp
    core/font_merge.cpp
    core/ldn.cpp
    core/internal_network/socket_proxy.cpp
    core/nup_writer.cpp
    core/ncz_decompressor.cpp
    core/savestate_result.cpp
    core/savestate_svci_command.cpp
    core/firmware_manager.cpp
    core/capture_album.cpp
    core/launch_params.cpp
    core/music_extract.cpp
    core/nup_zstd_read.cpp
    core/nx2_debug_server.cpp
    core/nx2_movie_pacing.cpp
    core/nx2_gpu_memory_registry.cpp
    core/page_tracker.cpp
    core/priority_queue.cpp
    core/internal_network/network.cpp
    video_core/frame_dump_schedule.cpp
    video_core/resource_trace.cpp
    video_core/framebuffer_limits.cpp
    video_core/texture_alias_ticks.cpp
    video_core/padded_square.cpp
    video_core/blit_dither.cpp
    video_core/texture_handles.cpp
    video_core/separate_texture_arrays.cpp
    video_core/fast_draw.cpp
    video_core/memory_tracker.cpp
    video_core/nx2_perf.cpp
    video_core/nx2_perf_draw_binds.cpp
    video_core/nx2_perf_texture_writes.cpp
    video_core/nx2_perf_native_qmd.cpp
    video_core/nx2_perf_query_callback.cpp
    video_core/nx2_perf_switches.cpp
    video_core/memory_manager_runs.cpp
    video_core/cold_hint_ranges.cpp
    video_core/nx2_sparse_residency.cpp
    video_core/spirv_storage_alignment.cpp
    video_core/spirv_ssbo_aliasing.cpp
    video_core/pipeline_cache_dir.cpp
    video_core/pipeline_optimization.cpp
    video_core/spirv_atomic_retry.cpp
    video_core/spirv_fragment_shuffle.cpp
    video_core/ampere_depth_compare.cpp
    video_core/shader_bench.cpp
    video_core/shader_precache.cpp
    video_core/shader_precache_identity.cpp
    video_core/stage_cache_in_flight.cpp
    video_core/h264_packet.cpp
    video_core/savestate_stream_restart.cpp
    video_core/nx2_video_gpu_fallback.cpp
    video_core/vertex_repack.cpp
    video_core/virtual_range_cache.cpp
    video_core/query_copy.cpp
    video_core/texture_readback.cpp
    video_core/ampere_lowering.cpp
    video_core/ampere_direct.cpp
    video_core/spirv_software_matrix.cpp
    video_core/ampere_geometry.cpp
    video_core/ampere_i2f.cpp
    video_core/ampere_gradient.cpp
    video_core/ampere_returns.cpp
    video_core/ampere_guarded_ulea.cpp
    video_core/ampere_compute_lowering.cpp
    video_core/native_macro_fifo.cpp
    video_core/native_image_matching.cpp
    video_core/texture_cache_budget.cpp
    video_core/usage_tracker.cpp
    video_core/native_swizzle.cpp
    video_core/image_allocation_pool.cpp
    video_core/plain_unswizzle.cpp
    video_core/uniform_stream_reuse.cpp
    video_core/shader_invalidation.cpp
    video_core/vertex_input_cache.cpp
    video_core/pipeline_layout_cache.cpp
    video_core/nx2_backx.cpp
    video_core/descriptor_table.cpp
    video_core/vp9_range_encoder.cpp
    video_core/vulkan_surface.cpp
    video_core/vk_timeline_waits.cpp
    video_core/global_address_tracking.cpp
    video_core/global_atomic_routing.cpp
    video_core/nvn_storage_descriptor.cpp
    video_core/ampere_f2i.cpp
    video_core/ampere_ldc.cpp
    video_core/ampere_vote.cpp
    video_core/shader_attributes.cpp
    video_core/nx2_present.cpp
    video_core/indirect_reset.cpp
    video_core/object_pool.cpp
    video_core/ocarina_upscale.cpp
    input_common/calibration_configuration_job.cpp
    input_common/input_engine.cpp
    common/vtx_hle_settings.cpp
    nvn/ampere_exec.cpp
    nvn/ampere_direct_exec.cpp
    nvn/astc_bc.cpp
    nvn/astc_gpu.cpp
    nvn/backing_log.cpp
    nvn/barrier_track.cpp
    nvn/bridge.cpp
    nvn/compile_claims.cpp
    nvn/compute.cpp
    nvn/compute_census.cpp
    nvn/compute_legacy.cpp
    nvn/command_stream.cpp
    nvn/compute_vulkan.cpp
    nvn/camera_motion.cpp
    nvn/condition_lookahead.cpp
    nvn/condition_prefetch.cpp
    nvn/costsplit.cpp
    nvn/draw.cpp
    nvn/draw_debug.cpp
    nvn/frame_gen.cpp
    nvn/game_dlss.cpp
    nvn/gpu_conversions.cpp
    nvn/gpu_contents.cpp
    nvn/gpu_profile.cpp
    nvn/gpu_writes.cpp
    nvn/handle_storage_memo.cpp
    nvn/hle_cmdbuf.cpp
    nvn/hle_cmdbuf_bind.cpp
    nvn/hle_core.cpp
    nvn/hle_device.cpp
    nvn/hle_dlss.cpp
    nvn/hle_native_image.cpp
    nvn/hle_queue.cpp
    nvn/hle_resources.cpp
    nvn/hle_state.cpp
    nvn/hle_texture.cpp
    nvn/hle_window.cpp
    nvn/indirect.cpp
    nvn/lifecycle.cpp
    nvn/line_guard.cpp
    nvn/memory.cpp
    nvn/nvn_shader_containers.cpp
    nvn/pass_state.cpp
    nvn/pending_write_index.cpp
    nvn/input_use.cpp
    nvn/pipeline_cache.cpp
    nvn/pool_mirror.cpp
    nvn/present_chain.cpp
    nvn/present_pacing.cpp
    nvn/queue_sync.cpp
    nvn/raw_global.cpp
    nvn/recorder.cpp
    nvn/rescale.cpp
    nvn/screenshot.cpp
    nvn/sampler_aniso.cpp
    nvn/sdk_device_info.cpp
    nvn/sdk_dlss_layout.cpp
    nvn/sdk_impl_table.cpp
    nvn/shaders.cpp
    nvn/shaders_containers.cpp
    nvn/shaders_coverage.cpp
    nvn/shaders_position.cpp
    nvn/sparse_layout.cpp
    nvn/sparse_writes.cpp
    nvn/submit_hashes.cpp
    nvn/timestamps.cpp
    nvn/types.cpp
    nvn/uniform_snapshot.cpp
    nvn/untile_gpu.cpp
    nvn/upscale.cpp
    nvn/vulkan.cpp
    nvn/vulkan_fixture.cpp
    nvn/write_back.cpp
    temp_path.cpp
    temp_path.h
)

create_target_directory_groups(tests)

if (ENABLE_UPDATE_CHECKER)
    target_sources(tests PRIVATE
        common/update_checker.cpp
        common/net_heads.cpp
        common/update_installer.cpp
        common/tester_build.cpp
        ../frontend_common/update_checker.cpp
        ../frontend_common/update_installer.cpp
        ../frontend_common/tester_build.cpp
        ${CMAKE_BINARY_DIR}/src/frontend_common/tester_recipe.cpp)
endif()

target_link_libraries(tests PRIVATE common core input_common video_core frontend_common Opus::opus)

if (ENABLE_SCARLETNX)
    set_property(SOURCE common/cpu_backend_settings.cpp APPEND PROPERTY COMPILE_DEFINITIONS HAS_SCARLETNX=1)
    target_sources(tests PRIVATE core/scarletnx.cpp)
    set_property(SOURCE core/scarletnx.cpp APPEND PROPERTY INCLUDE_DIRECTORIES ${SCARLETNX_INCLUDE_DIRS})
    target_link_libraries(tests PRIVATE ScarletNX::recompiler)
    if (LINUX AND ARCHITECTURE_x86_64)
        target_link_options(tests PRIVATE "LINKER:--wrap=snx_fresh_image_load"
            "LINKER:--wrap=mprotect" "LINKER:--wrap=mmap")
    endif()
endif()

if (ARCHITECTURE_x86_64)
    target_sources(tests PRIVATE core/dynarmic.cpp)
    target_link_libraries(tests PRIVATE dynarmic::dynarmic)
endif()

if (ENABLE_MCP_SERVER)
    target_sources(tests PRIVATE mcp/protocol.cpp)
    target_link_libraries(tests PRIVATE mcp)
endif()
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} stb::headers Catch2::Catch2 Threads::Threads)

add_executable(frame-check visual/frame_check_main.cpp visual/frame_check.cpp visual/frame_check.h)
target_include_directories(frame-check PRIVATE ..)
target_link_libraries(frame-check PRIVATE stb::headers)

target_compile_definitions(tests PRIVATE
    EGLANTINE_NX_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/core/nx_fixtures")

add_test(NAME tests COMMAND tests)

if(NOT MSVC)
    target_compile_options(tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()

if(LINUX AND ENABLE_CUBEB)
    target_sources(tests PRIVATE audio_core/cubeb_recovery.cpp)
    target_link_libraries(tests PRIVATE cubeb::cubeb)
    foreach(function init destroy get_max_channel_count get_min_latency
                     stream_init stream_destroy stream_start stream_stop)
        target_link_options(tests PRIVATE "-Wl,--wrap=cubeb_${function}")
    endforeach()
endif()

if(LINUX)
    target_sources(tests PRIVATE audio_core/sdl_recovery.cpp)
    target_link_libraries(tests PRIVATE SDL3::SDL3)
    foreach(function WasInit GetAudioPlaybackDevices GetAudioDeviceName OpenAudioDeviceStream
                     AddEventWatch RemoveEventWatch DestroyAudioStream
                     ResumeAudioStreamDevice PauseAudioStreamDevice GetAudioStreamFormat
                     GetAudioStreamDevice GetAudioDeviceFormat)
        target_link_options(tests PRIVATE "-Wl,--wrap=SDL_${function}")
    endforeach()
endif()

if (ENABLE_SW2_NATIVE_CONTROLLERS)
    add_executable(sw2_native_tests
        input_common/switch2_native.cpp
        ../input_common/drivers/switch2_dsp.cpp
    )
    target_include_directories(sw2_native_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(sw2_native_tests PRIVATE sw2_input_bridge Catch2::Catch2WithMain Threads::Threads)
    target_compile_definitions(sw2_native_tests PRIVATE ENABLE_SW2_NATIVE_CONTROLLERS)
    add_dependencies(tests sw2_native_tests)
    add_test(NAME sw2_native_tests COMMAND sw2_native_tests)
endif()
