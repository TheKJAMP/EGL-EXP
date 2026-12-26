// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/launch_params.h"
#if defined(QT_STATICPLUGIN) && !defined(__APPLE__)
#undef VMA_IMPLEMENTATION
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#include <boost/algorithm/string/split.hpp>
#include "common/crash_record.h"
#include "common/driver_shader_cache.h"
#include "common/frame_stats.h"
#include "common/fs/path_util.h"
#include "common/game_presets.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "frontend_common/settings_generator.h"
#include "render/performance_overlay.h"
#include "render/shader_status_overlay.h"
#ifdef HAS_RESHADE
#include "configuration/configure_post_processing.h"
#include "video_core/post_processing/fx_preset.h"
#endif
#include "updater/update_dialog.h"

#include "main_window.h"
#include "network/network.h"
#include "qt_common/discord/discord.h"
#include "qt_common/game_list/game_list_p.h"
#include "qt_common/icons.h"
#include "quick_start_dialog.h"
#include "ui_main.h"

#include "debugger/console.h"
#include "debugger/controller.h"

#include "about_dialog.h"
#include "data_dialog.h"
#include "deps_dialog.h"
#include "install_dialog.h"

#include "bootmanager.h"
#include "loading_screen.h"
#include "qt_common/util/vk.h"
#include "recommended_settings_dialog.h"
#include "set_play_time_dialog.h"
#include "util/util.h"
#include "yuzu/game/game_list.h"
#include "yuzu/music_extract_dialog.h"
#include "yuzu/nup_dialogs.h"
#include "yuzu/quick_start_dialog.h"
#include "yuzu/shader_warm_dialog.h"
#include "yuzu/user_data_migration.h"
#include <QScopedValueRollback>
#include <QStyleHints>
#ifdef YUZU_ENABLE_MCP
#include <atomic>
#include <thread>
#include <utility>
#ifdef Q_OS_LINUX
#include <QDBusReply>
#include <QDBusVariant>
#endif
#include <QClipboard>
#include <QCoreApplication>
#include <QGuiApplication>
#include <QSignalBlocker>
#include <QWindow>
#include "mcp/server.h"
#include "yuzu/mcp_host_qt.h"
#endif
#ifdef EGLANTINE_NX_TOOLS
#include "core/file_sys/registered_cache.h"
#include "yuzu/nx_tools.h"
#endif

#include "common/joycon2_mouse.h"

#include "applets/qt_amiibo_settings.h"
#include "applets/qt_controller.h"
#include "applets/qt_error.h"
#include "applets/qt_profile_select.h"
#include "applets/qt_software_keyboard.h"
#include "applets/qt_web_browser.h"

#include "configuration/configure_dialog.h"
#include "configuration/configure_input.h"
#include "configuration/configure_per_game.h"
#include "configuration/configure_switch2.h"
#include "configuration/configure_tas.h"

#include "util/clickable_label.h"
#include "util/controller_navigation.h"
#include "util/overlay_dialog.h"
#include "util/title_bar.h"
#include "util/window_decoration.h"

#include "multiplayer/state.h"
#ifdef YUZU_ENABLE_MCP
#include <atomic>
#include <thread>
#include <QClipboard>
#include <QCoreApplication>
#include <QGuiApplication>
#include <QSignalBlocker>
#include "mcp/server.h"
#include "yuzu/mcp_host_qt.h"
#endif

#define QT_NO_OPENGL

#include <QAbstractButton>
#include <QActionGroup>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QClipboard>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFileSystemWatcher>
#include <QFutureWatcher>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QMenu>
#include <QMimeData>
#include <QPalette>
#include <QPointer>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressDialog>
#include <QSaveFile>
#include <QSet>
#include <QScreen>
#include <QShortcut>
#include <QStatusBar>
#include <QThread>
#include <QVBoxLayout>
#include <QtConcurrentRun>

#ifdef __APPLE__
#include "util/macos_sleep.h"
#endif

#include "qt_common/config/shared_translation.h"
#include "qt_common/config/uisettings.h"
#include "qt_common/game_list/game_list_p.h"

#include "qt_common/abstract/frontend.h"

#include "qt_common/qt_common.h"
#include "qt_common/qt_string_lookup.h"

#include "qt_common/util/content.h"
#include "qt_common/util/fs.h"
#include "qt_common/util/meta.h"
#include "qt_common/util/mod.h"
#include "qt_common/util/path.h"

#include "qt_common/render/emu_thread.h"

static FileSys::VirtualDir VfsFilesystemCreateDirectoryWrapper(const std::string& path,
                                                               FileSys::OpenMode mode) {
    return QtCommon::vfs->CreateDirectory(path, mode);
}

static FileSys::VirtualFile VfsDirectoryCreateFileWrapper(const FileSys::VirtualDir& dir,
                                                          const std::string& path) {
    return dir->CreateFile(path);
}

#include "frontend_common/play_time_manager.h"

#ifdef ENABLE_UPDATE_CHECKER
#include "frontend_common/update_checker.h"
#include "frontend_common/update_installer.h"
#include "yuzu/updater/version_manager_dialog.h"
#endif

#include "common/fs/file.h"
#include "common/fs/fs.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/param_package.h"
#include "common/savestate/archive.h"
#include "common/scm_rev.h"
#include "common/scope_exit.h"
#include "common/string_util.h"

#ifdef ARCHITECTURE_x86_64
#include "common/cpu_features.h"
#endif

#include "core/frontend/applets/general.h"
#include "core/frontend/applets/mii_edit.h"
#include "core/frontend/applets/software_keyboard.h"
#include "core/savestate/enabled.h"

#include "core/hle/kernel/k_process.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/am/frontend/applet_web_browser_types.h"

#include "core/file_sys/card_image.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/nup_writer.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/savedata_factory.h"
#include "core/loader/nx.h"

#include "core/tools/renderdoc.h"

#include "core/perf_stats.h"

#include "core/crypto/key_manager.h"

#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "input_common/drivers/virtual_amiibo.h"
#include "input_common/main.h"

#include "video_core/gpu.h"
#include "video_core/pipeline_cache_backups.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_notify.h"
#include "video_core/shader_warm/shader_warm_builder.h"
#ifdef EGLANTINE_STREAMLINE
#include "video_core/vulkan_common/streamline.h"
#include "yuzu/configuration/nvidia_dlss_panel.h"
#endif

#include <SDL3/SDL.h>

#include <boost/container/flat_set.hpp>

#include <boost/container/flat_set.hpp>

#ifdef __APPLE__
#include <unistd.h>
#endif

#ifdef __unix__

#include <csignal>
#include <QSocketNotifier>
#include <sys/socket.h>
#include "qt_common/gui_settings.h"

#endif

#include "qt_common/gamemode.h"

#ifdef _WIN32
#include "common/windows/timer_resolution.h"
#include "core/core_timing.h"

#include <QAbstractNativeEventFilter>
#include <QPlatformSurfaceEvent>
#include <QSettings>
#include <dwmapi.h>
#include <windows.h>
#ifdef _MSC_VER
#pragma comment(lib, "Dwmapi.lib")
#endif

static inline void ApplyWindowsTitleBarDarkMode(HWND hwnd, bool enabled) {
    if (!hwnd)
        return;
    BOOL val = enabled ? TRUE : FALSE;
    if (SUCCEEDED(DwmSetWindowAttribute(hwnd, 20, &val, sizeof(val))))
        return;
    DwmSetWindowAttribute(hwnd, 19, &val, sizeof(val));
}

static inline void ApplyDarkToTopLevel(QWidget* w, bool on) {
    if (!w || !w->isWindow())
        return;
    ApplyWindowsTitleBarDarkMode(reinterpret_cast<HWND>(w->internalWinId()), on);
}

namespace {
class GameplayKeyFilter final : public QObject, public QAbstractNativeEventFilter {
public:
    explicit GameplayKeyFilter(QWidget* owner) : QObject{owner} {
        qApp->installNativeEventFilter(this);
    }

    bool nativeEventFilter(const QByteArray& type, void* message, qintptr* result) override {
        if (type != "windows_generic_MSG") {
            return false;
        }
        const auto& msg = *static_cast<const MSG*>(message);
        if (msg.message != WM_KEYDOWN && msg.message != WM_SYSKEYDOWN &&
            msg.message != WM_KEYUP && msg.message != WM_SYSKEYUP) {
            return false;
        }
        if (msg.wParam != VK_ESCAPE && msg.wParam != VK_MENU && msg.wParam != VK_APPS &&
            msg.wParam != VK_F10 && msg.wParam != VK_F11) {
            return false;
        }
        INPUT_MESSAGE_SOURCE source{};
        if (!GetCurrentInputMessageSource(&source) || source.originId != IMO_INJECTED ||
            !QtCommon::emu_thread || !QtCommon::emu_thread->IsRunning() ||
            QApplication::activeModalWidget() || QApplication::activePopupWidget() ||
            QApplication::activeWindow() != parent()) {
            return false;
        }
        if (msg.message == WM_KEYDOWN || msg.message == WM_SYSKEYDOWN) {
            LOG_INFO(Frontend, "Ignored injected gameplay navigation key {}", msg.wParam);
        }
        *result = 0;
        return true;
    }
};

struct TitlebarFilter final : QObject {
    bool dark;
    explicit TitlebarFilter(bool is_dark) : QObject(qApp), dark(is_dark) {}

    void setDark(bool is_dark) {
        dark = is_dark;
    }

    void onFocusChanged(QWidget*, QWidget* now) {
        if (now)
            ApplyDarkToTopLevel(now->window(), dark);
    }

    bool eventFilter(QObject* obj, QEvent* ev) override {
        if (auto* w = qobject_cast<QWidget*>(obj)) {
            switch (ev->type()) {
            case QEvent::WinIdChange:
            case QEvent::Polish:
            case QEvent::ShowToParent:
            case QEvent::PlatformSurface:
            case QEvent::WindowStateChange:
            case QEvent::ZOrderChange:
                ApplyDarkToTopLevel(w, dark);
                break;
            case QEvent::Show: {
                ApplyDarkToTopLevel(w, dark);
                const bool value = dark;
                QTimer::singleShot(
                    0, w, [w = QPointer<QWidget>(w), value] { ApplyDarkToTopLevel(w, value); });
                break;
            }
            default:
                break;
            }
        }
        return QObject::eventFilter(obj, ev);
    }
};

static TitlebarFilter* g_filter = nullptr;
static QMetaObject::Connection g_focusConn;

}

static void ApplyGlobalDarkTitlebar(bool is_dark) {
    if (!g_filter) {
        g_filter = new TitlebarFilter(is_dark);
        qApp->installEventFilter(g_filter);
        g_focusConn = QObject::connect(qApp, &QApplication::focusChanged, g_filter,
                                       &TitlebarFilter::onFocusChanged);
    } else {
        g_filter->setDark(is_dark);
    }
    for (QWidget* w : QApplication::topLevelWidgets())
        ApplyDarkToTopLevel(w, is_dark);
}

static void RemoveTitlebarFilter() {
    if (!g_filter)
        return;
    qApp->removeEventFilter(g_filter);
    QObject::disconnect(g_focusConn);
    g_filter->deleteLater();
    g_filter = nullptr;
}

#endif

#include "yuzu/crash_report.h"
#include "yuzu/crash_report_dialog.h"
#ifdef YUZU_CRASH_DUMPS
#include "yuzu/breakpad.h"
#endif

using namespace Common::Literals;

#include "qt_common/discord/discord.h"

#ifdef USE_DISCORD_PRESENCE
#include "qt_common/discord/discord_impl.h"
#endif

#ifdef QT_STATICPLUGIN
#include <QtPlugin>

#if defined(_WIN32)
Q_IMPORT_PLUGIN(QWindowsIntegrationPlugin);
#elif defined(__APPLE__)
Q_IMPORT_PLUGIN(QCocoaIntegrationPlugin)
#endif

#endif

#ifdef _WIN32
#include <windows.h>
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

constexpr int default_mouse_hide_timeout = 2500;
constexpr int default_input_update_timeout = 1;
constexpr int EmuThreadStopTimeoutMs = 10'000;
constexpr int EmuThreadAbandonWaitMs = 5'000;

constexpr size_t CopyBufferSize = 1_MiB;

enum class CalloutFlag : uint32_t {
    DRDDeprecation = 0x2,
    NvidiaDlssOffer = 0x4,
};

const int MainWindow::max_recent_files_item;

namespace {

constexpr std::array<std::pair<u32, const char*>, 3> default_game_icon_sizes{
    std::make_pair(64, QT_TRANSLATE_NOOP("MainWindow", "Standard (64x64)")),
    std::make_pair(128, QT_TRANSLATE_NOOP("MainWindow", "Large (128x128)")),
    std::make_pair(256, QT_TRANSLATE_NOOP("MainWindow", "Full Size (256x256)")),
};

#ifdef EGLANTINE_STREAMLINE
void OfferNvidiaDlss(QWidget* parent, bool rtx_card) {
    constexpr u32 asked = static_cast<u32>(CalloutFlag::NvidiaDlssOffer);
    if (!rtx_card || (UISettings::values.callout_flags.GetValue() & asked) != 0) {
        return;
    }
    const auto ready = [] {
        const Vulkan::Streamline::DlssFiles files = Vulkan::Streamline::FindDlssFiles();
        return !files.interposer.empty() && (!files.model.empty() || !files.app_model.empty());
    };
    if (Settings::values.nvidia_dlss.GetValue(true) && ready()) {
        return;
    }
    UISettings::values.callout_flags =
        UISettings::values.callout_flags.GetValue() | asked;
    const auto choice = QMessageBox::question(
        parent, QCoreApplication::translate("MainWindow", "NVIDIA DLSS"),
        QCoreApplication::translate(
            "MainWindow",
            "Your graphics card supports NVIDIA DLSS, which gives a sharper, steadier picture in "
            "games that upscale. Use it?\n\nIf NVIDIA's files are missing, they are downloaded once "
            "from NVIDIA. You can change this later in the Graphics settings."),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
    if (choice != QMessageBox::Yes) {
        return;
    }
    if (!ready()) {
        NvidiaDlssPanel{parent}.download();
    }
    if (ready()) {
        Settings::values.nvidia_dlss.SetValue(true);
    }
}
#endif

QString GetTranslatedGameIconSize(size_t index) {
    return QCoreApplication::translate("MainWindow", default_game_icon_sizes[index].second);
}

}

#ifdef ENABLE_UPDATE_CHECKER
static Settings::UpdateChannel ToSettingsChannel(UpdateChecker::Channel channel) {
    return channel == UpdateChecker::Channel::Daily ? Settings::UpdateChannel::Daily
                                                    : Settings::UpdateChannel::Stable;
}
#endif

MainWindow::MainWindow(bool has_broken_vulkan)
    : ui{std::make_unique<Ui::MainWindow>()},
      input_subsystem{std::make_shared<InputCommon::InputSubsystem>()} {
    UserDataMigrator::RecoverPendingImport();
    QtCommon::Init(this);

    Common::FS::CreateEdenPaths();
    CrashReports::PrunePendingReports();
    Common::CreateDriverShaderCacheFolder();
    const bool first_launch = !Common::FS::Exists(
        Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "qt-config.ini");
    this->config = std::make_unique<QtConfig>();
    if (first_launch) {
        UISettings::values.quickstart_completed.SetValue(false);
        config->SaveAllValues();
    }

    Common::Log::Filter filter;
    filter.ParseFilterString(Settings::values.log_filter.GetValue());
    Common::Log::SetGlobalFilter(filter);

#ifdef __unix__
    SetupSigInterrupts();
#endif

    SetGamemodeEnabled(UISettings::values.enable_gamemode.GetValue());

    UISettings::RestoreWindowState(config);

    LoadTranslation();
    UserDataMigrator::ReconcileLegacyPaths(this, *config);
    FrontendCommon::GenerateSettings();

    setAcceptDrops(true);
    ui->setupUi(this);
#ifdef Q_OS_LINUX
    ui->menubar->setNativeMenuBar(false);
#endif
    statusBar()->hide();

    qApp->installEventFilter(this);
#ifdef _WIN32
    if (qEnvironmentVariableIntValue("EGLANTINE_FILTER_INJECTED_NAV") == 1) {
        new GameplayKeyFilter(this);
    }
#endif
    SetupWindowDecoration();
    UpdateUITheme();

    SetDiscordEnabled(UISettings::values.enable_discord_presence.GetValue());
    discord_rpc->Update();

    play_time_manager = std::make_unique<PlayTime::PlayTimeManager>();

    InitializeWidgets();
    InitializeDebugWidgets();
    InitializeRecentFileMenuActions();
    InitializeHotkeys();

    SetDefaultUIGeometry();
    RestoreUIState();

    ConnectMenuEvents();
    InitializeMenuIcons();
    ConnectWidgetEvents();

    QtCommon::SetupHID();
    controller_dialog->refreshConfiguration();
    WatchControlsReloadRequests();

    UpdateWindowTitle();

    show();

#ifdef ENABLE_UPDATE_CHECKER
    connect(&update_watcher, &QFutureWatcher<UpdateChecker::CheckResult>::finished, this,
            &MainWindow::OnEmulatorUpdateAvailable);
    if (TesterLauncher::IsTesterBuild() || Common::g_build_follow_branch[0] != '\0') {
        tester_monitor =
            std::make_unique<TesterBuildMonitor>([this] { return emulation_running; }, this);
        tester_monitor->Start();
    } else if (const auto build_channel = UpdateChecker::BuildChannel()) {
        if (UISettings::values.update_channel.GetValue() == Settings::UpdateChannel::Unset) {
            UISettings::values.update_channel.SetValue(ToSettingsChannel(*build_channel));
            config->SaveAllValues();
        }
        if (UISettings::values.check_for_updates) {
            CheckForUpdates(false);
        }
    }
#endif

    QtCommon::SetupContentProviders();

    OnCheckFirmwareDecryption(false);

    QtCommon::Content::FixProfiles();

    if (Settings::values.use_dev_keys.GetValue()) {
        Core::Crypto::KeyManager::Instance().ReloadKeys();
    }
    game_list->PopulateAsync(UISettings::values.game_dirs);

    SetGameListMode(UISettings::values.game_list_mode.GetValue());

    ui->menubar->setCursor(QCursor());
    statusBar()->setCursor(QCursor());

    mouse_hide_timer.setInterval(default_mouse_hide_timeout);
    connect(&mouse_hide_timer, &QTimer::timeout, this, &MainWindow::HideMouseCursor);
    connect(ui->menubar, &QMenuBar::hovered, this, &MainWindow::ShowMouseCursor);

    update_input_timer.setInterval(default_input_update_timeout);
    connect(&update_input_timer, &QTimer::timeout, this, &MainWindow::UpdateInputDrivers);
    update_input_timer.start();

    freeze_timer.setInterval(1000);
    connect(&freeze_timer, &QTimer::timeout, this, &MainWindow::OnFreezeTick);
    freeze_timer.start();

    if (has_broken_vulkan) {
        UISettings::values.has_broken_vulkan = true;

        QMessageBox::warning(this, tr("Broken Vulkan Installation Detected"),
                             tr("Vulkan initialization failed during boot."));
#ifdef HAS_OPENGL
        Settings::values.renderer_backend = Settings::RendererBackend::OpenGL_GLSL;
#else
        Settings::values.renderer_backend = Settings::RendererBackend::Null;
#endif

        UpdateAPIText();
        renderer_status_button->setDisabled(true);
        renderer_status_button->setChecked(false);
    } else {
        VkDeviceInfo::PopulateRecords(vk_device_records, this->window()->windowHandle());
    }

#if !defined(_WIN32) && !defined(__APPLE__)
    SDL_InitSubSystem(SDL_INIT_VIDEO);

    QByteArray wakelock_reason = tr("Running a game").toUtf8();
    SDL_SetHint(SDL_HINT_SCREENSAVER_INHIBIT_ACTIVITY_NAME, wakelock_reason.data());

    SDL_EnableScreenSaver();
#endif

    SetupPrepareForSleep();

    UpdateUITheme();

    Core::LaunchParams lp{};
    if (QStringList args = QApplication::arguments(); args.size() >= 2) {
        QList<QByteArray> qba{};
        for (auto const& e : args)
            qba.push_back(e.toUtf8());
        std::vector<char*> args_cstr{};
        for (auto& e : qba)
            args_cstr.push_back(e.data());

        lp = Core::ParseLaunchParams(*QtCommon::system, args_cstr.size(), args_cstr.data(), nullptr);
    }

    MaybeStartMcpServer(lp.mcp_enable, lp.mcp_address, lp.mcp_port, lp.mcp_allow_writes);

    if (!lp.filepath.empty() || lp.fullscreen) {
        ui->action_Fullscreen->setChecked(lp.fullscreen);
    }

    if (!lp.filepath.empty()) {
        std::optional<std::filesystem::path> launch_savestate;
        if (const char* load = std::getenv("EDEN_NX2_SAVESTATE_LOAD");
            load != nullptr && load[0] != '\0') {
            launch_savestate = std::filesystem::path{load};
        }
        BootGame(QString::fromStdString(lp.filepath), ApplicationAppletParameters(),
                 StartGameType::Normal, false, launch_savestate, launch_savestate.has_value());
    } else if (lp.launch_setup) {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Starter), std::nullopt);
    } else if (lp.launch_qlaunch) {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::QLaunch), std::nullopt);
    } else if (lp.launch_hlaunch) {
        std::filesystem::path const sd_dir =
            Common::FS::GetEdenPathString(Common::FS::EdenPath::SDMCDir);
        auto const hbl_path = (sd_dir / "atmosphere" / "hbl.nsp").string();
        BootGame(
            QString::fromStdString(hbl_path),
            LibraryAppletParameters(0x010000000000100Dull, Service::AM::AppletId::QLaunch));
    } else if (UISettings::values.start_in_home_menu.GetValue()) {
        StartInHomeMenu();
    }

    if (lp.filepath.empty() &&
        (lp.quickstart || !UISettings::values.quickstart_completed.GetValue())) {
        QTimer::singleShot(0, this, &MainWindow::ShowQuickStart);
    }

    QTimer::singleShot(900, this, &MainWindow::ProcessPendingCrashReports);
}

void MainWindow::OnQuickStart() {
    if (emulation_running || boot_in_progress) {
        return;
    }
    ShowQuickStart();
}

void MainWindow::ShowQuickStart() {
    if (emulation_running || boot_in_progress || !game_list || !input_subsystem) {
        return;
    }

    QuickStartSetup setup;
    setup.version = QString::fromStdString(Common::BuildDisplayName());
    setup.emulators = [] {
        QList<QuickStartEmulator> found;
        for (std::size_t i = 0; i < legacy_emus.size(); ++i) {
            const Emulator& emu = legacy_emus[i];
            const std::string path = emu.get_user_dir();
            std::error_code ec;
            if (!std::filesystem::is_directory(path, ec)) {
                continue;
            }
            found.push_back({static_cast<int>(i), emu.name(),
                             QString::fromStdString(Common::FS::PathToUTF8String(path))});
        }
        return found;
    };
    setup.import_emulator = [this](int index, MigrationWorker::MigrationStrategy strategy,
                                   bool clear_shaders,
                                   std::function<void(bool, const QString&)> done) {
        if (index < 0 || index >= static_cast<int>(legacy_emus.size())) {
            done(false, tr("The selected emulator is no longer available."));
            return;
        }
        auto* thread = new QThread(this);
        auto* worker = new MigrationWorker(legacy_emus[static_cast<std::size_t>(index)],
                                           clear_shaders, strategy);
        worker->moveToThread(thread);
        connect(thread, &QThread::started, worker, &MigrationWorker::process);
        connect(worker, &MigrationWorker::finished, this,
                [this, thread, done](const QString& message, const std::string&) {
                    thread->quit();
                    ReloadAfterImport();
                    UISettings::values.quickstart_completed.SetValue(false);
                    config->SaveAllValues();
                    done(true, message);
                });
        connect(worker, &MigrationWorker::error, this,
                [thread, done](const QString& message) {
                    thread->quit();
                    done(false, message);
                });
        connect(worker, &MigrationWorker::finished, worker, &QObject::deleteLater);
        connect(worker, &MigrationWorker::error, worker, &QObject::deleteLater);
        connect(thread, &QThread::finished, thread, &QObject::deleteLater);
        thread->start();
    };
    setup.game_folders = [] {
        QList<QuickStartFolder> folders;
        for (const auto& game_dir : UISettings::values.game_dirs) {
            QuickStartFolder folder;
            folder.path = QString::fromStdString(game_dir.path);
            folder.deep_scan = game_dir.deep_scan;
            if (game_dir.path == std::string("SDMC")) {
                folder.label = tr("System SD card (SDMC)");
                folder.built_in = true;
            } else if (game_dir.path == std::string("UserNAND")) {
                folder.label = tr("User NAND (UserNAND)");
                folder.built_in = true;
            } else if (game_dir.path == std::string("SysNAND")) {
                folder.label = tr("System NAND (SysNAND)");
                folder.built_in = true;
            } else {
                folder.label = QDir::toNativeSeparators(QString::fromStdString(game_dir.path));
            }
            folders.push_back(std::move(folder));
        }
        return folders;
    };
    setup.add_game_folder = [this](const QString& folder) {
        const std::string path = folder.toStdString();
        UISettings::GameDir game_dir{path, false, true};
        if (UISettings::values.game_dirs.contains(game_dir)) {
            return;
        }
        UISettings::values.game_dirs.append(game_dir);
        config->SaveAllValues();
        game_list->PopulateAsync(UISettings::values.game_dirs);
    };
    setup.set_game_folder_deep_scan = [this](const QString& folder, bool deep_scan) {
        const std::string path = folder.toStdString();
        auto& dirs = UISettings::values.game_dirs;
        const auto existing = std::find_if(dirs.begin(), dirs.end(), [&path](const auto& dir) {
            return dir.path == path;
        });
        if (existing == dirs.end() || existing->deep_scan == deep_scan) {
            return;
        }
        existing->deep_scan = deep_scan;
        config->SaveAllValues();
        game_list->PopulateAsync(UISettings::values.game_dirs);
    };
    setup.games = [this] {
        QList<QuickStartGame> result;
        const QStandardItemModel* model = game_list->GetModel();
        if (model == nullptr) {
            return result;
        }
        QSet<QString> seen;
        std::function<void(const QStandardItem*)> walk = [&](const QStandardItem* item) {
            if (item == nullptr) {
                return;
            }
            const auto type = item->data(GameListItem::TypeRole).value<GameListItemType>();
            if (type == GameListItemType::Game) {
                const QString path = item->data(GameListItemPath::FullPathRole).toString();
                if (path.isEmpty() || seen.contains(path)) {
                    return;
                }
                seen.insert(path);
                QuickStartGame game;
                game.title = item->data(GameListItemPath::TitleRole).toString();
                game.path = path;
                game.icon = item->data(Qt::DecorationRole).value<QPixmap>();
                result.push_back(std::move(game));
                return;
            }
            if (type == GameListItemType::Favorites || type == GameListItemType::AddDir) {
                return;
            }
            for (int i = 0; i < item->rowCount(); ++i) {
                if (const QStandardItem* child = item->child(i, 0)) {
                    walk(child);
                }
            }
        };
        const QStandardItem* root = model->invisibleRootItem();
        for (int i = 0; i < root->rowCount(); ++i) {
            if (const QStandardItem* child = root->child(i, 0)) {
                walk(child);
            }
        }
        std::sort(result.begin(), result.end(),
                  [](const QuickStartGame& left, const QuickStartGame& right) {
                      return left.title.localeAwareCompare(right.title) < 0;
                  });
        return result;
    };
    setup.games_scanning = [this] { return game_list->IsPopulating(); };
    setup.controllers = [this] {
        QList<QuickStartController> controllers;
        for (const auto& device : input_subsystem->GetInputDevices()) {
            const auto engine = device.Get("engine", "");
            if (engine == "any") {
                continue;
            }
            if (engine == "keyboard") {
                controllers.push_back(
                    {QStringLiteral("keyboard_only"), tr("Keyboard only")});
            } else if (engine == "mouse") {
                controllers.push_back(
                    {QStringLiteral("keyboard_mouse"), tr("Keyboard and mouse")});
            } else {
                controllers.push_back(
                    {QString::fromStdString(device.Serialize()),
                     QString::fromStdString(device.Get("display", "Unknown"))});
            }
        }
        return controllers;
    };
    setup.active_controller = [this] {
        if (!input_subsystem) {
            return QStringLiteral("keyboard_only");
        }
        const auto& player = Settings::values.players.GetValue()[0];
        const auto devices = input_subsystem->GetInputDevices();
        bool has_mouse = false;
        QString matched = QStringLiteral("keyboard_only");
        const auto inspect = [&](const std::string& serialized) {
            if (serialized.empty()) {
                return false;
            }
            Common::ParamPackage param{serialized};
            const auto engine = param.Get("engine", "");
            if (engine.empty() || engine == "keyboard") {
                return false;
            }
            if (engine == "mouse") {
                has_mouse = true;
                return false;
            }
            for (const auto& device : devices) {
                if (device.Get("engine", "") != engine) {
                    continue;
                }
                const auto guid = param.Get("guid", "");
                const auto guid2 = param.Get("guid2", "");
                const bool guid_match = device.Get("guid", "") == guid ||
                                        device.Get("guid2", "") == guid ||
                                        (!guid2.empty() && device.Get("guid", "") == guid2);
                if (guid_match && device.Get("port", 0) == param.Get("port", 0)) {
                    matched = QString::fromStdString(device.Serialize());
                    return true;
                }
            }
            return false;
        };
        for (const auto& button : player.buttons) {
            if (inspect(button)) {
                return matched;
            }
        }
        for (const auto& analog : player.analogs) {
            if (inspect(analog)) {
                return matched;
            }
        }
        if (has_mouse) {
            matched = QStringLiteral("keyboard_mouse");
        }
        return matched;
    };
    setup.profile_name = [] {
        auto& manager = QtCommon::system->GetProfileManager();
        const auto user = manager.GetUser(Settings::values.current_user.GetValue());
        if (!user) {
            return QString{};
        }
        Service::Account::ProfileBase profile{};
        if (!manager.GetProfileBase(*user, profile)) {
            return QString{};
        }
        return QString::fromStdString(Common::StringFromFixedZeroTerminatedBuffer(
            reinterpret_cast<const char*>(profile.username.data()), profile.username.size()));
    };
    setup.keys_present = [] { return ContentManager::AreKeysPresent(); };
    setup.firmware_version = [] {
        if (!FirmwareManager::CheckFirmwarePresence(*QtCommon::system)) {
            return QString{};
        }
        const auto [firmware, result] = FirmwareManager::GetFirmwareVersion(*QtCommon::system);
        if (result.IsError()) {
            return QString{};
        }
        return QString::fromStdString(firmware.display_version.data());
    };
    setup.install_keys = [this](QWidget* parent) {
        QtCommon::Content::InstallKeys(parent);
        game_list->PopulateAsync(UISettings::values.game_dirs);
        OnCheckFirmwareDecryption(false);
    };
    setup.install_firmware_folder = [this](QWidget* parent) {
        QtCommon::Content::InstallFirmware(parent);
        game_list->PopulateAsync(UISettings::values.game_dirs);
        OnCheckFirmwareDecryption(false);
    };
    setup.install_firmware_zip = [this](QWidget* parent) {
        QtCommon::Content::InstallFirmwareZip(parent);
        game_list->PopulateAsync(UISettings::values.game_dirs);
        OnCheckFirmwareDecryption(false);
    };
    setup.preview_theme = [this](const QString& theme_id) {
        UISettings::values.theme = theme_id.toStdString();
        UpdateUITheme();
        game_list->ApplyThemeBackgroundColor(qApp->palette().color(QPalette::AlternateBase));
        emit UpdateThemedIcons();
    };
    setup.apply = [this](const QuickStartResult& result) { ApplyQuickStartResult(result); };

    auto dialog = std::make_unique<QuickStartDialog>(this, std::move(setup));
    connect(game_list, &GameList::PopulatingStarted, dialog.get(), &QuickStartDialog::RefreshGames);
    connect(game_list, &GameList::PopulatingCompleted, dialog.get(), &QuickStartDialog::RefreshGames);
    const int result = dialog->exec();
    if (result != QDialog::Accepted) {
        OnLanguageChanged(QString::fromStdString(UISettings::values.language.GetValue()));
    }
    UISettings::values.quickstart_completed.SetValue(true);
    config->SaveAllValues();
}

void MainWindow::ReloadAfterImport() {
    const auto old_theme = UISettings::values.theme;
    const bool old_discord = UISettings::values.enable_discord_presence.GetValue();
    const bool old_gamemode = UISettings::values.enable_gamemode.GetValue();
#ifdef YUZU_ENABLE_MCP
    const std::string old_mcp_address = Settings::values.mcp_address.GetValue();
    const bool old_mcp_enabled = Settings::values.enable_mcp_server.GetValue();
    const u16 old_mcp_port = Settings::values.mcp_port.GetValue();
    const std::string old_mcp_token = Settings::values.mcp_token.GetValue();
    const bool old_mcp_writes = Settings::values.mcp_allow_writes.GetValue();
#endif

    config->ReloadAllValues();
    Common::FS::CreateEdenPaths();
    Core::Crypto::KeyManager::Instance().ReloadKeys();
    QtCommon::provider->ClearAllEntries();
    QtCommon::SetupContentProviders();

    auto& profile_manager = QtCommon::system->GetProfileManager();
    profile_manager.ResetUserSaveFile();
    if (profile_manager.GetUserCount() == 0) {
        profile_manager.CreateNewUser(Common::UUID::MakeRandom(), "Eglantine");
        profile_manager.WriteUserSaveFile();
    }
    Settings::values.current_user = std::clamp<s32>(
        Settings::values.current_user.GetValue(), 0,
        static_cast<s32>(profile_manager.GetUserCount() - 1));

    QtCommon::system->HIDCore().ReloadInputDevices();
    QtCommon::system->ApplySettings();
    controller_dialog->refreshConfiguration();

    if (old_theme != UISettings::values.theme) {
        UpdateUITheme();
        game_list->ApplyThemeBackgroundColor(qApp->palette().color(QPalette::AlternateBase));
        emit UpdateThemedIcons();
    }
    if (UISettings::values.enable_discord_presence.GetValue() != old_discord) {
        SetDiscordEnabled(UISettings::values.enable_discord_presence.GetValue());
    }
    if (UISettings::values.enable_gamemode.GetValue() != old_gamemode) {
        SetGamemodeEnabled(UISettings::values.enable_gamemode.GetValue());
    }
#ifdef YUZU_ENABLE_MCP
    ApplyMcpSettings(old_mcp_enabled, old_mcp_address, old_mcp_port, old_mcp_token,
                     old_mcp_writes);
#endif
    SetGameListMode(UISettings::values.game_list_mode.GetValue());
    UpdateStatusButtons();
    QtCommon::Game::ResetMetadata(false);
    game_list->PopulateAsync(UISettings::values.game_dirs);
    OnCheckFirmwareDecryption(false);
}

void MainWindow::ApplyQuickStartResult(const QuickStartResult& result) {
    UISettings::values.theme = result.theme;
    UISettings::values.language = result.language;
    Settings::values.graphics_path.SetValue(result.graphics_path);
    Settings::values.use_docked_mode.SetValue(result.console_mode);

    if (!result.profile_name.isEmpty()) {
        auto& manager = QtCommon::system->GetProfileManager();
        const auto user = manager.GetUser(Settings::values.current_user.GetValue());
        if (user) {
            manager.SetProfileUsername(*user, result.profile_name.toStdString());
            manager.WriteUserSaveFile();
        }
    }
    if (!result.controller_id.isEmpty()) {
        ApplyQuickStartController(result.controller_id);
    }

    UISettings::values.quickstart_completed.SetValue(true);
    config->SaveAllValues();
    QtCommon::system->ApplySettings();
    UpdateStatusButtons();
    OnLanguageChanged(QString::fromStdString(result.language));
    controller_dialog->refreshConfiguration();
}

void MainWindow::ApplyQuickStartController(const QString& device_id) {
    if (device_id.isEmpty() || !input_subsystem) {
        return;
    }
    Settings::values.players.SetGlobal(true);
    auto& player = Settings::values.players.GetValue()[0];
    for (auto& button : player.buttons) {
        button.clear();
    }
    for (auto& analog : player.analogs) {
        analog.clear();
    }
    for (auto& motion : player.motions) {
        motion.clear();
    }

    const auto apply_keyboard = [&player] {
        for (std::size_t i = 0; i < player.buttons.size(); ++i) {
            player.buttons[i] =
                InputCommon::GenerateKeyboardParam(QtConfig::default_buttons[i]);
        }
        for (std::size_t i = 0; i < player.analogs.size(); ++i) {
            const auto& keys = QtConfig::default_analogs[i];
            player.analogs[i] = InputCommon::GenerateAnalogParamFromKeys(
                keys[0], keys[1], keys[2], keys[3], QtConfig::default_stick_mod[i], 0.5f);
        }
        for (std::size_t i = 0; i < player.motions.size(); ++i) {
            player.motions[i] =
                InputCommon::GenerateKeyboardParam(QtConfig::default_motions[i]);
        }
    };
    const auto apply_device = [&](const Common::ParamPackage& device) {
        for (const auto& [index, param] : input_subsystem->GetButtonMappingForDevice(device)) {
            if (static_cast<std::size_t>(index) < player.buttons.size()) {
                player.buttons[index] = param.Serialize();
            }
        }
        for (const auto& [index, param] : input_subsystem->GetAnalogMappingForDevice(device)) {
            if (static_cast<std::size_t>(index) < player.analogs.size()) {
                player.analogs[index] = param.Serialize();
            }
        }
        for (const auto& [index, param] : input_subsystem->GetMotionMappingForDevice(device)) {
            if (static_cast<std::size_t>(index) < player.motions.size()) {
                player.motions[index] = param.Serialize();
            }
        }
    };

    if (device_id == QStringLiteral("keyboard_only")) {
        apply_keyboard();
    } else if (device_id == QStringLiteral("keyboard_mouse")) {
        apply_keyboard();
        for (const auto& device : input_subsystem->GetInputDevices()) {
            if (device.Get("engine", "") == "mouse") {
                apply_device(device);
                break;
            }
        }
    } else {
        for (const auto& device : input_subsystem->GetInputDevices()) {
            if (QString::fromStdString(device.Serialize()) == device_id) {
                apply_device(device);
                break;
            }
        }
    }
    QtCommon::SetupHID();
}

void MainWindow::StartInHomeMenu() {
    if (!ContentManager::AreKeysPresent()) {
        LOG_INFO(Frontend, "Start in Home Menu skipped: decryption keys are not installed");
        return;
    }
    if (FirmwareManager::VerifyFirmware(*QtCommon::system) != FirmwareManager::FirmwareGood) {
        LOG_INFO(Frontend, "Start in Home Menu skipped: firmware is missing or unreadable");
        return;
    }
    const bool was_fullscreen = ui->action_Fullscreen->isChecked();
    ui->action_Fullscreen->setChecked(true);
    if (!LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::QLaunch), std::nullopt, false)) {
        ui->action_Fullscreen->setChecked(was_fullscreen);
        LOG_INFO(Frontend, "Start in Home Menu skipped: Home Menu applet unavailable");
    }
}

void MainWindow::MaybeStartMcpServer([[maybe_unused]] bool cli_enable,
                                     [[maybe_unused]] std::optional<std::string> cli_address,
                                     [[maybe_unused]] std::optional<u16> cli_port,
                                     [[maybe_unused]] bool cli_allow_writes) {
#ifdef YUZU_ENABLE_MCP
    mcp_cli_address = std::move(cli_address);
    mcp_cli_port = cli_port;
    mcp_cli_allow_writes = cli_allow_writes;
    SetupMcpMenu();
    connect(&mcp_status_timer, &QTimer::timeout, this, &MainWindow::UpdateMcpStatusLabel);
    mcp_status_timer.start(1000);
    if (cli_enable || Settings::values.enable_mcp_server.GetValue()) {
        StartMcpServer();
    }
    UpdateMcpMenu();
#endif
}

#ifdef YUZU_ENABLE_MCP
void MainWindow::StartMcpServer() {
    if (mcp_server || mcp_stopping) {
        return;
    }
    Mcp::ServerConfig mcp_config;
    mcp_config.bind_address =
        mcp_cli_address.value_or(Settings::values.mcp_address.GetValue());
    mcp_config.port = mcp_cli_port.value_or(Settings::values.mcp_port.GetValue());
    mcp_config.allow_writes = mcp_cli_allow_writes || Settings::values.mcp_allow_writes.GetValue();
    mcp_config.bearer_token = Settings::values.mcp_token.GetValue();

    if (!mcp_host) {
        mcp_host = std::make_unique<QtMcpHost>(*this);
        connect(
            this, &MainWindow::statsUpdated, this,
            [this](const Core::PerfStatsResults& results, const VideoCore::ShaderNotify& shaders) {
                if (mcp_host) {
                    mcp_host->OnStatsUpdated(results, shaders);
                }
            });
    }
    mcp_server = std::make_unique<Mcp::Server>(*QtCommon::system, *mcp_host, mcp_config);
    if (const std::string error = mcp_server->Start(); !error.empty()) {
        mcp_last_error = error;
        mcp_server.reset();
        statusBar()->showMessage(
            tr("MCP server failed to start: %1").arg(QString::fromStdString(error)), 15000);
        return;
    }
    mcp_last_error.clear();
}

void MainWindow::StopMcpServer() {
    if (!mcp_server) {
        return;
    }
    std::unique_ptr<Mcp::Server> stopping = std::move(mcp_server);
    mcp_stopping = true;
    std::atomic<bool> done{false};
    std::thread stopper{[&stopping, &done] {
        stopping.reset();
        done = true;
    }};
    while (!done) {
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    stopper.join();
    mcp_stopping = false;
}

void MainWindow::ApplyMcpSettings(bool old_enabled, const std::string& old_address, u16 old_port,
                                  const std::string& old_token, bool old_writes) {
    const bool enabled = Settings::values.enable_mcp_server.GetValue();
    const bool address_changed = Settings::values.mcp_address.GetValue() != old_address;
    const bool port_changed = Settings::values.mcp_port.GetValue() != old_port;
    const bool token_changed = Settings::values.mcp_token.GetValue() != old_token;
    if (address_changed) {
        mcp_cli_address.reset();
    }
    if (port_changed) {
        mcp_cli_port.reset();
    }
    if (Settings::values.mcp_allow_writes.GetValue() != old_writes) {
        mcp_cli_allow_writes = false;
        if (mcp_server) {
            mcp_server->SetWritesAllowed(Settings::values.mcp_allow_writes.GetValue());
        }
    }
    if (old_enabled && !enabled) {
        StopMcpServer();
    } else if (!old_enabled && enabled) {
        StartMcpServer();
    } else if ((mcp_server || (enabled && !mcp_last_error.empty())) &&
               (address_changed || port_changed || token_changed)) {
        StopMcpServer();
        StartMcpServer();
    }
    UpdateMcpMenu();
    UpdateMcpStatusLabel();
}

QString MainWindow::McpUrl(const char* path) const {
    return QString::fromStdString(Mcp::EndpointUrl(
        mcp_cli_address.value_or(Settings::values.mcp_address.GetValue()),
        mcp_cli_port.value_or(Settings::values.mcp_port.GetValue()), path));
}

void MainWindow::SetupMcpMenu() {
    if (mcp_menu) {
        return;
    }
    ui->menu_Tools->addSeparator();
    mcp_menu = ui->menu_Tools->addMenu(tr("MCP Server"));
    mcp_status_action = mcp_menu->addAction(QString{});
    mcp_status_action->setEnabled(false);
    mcp_menu->addSeparator();

    mcp_enable_action = mcp_menu->addAction(tr("Enabled"));
    mcp_enable_action->setCheckable(true);
    connect(mcp_enable_action, &QAction::toggled, this, [this](bool enabled) {
        Settings::values.enable_mcp_server.SetValue(enabled);
        if (enabled) {
            StartMcpServer();
        } else {
            StopMcpServer();
        }
        UpdateMcpMenu();
    });

    mcp_writes_action = mcp_menu->addAction(tr("Allow Writes (input, memory, settings)"));
    mcp_writes_action->setCheckable(true);
    connect(mcp_writes_action, &QAction::toggled, this, [this](bool allowed) {
        mcp_cli_allow_writes = false;
        Settings::values.mcp_allow_writes.SetValue(allowed);
        if (mcp_server) {
            mcp_server->SetWritesAllowed(allowed);
        }
        UpdateMcpMenu();
    });

    mcp_debug_server_action = mcp_menu->addAction(tr("Start Debug Session Automatically"));
    mcp_debug_server_action->setCheckable(true);
    mcp_debug_server_action->setToolTip(
        tr("Starts the NX2 debug server with each game (applies at the next game start)."));
    connect(mcp_debug_server_action, &QAction::toggled, this, [this](bool enabled) {
        Settings::values.mcp_debug_server.SetValue(enabled);
        if (emulation_running) {
            statusBar()->showMessage(tr("The debug session setting applies at the next game start."),
                                     5000);
        }
    });

    mcp_menu->addSeparator();
    mcp_routes_menu = mcp_menu->addMenu(tr("Routes"));
    connect(mcp_routes_menu, &QMenu::aboutToShow, this, &MainWindow::PopulateMcpRoutesMenu);

    mcp_menu->addSeparator();
    connect(mcp_menu->addAction(tr("Open Dashboard")), &QAction::triggered, this,
            [this] { QDesktopServices::openUrl(QUrl{McpUrl("/")}); });
    connect(mcp_menu->addAction(tr("Copy Connection URL")), &QAction::triggered, this,
            [this] { QGuiApplication::clipboard()->setText(McpUrl("/mcp")); });
    connect(mcp_menu->addAction(tr("Copy Claude Code Command")), &QAction::triggered, this, [this] {
        QGuiApplication::clipboard()->setText(
            QStringLiteral("claude mcp add --transport http eglantine %1").arg(McpUrl("/mcp")));
    });
}

void MainWindow::UpdateMcpMenu() {
    if (!mcp_menu) {
        return;
    }
    const QSignalBlocker block_enable{mcp_enable_action};
    const QSignalBlocker block_writes{mcp_writes_action};
    const QSignalBlocker block_debug_server{mcp_debug_server_action};
    mcp_debug_server_action->setChecked(Settings::values.mcp_debug_server.GetValue());
    mcp_enable_action->setChecked(mcp_server != nullptr);
    mcp_writes_action->setChecked(mcp_cli_allow_writes ||
                                  Settings::values.mcp_allow_writes.GetValue());
    if (mcp_server) {
        mcp_status_action->setText(
            tr("Listening on %1").arg(QString::fromStdString(mcp_server->Url())));
    } else if (!mcp_last_error.empty()) {
        mcp_status_action->setText(tr("Failed: %1").arg(QString::fromStdString(mcp_last_error)));
    } else {
        mcp_status_action->setText(tr("Stopped"));
    }
    UpdateMcpStatusLabel();
}

void MainWindow::PopulateMcpRoutesMenu() {
    mcp_routes_menu->clear();
    const auto disabled = [this](const QString& text) {
        mcp_routes_menu->addAction(text)->setEnabled(false);
    };
    const auto open_folder = [this] {
        connect(
            mcp_routes_menu->addAction(tr("Open Routes Folder")), &QAction::triggered, this, [] {
                const auto dir =
                    Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "mcp" / "routes";
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                QDesktopServices::openUrl(
                    QUrl::fromLocalFile(QString::fromStdString(Common::FS::PathToUTF8String(dir))));
            });
    };
    if (!mcp_server) {
        disabled(tr("The MCP server is off"));
        return;
    }
    if (!emulation_running) {
        disabled(tr("Start a game to record or run its routes"));
        mcp_routes_menu->addSeparator();
        open_folder();
        return;
    }
    const auto activity = mcp_server->GetSummary().activity;
    const auto show_error = [this](const Mcp::ToolResult& r) {
        if (r.is_error && !r.content.empty()) {
            QMessageBox::warning(this, tr("Routes"),
                                 QString::fromStdString(r.content[0].value("text", "")));
            return true;
        }
        return false;
    };
    const auto call = [this](const std::string& tool, const Mcp::json& args) {
        return mcp_server ? mcp_server->CallTool(tool, args)
                          : Mcp::ToolResult::Error("The MCP server is off.");
    };

    if (activity.recording) {
        connect(mcp_routes_menu->addAction(
                    tr("Stop Recording \"%1\"").arg(QString::fromStdString(activity.record_name))),
                &QAction::triggered, this, [this, show_error, call] {
                    const auto r = call("route_record_stop", Mcp::json::object());
                    if (show_error(r) || !r.structured) {
                        return;
                    }
                    const auto& s = *r.structured;
                    QStringList lines;
                    for (const auto& step : s.value("steps", Mcp::json::array())) {
                        lines << QString::fromStdString(step.get<std::string>());
                    }
                    QMessageBox::information(
                        this, tr("Route saved"),
                        tr("Saved \"%1\": %2 checkpoints, %3 timed steps.\n\n%4")
                            .arg(QString::fromStdString(s.value("route", "")))
                            .arg(s.value("checkpoints", 0))
                            .arg(s.value("timed_steps", 0))
                            .arg(lines.join(QStringLiteral("\n"))));
                });
    } else {
        connect(mcp_routes_menu->addAction(tr("Record New Route...")), &QAction::triggered, this,
                [this, show_error, call] {
                    bool ok = false;
                    const QString name =
                        QInputDialog::getText(
                            this, tr("Record Route"),
                            tr("Route name (e.g. to_gameplay). Pause briefly on each screen before "
                               "pressing; stop from this menu when done:"),
                            QLineEdit::Normal, QStringLiteral("to_gameplay"), &ok)
                            .trimmed();
                    if (!ok || name.isEmpty()) {
                        return;
                    }
                    const auto r = call("route_record_start", {{"name", name.toStdString()}});
                    if (!show_error(r)) {
                        statusBar()->showMessage(
                            tr("Recording route \"%1\"... stop it in Tools > MCP Server > Routes")
                                .arg(name),
                            8000);
                    }
                });
    }
    if (activity.route_state == "running") {
        connect(mcp_routes_menu->addAction(
                    tr("Stop Route \"%1\"").arg(QString::fromStdString(activity.route))),
                &QAction::triggered, this, [call] { call("route_stop", Mcp::json::object()); });
    }

    mcp_routes_menu->addSeparator();
    const auto list = mcp_server->CallTool("route_list", {{"summary", true}});
    const auto routes =
        list.structured ? list.structured->value("routes", Mcp::json::array()) : Mcp::json::array();
    if (routes.empty()) {
        disabled(tr("No routes for this game yet"));
    }
    for (const auto& route : routes) {
        const std::string name = route.value("name", "");
        const QString qname = QString::fromStdString(name);
        auto* sub = mcp_routes_menu->addMenu(
            tr("%1 (%2 steps%3)")
                .arg(qname)
                .arg(route.value("step_count", 0))
                .arg(route.value("recorded", false) ? tr(", recorded") : QString{}));
        connect(sub->addAction(tr("Run")), &QAction::triggered, this, [name, show_error, call] {
            show_error(
                call("route_run", {{"name", name}, {"background", true}, {"screenshot", false}}));
        });
        connect(sub->addAction(tr("Delete...")), &QAction::triggered, this,
                [this, name, qname, call] {
                    if (QMessageBox::question(this, tr("Delete Route"),
                                              tr("Delete the route \"%1\"?").arg(qname)) ==
                        QMessageBox::Yes) {
                        call("route_list", {{"remove", name}, {"summary", true}});
                    }
                });
    }
    mcp_routes_menu->addSeparator();
    open_folder();
}

void MainWindow::UpdateMcpStatusLabel() {
    if (!mcp_status_label) {
        return;
    }
    if (!mcp_server) {
        mcp_status_label->setVisible(!mcp_last_error.empty());
        mcp_status_label->setText(tr("MCP failed"));
        mcp_status_label->setStyleSheet(QStringLiteral("color: #e05555;"));
        mcp_status_label->setToolTip(QString::fromStdString(mcp_last_error));
        return;
    }
    mcp_status_label->setVisible(true);
    const auto s = mcp_server->GetSummary();
    const auto& a = s.activity;
    const auto idle_s = a.tool_calls == 0 ? -1
                                          : std::chrono::duration_cast<std::chrono::seconds>(
                                                std::chrono::steady_clock::now() - a.last_tool_time)
                                                .count();
    const bool active = idle_s >= 0 && idle_s < 10;

    QStringList parts;
    parts << QStringLiteral("MCP :%1").arg(mcp_server->Config().port);
    if (!s.controller.empty()) {
        parts << tr("agent: %1").arg(QString::fromStdString(s.controller));
    } else if (s.sessions > 0) {
        parts << tr("%n client(s)", "", static_cast<int>(s.sessions));
    }
    if (a.recording) {
        parts << tr("REC %1 (%2 frames, %3 checkpoints)")
                     .arg(QString::fromStdString(a.record_name))
                     .arg(a.record_frames)
                     .arg(a.record_checkpoints);
    }
    const bool route_recent =
        a.route_state == "running" ||
        std::chrono::steady_clock::now() - a.route_changed < std::chrono::seconds{30};
    if (!a.route.empty() && !a.route_state.empty() && route_recent) {
        parts << tr("route %1 %2/%3 %4")
                     .arg(QString::fromStdString(a.route))
                     .arg(a.route_step)
                     .arg(a.route_total)
                     .arg(QString::fromStdString(a.route_state));
    }
    if (active) {
        parts << tr("last: %1").arg(QString::fromStdString(a.last_tool));
    }
    mcp_status_label->setText(parts.join(QStringLiteral(" · ")));
    mcp_status_label->setStyleSheet(a.recording ? QStringLiteral("color: #e05555;")
                                    : active    ? QStringLiteral("color: #4aa3ff;")
                                                : QString{});
    QString tip = tr("MCP server %1\nClients: %2\nWrites: %3\nControl: %4\nTool calls: %5")
                      .arg(QString::fromStdString(s.url))
                      .arg(s.sessions)
                      .arg(s.writes ? tr("allowed") : tr("off"))
                      .arg(s.controller.empty() ? tr("free") : QString::fromStdString(s.controller))
                      .arg(a.tool_calls);
    if (idle_s >= 0) {
        tip +=
            tr("\nLast call: %1 (%2 s ago)").arg(QString::fromStdString(a.last_tool)).arg(idle_s);
    }
    if (!a.route_detail.empty()) {
        tip += QStringLiteral("\n") + QString::fromStdString(a.route_detail);
    }
    tip += tr("\nDashboard: %1").arg(QString::fromStdString(s.url.substr(0, s.url.size() - 3)));
    tip.replace(QLatin1Char('<'), QStringLiteral("\u2039"));
    mcp_status_label->setToolTip(tip);
}
#endif

MainWindow::~MainWindow() {
    if (nup_cancel) {
        nup_cancel->store(true);
    }
    nup_watcher.waitForFinished();
#ifdef YUZU_ENABLE_MCP
    mcp_server.reset();
    mcp_host.reset();
#endif
#ifdef __APPLE__
    AllowOSSleep();
#endif

    if (render_window->parent() == nullptr) {
        delete render_window;
    }

#ifdef __unix__
    ::close(sig_interrupt_fds[0]);
    ::close(sig_interrupt_fds[1]);
#endif
}

void MainWindow::AmiiboSettingsShowDialog(const Core::Frontend::CabinetParameters& parameters,
                                          std::shared_ptr<Service::NFC::NfcDevice> nfp_device) {
    cabinet_applet =
        new QtAmiiboSettingsDialog(this, parameters, input_subsystem.get(), nfp_device);
    SCOPE_EXIT {
        cabinet_applet->deleteLater();
        cabinet_applet = nullptr;
    };

    cabinet_applet->setWindowFlags(Qt::Dialog | Qt::CustomizeWindowHint | Qt::WindowStaysOnTopHint |
                                   Qt::WindowTitleHint | Qt::WindowSystemMenuHint);
    cabinet_applet->setWindowModality(Qt::WindowModal);

    if (cabinet_applet->exec() == QDialog::Rejected) {
        emit AmiiboSettingsFinished(false, {});
        return;
    }

    emit AmiiboSettingsFinished(true, cabinet_applet->GetName());
}

void MainWindow::AmiiboSettingsRequestExit() {
    if (cabinet_applet) {
        cabinet_applet->reject();
    }
}

void MainWindow::ControllerSelectorReconfigureControllers(
    const Core::Frontend::ControllerParameters& parameters) {
    controller_applet =
        new QtControllerSelectorDialog(this, parameters, input_subsystem.get(), *QtCommon::system);
    SCOPE_EXIT {
        controller_applet->deleteLater();
        controller_applet = nullptr;
    };

    controller_applet->setWindowFlags(Qt::Dialog | Qt::CustomizeWindowHint |
                                      Qt::WindowStaysOnTopHint | Qt::WindowTitleHint |
                                      Qt::WindowSystemMenuHint);
    controller_applet->setWindowModality(Qt::WindowModal);
    bool is_success = controller_applet->exec() != QDialog::Rejected;

    QtCommon::system->HIDCore().DisableAllControllerConfiguration();
    QtCommon::system->ApplySettings();
    config->SaveAllValues();

    UpdateStatusButtons();

    emit ControllerSelectorReconfigureFinished(is_success);
}

void MainWindow::ControllerSelectorRequestExit() {
    if (controller_applet) {
        controller_applet->reject();
    }
}

void MainWindow::ProfileSelectorSelectProfile(
    const Core::Frontend::ProfileSelectParameters& parameters) {
    profile_select_applet = new QtProfileSelectionDialog(*QtCommon::system, this, parameters);
    SCOPE_EXIT {
        profile_select_applet->deleteLater();
        profile_select_applet = nullptr;
    };

    profile_select_applet->setWindowFlags(Qt::Dialog | Qt::CustomizeWindowHint |
                                          Qt::WindowStaysOnTopHint | Qt::WindowTitleHint |
                                          Qt::WindowSystemMenuHint | Qt::WindowCloseButtonHint);
    profile_select_applet->setWindowModality(Qt::WindowModal);
    if (profile_select_applet->exec() == QDialog::Rejected) {
        emit ProfileSelectorFinishedSelection(std::nullopt);
        return;
    }

    const auto uuid = QtCommon::system->GetProfileManager().GetUser(
        static_cast<std::size_t>(profile_select_applet->GetIndex()));
    if (!uuid.has_value()) {
        emit ProfileSelectorFinishedSelection(std::nullopt);
        return;
    }

    emit ProfileSelectorFinishedSelection(uuid);
}

void MainWindow::ProfileSelectorRequestExit() {
    if (profile_select_applet) {
        profile_select_applet->reject();
    }
}

void MainWindow::SoftwareKeyboardInitialize(
    bool is_inline, Core::Frontend::KeyboardInitializeParameters initialize_parameters) {
    if (software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is already initialized!");
        return;
    }

    software_keyboard = new QtSoftwareKeyboardDialog(render_window, *QtCommon::system, is_inline,
                                                     std::move(initialize_parameters));

    if (is_inline) {
        connect(
            software_keyboard, &QtSoftwareKeyboardDialog::SubmitInlineText, this,
            [this](Service::AM::Frontend::SwkbdReplyType reply_type, std::u16string submitted_text,
                   s32 cursor_position) {
                emit SoftwareKeyboardSubmitInlineText(reply_type, submitted_text, cursor_position);
            },
            Qt::QueuedConnection);
    } else {
        connect(
            software_keyboard, &QtSoftwareKeyboardDialog::SubmitNormalText, this,
            [this](Service::AM::Frontend::SwkbdResult result, std::u16string submitted_text,
                   bool confirmed) {
                emit SoftwareKeyboardSubmitNormalText(result, submitted_text, confirmed);
            },
            Qt::QueuedConnection);
    }
}

void MainWindow::SoftwareKeyboardShowNormal() {
    if (!software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is not initialized!");
        return;
    }

    const auto layout = render_window->GetFramebufferLayout();

    const auto x = layout.screen.left;
    const auto y = layout.screen.top;
    const auto w = layout.screen.GetWidth();
    const auto h = layout.screen.GetHeight();
    const auto scale_ratio = devicePixelRatioF();

    software_keyboard->ShowNormalKeyboard(render_window->mapToGlobal(QPoint(x, y) / scale_ratio),
                                          QSize(w, h) / scale_ratio);
}

void MainWindow::SoftwareKeyboardShowTextCheck(
    Service::AM::Frontend::SwkbdTextCheckResult text_check_result,
    std::u16string text_check_message) {
    if (!software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is not initialized!");
        return;
    }

    software_keyboard->ShowTextCheckDialog(text_check_result, text_check_message);
}

void MainWindow::SoftwareKeyboardShowInline(
    Core::Frontend::InlineAppearParameters appear_parameters) {
    if (!software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is not initialized!");
        return;
    }

    const auto layout = render_window->GetFramebufferLayout();

    const auto x =
        static_cast<int>(layout.screen.left + (0.5f * layout.screen.GetWidth() *
                                               ((2.0f * appear_parameters.key_top_translate_x) +
                                                (1.0f - appear_parameters.key_top_scale_x))));
    const auto y =
        static_cast<int>(layout.screen.top + (layout.screen.GetHeight() *
                                              ((2.0f * appear_parameters.key_top_translate_y) +
                                               (1.0f - appear_parameters.key_top_scale_y))));
    const auto w = static_cast<int>(layout.screen.GetWidth() * appear_parameters.key_top_scale_x);
    const auto h = static_cast<int>(layout.screen.GetHeight() * appear_parameters.key_top_scale_y);
    const auto scale_ratio = devicePixelRatioF();

    software_keyboard->ShowInlineKeyboard(std::move(appear_parameters),
                                          render_window->mapToGlobal(QPoint(x, y) / scale_ratio),
                                          QSize(w, h) / scale_ratio);
}

void MainWindow::SoftwareKeyboardHideInline() {
    if (!software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is not initialized!");
        return;
    }

    software_keyboard->HideInlineKeyboard();
}

void MainWindow::SoftwareKeyboardInlineTextChanged(
    Core::Frontend::InlineTextParameters text_parameters) {
    if (!software_keyboard) {
        LOG_ERROR(Frontend, "The software keyboard is not initialized!");
        return;
    }

    software_keyboard->InlineTextChanged(std::move(text_parameters));
}

void MainWindow::SoftwareKeyboardExit() {
    if (!software_keyboard) {
        return;
    }

    software_keyboard->ExitKeyboard();

    software_keyboard = nullptr;
}

void MainWindow::WebBrowserOpenWebPage(const std::string& main_url,
                                       const std::string& additional_args, bool is_local) {
#ifdef YUZU_USE_QT_WEB_ENGINE

    if (Settings::values.disable_web_applet || Settings::values.enable_raw_input) {
        emit WebBrowserClosed(Service::AM::Frontend::WebExitReason::WindowClosed,
                              "http://localhost/");
        return;
    }

    web_applet = new QtNXWebEngineView(this, *QtCommon::system, input_subsystem.get());

    ui->action_Pause->setEnabled(false);
    ui->action_Restart->setEnabled(false);
    ui->action_Stop->setEnabled(false);

    {
        QProgressDialog loading_progress(this);
        loading_progress.setLabelText(tr("Loading Web Applet..."));
        loading_progress.setRange(0, 3);
        loading_progress.setValue(0);

        if (is_local && !Common::FS::Exists(main_url)) {
            loading_progress.show();

            auto future = QtConcurrent::run([this] { emit WebBrowserExtractOfflineRomFS(); });

            while (!future.isFinished()) {
                QCoreApplication::processEvents();

                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        loading_progress.setValue(1);

        if (is_local) {
            web_applet->LoadLocalWebPage(main_url, additional_args);
        } else {
            web_applet->LoadExternalWebPage(main_url, additional_args);
        }

        if (render_window->IsLoadingComplete()) {
            render_window->hide();
        }

        const auto layout = render_window->GetFramebufferLayout();
        const auto scale_ratio = devicePixelRatioF();
        web_applet->resize(layout.screen.GetWidth() / scale_ratio,
                           layout.screen.GetHeight() / scale_ratio);
        web_applet->move(layout.screen.left / scale_ratio,
                         (layout.screen.top / scale_ratio) + ui->menubar->height());
        web_applet->setZoomFactor(static_cast<qreal>(layout.screen.GetWidth() / scale_ratio) /
                                  static_cast<qreal>(Layout::ScreenUndocked::Width));

        web_applet->setFocus();
        web_applet->show();

        loading_progress.setValue(2);

        QCoreApplication::processEvents();

        loading_progress.setValue(3);
    }

    bool exit_check = false;

    QAction* exit_action = new QAction(tr("Disable Web Applet"), this);
    connect(exit_action, &QAction::triggered, this, [this] {
        const auto result = QMessageBox::warning(
            this, tr("Disable Web Applet"),
            tr("Disabling the web applet can lead to undefined behavior and should only be used "
               "with Super Mario 3D All-Stars. Are you sure you want to disable the web "
               "applet?\n(This can be re-enabled in the Debug settings.)"),
            QMessageBox::Yes | QMessageBox::No);
        if (result == QMessageBox::Yes) {
            Settings::values.disable_web_applet = true;
            web_applet->SetFinished(true);
        }
    });
    ui->menubar->addAction(exit_action);

    while (!web_applet->IsFinished()) {
        QCoreApplication::processEvents();

        if (!exit_check) {
            web_applet->page()->runJavaScript(
                QStringLiteral("end_applet;"), [&](const QVariant& variant) {
                    exit_check = false;
                    if (variant.toBool()) {
                        web_applet->SetFinished(true);
                        web_applet->SetExitReason(
                            Service::AM::Frontend::WebExitReason::EndButtonPressed);
                    }
                });

            exit_check = true;
        }

        if (web_applet->GetCurrentURL().contains(QStringLiteral("localhost"))) {
            if (!web_applet->IsFinished()) {
                web_applet->SetFinished(true);
                web_applet->SetExitReason(Service::AM::Frontend::WebExitReason::CallbackURL);
            }

            web_applet->SetLastURL(web_applet->GetCurrentURL().toStdString());
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    const auto exit_reason = web_applet->GetExitReason();
    const auto last_url = web_applet->GetLastURL();

    web_applet->hide();

    render_window->setFocus();

    if (render_window->IsLoadingComplete()) {
        render_window->show();
    }

    ui->action_Pause->setEnabled(true);
    ui->action_Restart->setEnabled(true);
    ui->action_Stop->setEnabled(true);

    ui->menubar->removeAction(exit_action);

    QCoreApplication::processEvents();

    emit WebBrowserClosed(exit_reason, last_url);

#else

    emit WebBrowserClosed(Service::AM::Frontend::WebExitReason::WindowClosed, "http://localhost/");

#endif
}

void MainWindow::WebBrowserRequestExit() {
#ifdef YUZU_USE_QT_WEB_ENGINE
    if (web_applet) {
        web_applet->SetExitReason(Service::AM::Frontend::WebExitReason::ExitRequested);
        web_applet->SetFinished(true);
    }
#endif
}

void MainWindow::InitializeWidgets() {
    render_window = new GRenderWindow(this, input_subsystem);
    render_window->hide();

    game_list = new GameList(QtCommon::vfs, QtCommon::provider.get(), *play_time_manager,
                             *QtCommon::system, this);
    ui->horizontalLayout->addWidget(game_list);

    game_list_placeholder = new GameListPlaceholder(this);
    ui->horizontalLayout->addWidget(game_list_placeholder);
    game_list_placeholder->setVisible(false);

    loading_screen = new LoadingScreen(this);
    loading_screen->hide();
    ui->horizontalLayout->addWidget(loading_screen);
    connect(loading_screen, &LoadingScreen::Hidden, this, [&] {
        loading_screen->Clear();
        if (emulation_running) {
            render_window->show();
            render_window->setFocus();
        }
    });

    multiplayer_state = new MultiplayerState(this, game_list->GetModel(), ui->action_Leave_Room,
                                             ui->action_Show_Room, *QtCommon::system);
    multiplayer_state->setVisible(false);

    message_label = new QLabel();
    message_label->setFrameStyle(QFrame::NoFrame);
    message_label->setContentsMargins(4, 0, 4, 0);
    message_label->setAlignment(Qt::AlignLeft);
    statusBar()->addPermanentWidget(message_label, 1);

    shader_building_label = new QLabel();
    shader_building_label->setToolTip(tr("The amount of shaders currently being built"));
    res_scale_label = new QLabel();
    res_scale_label->setToolTip(tr("The current selected resolution scaling multiplier."));
    emu_speed_label = new QLabel();
    emu_speed_label->setToolTip(
        tr("Current emulation speed. Values higher or lower than 100% "
           "indicate emulation is running faster or slower than a Switch."));
    game_fps_label = new QLabel();
    game_fps_label->setToolTip(tr("How many frames per second the game is currently displaying. "
                                  "This will vary from game to game and scene to scene."));
    session_timer_label = new QLabel();
    session_timer_label->setToolTip(tr("Elapsed time since the game started, including pauses."));
    emu_frametime_label = new QLabel();
    emu_frametime_label->setToolTip(
        tr("Time taken to emulate a Switch frame, not counting framelimiting or v-sync. For "
           "full-speed emulation this should be at most 16.67 ms."));

    for (auto& label : {shader_building_label, res_scale_label, emu_speed_label, game_fps_label,
                        session_timer_label, emu_frametime_label}) {
        label->setVisible(false);
        label->setFrameStyle(QFrame::NoFrame);
        label->setContentsMargins(4, 0, 4, 0);
        statusBar()->addPermanentWidget(label);
    }

    firmware_label = new QLabel();
    firmware_label->setObjectName(QStringLiteral("FirmwareLabel"));
    firmware_label->setVisible(false);
    firmware_label->setContentsMargins(4, 0, 4, 0);
    firmware_label->setFocusPolicy(Qt::NoFocus);
    statusBar()->addPermanentWidget(firmware_label);

    statusBar()->addPermanentWidget(multiplayer_state->GetStatusText(), 0);
    statusBar()->addPermanentWidget(multiplayer_state->GetStatusIcon(), 0);

#ifdef YUZU_ENABLE_MCP
    mcp_status_label = new QLabel();
    mcp_status_label->setObjectName(QStringLiteral("McpStatusLabel"));
    mcp_status_label->setTextFormat(Qt::PlainText);
    mcp_status_label->setFocusPolicy(Qt::NoFocus);
    mcp_status_label->setContentsMargins(4, 0, 4, 0);
    statusBar()->insertPermanentWidget(0, mcp_status_label);
#endif

    tas_label = new QLabel();
    tas_label->setObjectName(QStringLiteral("TASlabel"));
    tas_label->setFocusPolicy(Qt::NoFocus);
    statusBar()->insertPermanentWidget(0, tas_label);

    savestate_slot_label = new QLabel();
    savestate_slot_label->setObjectName(QStringLiteral("SaveStateSlotLabel"));
    savestate_slot_label->setFocusPolicy(Qt::NoFocus);
    savestate_slot_label->setContentsMargins(4, 0, 4, 0);
    savestate_slot_label->setToolTip(tr("Current save state slot"));
    statusBar()->insertPermanentWidget(0, savestate_slot_label);
    UpdateSaveStateSlotLabel();

    volume_popup = new QWidget(this);
    volume_popup->setWindowFlags(Qt::FramelessWindowHint | Qt::NoDropShadowWindowHint | Qt::Popup);
    volume_popup->setLayout(new QVBoxLayout());
    volume_popup->setMinimumWidth(200);

    volume_slider = new QSlider(Qt::Horizontal);
    volume_slider->setObjectName(QStringLiteral("volume_slider"));
    volume_slider->setMaximum(200);
    volume_slider->setPageStep(5);
    volume_popup->layout()->addWidget(volume_slider);

    volume_button = new VolumeButton();
    volume_button->setObjectName(QStringLiteral("TogglableStatusBarButton"));
    volume_button->setFocusPolicy(Qt::NoFocus);
    volume_button->setCheckable(true);
    UpdateVolumeUI();
    connect(volume_slider, &QSlider::valueChanged, this, [this](int percentage) {
        Settings::values.audio_muted = false;
        const auto volume = static_cast<u8>(percentage);
        Settings::values.volume.SetValue(volume);
        UpdateVolumeUI();
    });
    connect(volume_button, &QPushButton::clicked, this, [&] {
        UpdateVolumeUI();
        volume_popup->setVisible(!volume_popup->isVisible());
        QRect rect = volume_button->geometry();
        QPoint bottomLeft = statusBar()->mapToGlobal(rect.topLeft());
        bottomLeft.setY(bottomLeft.y() - volume_popup->geometry().height());
        volume_popup->setGeometry(QRect(bottomLeft, QSize(rect.width(), rect.height())));
    });
    volume_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(volume_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;
                context_menu.addAction(
                    Settings::values.audio_muted ? tr("Unmute") : tr("Mute"), [this] {
                        Settings::values.audio_muted = !Settings::values.audio_muted;
                        UpdateVolumeUI();
                    });

                context_menu.addAction(tr("Reset Volume"), [this] {
                    Settings::values.volume.SetValue(100);
                    UpdateVolumeUI();
                });

                context_menu.exec(volume_button->mapToGlobal(menu_location));
                volume_button->repaint();
            });
    connect(volume_button, &VolumeButton::VolumeChanged, this, &MainWindow::UpdateVolumeUI);

    statusBar()->insertPermanentWidget(0, volume_button);

#ifdef HAS_RESHADE
    post_shader_status_button = new QPushButton();
    post_shader_status_button->setObjectName(QStringLiteral("TogglableStatusBarButton"));
    post_shader_status_button->setFocusPolicy(Qt::NoFocus);
    post_shader_status_button->setCheckable(true);
    connect(post_shader_status_button, &QPushButton::clicked, this, [this] {
        const bool enabled = Settings::values.post_shader_enabled.GetValue();
        Settings::values.post_shader_enabled.SetValue(!enabled);
        UpdatePostShaderText();
    });
    UpdatePostShaderText();
    post_shader_status_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(post_shader_status_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;

                for (auto const& preset : VideoCore::GetFxPresetCatalog()) {
                    context_menu.addAction(QString::fromStdString(preset.name),
                                           [this, name = preset.name] {
                                               VideoCore::ApplyFxPreset(name);
                                               Settings::values.post_shader_enabled.SetValue(true);
                                               UpdatePostShaderText();
                                           });
                }

                context_menu.addSeparator();
                context_menu.addAction(tr("Configure Effects..."), this,
                                       &MainWindow::OnPostProcessingShaders);

                context_menu.exec(post_shader_status_button->mapToGlobal(menu_location));
                post_shader_status_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, post_shader_status_button);
#endif

    aa_status_button = new QPushButton();
    aa_status_button->setObjectName(QStringLiteral("TogglableStatusBarButton"));
    aa_status_button->setFocusPolicy(Qt::NoFocus);
    connect(aa_status_button, &QPushButton::clicked, [&] {
        auto aa_mode = Settings::values.anti_aliasing.GetValue();
        aa_mode = Settings::AntiAliasing(u32(aa_mode) + 1);
        if (u32(aa_mode) > u32(Settings::EnumMetadata<Settings::AntiAliasing>::GetLast()))
            aa_mode = Settings::EnumMetadata<Settings::AntiAliasing>::GetFirst();
        Settings::values.anti_aliasing.SetValue(aa_mode);
        UpdateAAText();
    });
    aa_status_button->setCheckable(true);
    UpdateAAText();
    aa_status_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(aa_status_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;
                for (auto const& aa_text_pair : ConfigurationShared::anti_aliasing_texts_map) {
                    context_menu.addAction(aa_text_pair.second, [this, aa_text_pair] {
                        Settings::values.anti_aliasing.SetValue(aa_text_pair.first);
                        UpdateAAText();
                    });
                }
                context_menu.exec(aa_status_button->mapToGlobal(menu_location));
                aa_status_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, aa_status_button);

    filter_status_button = new QPushButton();
    filter_status_button->setObjectName(QStringLiteral("TogglableStatusBarButton"));
    filter_status_button->setFocusPolicy(Qt::NoFocus);
    connect(filter_status_button, &QPushButton::clicked, this, &MainWindow::OnToggleAdaptingFilter);
    UpdateFilterText();
    filter_status_button->setCheckable(true);
    filter_status_button->setChecked(true);
    filter_status_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(filter_status_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;
                for (auto const& filter_text_pair : ConfigurationShared::scaling_filter_texts_map) {
                    context_menu.addAction(filter_text_pair.second, [this, filter_text_pair] {
                        Settings::values.scaling_filter.SetValue(filter_text_pair.first);
                        UpdateFilterText();
                    });
                }
                context_menu.exec(filter_status_button->mapToGlobal(menu_location));
                filter_status_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, filter_status_button);

    dock_status_button = new QPushButton();
    dock_status_button->setObjectName(QStringLiteral("DockingStatusBarButton"));
    dock_status_button->setFocusPolicy(Qt::NoFocus);
    connect(dock_status_button, &QPushButton::clicked, this, &MainWindow::OnToggleDockedMode);
    dock_status_button->setCheckable(true);
    UpdateDockedButton();
    dock_status_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(dock_status_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;

                for (auto const& pair : ConfigurationShared::use_docked_mode_texts_map) {
                    context_menu.addAction(pair.second, [this, &pair] {
                        if (pair.first != Settings::values.use_docked_mode.GetValue()) {
                            OnToggleDockedMode();
                        }
                    });
                }
                context_menu.exec(dock_status_button->mapToGlobal(menu_location));
                dock_status_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, dock_status_button);

    graphics_path_button = new QPushButton();
    graphics_path_button->setObjectName(QStringLiteral("TogglableStatusBarButton"));
    graphics_path_button->setCheckable(true);
    graphics_path_button->setFocusPolicy(Qt::NoFocus);
    graphics_path_button->setToolTip(
        tr("Graphics path for Switch 2 games. Takes effect at the next game start."));
    connect(graphics_path_button, &QPushButton::clicked, this, &MainWindow::OnToggleGraphicsPath);
    UpdateGraphicsPathButton();
    graphics_path_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(graphics_path_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;
                for (auto const& pair : ConfigurationShared::graphics_path_texts_map) {
                    context_menu.addAction(pair.second, [this, pair] {
                        Settings::values.graphics_path.SetValue(pair.first);
                        UpdateGraphicsPathButton();
                    });
                }
                context_menu.exec(graphics_path_button->mapToGlobal(menu_location));
                graphics_path_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, graphics_path_button);

    gpu_accuracy_button = new QPushButton();
    gpu_accuracy_button->setObjectName(QStringLiteral("GPUStatusBarButton"));
    gpu_accuracy_button->setCheckable(true);
    gpu_accuracy_button->setFocusPolicy(Qt::NoFocus);
    connect(gpu_accuracy_button, &QPushButton::clicked, this, &MainWindow::OnToggleGpuAccuracy);
    UpdateGPUAccuracyButton();
    gpu_accuracy_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(gpu_accuracy_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;

                for (auto const& gpu_accuracy_pair : ConfigurationShared::gpu_accuracy_texts_map) {
                    context_menu.addAction(gpu_accuracy_pair.second, [this, gpu_accuracy_pair] {
                        Settings::values.gpu_accuracy.SetValue(gpu_accuracy_pair.first);
                        UpdateGPUAccuracyButton();
                    });
                }
                context_menu.exec(gpu_accuracy_button->mapToGlobal(menu_location));
                gpu_accuracy_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, gpu_accuracy_button);

    renderer_status_button = new QPushButton();
    renderer_status_button->setObjectName(QStringLiteral("RendererStatusBarButton"));
    renderer_status_button->setCheckable(true);
    renderer_status_button->setFocusPolicy(Qt::NoFocus);
    connect(renderer_status_button, &QPushButton::clicked, this, &MainWindow::OnToggleGraphicsAPI);
    UpdateAPIText();
    renderer_status_button->setCheckable(true);
    renderer_status_button->setChecked(Settings::values.renderer_backend.GetValue() ==
                                       Settings::RendererBackend::Vulkan);
    renderer_status_button->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(renderer_status_button, &QPushButton::customContextMenuRequested,
            [this](const QPoint& menu_location) {
                QMenu context_menu;

                for (auto const& renderer_backend_pair :
                     ConfigurationShared::renderer_backend_texts_map) {
                    if (renderer_backend_pair.first == Settings::RendererBackend::Null) {
                        continue;
                    }
                    context_menu.addAction(
                        renderer_backend_pair.second, [this, renderer_backend_pair] {
                            Settings::values.renderer_backend.SetValue(renderer_backend_pair.first);
                            UpdateAPIText();
                        });
                }
                context_menu.exec(renderer_status_button->mapToGlobal(menu_location));
                renderer_status_button->repaint();
            });
    statusBar()->insertPermanentWidget(0, renderer_status_button);

    refresh_button = new QPushButton();
    refresh_button->setIcon(QtCommon::Icons::Get(QStringLiteral("view-refresh")));
    refresh_button->setObjectName(QStringLiteral("RefreshButton"));
    refresh_button->setFocusPolicy(Qt::NoFocus);
    connect(refresh_button, &QPushButton::clicked, this, &MainWindow::OnGameListRefresh);

    statusBar()->insertPermanentWidget(0, refresh_button);

    for (auto* layout : statusBar()->findChildren<QHBoxLayout*>()) {
        if (layout->indexOf(refresh_button) != -1) {
            layout->setSpacing(4);
            break;
        }
    }

    statusBar()->setVisible(true);
}

void MainWindow::InitializeDebugWidgets() {
    QMenu* debug_menu = ui->menu_View_Debugging;

    controller_dialog = new ControllerDialog(QtCommon::system->HIDCore(), input_subsystem, this);
    controller_dialog->hide();
    debug_menu->addAction(controller_dialog->toggleViewAction());
}

void MainWindow::InitializeRecentFileMenuActions() {
    for (int i = 0; i < max_recent_files_item; ++i) {
        actions_recent_files[i] = new QAction(this);
        actions_recent_files[i]->setVisible(false);
        connect(actions_recent_files[i], &QAction::triggered, this, &MainWindow::OnMenuRecentFile);

        ui->menu_recent_files->addAction(actions_recent_files[i]);
    }
    ui->menu_recent_files->addSeparator();
    QAction* action_clear_recent_files = new QAction(this);
    action_clear_recent_files->setText(tr("&Clear Recent Files"));
    connect(action_clear_recent_files, &QAction::triggered, this, [this] {
        UISettings::values.recent_files.clear();
        UpdateRecentFiles();
    });
    ui->menu_recent_files->addAction(action_clear_recent_files);

    UpdateRecentFiles();
}

void MainWindow::LinkActionShortcut(QAction* action, const QString& action_name,
                                    const bool tas_allowed) {
    static const auto main_window = std::string("Main Window");
    action->setShortcut(hotkey_registry.GetKeySequence(main_window, action_name.toStdString()));
    action->setShortcutContext(
        hotkey_registry.GetShortcutContext(main_window, action_name.toStdString()));
    action->setAutoRepeat(false);

    this->addAction(action);

    auto* controller =
        QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
    const auto* controller_hotkey =
        hotkey_registry.GetControllerHotkey(main_window, action_name.toStdString(), controller);
    connect(
        controller_hotkey, &ControllerShortcut::Activated, this,
        [action, tas_allowed, this] {
            auto [tas_status, current_tas_frame, total_tas_frames] =
                input_subsystem->GetTas()->GetStatus();
            if (tas_allowed || tas_status == InputCommon::TasInput::TasState::Stopped) {
                action->trigger();
            }
        },
        Qt::QueuedConnection);
}

void MainWindow::InitializeHotkeys() {
    hotkey_registry.LoadHotkeys();

    LinkActionShortcut(ui->action_Load_File, QStringLiteral("Load File"));
    LinkActionShortcut(ui->action_Exit, QStringLiteral("Exit Eglantine"));
    LinkActionShortcut(ui->action_Restart, QStringLiteral("Restart Emulation"));
    LinkActionShortcut(ui->action_Pause, QStringLiteral("Continue/Pause Emulation"));
    LinkActionShortcut(ui->action_Stop, QStringLiteral("Stop Emulation"));
    LinkActionShortcut(ui->action_Prev_Save_Slot, QStringLiteral("Previous Save Slot"));
    LinkActionShortcut(ui->action_Next_Save_Slot, QStringLiteral("Next Save Slot"));
    LinkActionShortcut(ui->action_Show_Filter_Bar, QStringLiteral("Toggle Filter Bar"));
    LinkActionShortcut(ui->action_Show_Status_Bar, QStringLiteral("Toggle Status Bar"));
    LinkActionShortcut(ui->action_Show_Performance_Overlay,
                       QStringLiteral("Toggle Performance Overlay"));
    LinkActionShortcut(ui->action_Fullscreen, QStringLiteral("Fullscreen"));
    LinkActionShortcut(ui->action_Capture_Screenshot, QStringLiteral("Capture Screenshot"));
    LinkActionShortcut(ui->action_Report_a_Bug, QStringLiteral("Report a Bug"));
    LinkActionShortcut(ui->action_TAS_Start, QStringLiteral("TAS Start/Stop"), true);
    LinkActionShortcut(ui->action_TAS_Record, QStringLiteral("TAS Record"), true);
    LinkActionShortcut(ui->action_TAS_Reset, QStringLiteral("TAS Reset"), true);
    LinkActionShortcut(ui->action_View_Lobby, QStringLiteral("Browse Public Game Lobby"));
    LinkActionShortcut(ui->action_Start_Room, QStringLiteral("Create Room"));
    LinkActionShortcut(ui->action_Connect_To_Room, QStringLiteral("Direct Connect to Room"));
    LinkActionShortcut(ui->action_Show_Room, QStringLiteral("Show Current Room"));
    LinkActionShortcut(ui->action_Leave_Room, QStringLiteral("Leave Room"));
    LinkActionShortcut(ui->action_Configure, QStringLiteral("Configure"));
    LinkActionShortcut(ui->action_Configure_Current_Game, QStringLiteral("Configure Current Game"));

    const auto link_savestate_shortcut = [&](QAction* action, const QString& action_name,
                                             QShortcut*& disabled_shortcut) {
        const std::string group = "Main Window";
        const std::string name = action_name.toStdString();
        action->setShortcut(hotkey_registry.GetKeySequence(group, name));
        action->setShortcutContext(hotkey_registry.GetShortcutContext(group, name));
        action->setAutoRepeat(false);
        this->addAction(action);

        disabled_shortcut = hotkey_registry.GetHotkey(group, name, this);
        disabled_shortcut->setContext(Qt::ApplicationShortcut);
        disabled_shortcut->setEnabled(emulation_running && !Core::SaveState::Enabled());
        connect(disabled_shortcut, &QShortcut::activated, this, [this] {
            const QWidget* active = QApplication::activeWindow();
            if (emulation_running && !Core::SaveState::Enabled() &&
                (active == this || active == render_window)) {
                statusBar()->showMessage(SaveStatesDisabledText(), 5000);
            }
        });

        auto* controller =
            QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
        const auto* controller_hotkey = hotkey_registry.GetControllerHotkey(group, name, controller);
        connect(
            controller_hotkey, &ControllerShortcut::Activated, this,
            [action, this] {
                auto [tas_status, current_tas_frame, total_tas_frames] =
                    input_subsystem->GetTas()->GetStatus();
                if (tas_status != InputCommon::TasInput::TasState::Stopped) {
                    return;
                }
                if (action->isEnabled()) {
                    action->trigger();
                } else if (emulation_running && !Core::SaveState::Enabled()) {
                    statusBar()->showMessage(SaveStatesDisabledText(), 5000);
                }
            },
            Qt::QueuedConnection);
    };
    link_savestate_shortcut(ui->action_Save_State, QStringLiteral("Save State"),
                            savestate_disabled_shortcut);
    link_savestate_shortcut(ui->action_Load_State, QStringLiteral("Load State"),
                            loadstate_disabled_shortcut);

    static const QString main_window = QStringLiteral("Main Window");
    const auto connect_shortcut = [&]<typename Fn>(const QString& action_name, const Fn& function) {
        const auto* hotkey =
            hotkey_registry.GetHotkey(main_window.toStdString(), action_name.toStdString(), this);
        auto* controller =
            QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
        const auto* controller_hotkey = hotkey_registry.GetControllerHotkey(
            main_window.toStdString(), action_name.toStdString(), controller);
        connect(hotkey, &QShortcut::activated, this, function);
        connect(controller_hotkey, &ControllerShortcut::Activated, this, function,
                Qt::QueuedConnection);
    };

    connect_shortcut(QStringLiteral("Exit Fullscreen"), [&] {
        if (emulation_running && ui->action_Fullscreen->isChecked()) {
            ui->action_Fullscreen->setChecked(false);
            ToggleFullscreen();
        }
    });
    connect_shortcut(QStringLiteral("Change Adapting Filter"), &MainWindow::OnToggleAdaptingFilter);
    connect_shortcut(QStringLiteral("Change Docked Mode"), &MainWindow::OnToggleDockedMode);
    connect_shortcut(QStringLiteral("Change GPU Mode"), &MainWindow::OnToggleGpuAccuracy);
    connect_shortcut(QStringLiteral("Audio Mute/Unmute"), &MainWindow::OnMute);
    connect_shortcut(QStringLiteral("Audio Volume Down"), &MainWindow::OnDecreaseVolume);
    connect_shortcut(QStringLiteral("Audio Volume Up"), &MainWindow::OnIncreaseVolume);

    connect_shortcut(QStringLiteral("Toggle Framerate Limit"), [this] {
        Settings::ToggleStandardMode();
        SetFPSSuffix();
    });

    connect_shortcut(QStringLiteral("Toggle Turbo Speed"), [this] {
        Settings::ToggleTurboMode();
        SetFPSSuffix();
    });

    connect_shortcut(QStringLiteral("Toggle Slow Speed"), [this] {
        Settings::ToggleSlowMode();
        SetFPSSuffix();
    });

    connect_shortcut(QStringLiteral("Toggle Switch 2 Joy-Con Join/Split"), [this] {
        const QString msg = ToggleSwitch2JoyConJoinSplit(QtCommon::system->HIDCore());
        statusBar()->showMessage(msg, 4000);
    });

    connect_shortcut(QStringLiteral("Toggle Switch 2 PC Mouse Mode"), [this] {
        auto& hub = Common::Input::JoyCon2MouseHub::Instance();
        const bool next = !hub.IsPcCaptureEnabled();
        hub.SetPcCaptureEnabled(next);
        if (render_window != nullptr) {
            if (next) {
                render_window->installEventFilter(render_window);
                render_window->setAttribute(Qt::WA_Hover, true);
            } else {
                render_window->ReleasePcMouseLock();
            }
        }
        statusBar()->showMessage(
            next ? tr("Switch 2 PC Mouse Emulation: Enabled")
                 : tr("Switch 2 PC Mouse Emulation: Paused"),
            3000);
    });

    connect_shortcut(QStringLiteral("Toggle Renderdoc Capture"), [] {
        if (Settings::values.enable_renderdoc_hotkey) {
            QtCommon::system->GetRenderdocAPI().ToggleCapture();
        }
    });
    connect_shortcut(QStringLiteral("Toggle Mouse Panning"), [&] {
        Settings::values.mouse_panning = !Settings::values.mouse_panning;
        if (Settings::values.mouse_panning) {
            render_window->installEventFilter(render_window);
            render_window->setAttribute(Qt::WA_Hover, true);
        }
    });
}

void MainWindow::SetDefaultUIGeometry() {
    const QRect screenRect = QGuiApplication::primaryScreen()->geometry();

    const int w = screenRect.width() * 2 / 3;
    const int h = screenRect.height() * 2 / 3;
    const int x = (screenRect.x() + screenRect.width()) / 2 - w / 2;
    const int y = (screenRect.y() + screenRect.height()) / 2 - h * 53 / 100;

    setGeometry(x, y, w, h);
}

void MainWindow::RestoreUIState() {
    if (!custom_window_decoration) {
        setWindowFlags(windowFlags() & ~Qt::FramelessWindowHint);
    }
    restoreGeometry(UISettings::values.geometry);
    if (isFullScreen()) {
        showNormal();
    }
    restoreState(UISettings::values.state);
    render_window->setWindowFlags(render_window->windowFlags() & ~Qt::FramelessWindowHint);
    render_window->restoreGeometry(UISettings::values.renderwindow_geometry);

    game_list->LoadInterfaceLayout();

    ui->action_Single_Window_Mode->setChecked(UISettings::values.single_window_mode.GetValue());
    ToggleWindowMode();

    ui->action_Fullscreen->setChecked(UISettings::values.fullscreen.GetValue());
    ui->action_Fill_Display_In_Fullscreen->setChecked(
        UISettings::values.fill_display_in_fullscreen.GetValue());

    ui->action_Enable_Overlay_Applet->setChecked(Settings::values.enable_overlay.GetValue());

    ui->action_Show_Filter_Bar->setChecked(UISettings::values.show_filter_bar.GetValue());
    game_list->SetFilterVisible(ui->action_Show_Filter_Bar->isChecked());

    ui->action_Show_Status_Bar->setChecked(UISettings::values.show_status_bar.GetValue());
    statusBar()->setVisible(ui->action_Show_Status_Bar->isChecked());

    ui->action_Show_Performance_Overlay->setChecked(
        UISettings::values.show_perf_overlay.GetValue());
    if (perf_overlay)
        perf_overlay->setVisible(ui->action_Show_Performance_Overlay->isChecked());
    ui->action_Show_Shader_Status_Overlay->setChecked(
        UISettings::values.show_shader_status_overlay.GetValue());
    UpdateShaderStatusOverlay();
    Debugger::ToggleConsole();
}

void MainWindow::OnAppFocusStateChanged(Qt::ApplicationState state) {
    if (state != Qt::ApplicationHidden && state != Qt::ApplicationInactive &&
        state != Qt::ApplicationActive) {
        LOG_DEBUG(Frontend, "ApplicationState unusual flag: {} ", state);
    }
    if (!emulation_running || (savestate_in_progress && !savestate_delete_confirming)) {
        return;
    }
    if (UISettings::values.pause_when_in_background) {
        if (QtCommon::emu_thread->IsRunning() &&
            (state & (Qt::ApplicationHidden | Qt::ApplicationInactive))) {
            auto_paused = true;
            OnPauseGame();
        } else if (!QtCommon::emu_thread->IsRunning() && auto_paused &&
                   (state & Qt::ApplicationActive)) {
            auto_paused = false;
            OnStartGame();
        }
    }
    if (UISettings::values.mute_when_in_background) {
        if (!Settings::values.audio_muted &&
            (state & (Qt::ApplicationHidden | Qt::ApplicationInactive))) {
            Settings::values.audio_muted = true;
            auto_muted = true;
        } else if (auto_muted && (state & Qt::ApplicationActive)) {
            Settings::values.audio_muted = false;
            auto_muted = false;
        }
        UpdateVolumeUI();
    }
}

static std::optional<std::pair<u64, u64>> ParseGuiSaveStateTest(const char* text) {
    if (text == nullptr || text[0] == '\0') {
        return std::nullopt;
    }
    const char* end = text + std::strlen(text);
    const char* colon = std::strchr(text, ':');
    const auto parse = [](const char* first, const char* last, u64& out) {
        const auto [ptr, ec] = std::from_chars(first, last, out);
        return first != last && ec == std::errc{} && ptr == last;
    };
    u64 save_at = 0;
    u64 load_at = 0;
    if (!parse(text, colon != nullptr ? colon : end, save_at) ||
        (colon != nullptr && !parse(colon + 1, end, load_at))) {
        LOG_ERROR(Frontend, "Ignoring invalid EDEN_NX2_GUI_SS_TEST: {}", text);
        return std::nullopt;
    }
    return std::pair{save_at, load_at};
}

void MainWindow::ConnectWidgetEvents() {
    connect(game_list, &GameList::BootGame, this, &MainWindow::BootGameFromList);
    connect(game_list, &GameList::GameChosen, this, &MainWindow::OnGameListLoadFile);
    connect(game_list, &GameList::OpenDirectory, this, &MainWindow::OnGameListOpenDirectory);
    connect(game_list, &GameList::OpenFolderRequested, this, &MainWindow::OnGameListOpenFolder);
    connect(game_list, &GameList::OpenTransferableShaderCacheRequested, this,
            [this](u64 program_id) { QtCommon::Path::OpenShaderCache(program_id, this); });
    connect(game_list, &GameList::RemoveInstalledEntryRequested, this,
            &MainWindow::OnGameListRemoveInstalledEntry);
    connect(game_list, &GameList::RemoveFileRequested, this, &MainWindow::OnGameListRemoveFile);
    connect(game_list, &GameList::RemovePlayTimeRequested, this,
            &MainWindow::OnGameListRemovePlayTimeData);
    connect(game_list, &GameList::SetPlayTimeRequested, this, &MainWindow::OnGameListSetPlayTime);
    connect(game_list, &GameList::DumpRomFSRequested, this, &MainWindow::OnGameListDumpRomFS);
    connect(game_list, &GameList::VerifyIntegrityRequested, this,
            &MainWindow::OnGameListVerifyIntegrity);
    connect(game_list, &GameList::ConvertToNupRequested, this, &MainWindow::OnGameListConvertToNup);
    connect(game_list, &GameList::PrepareShaderWarmRequested, this,
            &MainWindow::OnGameListPrepareShaderWarm);
    connect(game_list, &GameList::DeleteShaderWarmRequested, this,
            &MainWindow::OnGameListDeleteShaderWarm);
    connect(game_list, &GameList::ExtractNupRequested, this, &MainWindow::OnGameListExtractNup);
    connect(game_list, &GameList::ExtractMusicRequested, this, &MainWindow::OnGameListExtractMusic);
    connect(game_list, &GameList::EditNupMetadataRequested, this,
            &MainWindow::OnGameListEditNupMetadata);
#ifdef EGLANTINE_NX_TOOLS
    nx_tools = new NxTools(QtCommon::vfs, this, [this] { return PrepareNxWrite(); });
    connect(nx_tools, &NxTools::RunningChanged, game_list, &GameList::SetNxToolRunning);
    connect(nx_tools, &NxTools::ArchivesChanged, this, &MainWindow::OnGameListRefresh);
    connect(nx_tools, &NxTools::ArchiveWriteFinished, this, [this] {
        nx_write_in_progress = false;
        if (!close_pending) {
            QtCommon::Game::ResetMetadata(false);
            game_list->SetScanEnabled(true);
            game_list->PopulateAsync(UISettings::values.game_dirs);
        }
    });
    connect(game_list, &GameList::ConvertToNxRequested, nx_tools, &NxTools::ConvertToNx);
    connect(game_list, &GameList::ExtractNxRequested, nx_tools, &NxTools::ExtractNx);
    connect(game_list, &GameList::AddToNxRequested, nx_tools, &NxTools::AddToNx);
    connect(game_list, &GameList::RemoveFromNxRequested, nx_tools, &NxTools::RemoveFromNx);
    connect(game_list, &GameList::EditNxMetadataRequested, nx_tools, &NxTools::EditNxMetadata);
#endif
    connect(game_list, &GameList::CopyTIDRequested, this, &MainWindow::OnGameListCopyTID);
    connect(game_list, &GameList::CreateShortcut, this, &MainWindow::OnGameListCreateShortcut);
    connect(game_list, &GameList::AddDirectory, this, &MainWindow::OnGameListAddDirectory);
    connect(game_list_placeholder, &GameListPlaceholder::AddDirectory, this,
            &MainWindow::OnGameListAddDirectory);
    connect(game_list, &GameList::ShowList, this, &MainWindow::OnGameListShowList);
    connect(game_list, &GameList::PopulatingCompleted,
            [this] { multiplayer_state->UpdateGameList(game_list->GetModel()); });
    connect(game_list, &GameList::SaveConfig, this, &MainWindow::OnSaveConfig);
    connect(game_list, &GameList::GameListModeRequested, this, &MainWindow::SetGameListMode);
    connect(game_list, &GameList::ShowGameNameToggleRequested, this,
            &MainWindow::ToggleShowGameName);
    connect(game_list, &GameList::GameIconSizeRequested, this, &MainWindow::SetGameIconSize);

    connect(game_list, &GameList::OpenPerGameGeneralRequested, this,
            &MainWindow::OnGameListOpenPerGameProperties);
    connect(game_list, &GameList::ResetRecommendedSettingsPromptRequested, this,
            [this](u64 program_id) {
                UISettings::values.skipped_recommended_settings.erase(program_id);
                asked_recommended_settings.erase(program_id);
                const bool players_were_global = Settings::values.players.UsingGlobal();
                config->SaveAllValues();
                Settings::values.players.SetGlobal(players_were_global);
            });

    connect(this, &MainWindow::UpdateInstallProgress, this, &MainWindow::IncrementInstallProgress);

    connect(this, &MainWindow::EmulationStarting, this, &MainWindow::SoftwareKeyboardExit);
    connect(this, &MainWindow::EmulationStopping, this, &MainWindow::SoftwareKeyboardExit);

    connect(&status_bar_update_timer, &QTimer::timeout, this, &MainWindow::UpdateStatusBar);
    connect(&savestate_watcher, &QFutureWatcher<Core::SaveState::Result>::finished, this,
            &MainWindow::OnSaveStateTaskFinished);

    if (const auto thresholds = ParseGuiSaveStateTest(std::getenv("EDEN_NX2_GUI_SS_TEST"))) {
        savestate_gui_test = true;
        const u64 save_at = thresholds->first;
        const u64 load_at = thresholds->second;
        struct GuiSaveStateTest {
            enum class Step { WaitSave, WaitSaveResult, WaitLoad, Done };
            Step step = Step::WaitSave;
            std::filesystem::path saved_path;
            u64 saved_program_id = 0;
            u64 saved_stop_count = 0;
        };
        auto test_state = std::make_shared<GuiSaveStateTest>();
        auto* timer = new QTimer(this);
        connect(&savestate_watcher, &QFutureWatcher<Core::SaveState::Result>::finished, this,
                [this, timer, load_at, test_state] {
                    if (test_state->step != GuiSaveStateTest::Step::WaitSaveResult ||
                        !savestate_is_save) {
                        return;
                    }
                    bool saved = false;
                    try {
                        saved = savestate_watcher.result() == Core::SaveState::Result::Success;
                    } catch (...) {
                    }
                    if (saved && load_at != 0) {
                        test_state->saved_path = savestate_active_path;
                        test_state->step = GuiSaveStateTest::Step::WaitLoad;
                    } else {
                        test_state->step = GuiSaveStateTest::Step::Done;
                        timer->stop();
                    }
                });
        connect(timer, &QTimer::timeout, this, [this, timer, save_at, load_at, test_state]() {
            if (!CanRunSaveStateTask()) {
                return;
            }
            const u64 present = Core::g_nx2_present_count.load();
            if (test_state->step == GuiSaveStateTest::Step::WaitSave && present >= save_at) {
                LOG_INFO(Frontend, "GUI save state test: Save State at present {}", present);
                const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
                const u64 stop_count = emulation_stop_count;
                OnSaveState();
                if (savestate_in_progress) {
                    test_state->saved_program_id = program_id;
                    test_state->saved_stop_count = stop_count;
                    test_state->step = GuiSaveStateTest::Step::WaitSaveResult;
                } else {
                    test_state->step = GuiSaveStateTest::Step::Done;
                    timer->stop();
                }
            } else if (test_state->step == GuiSaveStateTest::Step::WaitLoad &&
                       present >= load_at) {
                LOG_INFO(Frontend, "GUI save state test: Load State at present {}", present);
                if (emulation_stop_count != test_state->saved_stop_count ||
                    QtCommon::system->GetApplicationProcessProgramID() !=
                        test_state->saved_program_id) {
                    LOG_ERROR(Frontend,
                              "GUI save state test did not finish: the session changed before "
                              "the load");
                } else {
                    StartSaveStateTask(false, test_state->saved_path,
                                       QtCommon::emu_thread->IsRunning());
                }
                test_state->step = GuiSaveStateTest::Step::Done;
                timer->stop();
            }
        });
        timer->start(50);
    }

    connect(this, &MainWindow::UpdateThemedIcons, multiplayer_state,
            &MultiplayerState::UpdateThemedIcons);
}

void MainWindow::InitializeMenuIcons() {
    const std::initializer_list<std::pair<QAction*, const char*>> icons{
        {ui->action_Install_File_NAND, "hard-drive-download"},
        {ui->action_Load_File, "file-input"},
        {ui->action_Load_Folder, "folder-open"},
        {ui->menu_recent_files->menuAction(), "history"},
        {ui->action_Load_Amiibo, "nfc"},
        {ui->menuOpen_Eden_Folders->menuAction(), "folders"},
        {ui->action_Root_Data_Folder, "folder-root"},
        {ui->action_NAND_Folder, "chip"},
        {ui->action_SDMC_Folder, "sd_card"},
        {ui->action_Mod_Folder, "folder-cog"},
        {ui->action_Log_Folder, "scroll-text"},
        {ui->action_Exit, "log-out"},
        {ui->action_Pause, "pause"},
        {ui->action_Stop, "square"},
        {ui->action_Restart, "rotate-ccw"},
        {ui->action_Save_State, "hard-drive-download"},
        {ui->action_Load_State, "archive-restore"},
        {ui->menu_Save_State_Slot->menuAction(), "layers"},
        {ui->action_Save_State_As, "download"},
        {ui->action_Load_State_From_File, "file-input"},
        {ui->action_Configure, "settings"},
        {ui->action_Configure_Current_Game, "sliders-vertical"},
        {ui->action_Customize_Home_Screen, "customize"},
        {ui->action_Post_Processing_Shaders, "sparkles"},
        {ui->menu_Reset_Window_Size->menuAction(), "scaling"},
        {ui->menu_View_Debugging->menuAction(), "bug"},
        {ui->menu_Game_List_Mode->menuAction(), "layout-list"},
        {ui->menuGame_Icon_Size->menuAction(), "image"},
        {ui->action_Install_Keys, "key-round"},
        {ui->menuInstall_Firmware->menuAction(), "microchip"},
        {ui->action_Firmware_From_Folder, "folder"},
        {ui->action_Firmware_From_ZIP, "file-archive"},
        {ui->action_Verify_installed_contents, "shield-check"},
        {ui->action_Data_Manager, "database"},
        {ui->menu_cabinet_applet->menuAction(), "nfc"},
        {ui->action_Launch_Cabinet_Nickname_Owner, "user-pen"},
        {ui->action_Launch_Cabinet_Eraser, "user-trash"},
        {ui->action_Launch_Cabinet_Restorer, "archive-restore"},
        {ui->action_Launch_Cabinet_Formatter, "eraser"},
        {ui->menu_Applets->menuAction(), "app-window"},
        {ui->action_Launch_QLaunch, "house"},
        {ui->action_Launch_MiiEdit, "smile"},
        {ui->action_Launch_Controller, "gamepad-2"},
        {ui->action_Launch_PhotoViewer, "images"},
        {ui->menu_Create_Shortcuts->menuAction(), "link"},
        {ui->action_Desktop, "monitor"},
        {ui->action_Application_Menu, "layout-grid"},
        {ui->action_Capture_Screenshot, "camera"},
        {ui->menuTAS->menuAction(), "keyboard"},
        {ui->action_TAS_Start, "play"},
        {ui->action_TAS_Record, "circle-dot"},
        {ui->action_TAS_Reset, "rotate-ccw"},
        {ui->action_Configure_Tas, "settings"},
        {ui->action_View_Lobby, "globe"},
        {ui->action_Start_Room, "circle-plus"},
        {ui->action_Connect_To_Room, "plug"},
        {ui->action_Show_Room, "users"},
        {ui->action_Leave_Room, "door-open"},
        {ui->action_Open_Mods_Page, "puzzle"},
        {ui->action_Open_UserHandbook, "book-open"},
        {ui->action_Check_For_Updates, "circle-fading-arrow-up"},
        {ui->action_Version_Manager, "layers"},
        {ui->action_Quick_Start, "sparkles"},
        {ui->action_Report_a_Bug, "bug"},
        {ui->action_Sent_Crash_Reports, "bug"},
        {ui->action_About, "info"},
        {ui->action_Eden_Dependencies, "package"},
        {ui->action_Restore_Previous_Version, "undo-2"},
    };
    for (const auto& [action, name] : icons) {
        action->setIcon(QtCommon::Icons::Get(QString::fromLatin1(name)));
    }
}

void MainWindow::ConnectMenuEvents() {
    const auto connect_menu = [&]<typename Fn>(QAction* action, const Fn& event_fn) {
        connect(action, &QAction::triggered, this, event_fn);
        addAction(action);
        render_window->addAction(action);
    };

    connect_menu(ui->action_Load_File, &MainWindow::OnMenuLoadFile);
    connect_menu(ui->action_Load_Folder, &MainWindow::OnMenuLoadFolder);
    connect_menu(ui->action_Install_File_NAND, &MainWindow::OnMenuInstallToNAND);
    connect_menu(ui->action_Exit, &QMainWindow::close);
    connect_menu(ui->action_Load_Amiibo, &MainWindow::OnLoadAmiibo);

    connect_menu(ui->action_Pause, &MainWindow::OnPauseContinueGame);
    connect_menu(ui->action_Stop, &MainWindow::OnStopGame);
    connect_menu(ui->action_Open_Mods_Page, &MainWindow::OnOpenModsPage);
    connect_menu(ui->action_Open_UserHandbook, &MainWindow::OnOpenUserHandbook);
    connect_menu(ui->action_Restart, &MainWindow::OnRestartGame);
    connect_menu(ui->action_Save_State, &MainWindow::OnSaveState);
    connect_menu(ui->action_Load_State, &MainWindow::OnLoadState);
    connect_menu(ui->action_Save_State_As, &MainWindow::OnSaveStateAs);
    connect_menu(ui->action_Load_State_From_File, &MainWindow::OnLoadStateFromFile);
    connect_menu(ui->action_Prev_Save_Slot, &MainWindow::OnPrevSaveSlot);
    connect_menu(ui->action_Next_Save_Slot, &MainWindow::OnNextSaveSlot);
    connect_menu(ui->action_Delete_Save_Slot, &MainWindow::OnDeleteSaveSlot);

    savestate_slot_group = new QActionGroup(this);
    savestate_slot_group->setExclusive(true);
    for (int slot = 1; slot <= 9; ++slot) {
        QAction* action = ui->menu_Save_State_Slot->addAction(tr("Slot &%1").arg(slot));
        action->setCheckable(true);
        action->setChecked(slot == current_savestate_slot);
        savestate_slot_group->addAction(action);
        savestate_slot_actions[static_cast<std::size_t>(slot - 1)] = action;
        connect(action, &QAction::triggered, this, [this, slot] { SetSaveStateSlot(slot); });
    }
    connect_menu(ui->action_Configure, &MainWindow::OnConfigure);
    connect_menu(ui->action_Configure_Current_Game, &MainWindow::OnConfigurePerGame);

    connect_menu(ui->action_Fullscreen, &MainWindow::ToggleFullscreen);
    connect_menu(ui->action_Fill_Display_In_Fullscreen, [this](bool fill) {
        UISettings::values.fill_display_in_fullscreen = fill;
        if (fullscreen_window) {
            render_window->SetFramebufferFill(fill);
        }
    });
    connect_menu(ui->action_Single_Window_Mode, &MainWindow::ToggleWindowMode);
    connect_menu(ui->action_Show_Filter_Bar, &MainWindow::OnToggleFilterBar);
    connect_menu(ui->action_Show_Status_Bar, &MainWindow::OnToggleStatusBar);
    connect(ui->action_Customize_Home_Screen, &QAction::triggered, this,
            [this] { game_list->ShowCustomizePanel(true); });
    connect_menu(ui->action_Show_Performance_Overlay, &MainWindow::OnTogglePerfOverlay);
    connect_menu(ui->action_Show_Shader_Status_Overlay, &MainWindow::UpdateShaderStatusOverlay);
#ifdef HAS_RESHADE
    connect_menu(ui->action_Post_Processing_Shaders, &MainWindow::OnPostProcessingShaders);
#else
    ui->action_Post_Processing_Shaders->setVisible(false);
#endif

    connect_menu(ui->action_Reset_Window_Size_720, [this] { ResetWindowSizePhysical(1280, 720); });
    connect_menu(ui->action_Reset_Window_Size_900, [this] { ResetWindowSizePhysical(1600, 900); });
    connect_menu(ui->action_Reset_Window_Size_1080, [this] { ResetWindowSizePhysical(1920, 1080); });
    connect_menu(ui->action_Reset_Window_Size_1440, [this] { ResetWindowSizePhysical(2560, 1440); });
    connect_menu(ui->action_Reset_Window_Size_2160, [this] { ResetWindowSizePhysical(3840, 2160); });
    ui->menu_Reset_Window_Size->addActions({ui->action_Reset_Window_Size_720,
                                            ui->action_Reset_Window_Size_900,
                                            ui->action_Reset_Window_Size_1080,
                                            ui->action_Reset_Window_Size_1440,
                                            ui->action_Reset_Window_Size_2160});

    connect_menu(ui->action_Grid_View, &MainWindow::SetGridView);
    connect_menu(ui->action_Tree_View, &MainWindow::SetTreeView);
    connect_menu(ui->action_Carousel_View, &MainWindow::SetCarouselView);

    game_size_actions = new QActionGroup(this);
    game_size_actions->setExclusionPolicy(QActionGroup::ExclusionPolicy::ExclusiveOptional);

    for (size_t i = 0; i < default_game_icon_sizes.size(); i++) {
        const auto size = default_game_icon_sizes[i].first;
        QAction* action = ui->menuGame_Icon_Size->addAction(GetTranslatedGameIconSize(i));
        action->setCheckable(true);
        game_size_actions->addAction(action);

        connect(action, &QAction::triggered, this, [this, size](bool checked) {
            if (checked) {
                SetGameIconSize(size);
            }
        });
    }

    SyncIconSizeActions();

    ui->action_Show_Game_Name->setChecked(UISettings::values.show_game_name.GetValue());
    connect(ui->action_Show_Game_Name, &QAction::triggered, this, &MainWindow::ToggleShowGameName);

    connect(ui->action_View_Lobby, &QAction::triggered, multiplayer_state,
            &MultiplayerState::OnViewLobby);
    connect(ui->action_Start_Room, &QAction::triggered, multiplayer_state,
            &MultiplayerState::OnCreateRoom);
    connect(ui->action_Leave_Room, &QAction::triggered, multiplayer_state,
            &MultiplayerState::OnCloseRoom);
    connect(ui->action_Connect_To_Room, &QAction::triggered, multiplayer_state,
            &MultiplayerState::OnDirectConnectToRoom);
    connect(ui->action_Show_Room, &QAction::triggered, multiplayer_state,
            &MultiplayerState::OnOpenNetworkRoom);
    connect(multiplayer_state, &MultiplayerState::SaveConfig, this, &MainWindow::OnSaveConfig);
    connect(multiplayer_state, &MultiplayerState::RequestProfileConfiguration, this,
            &MainWindow::OnConfigureProfiles);

    connect_menu(ui->action_Launch_PhotoViewer, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::PhotoViewer), std::nullopt);
    });
    connect_menu(ui->action_Launch_MiiEdit, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::MiiEdit), std::nullopt);
    });
    connect_menu(ui->action_Launch_Controller, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Controller), std::nullopt);
    });
    connect_menu(ui->action_Launch_QLaunch, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::QLaunch), std::nullopt);
    });
    connect_menu(ui->action_Launch_Cabinet_Nickname_Owner, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Cabinet),
                             {Service::NFP::CabinetMode::StartNicknameAndOwnerSettings});
    });
    connect_menu(ui->action_Launch_Cabinet_Eraser, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Cabinet),
                             {Service::NFP::CabinetMode::StartGameDataEraser});
    });
    connect_menu(ui->action_Launch_Cabinet_Restorer, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Cabinet),
                             {Service::NFP::CabinetMode::StartRestorer});
    });
    connect_menu(ui->action_Launch_Cabinet_Formatter, [this] {
        LaunchFirmwareApplet(u64(Service::AM::AppletProgramId::Cabinet),
                             {Service::NFP::CabinetMode::StartFormatter});
    });

    connect_menu(ui->action_Desktop, &MainWindow::OnCreateHomeMenuDesktopShortcut);
    connect_menu(ui->action_Application_Menu, &MainWindow::OnCreateHomeMenuApplicationMenuShortcut);
    connect_menu(ui->action_Capture_Screenshot, &MainWindow::OnCaptureScreenshot);

    connect_menu(ui->action_TAS_Start, &MainWindow::OnTasStartStop);
    connect_menu(ui->action_TAS_Record, &MainWindow::OnTasRecord);
    connect_menu(ui->action_TAS_Reset, &MainWindow::OnTasReset);
    connect_menu(ui->action_Configure_Tas, &MainWindow::OnConfigureTas);

    connect_menu(ui->action_Root_Data_Folder, &MainWindow::OnOpenRootDataFolder);
    connect_menu(ui->action_NAND_Folder, &MainWindow::OnOpenNANDFolder);
    connect_menu(ui->action_SDMC_Folder, &MainWindow::OnOpenSDMCFolder);
    connect_menu(ui->action_Mod_Folder, &MainWindow::OnOpenModFolder);
    connect_menu(ui->action_Log_Folder, &MainWindow::OnOpenLogFolder);

    connect_menu(ui->action_Verify_installed_contents, &MainWindow::OnVerifyInstalledContents);
    connect_menu(ui->action_Firmware_From_Folder, &MainWindow::OnInstallFirmware);
    connect_menu(ui->action_Firmware_From_ZIP, &MainWindow::OnInstallFirmwareFromZIP);
    connect_menu(ui->action_Install_Keys, &MainWindow::OnInstallDecryptionKeys);
#ifdef ENABLE_UPDATE_CHECKER
    connect_menu(ui->action_Check_For_Updates, &MainWindow::OnCheckForUpdates);
    connect_menu(ui->action_Version_Manager, &MainWindow::OnVersionManager);
#else
    ui->action_Check_For_Updates->setVisible(false);
    ui->action_Version_Manager->setVisible(false);
#endif
#if defined(ENABLE_UPDATE_CHECKER) && (defined(__linux__) || defined(_WIN32))
    auto* restore_action = ui->action_Restore_Previous_Version;
#ifdef __linux__
    const auto previous_version = [] {
        const std::filesystem::path target{qEnvironmentVariable("APPIMAGE").toStdString()};
        std::error_code ec;
        return !target.empty() &&
                       std::filesystem::is_regular_file(UpdateInstaller::PreviousPath(target), ec)
                   ? target
                   : std::filesystem::path{};
    };
#else
    const auto previous_version = [] {
        const std::filesystem::path backup =
            std::filesystem::path{QCoreApplication::applicationDirPath().toStdWString()} /
            UpdateInstaller::BackupName;
        std::error_code ec;
        const bool has_files = std::filesystem::is_directory(backup, ec) &&
                               std::filesystem::directory_iterator{backup, ec} !=
                                   std::filesystem::directory_iterator{};
        return has_files ? backup : std::filesystem::path{};
    };
#endif
    connect(ui->menu_Help, &QMenu::aboutToShow, restore_action, [restore_action, previous_version] {
        restore_action->setVisible(!previous_version().empty());
    });
    connect(restore_action, &QAction::triggered, this, [this, previous_version] {
        const auto previous = previous_version();
        if (previous.empty()) {
            return;
        }
        const auto answer = QtCommon::Frontend::Question(
            tr("Restore Previous Version"),
            tr("Go back to the version this one replaced? Your settings and data are not "
               "changed."),
            QtCommon::Frontend::Yes | QtCommon::Frontend::No);
        if (answer != QtCommon::Frontend::Yes) {
            return;
        }
#ifdef __linux__
        const UpdateInstaller::Lock lock{UpdateInstaller::LockPath(previous)};
        std::error_code ec;
        if (!lock.Held()) {
            ec = std::make_error_code(std::errc::device_or_resource_busy);
        }
        if (!lock.Held() || !UpdateInstaller::Rollback(previous, ec)) {
            LOG_ERROR(Frontend, "Could not restore the previous version: {}", ec.message());
            QtCommon::Frontend::Critical(tr("Failed to restore"),
                                         tr("Could not restore the previous version: %1")
                                             .arg(QString::fromStdString(ec.message())));
            return;
        }
        LOG_INFO(Frontend, "Restored the previous version of {}", previous.string());
        UpdateDialog::Restart(this, QString::fromStdString(previous.string()));
#else
        UpdateDialog::LaunchInstaller(this, QString::fromStdWString(previous.wstring()));
#endif
    });
#endif
    connect_menu(ui->action_Quick_Start, &MainWindow::OnQuickStart);
    connect_menu(ui->action_Report_a_Bug, &MainWindow::OnReportBug);
    connect_menu(ui->action_Sent_Crash_Reports, &MainWindow::OnSentCrashReports);
    connect_menu(ui->action_About, &MainWindow::OnAbout);
    connect_menu(ui->action_Quick_Start, &MainWindow::OnQuickStart);
    connect_menu(ui->action_Eden_Dependencies, &MainWindow::OnEdenDependencies);
    connect_menu(ui->action_Data_Manager, &MainWindow::OnDataDialog);
}

void MainWindow::UpdateMenuState() {
    const bool is_paused = QtCommon::emu_thread == nullptr || !QtCommon::emu_thread->IsRunning();
    const bool is_firmware_available = CheckFirmwarePresence();

    const std::array running_actions{
        ui->action_Stop,        ui->action_Restart, ui->action_Configure_Current_Game,
        ui->action_Load_Amiibo, ui->action_Pause,
    };

    const std::array applet_actions{
        ui->action_Launch_PhotoViewer,       ui->action_Launch_Cabinet_Nickname_Owner,
        ui->action_Launch_Cabinet_Eraser,    ui->action_Launch_Cabinet_Restorer,
        ui->action_Launch_Cabinet_Formatter, ui->action_Launch_MiiEdit,
        ui->action_Launch_QLaunch,           ui->action_Launch_Controller};

    for (QAction* action : running_actions) {
        action->setEnabled(emulation_running);
    }

    const bool shutting_down =
        close_pending || (QtCommon::system != nullptr && QtCommon::system->IsShuttingDown());
    const bool can_control_running = emulation_running && !savestate_in_progress && !shutting_down;
    const bool savestates_enabled = Core::SaveState::Enabled();
    const bool savestates_off_for_game = emulation_running && !savestates_enabled;
    const bool can_savestate_running = can_control_running && savestates_enabled;
    ui->action_Stop->setEnabled(can_control_running);
    ui->action_Restart->setEnabled(can_control_running);
    ui->action_Pause->setEnabled(can_control_running);
    ui->action_Save_State->setEnabled(can_savestate_running);
    ui->action_Load_State->setEnabled(can_savestate_running);
    ui->action_Save_State_As->setEnabled(can_savestate_running);
    const bool load_file_shutting_down =
        close_pending ||
        (emulation_running && QtCommon::system != nullptr && QtCommon::system->IsShuttingDown());
    ui->action_Load_State_From_File->setEnabled(!savestate_in_progress && !boot_in_progress &&
                                                !savestates_off_for_game &&
                                                !load_file_shutting_down);
    const QString savestate_tip = savestates_off_for_game ? SaveStatesDisabledText() : QString{};
    for (QAction* action : {ui->action_Save_State, ui->action_Load_State,
                            ui->action_Save_State_As, ui->action_Load_State_From_File}) {
        action->setToolTip(savestate_tip);
        action->setStatusTip(savestate_tip);
    }
    ui->menu_Emulation->setToolTipsVisible(savestates_off_for_game);
    if (savestate_disabled_shortcut != nullptr) {
        savestate_disabled_shortcut->setEnabled(savestates_off_for_game);
    }
    if (loadstate_disabled_shortcut != nullptr) {
        loadstate_disabled_shortcut->setEnabled(savestates_off_for_game);
    }
    ui->menu_Save_State_Slot->setEnabled(!savestate_in_progress);
    ui->action_Prev_Save_Slot->setEnabled(!savestate_in_progress);
    ui->action_Next_Save_Slot->setEnabled(!savestate_in_progress);
    UpdateDeleteSaveSlotAction();

    ui->action_Firmware_From_Folder->setEnabled(!emulation_running);
    ui->action_Firmware_From_ZIP->setEnabled(!emulation_running);
    ui->action_Install_Keys->setEnabled(!emulation_running);
    ui->action_Quick_Start->setEnabled(!emulation_running && !boot_in_progress);

    for (QAction* action : applet_actions) {
        action->setEnabled(is_firmware_available && !emulation_running);
    }

    ui->action_Capture_Screenshot->setEnabled(emulation_running && !is_paused);

    if (emulation_running && is_paused) {
        ui->action_Pause->setText(tr("&Continue"));
        ui->action_Pause->setIcon(QtCommon::Icons::Get(QStringLiteral("play")));
    } else {
        ui->action_Pause->setText(tr("&Pause"));
        ui->action_Pause->setIcon(QtCommon::Icons::Get(QStringLiteral("pause")));
    }

    multiplayer_state->UpdateNotificationStatus();
}

void MainWindow::SetupPrepareForSleep() {
#ifdef __unix__
    if (auto bus = QDBusConnection::systemBus(); bus.isConnected()) {
#ifdef __linux__
        const auto dbus_logind_service = QStringLiteral("org.freedesktop.login1");
        const auto dbus_logind_path = QStringLiteral("/org/freedesktop/login1");
        const auto dbus_logind_manager_if = QStringLiteral("org.freedesktop.login1.Manager");
#else
        const auto dbus_logind_service = QStringLiteral("org.freedesktop.ConsoleKit");
        const auto dbus_logind_path = QStringLiteral("/org/freedesktop/ConsoleKit/Manager");
        const auto dbus_logind_manager_if = QStringLiteral("org.freedesktop.ConsoleKit.Manager");
#endif
        const bool success = bus.connect(dbus_logind_service, dbus_logind_path,
                                         dbus_logind_manager_if, QStringLiteral("PrepareForSleep"),
                                         QStringLiteral("b"), this, SLOT(OnPrepareForSleep(bool)));
        if (!success)
            LOG_WARNING(Frontend, "Couldn't register PrepareForSleep signal");
    } else {
        LOG_WARNING(Frontend, "QDBusConnection system bus is not connected");
    }
#endif
}

void MainWindow::OnPrepareForSleep(bool prepare_sleep) {
    if (QtCommon::emu_thread == nullptr || (savestate_in_progress && !savestate_delete_confirming))
        return;

    if (prepare_sleep) {
        if (QtCommon::emu_thread->IsRunning()) {
            auto_paused = true;
            OnPauseGame();
        }
    } else {
        if (!QtCommon::emu_thread->IsRunning() && auto_paused) {
            auto_paused = false;
            OnStartGame();
        }
    }
}

#ifdef __unix__
std::array<int, 3> MainWindow::sig_interrupt_fds{0, 0, 0};
static std::atomic<bool> sig_term_pending{};

void MainWindow::SetupSigInterrupts() {
    if (sig_interrupt_fds[2] == 1) {
        return;
    }
    socketpair(AF_UNIX, SOCK_STREAM, 0, sig_interrupt_fds.data());
    sig_interrupt_fds[2] = 1;

    struct sigaction sa;
    sa.sa_handler = &MainWindow::HandleSigInterrupt;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    sig_interrupt_notifier = new QSocketNotifier(sig_interrupt_fds[1], QSocketNotifier::Read, this);
    connect(sig_interrupt_notifier, &QSocketNotifier::activated, this,
            &MainWindow::OnSigInterruptNotifierActivated);
    connect(this, &MainWindow::SigInterrupt, this, &MainWindow::close);
}

void MainWindow::HandleSigInterrupt(int sig) {
    if (sig == SIGINT) {
        _exit(1);
    }

    if (sig_term_pending.exchange(true)) {
        signal(SIGTERM, SIG_DFL);
        ::raise(SIGTERM);
        return;
    }

    char a = 1;
    int ret = write(sig_interrupt_fds[0], &a, sizeof(a));
    (void)ret;
}

void MainWindow::OnSigInterruptNotifierActivated() {
    sig_interrupt_notifier->setEnabled(false);

    char a;
    int ret = read(sig_interrupt_fds[1], &a, sizeof(a));
    (void)ret;
    sig_term_pending = false;

    sig_interrupt_notifier->setEnabled(true);

    emit SigInterrupt();
}
#endif

void MainWindow::PreventOSSleep() {
#ifdef _WIN32
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
#elif defined(__APPLE__)
    if (sleep_assertion_id == 0) {
        sleep_assertion_id = MacOS::PreventSleep();
    }
#else
    SDL_DisableScreenSaver();
#endif
}

void MainWindow::AllowOSSleep() {
#ifdef _WIN32
    SetThreadExecutionState(ES_CONTINUOUS);
#elif defined(__APPLE__)
    if (sleep_assertion_id != 0) {
        MacOS::AllowSleep(sleep_assertion_id);
        sleep_assertion_id = 0;
    }
#else
    SDL_EnableScreenSaver();
#endif
}

bool MainWindow::LoadROM(const QString& filename, Service::AM::FrontendAppletParameters params,
                         const std::optional<std::filesystem::path>& pending_savestate,
                         bool strict_savestate) {
    if (QtCommon::emu_thread != nullptr)
        ShutdownGame();

    if (!render_window->InitRenderTarget()) {
        last_load_failure_reason = "video_core";
        return false;
    }

    QtCommon::system->SetFilesystem(QtCommon::vfs);

    if (params.launch_type == Service::AM::LaunchType::FrontendInitiated)
        QtCommon::system->GetUserChannel().clear();

    QtCommon::system->SetFrontendAppletSet({
        std::make_unique<QtAmiiboSettings>(*this),
        (Settings::values.controller_applet_mode.GetValue() == Settings::AppletMode::Disabled)
            ? nullptr
            : std::make_unique<QtControllerSelector>(*this),
        std::make_unique<QtErrorDisplay>(*this),
        nullptr,
        nullptr,
        nullptr,
        std::make_unique<QtProfileSelector>(*this),
        std::make_unique<QtSoftwareKeyboard>(*this),
        std::make_unique<QtWebBrowser>(*this),
        nullptr,
    });


    if (!QtCommon::Content::CheckGameFirmware(params.program_id)) {
        last_load_failure_reason = "system_files";
        return false;
    }

    fresh_savestate_token.reset();
    fresh_savestate_fatal_pending = false;
    if (pending_savestate.has_value()) {
        fresh_savestate_token = std::make_shared<int>(0);
        Core::SaveState::PrepareFreshBootLoad(*QtCommon::system, *pending_savestate);
        QtCommon::system->RegisterFreshProcessHook(
            [this, token = fresh_savestate_token, path = *pending_savestate,
             strict = strict_savestate](Core::System& system) {
                const auto result = Core::SaveState::LoadIntoFreshProcess(system, path);
                using HookResult = Core::System::FreshProcessHookResult;
                QMetaObject::invokeMethod(
                    this,
                    [this, token, result, strict] { OnFreshSavestateLoaded(token, result, strict); },
                    Qt::QueuedConnection);
                if (result == Core::SaveState::Result::ApplyFailed ||
                    (strict && result != Core::SaveState::Result::Success)) {
                    LOG_CRITICAL(Frontend, "Save state fresh-boot load {}: {}; stopping emulation",
                                 Common::FS::PathToUTF8String(path),
                                 Core::SaveState::ResultToString(result));
                    return HookResult::Failed;
                }
                LOG_INFO(Frontend, "Save state fresh-boot load {}: {}",
                         Common::FS::PathToUTF8String(path),
                         Core::SaveState::ResultToString(result));
                return result == Core::SaveState::Result::Success ? HookResult::Applied
                                                                  : HookResult::NotApplied;
            });
    } else {
        QtCommon::system->RegisterFreshProcessHook({});
    }

    const Core::SystemResultStatus result = [&] {
        SCOPE_EXIT {
            if (pending_savestate.has_value()) {
                QtCommon::system->SetFreshBootCodeAslrOffset(std::nullopt);
            }
        };
        return QtCommon::system->Load(*render_window, filename.toStdString(), params);
    }();

    if (result != Core::SystemResultStatus::Success) {
        switch (result) {
        case Core::SystemResultStatus::ErrorSystemFiles:
            last_load_failure_reason = "system_files";
            break;
        case Core::SystemResultStatus::ErrorSharedFont:
            last_load_failure_reason = "shared_font";
            break;
        case Core::SystemResultStatus::ErrorVideoCore:
            last_load_failure_reason = "video_core";
            break;
        case Core::SystemResultStatus::ErrorNotInitialized:
        case Core::SystemResultStatus::ErrorUnknown:
            last_load_failure_reason = "unknown";
            break;
        default:
            break;
        }
        switch (result) {
        case Core::SystemResultStatus::ErrorGetLoader:
            LOG_CRITICAL(Frontend, "Failed to obtain loader for {}!", filename.toStdString());
            QMessageBox::critical(this, tr("Error while loading ROM!"),
                                  tr("The ROM format is not supported."));
            break;
        case Core::SystemResultStatus::ErrorVideoCore:
            QMessageBox::critical(this, tr("An error occurred initializing the video core."),
                                  tr("This is usually caused by outdated GPU drivers. "
                                     "Please see the log for more details. See: "
                                     "<a "
                                     "href='https://docs.eglantine-emu.org/user/"
                                     "HowToAccessLogs'>"
                                     "How to access log files</a>."));
            break;
        default:
            if (result > Core::SystemResultStatus::ErrorLoader) {
                const u16 loader_id = static_cast<u16>(Core::SystemResultStatus::ErrorLoader);
                const u16 error_id = static_cast<u16>(result) - loader_id;
                const std::string error_code = fmt::format("({:04X}-{:04X})", loader_id, error_id);
                LOG_CRITICAL(Frontend, "Failed to load ROM! {}", error_code);

                const auto title =
                    tr("Error while loading ROM! %1", "%1 signifies a numeric error code.")
                        .arg(QString::fromStdString(error_code));
                const auto description =
                    tr("%1<br>Please redump your files or ask on Discord for help.",
                       "%1 signifies an error string.")
                        .arg(QString::fromStdString(
                            GetResultStatusString(static_cast<Loader::ResultStatus>(error_id))));

                QMessageBox::critical(this, title, description);
            } else {
                QMessageBox::critical(
                    this, tr("Error while loading ROM!"),
                    tr("An unknown error occurred. Please see the log for more details."));
            }
            break;
        }
        return false;
    }
    current_game_path = filename;

    return true;
}

bool MainWindow::SelectAndSetCurrentUser(
    const Core::Frontend::ProfileSelectParameters& parameters) {
    QtProfileSelectionDialog dialog(*QtCommon::system, this, parameters);
    dialog.setWindowFlags(Qt::Dialog | Qt::CustomizeWindowHint | Qt::WindowTitleHint |
                          Qt::WindowSystemMenuHint | Qt::WindowCloseButtonHint);
    dialog.setWindowModality(Qt::WindowModal);

    if (dialog.exec() == QDialog::Rejected) {
        return false;
    }

    Settings::values.current_user = dialog.GetIndex();
    return true;
}

void MainWindow::BootGame(const QString& filename, Service::AM::FrontendAppletParameters params,
                          StartGameType type, bool allow_recommended_settings_prompt,
                          std::optional<std::filesystem::path> pending_savestate,
                          bool strict_savestate) {
#ifdef EGLANTINE_NX_TOOLS
    if (nx_write_in_progress) {
        QMessageBox::information(
            this, tr("NX Archive"),
            tr("Wait for the NX file operation to finish before starting a game."));
        return;
    }
#endif
    if (nup_running && filename.toStdString() == nup_source_path) {
        QMessageBox::information(this, tr("Conversion in Progress"),
                                 tr("This game cannot be started while its dump is being "
                                    "converted."));
        return;
    }
    if (shader_warm_dialog && shader_warm_dialog->IsRunning()) {
        QMessageBox::information(this, tr("Pre-compiling Shaders"),
                                 tr("Games cannot be started while shaders are being "
                                    "pre-compiled. Wait for it to finish or cancel it."));
        shader_warm_dialog->raise();
        shader_warm_dialog->activateWindow();
        return;
    }
    if (boot_in_progress || close_pending || savestate_in_progress) {
        return;
    }
    boot_in_progress = true;
    game_list->SetScanEnabled(false);
    QElapsedTimer boot_timer;
    boot_timer.start();
    SCOPE_EXIT {
        boot_in_progress = false;
        UpdateMenuState();
        LOG_INFO(Frontend, "Launch finished: elapsed_ms={} running={}", boot_timer.elapsed(),
                 emulation_running);
        if (!emulation_running && !close_pending) {
            game_list->SetScanEnabled(true);
            game_list->PopulateAsync(UISettings::values.game_dirs);
        }
        if (close_pending) {
            QTimer::singleShot(0, this, &QWidget::close);
        }
    };
    if (emulation_running) {
        ShutdownGame();
    }
    if (close_pending) {
        return;
    }
    LOG_INFO(Frontend, "Eglantine starting...");

    if (params.program_id == 0 ||
        params.program_id > static_cast<u64>(Service::AM::AppletProgramId::MaxProgramId)) {
        StoreRecentFile(filename);
    }

#ifdef EGLANTINE_STREAMLINE
    if (allow_recommended_settings_prompt) {
        const bool rtx = std::ranges::any_of(vk_device_records, [](const auto& record) {
            return record.name.find("NVIDIA") != std::string::npos &&
                   record.name.find("RTX") != std::string::npos;
        });
        OfferNvidiaDlss(this, rtx);
    }
#endif

    UpdateUISettings();
    game_list->SaveInterfaceLayout();
    config->SaveAllValues();

    u64 title_id{0};

    last_filename_booted = filename;

    QtCommon::Content::configureFilesystemProvider(filename.toStdString());
    const auto v_file = Core::GetGameFileFromPath(QtCommon::vfs, filename.toUtf8().constData());
    const auto loader =
        Loader::GetLoader(*QtCommon::system, v_file, params.program_id, params.program_index);

    std::optional<QtConfig> per_game_config;
    game_input_profile_players.clear();
    if (loader != nullptr && loader->ReadProgramId(title_id) == Loader::ResultStatus::Success &&
        type == StartGameType::Normal) {
        const auto file_path =
            std::filesystem::path{Common::U16StringFromBuffer(filename.utf16(), filename.size())};
        const auto config_file_name = title_id == 0
                                          ? Common::FS::PathToUTF8String(file_path.filename())
                                          : fmt::format("{:016X}", title_id);
        per_game_config.emplace(config_file_name, Config::ConfigType::PerGameConfig);
        QtCommon::system->HIDCore().ReloadInputDevices();
        QtCommon::system->ApplySettings();

        const bool players_global = Settings::values.players.UsingGlobal();
        Settings::values.players.SetGlobal(false);
        const auto& players = Settings::values.players.GetValue();
        for (std::size_t p = 0; p < players.size(); ++p) {
            if (!players[p].profile_name.empty()) {
                game_input_profile_players.push_back(p);
            }
        }
        Settings::values.players.SetGlobal(players_global);
    }

    const auto* preset = Settings::FindGamePreset(title_id);
    if (preset != nullptr && allow_recommended_settings_prompt &&
        !UISettings::values.skipped_recommended_settings.contains(title_id) &&
        asked_recommended_settings.insert(title_id).second) {
        RecommendedSettingsDialog dialog(*preset, per_game_config.has_value(),
                                         QtCommon::system->HIDCore(), this);
        const int choice = dialog.exec();
        if (choice == QDialog::Rejected) {
            LOG_INFO(Config, "Recommended settings prompt for {:016X} closed; boot cancelled",
                     title_id);
            asked_recommended_settings.erase(title_id);
            Settings::RestoreGlobalState(QtCommon::system->IsPoweredOn());
            QtCommon::system->HIDCore().ReloadInputDevices();
            return;
        }
        const bool accepted = choice == RecommendedSettingsDialog::Apply;
        const auto selected_keys = dialog.SelectedKeys();
        if (dialog.SkipPrompt()) {
            UISettings::values.skipped_recommended_settings.insert(title_id);
        }
        const bool players_were_global = Settings::values.players.UsingGlobal();
        config->SaveAllValues();
        Settings::values.players.SetGlobal(players_were_global);
        LOG_INFO(Config, "Recommended settings for {:016X} accepted: {} ({} selected)", title_id,
                 accepted, selected_keys.size());
        if (Settings::ApplyGamePreset(Settings::values, title_id, accepted, &selected_keys)) {
            QtCommon::system->ApplySettings();
            Settings::UpdateGPUAccuracy();
            if (dialog.SaveForGame() && per_game_config) {
                per_game_config->SaveAllValues();
            }
            LOG_INFO(Config,
                     "Applied recommended settings for {:016X} after per-game configuration",
                     title_id);
        }
    }

    Settings::LogSettings();

    if (UISettings::values.select_user_on_boot && !user_flag_cmd_line) {
        const Core::Frontend::ProfileSelectParameters parameters{
            .mode = Service::AM::Frontend::UiMode::UserSelector,
            .invalid_uid_list = {},
            .display_options = {},
            .purpose = Service::AM::Frontend::UserSelectionPurpose::General,
        };
        if (SelectAndSetCurrentUser(parameters) == false) {
            return;
        }
    }

    user_flag_cmd_line = false;

    FileSys::VirtualFile prepared_romfs;
    if (loader && loader->GetFileType() == Loader::FileType::DeconstructedRomDirectory) {
        QProgressDialog progress(tr("Preparing game files..."), QString{}, 0, 0, this);
        progress.setWindowModality(Qt::ApplicationModal);
        progress.setWindowFlag(Qt::WindowCloseButtonHint, false);
        progress.setCancelButton(nullptr);
        progress.setMinimumDuration(0);
        QFutureWatcher<FileSys::VirtualFile> watcher;
        QEventLoop loop;
        connect(&watcher, &QFutureWatcher<FileSys::VirtualFile>::finished, &loop,
                &QEventLoop::quit);
        watcher.setFuture(QtConcurrent::run([&loader] {
            FileSys::VirtualFile image;
            loader->ReadRomFS(image);
            return image;
        }));
        progress.show();
        loop.exec();
        try {
            prepared_romfs = watcher.result();
        } catch (const std::exception& error) {
            LOG_ERROR(Frontend, "Loose RomFS preparation failed: {}", error.what());
            QMessageBox::critical(this, tr("Unable to prepare game files"),
                                  tr("Game preparation failed. See the log for details."));
            return;
        }
        if (close_pending) {
            return;
        }
    }

    crash_facts = {};
    crash_facts.in_game = true;
    crash_facts.loading = true;
    crash_facts.program_id = title_id;
    crash_facts.game_title = Common::FS::PathToUTF8String(
        std::filesystem::path{Common::U16StringFromBuffer(filename.utf16(), filename.size())}
            .filename());
    crash_facts.gpu_api =
        std::string{Settings::CanonicalizeEnum(Settings::values.renderer_backend.GetValue())};
    CrashReports::SetSessionContext(crash_facts);
    last_load_failure_reason.clear();
    if (Settings::values.crash_report_offer.GetValue()) {
        Common::CrashRecord::Enable(CrashReports::Directory() / "pending");
    } else {
        Common::CrashRecord::Disable();
    }
    StartFreezeSession();

    QElapsedTimer load_timer;
    load_timer.start();
    if (!LoadROM(filename, params, pending_savestate, strict_savestate)) {
        LOG_ERROR(Frontend, "Core load failed: elapsed_ms={}", load_timer.elapsed());
        if (!last_load_failure_reason.empty() &&
            Settings::values.crash_report_offer.GetValue()) {
            CrashReports::RecordLaunchFailure(crash_facts, last_load_failure_reason);
            Common::CrashRecord::Disable();
            QTimer::singleShot(200, this, &MainWindow::ProcessPendingCrashReports);
        }
        return;
    }
    LOG_INFO(Frontend, "Core load completed: elapsed_ms={}", load_timer.elapsed());

    QtCommon::system->SetShuttingDown(false);
    game_list->setDisabled(true);

    emu_thread_abandoned = false;
    QtCommon::emu_thread = std::make_unique<EmuThread>();
    connect(QtCommon::emu_thread.get(), &QThread::finished, this, &MainWindow::OnEmulationStopped,
            Qt::QueuedConnection);
    emit EmulationStarting();
    QtCommon::emu_thread->start();

    QtCommon::system->RegisterExecuteProgramCallback(
        [this](std::size_t program_index_) { render_window->ExecuteProgram(program_index_); });

    QtCommon::system->RegisterExitCallback([this] { render_window->Exit(); });

    QtCommon::system->RegisterApplicationChangedCallback([this](u64 changed_program_id) {
        if (QtCommon::emu_thread)
            QtCommon::emu_thread->RequestDiskShaderCacheReload(changed_program_id);

        QMetaObject::invokeMethod(
            this, [this, changed_program_id] { this->OnApplicationChanged(changed_program_id); },
            Qt::QueuedConnection);
    });

    connect(render_window, &GRenderWindow::Closed, this, &MainWindow::OnStopGame);
    connect(render_window, &GRenderWindow::MouseActivity, this, &MainWindow::OnMouseActivity);

    connect(QtCommon::emu_thread.get(), &EmuThread::LoadProgress, loading_screen,
            &LoadingScreen::OnLoadProgress, Qt::QueuedConnection);

    connect(
        QtCommon::emu_thread.get(), &EmuThread::ShaderCacheReloadStarted, this,
        [this] {
            loading_screen->Prepare(QtCommon::system->GetAppLoader());
            loading_screen->show();
            render_window->hide();
        },
        Qt::QueuedConnection);

    connect(
        QtCommon::emu_thread.get(), &EmuThread::ShaderCacheReloadFinished, this,
        [this] { loading_screen->OnLoadComplete(); }, Qt::QueuedConnection);

    UpdateStatusButtons();
    if (ui->action_Single_Window_Mode->isChecked()) {
        game_list->hide();
        game_list_placeholder->hide();
    }
    renderer_status_button->setDisabled(true);
    graphics_path_button->setDisabled(true);
    refresh_button->setDisabled(true);
    SetFPSSuffix();

    if (UISettings::values.hide_mouse || Settings::values.mouse_panning) {
        render_window->installEventFilter(render_window);
        render_window->setAttribute(Qt::WA_Hover, true);
    }

    if (UISettings::values.hide_mouse) {
        mouse_hide_timer.start();
    }

    render_window->InitializeCamera();

    std::string title_name;
    std::string title_version;
    const auto res = QtCommon::system->GetGameName(title_name);

    const auto metadata = [title_id] {
        const FileSys::PatchManager pm(title_id, QtCommon::system->GetFileSystemController(),
                                       QtCommon::system->GetContentProvider());
        return pm.GetControlMetadata();
    }();
    if (metadata.first != nullptr) {
        title_version = metadata.first->GetVersionString();
        title_name = metadata.first->GetApplicationName();
    }
    if (res != Loader::ResultStatus::Success || title_name.empty()) {
        title_name = Common::FS::PathToUTF8String(
            std::filesystem::path{Common::U16StringFromBuffer(filename.utf16(), filename.size())}
                .filename());
    }
    const std::string crash_title = title_name;
    const bool is_64bit = QtCommon::system->Kernel().ApplicationProcess()->Is64Bit();
    const auto instruction_set_suffix = is_64bit ? tr("(64-bit)") : tr("(32-bit)");
    title_name = tr("%1 %2", "%1 is the title name. %2 indicates if the title is 64-bit or 32-bit")
                     .arg(QString::fromStdString(title_name), instruction_set_suffix)
                     .toStdString();
    LOG_INFO(Frontend, "Booting game: {:016X} | {} | {}", title_id, title_name, title_version);
    const auto gpu_vendor = QtCommon::system->GPU().Renderer().GetDeviceVendor();
    crash_facts.loading = false;
    crash_facts.program_id = title_id;
    crash_facts.game_title = crash_title;
    crash_facts.game_version = title_version;
    crash_facts.gpu = QtCommon::system->GPU().Renderer().GetDeviceName();
    crash_facts.gpu_driver = QtCommon::system->GPU().Renderer().GetDeviceDriverVersion();
    crash_facts.gpu_api =
        std::string{Settings::CanonicalizeEnum(Settings::values.renderer_backend.GetValue())};
    CrashReports::SetSessionContext(crash_facts);
    UpdateWindowTitle(title_name, title_version, gpu_vendor);

    loading_screen->Prepare(QtCommon::system->GetAppLoader());
    loading_screen->show();

    emulation_running = true;
    session_timer.start();
    UpdateSessionTimer();
    status_bar_update_timer.start(500);
    if (Settings::values.fullscreen_on_launch.GetValue()) {
        ui->action_Fullscreen->setChecked(true);
    }
    if (ui->action_Fullscreen->isChecked()) {
        ShowFullscreen();
    } else if (Settings::CurrentProgramIsSwitch2()) {
        FitWindowToDisplay();
    } else {
        if (Settings::IsDockedMode()) {
            ResetWindowSize1080();
        } else {
            ResetWindowSize720();
        }
    }
    OnStartGame();
}

void MainWindow::OnFreshSavestateLoaded(const std::shared_ptr<int>& token,
                                        Core::SaveState::Result result, bool strict) {
    if (token == nullptr || token != fresh_savestate_token) {
        return;
    }
    fresh_savestate_token.reset();
    const QString msg =
        QString::fromStdString(std::string(Core::SaveState::ResultToString(result)));
    if (result == Core::SaveState::Result::ApplyFailed ||
        (strict && result != Core::SaveState::Result::Success)) {
        fresh_savestate_fatal_pending = true;
        ShutdownAfterFatalFreshLoad();
        QMessageBox::critical(
            this, tr("Error loading save state!"),
            tr("Failed to apply save state: %1\nEmulation cannot continue.").arg(msg));
    } else if (result == Core::SaveState::Result::Success) {
        statusBar()->showMessage(tr("State loaded (%1)").arg(msg), 5000);
    } else {
        statusBar()->showMessage(tr("Save state not applied: %1").arg(msg), 8000);
    }
}

void MainWindow::BootGameFromList(const QString& filename, StartGameType with_config) {
    BootGame(filename, ApplicationAppletParameters(), with_config);
}

bool MainWindow::OnShutdownBegin() {
    if (!emulation_running || savestate_in_progress) {
        return false;
    }

    HideFullscreen();

    AllowOSSleep();

    Settings::values.use_speed_limit.SetValue(true);
    Settings::values.current_speed_mode = Settings::SpeedMode::Standard;

    if (QtCommon::system->IsShuttingDown()) {
        status_bar_update_timer.stop();
        return false;
    }

    if (perf_overlay) {
        perf_overlay->hide();
        perf_overlay->deleteLater();
        perf_overlay = nullptr;
    }

    if (shader_status_overlay) {
        shader_status_overlay->SetStatus({});
        shader_status_overlay->deleteLater();
        shader_status_overlay = nullptr;
    }

    QtCommon::system->SetShuttingDown(true);
    ErrorDisplayRequestExit();
    status_bar_update_timer.stop();
    LOG_INFO(Frontend, "Shutdown requested; waiting for emulation thread");
    discord_rpc->Pause();

    RequestGameExit();
    QtCommon::emu_thread->SetRunning(true);

    emit EmulationStopping();

    int shutdown_time = 1000;

    if (QtCommon::system->DebuggerEnabled()) {
        shutdown_time = 0;
    } else if (QtCommon::system->GetExitLocked()) {
        shutdown_time = 5000;
    }

    shutdown_timer.setSingleShot(true);
    shutdown_timer.start(shutdown_time);
    connect(&shutdown_timer, &QTimer::timeout, this, &MainWindow::OnEmulationStopTimeExpired,
            Qt::UniqueConnection);

    ui->action_Pause->setEnabled(false);
    ui->action_Restart->setEnabled(false);
    ui->action_Stop->setEnabled(false);
    ui->action_Save_State->setEnabled(false);
    ui->action_Load_State->setEnabled(false);
    ui->action_Save_State_As->setEnabled(false);
    ui->action_Load_State_From_File->setEnabled(false);
    ui->action_Delete_Save_Slot->setEnabled(false);

    return true;
}

void MainWindow::OnShutdownBeginDialog() {
    shutdown_dialog =
        new OverlayDialog(this, *QtCommon::system, QString{}, tr("Closing software..."), QString{},
                          QString{}, Qt::AlignHCenter | Qt::AlignVCenter);
    shutdown_dialog->open();
}

void MainWindow::OnEmulationStopTimeExpired() {
    if (QtCommon::emu_thread) {
        QtCommon::emu_thread->ForceStop();
        emu_terminate_timer.setSingleShot(true);
        emu_terminate_timer.start(EmuThreadStopTimeoutMs);
        connect(&emu_terminate_timer, &QTimer::timeout, this, &MainWindow::OnEmulationStopTimeout,
                Qt::UniqueConnection);
    }
}

void MainWindow::OnEmulationStopTimeout() {
    if (!QtCommon::emu_thread || !emulation_running || emu_thread_abandoned) {
        return;
    }

    LOG_WARNING(Frontend,
                "Emulation thread still running {} ms after the stop request; requesting a "
                "cooperative stop",
                EmuThreadStopTimeoutMs);
    QtCommon::system->RequestStop();
    QtCommon::emu_thread->ForceStop();

    if (QtCommon::emu_thread->WaitForStop(std::chrono::milliseconds(EmuThreadAbandonWaitMs))) {
        OnEmulationStopped();
        return;
    }

    AbandonEmulationThread();
}

void MainWindow::AbandonEmulationThread() {
    if (emu_thread_abandoned) {
        return;
    }

    emu_thread_abandoned = true;
    LOG_CRITICAL(Frontend, "Emulation thread still running {} ms after a cooperative stop; "
                           "abandoning it",
                 EmuThreadAbandonWaitMs);
    FinishAbandonedShutdown();
}

void MainWindow::FinishAbandonedShutdown() {
    shutdown_timer.stop();
    emu_terminate_timer.stop();
    status_bar_update_timer.stop();
    emulation_running = false;

    UpdateUISettings();
    game_list->SaveInterfaceLayout();
    UISettings::SaveWindowState();
    hotkey_registry.SaveHotkeys();
    if (config) {
        config->SaveAllValues();
    }

    if (QtCommon::emu_thread) {
        QtCommon::emu_thread.release();
    }

    LOG_CRITICAL(Frontend,
                 "Emulation thread abandoned; saved settings and exiting without emulation "
                 "teardown");
    Common::Log::Stop();
    std::_Exit(EXIT_SUCCESS);
}

void MainWindow::OnEmulationStopped() {
    if (!emulation_running) {
        return;
    }
    ++emulation_stop_count;
    if (emu_thread_abandoned) {
        FinishAbandonedShutdown();
        return;
    }
    if (!QtCommon::emu_thread || !QtCommon::emu_thread->HasStopped()) {
        return;
    }
    queued_guest_requests.clear();
    if (render_window != nullptr) {
        render_window->AdvanceGuestGeneration();
    }
    HideFullscreen();
    shutdown_timer.stop();
    emu_terminate_timer.stop();
    if (QtCommon::emu_thread) {
        QtCommon::emu_thread->disconnect();
        QtCommon::emu_thread->wait();
        QtCommon::emu_thread.reset();
    }

    if (shutdown_dialog) {
        shutdown_dialog->deleteLater();
        shutdown_dialog = nullptr;
    }

    emulation_running = false;
    crash_facts = {};
    Common::CrashRecord::Disable();
    freeze_recorded = false;
    freeze_ever_presented = false;
    ErrorDisplayRequestExit();
    game_input_profile_players.clear();

    discord_rpc->Update();
    Common::FeralGamemode::Stop();

    disconnect(render_window, &GRenderWindow::Closed, this, &MainWindow::OnStopGame);

    UpdateMenuState();

    render_window->hide();
    loading_screen->hide();
    loading_screen->Clear();
    if (game_list->IsEmpty()) {
        game_list_placeholder->show();
    } else {
        game_list->show();
    }
    game_list->SetFilterFocus();
    tas_label->clear();
    input_subsystem->GetTas()->Stop();
    OnTasStateChanged();
    render_window->FinalizeCamera();

    QtCommon::system->GetFrontendAppletHolder().SetCurrentAppletId(Service::AM::AppletId::None);

    QtCommon::system->HIDCore().SetSupportedStyleTag({Core::HID::NpadStyleSet::All});

    render_window->removeEventFilter(render_window);
    render_window->setAttribute(Qt::WA_Hover, false);

    UpdateWindowTitle();

    status_bar_update_timer.stop();
    session_timer.invalidate();
    UpdateSessionTimer();
    shader_building_label->setVisible(false);
    res_scale_label->setVisible(false);
    emu_speed_label->setVisible(false);
    game_fps_label->setVisible(false);
    emu_frametime_label->setVisible(false);
    renderer_status_button->setEnabled(!UISettings::values.has_broken_vulkan);
    graphics_path_button->setEnabled(true);
    refresh_button->setEnabled(true);

    if (!firmware_label->text().isEmpty()) {
        firmware_label->setVisible(true);
    }

    const QString stopped_game_path = current_game_path;
    current_game_path.clear();

    render_window->ReleaseRenderTarget();

    game_list->setEnabled(true);

    Settings::RestoreGlobalState(QtCommon::system->IsPoweredOn());
    QtCommon::system->HIDCore().ReloadInputDevices();
    UpdateStatusButtons();
    LOG_INFO(Frontend, "Emulation cleanup completed");
    if (close_pending) {
        QTimer::singleShot(0, this, &QWidget::close);
    } else if (!boot_in_progress) {
        game_list->SetScanEnabled(true);
        game_list->PopulateAsync(UISettings::values.game_dirs);
        if (!stopped_game_path.isEmpty()) {
            game_list->ShowGameDetailsForPath(stopped_game_path);
        }
    }
}

void MainWindow::ShutdownGame() {
    if (!emulation_running || savestate_in_progress) {
        return;
    }

    play_time_manager->Stop();
    OnShutdownBegin();
    if (!QtCommon::emu_thread || emu_thread_abandoned) {
        return;
    }
    emu_terminate_timer.stop();
    QtCommon::emu_thread->ForceStop();

    if (!QtCommon::emu_thread->WaitForStop(std::chrono::milliseconds(EmuThreadStopTimeoutMs))) {
        LOG_WARNING(Frontend,
                    "Emulation thread still running {} ms after the stop request; requesting a "
                    "cooperative stop",
                    EmuThreadStopTimeoutMs);
        QtCommon::system->RequestStop();
        QtCommon::emu_thread->ForceStop();
        if (!QtCommon::emu_thread->WaitForStop(
                std::chrono::milliseconds(EmuThreadAbandonWaitMs))) {
            AbandonEmulationThread();
            return;
        }
    }
    OnEmulationStopped();
}

void MainWindow::StoreRecentFile(const QString& filename) {
    UISettings::values.recent_files.prepend(filename);
    UISettings::values.recent_files.removeDuplicates();
    while (UISettings::values.recent_files.size() > max_recent_files_item) {
        UISettings::values.recent_files.removeLast();
    }

    UpdateRecentFiles();
}

void MainWindow::UpdateRecentFiles() {
    const int num_recent_files =
        (std::min)(static_cast<int>(UISettings::values.recent_files.size()), max_recent_files_item);

    for (int i = 0; i < num_recent_files; i++) {
        const QString text = QStringLiteral("&%1. %2").arg(i + 1).arg(
            QFileInfo(UISettings::values.recent_files[i]).fileName());
        actions_recent_files[i]->setText(text);
        actions_recent_files[i]->setData(UISettings::values.recent_files[i]);
        actions_recent_files[i]->setToolTip(UISettings::values.recent_files[i]);
        actions_recent_files[i]->setVisible(true);
    }

    for (int j = num_recent_files; j < max_recent_files_item; ++j) {
        actions_recent_files[j]->setVisible(false);
    }

    ui->menu_recent_files->setEnabled(num_recent_files != 0);
}

void MainWindow::OnGameListLoadFile(QString game_path, u64 program_id) {
    auto params = ApplicationAppletParameters();
    params.program_id = program_id;

    BootGame(game_path, params);
}

void MainWindow::OnGameListOpenFolder(u64 program_id, GameListOpenTarget target,
                                      const std::string& game_path) {
    std::filesystem::path path;
    QString open_target;

    const auto [user_save_size, device_save_size] = [&game_path, &program_id] {
        const FileSys::PatchManager pm{program_id, QtCommon::system->GetFileSystemController(),
                                       QtCommon::system->GetContentProvider()};
        const auto control = pm.GetControlMetadata().first;
        if (control != nullptr) {
            return std::make_pair(control->GetDefaultNormalSaveSize(),
                                  control->GetDeviceSaveDataSize());
        } else {
            const auto file = Core::GetGameFileFromPath(QtCommon::vfs, game_path);
            const auto loader = Loader::GetLoader(*QtCommon::system, file);

            FileSys::NACP nacp{};
            loader->ReadControlData(nacp);
            return std::make_pair(nacp.GetDefaultNormalSaveSize(), nacp.GetDeviceSaveDataSize());
        }
    }();

    const bool use_device_save{device_save_size > 0 && user_save_size == 0};

    switch (target) {
    case GameListOpenTarget::SaveData: {
        open_target = tr("Save Data");
        const auto save_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::SaveDir);
        auto vfs_save_dir = QtCommon::vfs->OpenDirectory(Common::FS::PathToUTF8String(save_dir),
                                                         FileSys::OpenMode::Read);

        u128 save_user_id{};
        if (!use_device_save) {
            const auto user_id = GetProfileID();
            if (user_id) {
                save_user_id = user_id->AsU128();
            }
        }

        const auto save_data_path = FileSys::SaveDataFactory::GetFullPath(
            {}, vfs_save_dir, FileSys::SaveDataSpaceId::User, FileSys::SaveDataType::Account,
            program_id, save_user_id, 0);

        path = Common::FS::ConcatPathSafe(save_dir, save_data_path);

        if ((user_save_size > 0 || device_save_size > 0) && !Common::FS::CreateDirs(path)) {
            LOG_ERROR(Frontend, "Unable to create the directories for save data");
        }

        break;
    }
    case GameListOpenTarget::ModData: {
        open_target = tr("Mod Data");
        path = Common::FS::GetEdenPath(Common::FS::EdenPath::LoadDir) /
               fmt::format("{:016X}", program_id);
        break;
    }
    default:
        UNIMPLEMENTED();
        break;
    }

    const QString qpath = QString::fromStdString(Common::FS::PathToUTF8String(path));
    const QDir dir(qpath);
    if (!dir.exists()) {
        QMessageBox::warning(this, tr("Error Opening %1 Folder").arg(open_target),
                             tr("Folder does not exist!"));
        return;
    }
    LOG_INFO(Frontend, "Opening {} path for program_id={:016x}", open_target.toStdString(),
             program_id);
    QDesktopServices::openUrl(QUrl::fromLocalFile(qpath));
}

static bool RomFSRawCopy(size_t total_size, size_t& read_size, QProgressDialog& dialog,
                         const FileSys::VirtualDir& src, const FileSys::VirtualDir& dest,
                         bool full) {
    if (src == nullptr || dest == nullptr || !src->IsReadable() || !dest->IsWritable())
        return false;
    if (dialog.wasCanceled())
        return false;

    std::vector<u8> buffer(CopyBufferSize);
    auto last_timestamp = std::chrono::steady_clock::now();

    const auto QtRawCopy = [&](const FileSys::VirtualFile& src_file,
                               const FileSys::VirtualFile& dest_file) {
        if (src_file == nullptr || dest_file == nullptr) {
            return false;
        }
        if (!dest_file->Resize(src_file->GetSize())) {
            return false;
        }

        for (std::size_t i = 0; i < src_file->GetSize(); i += buffer.size()) {
            if (dialog.wasCanceled()) {
                dest_file->Resize(0);
                return false;
            }

            using namespace std::literals::chrono_literals;
            const auto new_timestamp = std::chrono::steady_clock::now();

            if ((new_timestamp - last_timestamp) > 33ms) {
                last_timestamp = new_timestamp;
                dialog.setValue(
                    static_cast<int>((std::min)(read_size, total_size) * 100 / total_size));
                QCoreApplication::processEvents();
            }

            const auto read = src_file->Read(buffer.data(), buffer.size(), i);
            dest_file->Write(buffer.data(), read, i);

            read_size += read;
        }

        return true;
    };

    if (full) {
        for (const auto& file : src->GetFiles()) {
            const auto out = VfsDirectoryCreateFileWrapper(dest, file->GetName());
            if (!QtRawCopy(file, out))
                return false;
        }
    }

    for (const auto& dir : src->GetSubdirectories()) {
        const auto out = dest->CreateSubdirectory(dir->GetName());
        if (!RomFSRawCopy(total_size, read_size, dialog, dir, out, full))
            return false;
    }

    return true;
}

void MainWindow::OnGameListRemoveInstalledEntry(u64 program_id,
                                                QtCommon::Game::InstalledEntryType type) {
    const QString entry_question = [type] {
        switch (type) {
        case QtCommon::Game::InstalledEntryType::Game:
            return tr("Remove Installed Game Contents?");
        case QtCommon::Game::InstalledEntryType::Update:
            return tr("Remove Installed Game Update?");
        case QtCommon::Game::InstalledEntryType::AddOnContent:
            return tr("Remove Installed Game DLC?");
        default:
            return QStringLiteral("Remove Installed Game <Invalid Type>?");
        }
    }();

    if (!question(this, tr("Remove Entry"), entry_question, QMessageBox::Yes | QMessageBox::No,
                  QMessageBox::No)) {
        return;
    }

    switch (type) {
    case QtCommon::Game::InstalledEntryType::Game:
        QtCommon::Game::RemoveBaseContent(program_id, type);
        [[fallthrough]];
    case QtCommon::Game::InstalledEntryType::Update:
        QtCommon::Game::RemoveUpdateContent(program_id, type);
        if (type != QtCommon::Game::InstalledEntryType::Game) {
            break;
        }
        [[fallthrough]];
    case QtCommon::Game::InstalledEntryType::AddOnContent:
        QtCommon::Game::RemoveAddOnContent(program_id, type);
        break;
    }
    Common::FS::RemoveDirRecursively(Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) /
                                     "game_list");
    game_list->PopulateAsync(UISettings::values.game_dirs);
}

void MainWindow::OnGameListRemoveFile(u64 program_id, QtCommon::Game::GameListRemoveTarget target,
                                      const std::string& game_path) {
    const QString question = [target] {
        switch (target) {
        case QtCommon::Game::GameListRemoveTarget::GlShaderCache:
            return tr("Delete OpenGL Transferable Shader Cache?");
        case QtCommon::Game::GameListRemoveTarget::VkShaderCache:
            return tr("Delete Vulkan Transferable Shader Cache?");
        case QtCommon::Game::GameListRemoveTarget::AllShaderCache:
            return tr("Delete All Transferable Shader Caches?");
        case QtCommon::Game::GameListRemoveTarget::CustomConfiguration:
            return tr("Remove Custom Game Configuration?");
        case QtCommon::Game::GameListRemoveTarget::CacheStorage:
            return tr("Remove Cache Storage?");
        default:
            return QString{};
        }
    }();

    if (!MainWindow::question(this, tr("Remove File"), question, QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No)) {
        return;
    }

    switch (target) {
    case QtCommon::Game::GameListRemoveTarget::VkShaderCache: {
        namespace ShaderWarm = VideoCommon::ShaderWarm;
        std::error_code ec;
        std::filesystem::remove(ShaderWarm::WarmMarkerPath(ShaderWarm::ComputeWarmPath(program_id)),
                                ec);
        VideoCommon::RemovePipelineCacheVersionBackups(
            Common::FS::GetVulkanPipelineCacheDir(
                Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir), program_id) /
            "vulkan.mythos.bin");
        [[fallthrough]];
    }
    case QtCommon::Game::GameListRemoveTarget::GlShaderCache:
        QtCommon::Game::RemoveTransferableShaderCache(program_id, target);
        break;
    case QtCommon::Game::GameListRemoveTarget::AllShaderCache:
        QtCommon::Game::RemoveAllTransferableShaderCaches(program_id);
        break;
    case QtCommon::Game::GameListRemoveTarget::CustomConfiguration:
        QtCommon::Game::RemoveCustomConfiguration(program_id, game_path);
        break;
    case QtCommon::Game::GameListRemoveTarget::CacheStorage:
        QtCommon::Game::RemoveCacheStorage(program_id);
        break;
    }
}

void MainWindow::OnGameListSetPlayTime(u64 program_id) {
    const u64 current_play_time = play_time_manager->GetPlayTime(program_id);

    SetPlayTimeDialog dialog(this, current_play_time);

    if (dialog.exec() == QDialog::Accepted) {
        const u64 total_seconds = dialog.GetTotalSeconds();
        play_time_manager->SetPlayTime(program_id, total_seconds);
        game_list->PopulateAsync(UISettings::values.game_dirs);
    }
}

void MainWindow::OnGameListRemovePlayTimeData(u64 program_id) {
    if (QMessageBox::question(this, tr("Remove Play Time Data"), tr("Reset play time?"),
                              QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No) != QMessageBox::Yes) {
        return;
    }

    play_time_manager->ResetProgramPlayTime(program_id);
    game_list->PopulateAsync(UISettings::values.game_dirs);
}

void MainWindow::OnGameListDumpRomFS(u64 program_id, const std::string& game_path,
                                     DumpRomFSTarget target) {
    const auto failed = [this] {
        QMessageBox::warning(this, tr("RomFS Extraction Failed!"),
                             tr("There was an error copying the RomFS files or the user "
                                "cancelled the operation."));
    };

    const auto loader = Loader::GetLoader(
        *QtCommon::system, QtCommon::vfs->OpenFile(game_path, FileSys::OpenMode::Read));
    if (loader == nullptr) {
        failed();
        return;
    }

    const auto& installed = QtCommon::system->GetContentProvider();

    u64 title_id{};
    FileSys::VirtualFile romfs;
    if (loader->GetFileType() == Loader::FileType::NX) {
        Loader::AppLoader_NX nx_loader{*QtCommon::system,
                                       QtCommon::vfs->OpenFile(game_path, FileSys::OpenMode::Read),
                                       program_id};
        title_id = program_id;
        if (nx_loader.ReadPatchedRomFS(romfs) != Loader::ResultStatus::Success) {
            failed();
            return;
        }
    } else {
        FileSys::VirtualFile packed_update_raw{};
        loader->ReadUpdateRaw(packed_update_raw);

        u8 raw_type{};
        if (!SelectRomFSDumpTarget(installed, program_id, &title_id, &raw_type)) {
            failed();
            return;
        }

        const auto type = static_cast<FileSys::ContentRecordType>(raw_type);
        const auto base_nca = installed.GetEntry(title_id, type);
        if (!base_nca) {
            failed();
            return;
        }

        const FileSys::NCA update_nca{packed_update_raw, nullptr};
        if (type != FileSys::ContentRecordType::Program ||
            update_nca.GetStatus() != Loader::ResultStatus::ErrorMissingBKTRBaseRomFS ||
            update_nca.GetTitleId() != FileSys::GetUpdateTitleID(title_id)) {
            packed_update_raw = {};
        }

        const FileSys::PatchManager pm{title_id, QtCommon::system->GetFileSystemController(),
                                       installed};
        romfs = pm.PatchRomFS(base_nca.get(), base_nca->GetRomFS(), type, packed_update_raw, false);
    }

    const auto dump_dir =
        target == DumpRomFSTarget::Normal
            ? Common::FS::GetEdenPath(Common::FS::EdenPath::DumpDir)
            : Common::FS::GetEdenPath(Common::FS::EdenPath::SDMCDir) / "atmosphere" / "contents";
    const auto romfs_dir = fmt::format("{:016X}/romfs", title_id);

    const auto path = Common::FS::PathToUTF8String(dump_dir / romfs_dir);

    const auto out = VfsFilesystemCreateDirectoryWrapper(path, FileSys::OpenMode::ReadWrite);

    if (out == nullptr) {
        failed();
        QtCommon::vfs->DeleteDirectory(path);
        return;
    }

    bool ok = false;
    const QStringList selections{tr("Full"), tr("Skeleton")};
    const auto res = QInputDialog::getItem(
        this, tr("Select RomFS Dump Mode"),
        tr("Please select the how you would like the RomFS dumped.<br>Full will copy all of the "
           "files into the new directory while <br>skeleton will only create the directory "
           "structure."),
        selections, 0, false, &ok);
    if (!ok) {
        failed();
        QtCommon::vfs->DeleteDirectory(path);
        return;
    }

    const auto extracted = FileSys::ExtractRomFS(romfs);
    if (extracted == nullptr) {
        failed();
        return;
    }

    const auto full = res == selections.constFirst();

    const auto minimum_free_space = romfs->GetSize() + 0x40000000;

    if (full && Common::FS::GetFreeSpaceSize(path) < minimum_free_space) {
        QMessageBox::warning(this, tr("RomFS Extraction Failed!"),
                             tr("There is not enough free space at %1 to extract the RomFS. Please "
                                "free up space or select a different dump directory at "
                                "Emulation > Configure > System > Filesystem > Dump Root")
                                 .arg(QString::fromStdString(path)));
        return;
    }

    QProgressDialog progress(tr("Extracting RomFS..."), tr("Cancel"), 0, 100, this);
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(100);
    progress.setAutoClose(false);
    progress.setAutoReset(false);

    size_t read_size = 0;

    if (RomFSRawCopy(romfs->GetSize(), read_size, progress, extracted, out, full)) {
        progress.close();
        QMessageBox::information(this, tr("RomFS Extraction Succeeded!"),
                                 tr("The operation completed successfully."));
        QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(path)));
    } else {
        progress.close();
        failed();
        QtCommon::vfs->DeleteDirectory(path);
    }
}

void MainWindow::OnGameListVerifyIntegrity(const std::string& game_path) {
    QtCommon::Content::VerifyGameContents(game_path);
}

void MainWindow::OnGameListCopyTID(u64 program_id) {
    QClipboard* clipboard = QGuiApplication::clipboard();
    clipboard->setText(QString::fromStdString(fmt::format("{:016X}", program_id)));
}

void MainWindow::OnGameListCreateShortcut(u64 program_id, const std::string& game_path,
                                          const QtCommon::Game::ShortcutTarget target) {
    std::string arguments = fmt::format("-g \"{:s}\"", game_path);

    QtCommon::Game::CreateShortcut(game_path, program_id, "", target, arguments, true);
}

void MainWindow::OnGameListOpenDirectory(const QString& directory) {
    std::filesystem::path fs_path;
    if (directory == QStringLiteral("SDMC")) {
        fs_path =
            Common::FS::GetEdenPath(Common::FS::EdenPath::SDMCDir) / "Nintendo/Contents/registered";
    } else if (directory == QStringLiteral("UserNAND")) {
        fs_path =
            Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir) / "user/Contents/registered";
    } else if (directory == QStringLiteral("SysNAND")) {
        fs_path =
            Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir) / "system/Contents/registered";
    } else {
        fs_path = directory.toStdString();
    }

    const auto qt_path = QString::fromStdString(Common::FS::PathToUTF8String(fs_path));

    if (!Common::FS::IsDir(fs_path)) {
        QMessageBox::critical(this, tr("Error Opening %1").arg(qt_path),
                              tr("Folder does not exist!"));
        return;
    }

    QDesktopServices::openUrl(QUrl::fromLocalFile(qt_path));
}

void MainWindow::OnGameListAddDirectory() {
    const QString dir_path = QFileDialog::getExistingDirectory(this, tr("Select Directory"));
    if (dir_path.isEmpty()) {
        return;
    }

    UISettings::GameDir game_dir{dir_path.toStdString(), false, true};
    if (!UISettings::values.game_dirs.contains(game_dir)) {
        UISettings::values.game_dirs.append(game_dir);
        game_list->PopulateAsync(UISettings::values.game_dirs);
    } else {
        LOG_WARNING(Frontend, "Selected directory is already in the game list");
    }

    OnSaveConfig();
}

void MainWindow::OnGameListShowList(bool show) {
    if (emulation_running && ui->action_Single_Window_Mode->isChecked())
        return;
    game_list->setVisible(show);
    game_list_placeholder->setVisible(!show);
};

void MainWindow::OnGameListOpenPerGameProperties(const std::string& file) {
    u64 title_id{};
    const auto v_file = Core::GetGameFileFromPath(QtCommon::vfs, file);
    const auto loader = Loader::GetLoader(*QtCommon::system, v_file);

    if (loader == nullptr || loader->ReadProgramId(title_id) != Loader::ResultStatus::Success) {
        QMessageBox::information(this, tr("Properties"),
                                 tr("The game properties could not be loaded."));
        return;
    }

    OpenPerGameConfiguration(title_id, file);
}

void MainWindow::OnMenuLoadFile() {
    if (is_load_file_select_active) {
        return;
    }

    is_load_file_select_active = true;
    const QString extensions =
        QStringLiteral("*.")
            .append(QtCommon::supported_file_extensions.join(QStringLiteral(" *.")))
            .append(QStringLiteral(" main"));
    const QString file_filter = tr("Switch Executable (%1);;All Files (*.*)",
                                   "%1 is an identifier for the Switch executable file extensions.")
                                    .arg(extensions);
    const QString filename = QFileDialog::getOpenFileName(
        this, tr("Load File"), QString::fromStdString(UISettings::values.roms_path), file_filter);
    is_load_file_select_active = false;

    if (filename.isEmpty()) {
        return;
    }

    UISettings::values.roms_path = QFileInfo(filename).path().toStdString();
    BootGame(filename, ApplicationAppletParameters());
}

void MainWindow::OnMenuLoadFolder() {
    const QString dir_path =
        QFileDialog::getExistingDirectory(this, tr("Open Extracted ROM Directory"));

    if (dir_path.isNull()) {
        return;
    }

    const QDir dir{dir_path};
    const QStringList matching_main = dir.entryList({QStringLiteral("main")}, QDir::Files);
    if (matching_main.size() == 1) {
        BootGame(dir.path() + QDir::separator() + matching_main[0], ApplicationAppletParameters());
    } else {
        QMessageBox::warning(this, tr("Invalid Directory Selected"),
                             tr("The directory you have selected does not contain a 'main' file."));
    }
}

void MainWindow::IncrementInstallProgress() {
    install_progress->setValue(install_progress->value() + 1);
}

void MainWindow::OnMenuInstallToNAND() {
    const QString file_filter =
        tr("Installable Switch File (*.nca *.nsp *.nsz *.xci *.xcz);;Nintendo Content Archive "
           "(*.nca);;Nintendo Submission Package (*.nsp *.nsz);;NX Cartridge "
           "Image (*.xci *.xcz)");

    QStringList filenames = QFileDialog::getOpenFileNames(
        this, tr("Install Files"), QString::fromStdString(UISettings::values.roms_path),
        file_filter);

    if (filenames.isEmpty()) {
        return;
    }

    InstallDialog installDialog(this, filenames);
    if (installDialog.exec() == QDialog::Rejected) {
        return;
    }

    const QStringList files = installDialog.GetFiles();

    if (files.isEmpty()) {
        return;
    }

    UISettings::values.roms_path = QFileInfo(filenames[0]).path().toStdString();

    int remaining = filenames.size();

    int total_size = 0;
    for (const QString& file : files) {
        total_size += static_cast<int>(QFile(file).size() / CopyBufferSize);
    }
    if (total_size < 0) {
        LOG_CRITICAL(Frontend, "Attempting to install too many files, aborting.");
        return;
    }

    QStringList new_files{};
    QStringList overwritten_files{};
    QStringList failed_files{};
    bool detected_base_install{};

    ui->action_Install_File_NAND->setEnabled(false);

    install_progress = new QProgressDialog(QString{}, tr("Cancel"), 0, total_size, this);
    install_progress->setWindowFlags(windowFlags() & ~Qt::WindowMaximizeButtonHint);
    install_progress->setAttribute(Qt::WA_DeleteOnClose, true);
    install_progress->setFixedWidth(installDialog.GetMinimumWidth() + 40);
    install_progress->show();

    for (const QString& file : files) {
        install_progress->setWindowTitle(tr("%n file(s) remaining", "", remaining));
        install_progress->setLabelText(
            tr("Installing file \"%1\"...").arg(QFileInfo(file).fileName()));

        QFuture<ContentManager::InstallResult> future;
        ContentManager::InstallResult result;

        if (file.endsWith(QStringLiteral("nsp"), Qt::CaseInsensitive) ||
            file.endsWith(QStringLiteral("nsz"), Qt::CaseInsensitive) ||
            file.endsWith(QStringLiteral("xci"), Qt::CaseInsensitive) ||
            file.endsWith(QStringLiteral("xcz"), Qt::CaseInsensitive)) {
            const auto progress_callback = [this](size_t size, size_t progress) {
                emit UpdateInstallProgress();
                if (install_progress->wasCanceled()) {
                    return true;
                }
                return false;
            };
            future = QtConcurrent::run([&file, progress_callback] {
                return ContentManager::InstallNSP(*QtCommon::system, *QtCommon::vfs,
                                                  file.toStdString(), progress_callback);
            });

            while (!future.isFinished()) {
                QCoreApplication::processEvents();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            result = future.result();

        } else {
            result = InstallNCA(file);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        switch (result) {
        case ContentManager::InstallResult::Success:
            new_files.append(QFileInfo(file).fileName());
            break;
        case ContentManager::InstallResult::Overwrite:
            overwritten_files.append(QFileInfo(file).fileName());
            break;
        case ContentManager::InstallResult::Failure:
            failed_files.append(QFileInfo(file).fileName());
            break;
        case ContentManager::InstallResult::BaseInstallAttempted:
            failed_files.append(QFileInfo(file).fileName());
            detected_base_install = true;
            break;
        }

        --remaining;
    }

    install_progress->close();

    if (detected_base_install) {
        QMessageBox::warning(
            this, tr("Install Results"),
            tr("To avoid possible conflicts, we discourage users from installing base games to the "
               "NAND.\nPlease, only use this feature to install updates and DLC."));
    }

    const QString install_results =
        (new_files.isEmpty() ? QString{}
                             : tr("%n file(s) were newly installed\n", "", new_files.size())) +
        (overwritten_files.isEmpty()
             ? QString{}
             : tr("%n file(s) were overwritten\n", "", overwritten_files.size())) +
        (failed_files.isEmpty() ? QString{}
                                : tr("%n file(s) failed to install\n", "", failed_files.size()));

    QMessageBox::information(this, tr("Install Results"), install_results);
    Common::FS::RemoveDirRecursively(Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) /
                                     "game_list");
    game_list->PopulateAsync(UISettings::values.game_dirs);
    ui->action_Install_File_NAND->setEnabled(true);
}

ContentManager::InstallResult MainWindow::InstallNCA(const QString& filename) {
    const QStringList tt_options{tr("System Application"),
                                 tr("System Archive"),
                                 tr("System Application Update"),
                                 tr("Firmware Package (Type A)"),
                                 tr("Firmware Package (Type B)"),
                                 tr("Game"),
                                 tr("Game Update"),
                                 tr("Game DLC"),
                                 tr("Delta Title")};
    bool ok;
    const auto item = QInputDialog::getItem(
        this, tr("Select NCA Install Type..."),
        tr("Please select the type of title you would like to install this NCA as:\n(In "
           "most instances, the default 'Game' is fine.)"),
        tt_options, 5, false, &ok);

    auto index = tt_options.indexOf(item);
    if (!ok || index == -1) {
        QMessageBox::warning(this, tr("Failed to Install"),
                             tr("The title type you selected for the NCA is invalid."));
        return ContentManager::InstallResult::Failure;
    }

    if (index >= 5) {
        index += static_cast<size_t>(FileSys::TitleType::Application) -
                 static_cast<size_t>(FileSys::TitleType::FirmwarePackageB);
    }

    const bool is_application = index >= static_cast<s32>(FileSys::TitleType::Application);
    const auto& fs_controller = QtCommon::system->GetFileSystemController();
    auto* registered_cache = is_application ? fs_controller.GetUserNANDContents()
                                            : fs_controller.GetSystemNANDContents();

    const auto progress_callback = [this](size_t size, size_t progress) {
        emit UpdateInstallProgress();
        if (install_progress->wasCanceled()) {
            return true;
        }
        return false;
    };
    return ContentManager::InstallNCA(*QtCommon::vfs, filename.toStdString(), *registered_cache,
                                      static_cast<FileSys::TitleType>(index), progress_callback);
}

void MainWindow::OnMenuRecentFile() {
    QAction* action = qobject_cast<QAction*>(sender());
    assert(action);

    const QString filename = action->data().toString();
    if (QFileInfo::exists(filename)) {
        BootGame(filename, ApplicationAppletParameters());
    } else {
        QMessageBox::information(this, tr("File not found"),
                                 tr("File \"%1\" not found").arg(filename));

        UISettings::values.recent_files.removeOne(filename);
        UpdateRecentFiles();
    }
}

void MainWindow::OnStartGame() {
    if (savestate_in_progress && !savestate_delete_confirming) {
        return;
    }
    PreventOSSleep();

    QtCommon::emu_thread->SetRunning(true);

    UpdateMenuState();
    OnTasStateChanged();

    play_time_manager->SetProgramId(QtCommon::system->GetApplicationProcessProgramID());
    play_time_manager->Start();

    discord_rpc->Update();
    Common::FeralGamemode::Start();
}

void MainWindow::OnRestartGame() {
    if (!QtCommon::system->IsPoweredOn() || savestate_in_progress) {
        return;
    }

    if (ConfirmShutdownGame()) {
        if (savestate_in_progress) {
            return;
        }
        const auto current_game = QString(current_game_path);
        ShutdownGame();
        BootGame(current_game, ApplicationAppletParameters());
    }
}

void MainWindow::RestartEmulator() {
    if (close_pending || savestate_in_progress) {
        return;
    }
    OnSaveConfig();
    if (emulation_running && !ConfirmShutdownGame()) {
        return;
    }
    if (savestate_in_progress) {
        return;
    }
    if (emulation_running) {
        ShutdownGame();
    }
    if (!LaunchRestartedInstance()) {
        QMessageBox::warning(
            this, tr("Restart Failed"),
            tr("Could not start a new Eglantine process. Start Eglantine again after closing this "
               "window."));
        return;
    }
    restart_pending = true;
    close();
}

bool MainWindow::LaunchRestartedInstance() {
    const QByteArray appimage = qgetenv("APPIMAGE");
    const QString target = appimage.isEmpty() ? QCoreApplication::applicationFilePath()
                                              : QString::fromLocal8Bit(appimage);
    QProcess process;
#ifdef _WIN32
    process.setProgram(QStringLiteral("cmd.exe"));
    process.setNativeArguments(
        QStringLiteral("/s /c \"ping -n 2 127.0.0.1 > NUL && start \"\" \"%1\"\"")
            .arg(QDir::toNativeSeparators(target)));
    return process.startDetached();
#else
    auto environment = QProcessEnvironment::systemEnvironment();
    const auto app_dir = environment.value(QStringLiteral("APPDIR"));
    if (!app_dir.isEmpty()) {
        for (const auto& key : environment.keys()) {
            const auto value = environment.value(key);
            if (!value.contains(app_dir)) {
                continue;
            }
            QStringList kept;
            for (const auto& entry : value.split(QLatin1Char(':'))) {
                if (!entry.contains(app_dir)) {
                    kept.push_back(entry);
                }
            }
            if (kept.isEmpty()) {
                environment.remove(key);
            } else {
                environment.insert(key, kept.join(QLatin1Char(':')));
            }
        }
    }
    for (const auto& key : {"APPDIR", "APPIMAGE", "ARGV0", "OWD"}) {
        environment.remove(QString::fromLatin1(key));
    }
    process.setProgram(QStringLiteral("/bin/sh"));
    process.setArguments(
        {QStringLiteral("-c"),
         QStringLiteral("i=0; while kill -0 \"$1\" 2>/dev/null && [ \"$i\" -lt 1500 ]; do "
                        "sleep 0.2; i=$((i+1)); done; kill -0 \"$1\" 2>/dev/null && exit 0; "
                        "exec \"$2\""),
         QStringLiteral("sh"), QString::number(QCoreApplication::applicationPid()), target});
    process.setProcessEnvironment(environment);
    return process.startDetached();
#endif
}

void MainWindow::OnPauseGame() {
    QtCommon::emu_thread->SetRunning(false);
    play_time_manager->Stop();
    UpdateMenuState();
    AllowOSSleep();
    Common::FeralGamemode::Stop();
}

void MainWindow::OnPauseContinueGame() {
    if (emulation_running && !savestate_in_progress) {
        if (QtCommon::emu_thread->IsRunning()) {
            OnPauseGame();
        } else {
            OnStartGame();
        }
    }
}

void MainWindow::OnStopGame() {
    if (savestate_in_progress) {
        return;
    }
    if (ConfirmShutdownGame()) {
        if (savestate_in_progress) {
            return;
        }
        play_time_manager->Stop();
        if (OnShutdownBegin()) {
            OnShutdownBeginDialog();
        } else {
            OnEmulationStopped();
        }
    }
}

namespace {

std::filesystem::path SaveStateSlotPath(u64 program_id, int slot) {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "savestates" /
           fmt::format("{:016X}", program_id) / fmt::format("slot{}.egss", slot);
}

std::filesystem::path QPathToFsPath(const QString& filename) {
    return std::filesystem::path{Common::U16StringFromBuffer(filename.utf16(), filename.size())};
}

QString FsPathToQString(const std::filesystem::path& path) {
    return QString::fromStdString(Common::FS::PathToUTF8String(path));
}

QString SaveStateResultQString(Core::SaveState::Result result) {
    return QString::fromStdString(std::string(Core::SaveState::ResultToString(result)));
}

bool ReadSaveStateHeader(const std::filesystem::path& path,
                         Common::SaveState::FileHeader& out_header, QString& out_error) {
    Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read,
                           Common::FS::FileType::BinaryFile};
    if (!file.IsOpen() || !file.ReadObject(out_header)) {
        out_error = SaveStateResultQString(Core::SaveState::Result::IoError);
        return false;
    }
    if (out_header.magic != Common::SaveState::FileHeader::Magic ||
        out_header.format_version != Common::SaveState::FileHeader::CurrentFormatVersion ||
        out_header.header_size != sizeof(Common::SaveState::FileHeader)) {
        out_error = SaveStateResultQString(Core::SaveState::Result::BadFile);
        return false;
    }
    if (!Core::SaveState::AllowAnyBuild() &&
        Common::SaveState::ViewString(out_header.build_revision) != Common::g_scm_rev) {
        out_error = SaveStateResultQString(Core::SaveState::Result::BuildMismatch);
        return false;
    }
    return true;
}

std::filesystem::path PerGameConfigPath(u64 program_id, const QString& game_path) {
    const std::string config_file_name =
        program_id == 0 ? Common::FS::PathToUTF8String(QPathToFsPath(game_path).filename())
                        : fmt::format("{:016X}", program_id);
    return Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "custom" /
           Common::FS::ToU8String(fmt::format("{}.ini", config_file_name));
}

enum class IniLoadResult {
    Ok,
    Missing,
    Error,
};

IniLoadResult LoadIniFile(const std::filesystem::path& path, CSimpleIniA& ini) {
    ini.SetUnicode(true);
    ini.SetSpaces(false);
    FILE* fp = nullptr;
#ifdef _WIN32
    const errno_t err = _wfopen_s(&fp, path.c_str(), L"rb, ccs=UTF-8");
    if (err != 0 || fp == nullptr) {
        if (fp != nullptr) {
            std::fclose(fp);
        }
        return err == ENOENT ? IniLoadResult::Missing : IniLoadResult::Error;
    }
#else
    fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return errno == ENOENT ? IniLoadResult::Missing : IniLoadResult::Error;
    }
#endif
    const SI_Error rc = ini.LoadFile(fp);
    std::fclose(fp);
    return rc >= 0 ? IniLoadResult::Ok : IniLoadResult::Error;
}

bool IsSaveStatesEnabledForGame(u64 program_id, const QString& game_path) {
    const bool global_enabled = Settings::values.save_states.GetValue(true);
    CSimpleIniA ini;
    if (LoadIniFile(PerGameConfigPath(program_id, game_path), ini) != IniLoadResult::Ok) {
        return global_enabled;
    }
    const char* const section = Settings::TranslateCategory(Settings::Category::Core);
    if (ini.GetBoolValue(section, "save_states\\use_global", true)) {
        return global_enabled;
    }
    if (ini.GetBoolValue(section, "save_states\\default", true)) {
        return Settings::values.save_states.GetDefault();
    }
    return ini.GetBoolValue(section, "save_states", Settings::values.save_states.GetDefault());
}

bool EnableSaveStatesForGame(u64 program_id, const QString& game_path) {
    const auto ini_path = PerGameConfigPath(program_id, game_path);
    if (!Common::FS::CreateParentDirs(ini_path)) {
        return false;
    }
    CSimpleIniA ini;
    if (LoadIniFile(ini_path, ini) == IniLoadResult::Error) {
        LOG_ERROR(Frontend, "Failed to read per-game config {}",
                  Common::FS::PathToUTF8String(ini_path));
        return false;
    }
    const char* const section = Settings::TranslateCategory(Settings::Category::Core);
    ini.SetValue(section, "save_states\\use_global", "false");
    ini.SetValue(section, "save_states\\default", "false");
    ini.SetValue(section, "save_states", "true");
    std::string contents;
    if (ini.Save(contents, false) < 0) {
        return false;
    }
    QSaveFile out(FsPathToQString(ini_path));
    if (!out.open(QIODevice::WriteOnly)) {
        return false;
    }
    const qint64 size = static_cast<qint64>(contents.size());
    if (out.write(contents.data(), size) != size) {
        out.cancelWriting();
        return false;
    }
    return out.commit();
}

void SetProgramLaunchParams(Service::AM::FrontendAppletParameters& params, u64 program_id) {
    if (program_id > static_cast<u64>(Service::AM::AppletProgramId::MaxProgramId)) {
        const u64 base_program_id = FileSys::GetBaseTitleID(program_id);
        params.program_id = base_program_id;
        params.program_index = static_cast<s32>(program_id - base_program_id);
    } else {
        params.program_id = program_id;
    }
}

}

void MainWindow::SetSaveStateSlot(int slot) {
    if (savestate_in_progress || slot < 1 || slot > 9) {
        return;
    }
    current_savestate_slot = slot;
    if (QAction* action = savestate_slot_actions[static_cast<std::size_t>(slot - 1)]) {
        action->setChecked(true);
    }
    UpdateSaveStateSlotLabel();
    UpdateDeleteSaveSlotAction();
}

void MainWindow::UpdateSaveStateSlotLabel() {
    if (savestate_slot_label != nullptr) {
        savestate_slot_label->setText(tr("Slot %1").arg(current_savestate_slot));
    }
}

void MainWindow::UpdateDeleteSaveSlotAction() {
    if (ui == nullptr || ui->action_Delete_Save_Slot == nullptr) {
        return;
    }
    bool can_delete = false;
    if (emulation_running && !savestate_in_progress && QtCommon::system != nullptr &&
        QtCommon::system->IsPoweredOn()) {
        const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
        can_delete = Common::FS::Exists(SaveStateSlotPath(program_id, current_savestate_slot));
    }
    ui->action_Delete_Save_Slot->setEnabled(can_delete);
}

QString MainWindow::SaveStatesDisabledText() const {
    return tr("Save states are off for this game. Enable them in Settings > System > Core, "
              "then restart the game.");
}

bool MainWindow::CanRunSaveStateTask() const {
    return emulation_running && QtCommon::emu_thread != nullptr && QtCommon::system != nullptr &&
           QtCommon::system->IsPoweredOn() && !QtCommon::system->IsShuttingDown() &&
           !close_pending && !close_confirming && !emu_thread_abandoned && !savestate_in_progress;
}

bool MainWindow::IsSaveStateSessionCurrent(u64 expected_guest_generation,
                                           u64 expected_stop_count) const {
    return emulation_running && render_window != nullptr &&
           render_window->GuestGeneration() == expected_guest_generation &&
           emulation_stop_count == expected_stop_count && QtCommon::system != nullptr &&
           QtCommon::system->IsPoweredOn() && !QtCommon::system->IsShuttingDown() &&
           !close_pending && !emu_thread_abandoned;
}

void MainWindow::ShutdownAfterFatalFreshLoad() {
    if (!fresh_savestate_fatal_pending) {
        return;
    }
    if (savestate_in_progress) {
        QTimer::singleShot(100, this, &MainWindow::ShutdownAfterFatalFreshLoad);
        return;
    }
    fresh_savestate_fatal_pending = false;
    if (emulation_running) {
        ShutdownGame();
    }
}

void MainWindow::ResumeAfterSaveState(bool was_running) {
    if (fresh_savestate_fatal_pending) {
        ShutdownAfterFatalFreshLoad();
        return;
    }
    if (!emulation_running || QtCommon::emu_thread == nullptr ||
        QtCommon::system->IsShuttingDown() || close_pending) {
        UpdateMenuState();
        return;
    }
    const Qt::ApplicationState app_state = QGuiApplication::applicationState();
    const bool is_inactive =
        (app_state & (Qt::ApplicationHidden | Qt::ApplicationInactive)) != 0;
    if (was_running) {
        if (UISettings::values.pause_when_in_background && is_inactive) {
            auto_paused = true;
            UpdateMenuState();
        } else {
            OnStartGame();
        }
    } else {
        UpdateMenuState();
    }
    OnAppFocusStateChanged(app_state);
}

bool MainWindow::ConfirmBootWithSaveState(u64 program_id, const QString& game_path,
                                          const QString& default_prompt,
                                          std::optional<u64> expected_guest_generation,
                                          std::optional<u64> expected_stop_count) {
    const bool need_enable = !IsSaveStatesEnabledForGame(program_id, game_path);
    const QString prompt =
        need_enable ? tr("Save states are off for this game. Turn them on for this game and "
                         "restart with this state?")
                    : default_prompt;
    if (!question(this, tr("Load Save State"), prompt)) {
        return false;
    }
    if (expected_guest_generation.has_value() && expected_stop_count.has_value() &&
        !IsSaveStateSessionCurrent(*expected_guest_generation, *expected_stop_count)) {
        LOG_INFO(Frontend, "Session changed during save state restart confirmation; aborting");
        return false;
    }
    if (need_enable && !EnableSaveStatesForGame(program_id, game_path)) {
        QMessageBox::warning(this, tr("Load Save State"),
                             tr("Could not save per-game settings for this game."));
        return false;
    }
    return true;
}

void MainWindow::OnPrevSaveSlot() {
    SetSaveStateSlot((current_savestate_slot + 7) % 9 + 1);
}

void MainWindow::OnNextSaveSlot() {
    SetSaveStateSlot(current_savestate_slot % 9 + 1);
}

void MainWindow::OnDeleteSaveSlot() {
    if (!CanRunSaveStateTask()) {
        return;
    }
    const int slot = current_savestate_slot;
    const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
    const auto path = SaveStateSlotPath(program_id, slot);
    if (!Common::FS::Exists(path)) {
        UpdateDeleteSaveSlotAction();
        return;
    }
    const double size_mib = static_cast<double>(Common::FS::GetSize(path)) / (1024.0 * 1024.0);
    savestate_in_progress = true;
    savestate_delete_confirming = true;
    UpdateMenuState();
    const bool confirmed = question(this, tr("Delete Save State"),
                                    tr("Delete save state in slot %1 (%2 MiB)?")
                                        .arg(slot)
                                        .arg(size_mib, 0, 'f', 1));
    savestate_delete_confirming = false;
    if (!confirmed || !emulation_running || QtCommon::system == nullptr ||
        !QtCommon::system->IsPoweredOn() || QtCommon::system->IsShuttingDown() || close_pending ||
        emu_thread_abandoned || QtCommon::system->GetApplicationProcessProgramID() != program_id ||
        current_savestate_slot != slot) {
        savestate_in_progress = false;
        UpdateMenuState();
        ReplayQueuedGuestRequestSoon();
        return;
    }
    const bool removed = Common::FS::RemoveFile(path);
    savestate_in_progress = false;
    UpdateMenuState();
    ReplayQueuedGuestRequestSoon();
    if (removed) {
        statusBar()->showMessage(tr("Deleted save state in slot %1.").arg(slot), 5000);
    } else {
        statusBar()->showMessage(tr("Failed to delete save state in slot %1.").arg(slot), 8000);
    }
}

void MainWindow::OnSaveState() {
    if (!CanRunSaveStateTask()) {
        return;
    }
    if (!Core::SaveState::Enabled()) {
        statusBar()->showMessage(SaveStatesDisabledText(), 5000);
        return;
    }
    const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
    StartSaveStateTask(true, SaveStateSlotPath(program_id, current_savestate_slot),
                       QtCommon::emu_thread->IsRunning());
}

void MainWindow::OnLoadState() {
    if (!CanRunSaveStateTask()) {
        return;
    }
    if (!Core::SaveState::Enabled()) {
        statusBar()->showMessage(SaveStatesDisabledText(), 5000);
        return;
    }
    const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
    const auto path = SaveStateSlotPath(program_id, current_savestate_slot);
    if (!Common::FS::Exists(path)) {
        statusBar()->showMessage(tr("No save state in slot %1.").arg(current_savestate_slot),
                                 5000);
        return;
    }
    StartSaveStateTask(false, path, QtCommon::emu_thread->IsRunning());
}

void MainWindow::OnSaveStateAs() {
    if (!CanRunSaveStateTask()) {
        return;
    }
    if (!Core::SaveState::Enabled()) {
        statusBar()->showMessage(SaveStatesDisabledText(), 5000);
        return;
    }
    const bool was_running = QtCommon::emu_thread->IsRunning();
    savestate_in_progress = true;
    if (was_running) {
        OnPauseGame();
    } else {
        UpdateMenuState();
    }
    const u64 program_id = QtCommon::system->GetApplicationProcessProgramID();
    const auto slot_path = SaveStateSlotPath(program_id, current_savestate_slot);
    const auto initial_path = Common::FS::Exists(slot_path.parent_path())
                                  ? slot_path
                                  : Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) /
                                        slot_path.filename();
    QFileDialog dialog(this, tr("Save State As"), FsPathToQString(initial_path),
                       tr("Eglantine Save State (*.egss)"));
    dialog.setAcceptMode(QFileDialog::AcceptSave);
    dialog.setFileMode(QFileDialog::AnyFile);
    dialog.setDefaultSuffix(QStringLiteral("egss"));
    QString filename;
    if (dialog.exec() == QDialog::Accepted && !dialog.selectedFiles().isEmpty()) {
        filename = dialog.selectedFiles().constFirst();
    }
    const auto release_dialog_reservation = [&] {
        savestate_in_progress = false;
        if (was_running && emulation_running && QtCommon::emu_thread != nullptr &&
            !QtCommon::emu_thread->IsRunning() && !QtCommon::system->IsShuttingDown() &&
            !close_pending) {
            ResumeAfterSaveState(true);
        } else {
            UpdateMenuState();
        }
        ReplayQueuedGuestRequestSoon();
    };
    if (filename.isEmpty()) {
        release_dialog_reservation();
        return;
    }
    if (QFileInfo(filename).suffix().isEmpty()) {
        filename += QStringLiteral(".egss");
        if (QFileInfo::exists(filename) &&
            !question(this, tr("Save State As"),
                      tr("A file named \"%1\" already exists. Replace it?")
                          .arg(QFileInfo(filename).fileName()))) {
            release_dialog_reservation();
            return;
        }
    }
    savestate_in_progress = false;
    StartSaveStateTask(true, QPathToFsPath(filename), was_running);
    if (!savestate_in_progress) {
        UpdateMenuState();
        ReplayQueuedGuestRequestSoon();
    }
}

void MainWindow::OnLoadStateFromFile() {
    if (savestate_in_progress || boot_in_progress || close_pending || close_confirming ||
        emu_thread_abandoned) {
        return;
    }
    const bool is_running_game = emulation_running && QtCommon::emu_thread != nullptr &&
                                 QtCommon::system->IsPoweredOn();
    if (is_running_game) {
        if (QtCommon::system->IsShuttingDown()) {
            return;
        }
        if (!Core::SaveState::Enabled()) {
            statusBar()->showMessage(SaveStatesDisabledText(), 5000);
            return;
        }
    }
    const bool was_running = is_running_game && QtCommon::emu_thread->IsRunning();
    savestate_in_progress = true;
    if (was_running) {
        OnPauseGame();
    } else {
        UpdateMenuState();
    }

    std::filesystem::path initial_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir);
    if (is_running_game) {
        const auto slot_dir =
            SaveStateSlotPath(QtCommon::system->GetApplicationProcessProgramID(),
                              current_savestate_slot)
                .parent_path();
        if (Common::FS::Exists(slot_dir)) {
            initial_dir = slot_dir;
        }
    } else if (const auto savestates_dir = initial_dir / "savestates";
               Common::FS::Exists(savestates_dir)) {
        initial_dir = savestates_dir;
    }

    const QString filename = QFileDialog::getOpenFileName(this, tr("Load Save State From File"),
                                                          FsPathToQString(initial_dir),
                                                          tr("Eglantine Save State (*.egss)"));
    const auto release_dialog_reservation = [&] {
        savestate_in_progress = false;
        if (was_running && emulation_running && QtCommon::emu_thread != nullptr &&
            !QtCommon::emu_thread->IsRunning() && !QtCommon::system->IsShuttingDown() &&
            !close_pending) {
            ResumeAfterSaveState(true);
        } else {
            UpdateMenuState();
        }
        ReplayQueuedGuestRequestSoon();
    };
    if (filename.isEmpty()) {
        release_dialog_reservation();
        return;
    }

    const auto path = QPathToFsPath(filename);
    if (is_running_game) {
        savestate_in_progress = false;
        StartSaveStateTask(false, path, was_running);
        if (!savestate_in_progress) {
            UpdateMenuState();
            ReplayQueuedGuestRequestSoon();
        }
        return;
    }
    if (close_pending || boot_in_progress) {
        savestate_in_progress = false;
        UpdateMenuState();
        return;
    }

    Common::SaveState::FileHeader header{};
    QString error;
    if (!ReadSaveStateHeader(path, header, error)) {
        savestate_in_progress = false;
        UpdateMenuState();
        QMessageBox::warning(this, tr("Load Save State"), error);
        return;
    }
    const QString game_path = game_list->FindGamePathByProgramId(header.program_id);
    if (game_path.isEmpty()) {
        savestate_in_progress = false;
        UpdateMenuState();
        QMessageBox::warning(
            this, tr("Load Save State"),
            tr("Could not find game %1 in the game list.")
                .arg(QStringLiteral("%1")
                         .arg(header.program_id, 16, 16, QLatin1Char('0'))
                         .toUpper()));
        return;
    }
    const bool confirmed = ConfirmBootWithSaveState(
        header.program_id, game_path, tr("Restart the game and load this state?"));
    savestate_in_progress = false;
    UpdateMenuState();
    if (confirmed) {
        auto params = ApplicationAppletParameters();
        SetProgramLaunchParams(params, header.program_id);
        BootGame(game_path, params, StartGameType::Normal, true, path);
    }
}

void MainWindow::StartSaveStateTask(bool is_save, const std::filesystem::path& path,
                                    bool was_running) {
    if (!CanRunSaveStateTask()) {
        return;
    }
    if (is_save && !path.parent_path().empty() && !Common::FS::CreateDirs(path.parent_path())) {
        if (was_running && !QtCommon::emu_thread->IsRunning()) {
            ResumeAfterSaveState(true);
        } else {
            UpdateMenuState();
        }
        statusBar()->showMessage(tr("Save state failed: could not create directory"), 8000);
        return;
    }

    savestate_was_running = was_running;
    savestate_is_save = is_save;
    savestate_active_path = path;

    if (QtCommon::emu_thread->IsRunning()) {
        OnPauseGame();
    }

    savestate_in_progress = true;
    UpdateMenuState();

    const QString busy_text = is_save ? tr("Saving state...") : tr("Loading state...");
    savestate_progress = new QProgressDialog(busy_text, QString{}, 0, 0, this);
    savestate_progress->setWindowTitle(is_save ? tr("Save State") : tr("Load State"));
    savestate_progress->setWindowModality(Qt::NonModal);
    savestate_progress->setWindowFlag(Qt::WindowCloseButtonHint, false);
    savestate_progress->setCancelButton(nullptr);
    savestate_progress->setMinimumDuration(0);
    savestate_progress->setAutoClose(false);
    savestate_progress->setAutoReset(false);
    savestate_progress->show();

    statusBar()->showMessage(busy_text);

    savestate_watcher.setFuture(QtConcurrent::run([is_save, path, window = render_window] {
        if (is_save) {
            return QtCommon::system->WriteSaveState(path);
        }
        const auto result = QtCommon::system->ReadSaveState(path);
        if (result == Core::SaveState::Result::Success) {
            window->AdvanceGuestGeneration();
        }
        return result;
    }));
}

void MainWindow::OnSaveStateTaskFinished() {
    bool loaded = false;
    if (!savestate_is_save) {
        try {
            loaded = savestate_watcher.result() == Core::SaveState::Result::Success;
        } catch (...) {
        }
    }
    FinishSaveStateTask();
    if (loaded && !queued_guest_requests.empty()) {
        LOG_INFO(Frontend, "Dropping {} guest request(s) queued before the loaded state",
                 queued_guest_requests.size());
        queued_guest_requests.clear();
    }
    RunQueuedGuestRequest();
}

void MainWindow::ReplayQueuedGuestRequestSoon() {
    if (!queued_guest_requests.empty()) {
        QTimer::singleShot(0, this, &MainWindow::RunQueuedGuestRequest);
    }
}

void MainWindow::RunQueuedGuestRequest() {
    if (savestate_in_progress || queued_guest_requests.empty()) {
        return;
    }
    const auto requests = std::exchange(queued_guest_requests, {});
    const auto& request = requests.front();
    if (requests.size() > 1) {
        LOG_INFO(Frontend, "Running the first queued guest request; {} later one(s) end with it",
                 requests.size() - 1);
    }
    if (!emulation_running || QtCommon::emu_thread == nullptr ||
        QtCommon::emu_thread->HasStopped() || request.game_path != QString(current_game_path)) {
        return;
    }
    if (request.kind == QueuedGuestRequestKind::Exit) {
        OnExit();
    } else {
        OnExecuteProgram(request.program_index);
    }
}

void MainWindow::ShowSaveStateSaveFailed(const QString& text) {
    statusBar()->showMessage(text, 8000);
    if (savestate_gui_test) {
        return;
    }
    auto* box = new QMessageBox(QMessageBox::Warning, tr("Save state not saved"), text,
                                QMessageBox::Ok, this);
    box->setAttribute(Qt::WA_DeleteOnClose);
    box->open();
}

void MainWindow::FinishSaveStateTask() {
    if (savestate_progress != nullptr) {
        savestate_progress->close();
        savestate_progress->deleteLater();
        savestate_progress = nullptr;
    }

    const Core::SaveState::Result thrown_result = savestate_is_save
                                                      ? Core::SaveState::Result::IoError
                                                      : Core::SaveState::Result::ApplyFailed;
    Core::SaveState::Result result = thrown_result;
    try {
        result = savestate_watcher.result();
    } catch (const std::exception& e) {
        LOG_ERROR(Frontend, "Save state task threw: {}", e.what());
        result = thrown_result;
    } catch (...) {
        LOG_ERROR(Frontend, "Save state task threw an unknown exception");
        result = thrown_result;
    }
    const bool is_save = savestate_is_save;
    const bool was_running = savestate_was_running;
    const std::filesystem::path state_path = savestate_active_path;

    const QString result_text = SaveStateResultQString(result);
    LOG_INFO(Frontend, "Save state {} {}: {}", is_save ? "save to" : "load from",
             Common::FS::PathToUTF8String(state_path), Core::SaveState::ResultToString(result));

    if (is_save) {
        savestate_in_progress = false;
        ResumeAfterSaveState(was_running);
        if (result == Core::SaveState::Result::Unsupported) {
            ShowSaveStateSaveFailed(
                tr("Cannot save state right now (%1). Try again in a moment.").arg(result_text));
        } else if (result == Core::SaveState::Result::Success) {
            statusBar()->showMessage(tr("State saved (%1)").arg(result_text), 5000);
        } else if (result == Core::SaveState::Result::SyncFailed) {
            statusBar()->showMessage(
                tr("State saved, but durability could not be confirmed (%1).")
                    .arg(result_text),
                8000);
        } else {
            ShowSaveStateSaveFailed(tr("Save state failed: %1").arg(result_text));
        }
        return;
    }

    if (result == Core::SaveState::Result::ApplyFailed) {
        savestate_in_progress = false;
        play_time_manager->Stop();
        if (QtCommon::emu_thread) {
            QtCommon::emu_thread->ForceStop();
        }
        ShutdownGame();
        UpdateMenuState();
        QMessageBox::critical(
            this, tr("Load State Failed"),
            tr("Failed to apply save state: %1\nEmulation will now stop.").arg(result_text));
        return;
    }

    if (result == Core::SaveState::Result::Success) {
        savestate_in_progress = false;
        ResumeAfterSaveState(was_running);
        statusBar()->showMessage(tr("State loaded (%1)").arg(result_text), 5000);
        return;
    }

    if (result == Core::SaveState::Result::LayoutMismatch ||
        result == Core::SaveState::Result::Unsupported ||
        result == Core::SaveState::Result::ProgramMismatch) {
        QString target_game_path = current_game_path;
        u64 target_program_id = QtCommon::system->GetApplicationProcessProgramID();
        bool can_restart = !target_game_path.isEmpty() && render_window != nullptr;

        if (result == Core::SaveState::Result::ProgramMismatch) {
            Common::SaveState::FileHeader header{};
            QString header_error;
            if (ReadSaveStateHeader(state_path, header, header_error)) {
                target_program_id = header.program_id;
                target_game_path = game_list->FindGamePathByProgramId(header.program_id);
                can_restart = !target_game_path.isEmpty() && render_window != nullptr;
            } else {
                can_restart = false;
            }
        }

        if (can_restart) {
            const u64 expected_guest_generation = render_window->GuestGeneration();
            const u64 expected_stop_count = emulation_stop_count;
            const bool confirmed = ConfirmBootWithSaveState(
                target_program_id, target_game_path,
                tr("This save state cannot be loaded while the game is running (%1).\n\n"
                   "Restart the game and load this state?")
                    .arg(result_text),
                expected_guest_generation, expected_stop_count);
            const bool session_current =
                IsSaveStateSessionCurrent(expected_guest_generation, expected_stop_count);
            savestate_in_progress = false;
            if (!session_current) {
                UpdateMenuState();
                return;
            }
            if (confirmed) {
                UpdateMenuState();
                auto params = ApplicationAppletParameters();
                SetProgramLaunchParams(params, target_program_id);
                BootGame(target_game_path, params, StartGameType::Normal, false, state_path);
                if (was_running && emulation_running && QtCommon::emu_thread != nullptr &&
                    !QtCommon::emu_thread->IsRunning()) {
                    ResumeAfterSaveState(true);
                }
                return;
            }
        }
    }

    savestate_in_progress = false;
    ResumeAfterSaveState(was_running);
    statusBar()->showMessage(tr("Load state failed: %1").arg(result_text), 8000);
}

bool MainWindow::ConfirmShutdownGame() {
    if (UISettings::values.confirm_before_stopping.GetValue() == ConfirmStop::Ask_Always) {
        if (QtCommon::system->GetExitLocked()) {
            if (!ConfirmForceLockedExit()) {
                return false;
            }
        } else {
            if (!ConfirmChangeGame()) {
                return false;
            }
        }
    } else {
        if (UISettings::values.confirm_before_stopping.GetValue() ==
                ConfirmStop::Ask_Based_On_Game &&
            QtCommon::system->GetExitLocked()) {
            if (!ConfirmForceLockedExit()) {
                return false;
            }
        }
    }
    return true;
}

void MainWindow::OnLoadComplete() {
    loading_screen->OnLoadComplete();

    shader_status_overlay = new ShaderStatusOverlay(render_window);
    perf_overlay = new PerformanceOverlay(*QtCommon::system, this, render_window);
    perf_overlay->SetOptionsProvider([] {
        PerfOverlayOptions options;
        options.layout = UISettings::values.perf_overlay_layout.GetValue();
        options.position = static_cast<PerfOverlayPosition>(
            UISettings::values.perf_overlay_position.GetValue());
        return options;
    });
    connect(this, &MainWindow::positionChanged, perf_overlay, &PerformanceOverlay::resetPosition);
    connect(this, &MainWindow::statsUpdated, perf_overlay, &PerformanceOverlay::updateStats);
    perf_overlay->setVisible(ui->action_Show_Performance_Overlay->isChecked());

    connect(perf_overlay, &PerformanceOverlay::closed, perf_overlay,
            [this]() { ui->action_Show_Performance_Overlay->setChecked(false); });
    UpdateMenuState();
}

void MainWindow::OnExecuteProgram(std::size_t program_index) {
    if (savestate_in_progress) {
        queued_guest_requests.push_back(
            {QueuedGuestRequestKind::ExecuteProgram, program_index, QString(current_game_path)});
        LOG_INFO(Frontend, "ExecuteProgram request queued until the save state task finishes");
        return;
    }
    const u64 previous_program_id = QtCommon::system->GetApplicationProcessProgramID();

    const auto current_path =
        QString::fromStdString(QtCommon::system->GetCurrentApplicationFilePath());

    LOG_INFO(Frontend, "ExecuteProgram requested, program_index={} previous_program_id={:016X}",
             program_index, previous_program_id);

    ShutdownGame();

    auto params = ApplicationAppletParameters();
    params.program_index = static_cast<s32>(program_index);
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;

    if (previous_program_id > static_cast<u64>(Service::AM::AppletProgramId::MaxProgramId)) {
        params.previous_program_index =
            static_cast<s32>(previous_program_id - FileSys::GetBaseTitleID(previous_program_id));
        params.program_id = previous_program_id;
    }

    const auto filename = current_path.isEmpty() ? last_filename_booted : current_path;

    LOG_DEBUG(Frontend, "ExecuteProgram booting from path: {}", filename.toStdString());

    BootGame(filename, params);
}

void MainWindow::OnGuestExecuteProgram(std::size_t program_index, u64 guest_generation) {
    if (guest_generation != render_window->GuestGeneration()) {
        LOG_INFO(Frontend, "Dropping an ExecuteProgram request from before the loaded state");
        return;
    }
    OnExecuteProgram(program_index);
}

void MainWindow::OnGuestExit(u64 guest_generation) {
    if (guest_generation != render_window->GuestGeneration()) {
        LOG_INFO(Frontend, "Dropping an exit request from before the loaded state");
        return;
    }
    OnExit();
}

void MainWindow::OnExit() {
    if (savestate_in_progress) {
        queued_guest_requests.push_back(
            {QueuedGuestRequestKind::Exit, 0, QString(current_game_path)});
        LOG_INFO(Frontend, "Exit request queued until the save state task finishes");
        return;
    }
    ShutdownGame();
}

static std::filesystem::path ControlsReloadRequestPath() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "reload-controls";
}

static std::filesystem::path ControlsReloadApplyingPath() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "reload-controls.applying";
}

void MainWindow::WatchControlsReloadRequests() {
    Common::FS::RemoveFile(ControlsReloadApplyingPath());
    controls_reload_watcher = new QFileSystemWatcher(this);
    controls_reload_watcher->addPath(QString::fromStdString(
        Common::FS::PathToUTF8String(ControlsReloadRequestPath().parent_path())));
    connect(controls_reload_watcher, &QFileSystemWatcher::directoryChanged, this,
            &MainWindow::OnControlsReloadRequested);
    OnControlsReloadRequested();
}

void MainWindow::RetryControlsReloadLater() {
    if (controls_reload_queued) {
        return;
    }
    controls_reload_queued = true;
    QTimer::singleShot(500, this, [this] {
        controls_reload_queued = false;
        OnControlsReloadRequested();
    });
}

void MainWindow::OnControlsReloadRequested() {
    if (!Common::FS::Exists(ControlsReloadRequestPath())) {
        return;
    }
    if (QApplication::activeModalWidget() != nullptr) {
        RetryControlsReloadLater();
        return;
    }
    Common::FS::RemoveFile(ControlsReloadApplyingPath());
    if (!Common::FS::RenameFile(ControlsReloadRequestPath(), ControlsReloadApplyingPath())) {
        RetryControlsReloadLater();
        return;
    }
    LOG_INFO(Frontend, "Applying the controls sent by another program");
    const auto players = config->ApplyPlayerValuesFromFile(
        Common::FS::PathToUTF8String(ControlsReloadApplyingPath()), game_input_profile_players);
    Common::FS::RemoveFile(ControlsReloadApplyingPath());

    const bool player_1_handheld = Settings::values.players.GetValue()[0].controller_type ==
                                   Settings::ControllerType::Handheld;
    if (std::find(players.begin(), players.end(), std::size_t{0}) != players.end() &&
        player_1_handheld &&
        Settings::IsDockedMode()) {
        OnToggleDockedMode();
    }
    QtCommon::system->HIDCore().ReloadInputMappings(players);
    controller_dialog->refreshConfiguration();
}

void MainWindow::OnSaveConfig() {
    QtCommon::system->ApplySettings();
    config->SaveAllValues();
}

void MainWindow::ErrorDisplayDisplayError(QString error_code, QString error_text) {
    if (!emulation_running || close_pending || QtCommon::system->IsShuttingDown() || error_applet) {
        return;
    }

    error_applet = new OverlayDialog(render_window, *QtCommon::system, error_code, error_text,
                                     QString{}, tr("OK"), Qt::AlignLeft | Qt::AlignVCenter);
    error_applet->setWindowModality(Qt::NonModal);
    error_applet->installEventFilter(this);
    connect(error_applet, &QDialog::finished, this, [this] {
        auto* dialog = std::exchange(error_applet, nullptr);
        dialog->deleteLater();
        if (emulation_running) {
            emit ErrorDisplayFinished();
        }
    });
    error_applet->show();
}

void MainWindow::ErrorDisplayRequestExit() {
    if (error_applet) {
        error_applet->reject();
    }
}

void MainWindow::OnMenuReportCompatibility() {
    QtCommon::Frontend::Critical(
        tr("Function Disabled"),
        tr("Compatibility list reporting is currently disabled. Check back later!"));



}

void MainWindow::OpenURL(const QUrl& url) {
    const bool open = QDesktopServices::openUrl(url);
    if (!open) {
        QMessageBox::warning(this, tr("Error opening URL"),
                             tr("Unable to open the URL \"%1\".").arg(url.toString()));
    }
}

void MainWindow::OnOpenModsPage() {
    OpenURL(QUrl(QStringLiteral("https://github.com/eden-emulator/yuzu-mod-archive")));
}

void MainWindow::OnOpenUserHandbook() {
    OpenURL(QUrl(QStringLiteral(
        "https://docs.eglantine-emu.org/user/")));
}

void MainWindow::ToggleFullscreen() {
    if (!emulation_running) {
        return;
    }
    if (ui->action_Fullscreen->isChecked()) {
        ShowFullscreen();
    } else {
        HideFullscreen();
    }
}

static QScreen* GuessCurrentScreen(QWidget* window) {
    const QList<QScreen*> screens = QGuiApplication::screens();
    if (screens.isEmpty()) {
        return nullptr;
    }
    return *std::max_element(
        screens.cbegin(), screens.cend(), [window](const QScreen* left, const QScreen* right) {
            const QSize left_size = left->geometry().intersected(window->geometry()).size();
            const QSize right_size = right->geometry().intersected(window->geometry()).size();
            return (left_size.height() * left_size.width()) <
                   (right_size.height() * right_size.width());
        });
}

static bool UsesQtFullscreenState() {
#ifdef _WIN32
    return true;
#else
    return Settings::values.fullscreen_mode.GetValue() == Settings::FullscreenMode::Exclusive ||
           QGuiApplication::platformName() == QStringLiteral("wayland") ||
           QGuiApplication::platformName() == QStringLiteral("wayland-egl");
#endif
}

void MainWindow::ShowFullscreen() {
    if (fullscreen_window) {
        return;
    }

    if (ui->action_Single_Window_Mode->isChecked()) {
        fullscreen_window = this;
        UISettings::values.geometry = saveGeometry();
        ui->menubar->hide();
        if (title_bar) {
            title_bar->hide();
        }
        statusBar()->hide();
    } else {
        fullscreen_window = render_window;
        UISettings::values.renderwindow_geometry = render_window->saveGeometry();
    }

    render_window->SetFramebufferFill(ui->action_Fill_Display_In_Fullscreen->isChecked());
    auto* const screen = UsesQtFullscreenState() ? nullptr : GuessCurrentScreen(fullscreen_window);
    if (!screen) {
        fullscreen_window->showFullScreen();
#ifdef _WIN32
        if (auto* const fullscreen_screen = GuessCurrentScreen(fullscreen_window)) {
            const QRect screen_geometry = fullscreen_screen->geometry();
            fullscreen_window->setGeometry(screen_geometry.x(), screen_geometry.y(),
                                           screen_geometry.width(), screen_geometry.height());
        }
        WindowChrome::ApplyRoundedCorners(fullscreen_window);
#endif
        return;
    }

    const auto screen_geometry = screen->geometry();
    fullscreen_window_flags = fullscreen_window->windowFlags();
    fullscreen_window->hide();
    fullscreen_window->setWindowFlag(Qt::FramelessWindowHint);
    fullscreen_window->setGeometry(screen_geometry.x(), screen_geometry.y(), screen_geometry.width(),
                                   screen_geometry.height() + 1);
    fullscreen_window->raise();
    fullscreen_window->showNormal();
}

void MainWindow::HideFullscreen() {
    auto* const window = std::exchange(fullscreen_window, nullptr);
    if (!window) {
        return;
    }

    render_window->SetFramebufferFill(false);
    const auto flags = std::exchange(fullscreen_window_flags, std::nullopt);
    if (flags) {
        window->hide();
        window->setWindowFlags(*flags);
    } else {
        window->showNormal();
    }

    if (window == this) {
        restoreGeometry(UISettings::values.geometry);
        statusBar()->setVisible(ui->action_Show_Status_Bar->isChecked());
        ui->menubar->show();
        if (title_bar) {
            title_bar->show();
        }
    } else {
        render_window->restoreGeometry(UISettings::values.renderwindow_geometry);
    }

    if (flags) {
        window->raise();
        window->show();
    }
#ifdef _WIN32
    WindowChrome::ApplyRoundedCorners(window);
#endif
}

void MainWindow::ToggleWindowMode() {
    const bool was_fullscreen = fullscreen_window != nullptr;
    if (was_fullscreen) {
        HideFullscreen();
    }

    if (ui->action_Single_Window_Mode->isChecked()) {
        render_window->BackupGeometry();
        ui->horizontalLayout->addWidget(render_window);
        render_window->setFocusPolicy(Qt::StrongFocus);
        if (emulation_running) {
            render_window->setVisible(true);
            render_window->setFocus();
            game_list->hide();
        }

    } else {
        ui->horizontalLayout->removeWidget(render_window);
        render_window->setParent(nullptr);
        render_window->setFocusPolicy(Qt::NoFocus);
        if (emulation_running) {
            render_window->setVisible(true);
            render_window->RestoreGeometry();
            game_list->show();
        }
    }

    if (was_fullscreen) {
        ShowFullscreen();
    }
}

void MainWindow::ResetWindowSize(u32 width, u32 height) {
    const auto aspect_ratio = Layout::EmulationAspectRatio(Settings::values.aspect_ratio.GetValue(),
                                                           float(height) / width);
    const bool single_window = ui->action_Single_Window_Mode->isChecked();

    QWidget* const target = single_window ? static_cast<QWidget*>(this) : render_window;
    if (target == fullscreen_window || target->isFullScreen() || target->isMaximized()) {
        return;
    }

    const bool show_status_bar = ui->action_Show_Status_Bar->isChecked();
    const auto status_bar_height = (single_window && show_status_bar) ? statusBar()->height() : 0;
    const auto menu_bar_height = single_window ? ui->menubar->height() : 0;
    const auto extra_height = menu_bar_height + status_bar_height;

    auto* current_screen = this->screen();
    if (!current_screen) {
        current_screen = QGuiApplication::primaryScreen();
    }
    const auto available = current_screen ? current_screen->availableGeometry() : QRect();

    u32 target_h = height;
    u32 target_w = static_cast<u32>(std::round(height / aspect_ratio));

    if (!available.isEmpty()) {
        const int max_w = available.width();
        const int max_h = available.height() - extra_height;
        if (max_w > 0 && max_h > 0 &&
            (target_w > static_cast<u32>(max_w) || target_h > static_cast<u32>(max_h))) {
            const float scale = (std::min)(float(max_w) / target_w, float(max_h) / target_h);
            target_w = (std::max)(1U, static_cast<u32>(std::round(target_w * scale)));
            target_h = (std::max)(1U, static_cast<u32>(std::round(target_h * scale)));
        }
    }

    if (!single_window) {
        render_window->resize(target_w, target_h);
    } else {
        resize(target_w, target_h + extra_height);
    }
}

void MainWindow::ResetWindowSizePhysical(u32 width, u32 height) {
    const bool single_window = ui->action_Single_Window_Mode->isChecked();
    QWidget* const target = single_window ? static_cast<QWidget*>(this) : render_window;
    if (target == fullscreen_window || target->isFullScreen() || target->isMaximized()) {
        return;
    }
    QScreen* const screen = target->screen();
    const QRect available = screen ? screen->availableGeometry() : QRect();
    const QSize decoration = (target->frameGeometry().size() - target->size()).expandedTo(QSize(0, 0));
    const int ui_height = single_window
                              ? ui->menubar->height() + (ui->action_Show_Status_Bar->isChecked()
                                                           ? statusBar()->height()
                                                           : 0)
                              : 0;
    const auto fit = Layout::FitRequestedWindowSize(
        width, height, target->devicePixelRatioF(),
        available.isEmpty() ? 1000000U : static_cast<u32>(available.width()),
        available.isEmpty() ? 1000000U : static_cast<u32>(available.height()),
        decoration.width(), decoration.height(), ui_height, Settings::values.aspect_ratio.GetValue());
    target->resize(fit.width, fit.height);
    if (!available.isEmpty()) {
        const QRect frame = target->frameGeometry();
        const int x = (std::clamp)(frame.x(), available.left(),
                                   (std::max)(available.left(), available.right() - frame.width() + 1));
        const int y = (std::clamp)(frame.y(), available.top(),
                                   (std::max)(available.top(), available.bottom() - frame.height() + 1));
        target->move(target->pos() + QPoint(x - frame.x(), y - frame.y()));
    }
}

void MainWindow::FitWindowToDisplay() {
    const bool single_window = ui->action_Single_Window_Mode->isChecked();
    QWidget* const target = single_window ? static_cast<QWidget*>(this) : render_window;
    if (target == fullscreen_window || target->isFullScreen() || target->isMaximized()) {
        return;
    }
    QScreen* const screen = target->screen();
    if (!screen || screen->availableGeometry().isEmpty()) {
        Settings::IsDockedMode() ? ResetWindowSize1080() : ResetWindowSize720();
        return;
    }
    const QRect available = screen->availableGeometry();
    const QSize decoration = (target->frameGeometry().size() - target->size()).expandedTo(QSize(0, 0));
    const int extra_height = single_window
                                 ? ui->menubar->height() + (ui->action_Show_Status_Bar->isChecked()
                                                              ? statusBar()->height()
                                                              : 0)
                                 : 0;
    const auto fit = Layout::FitWindowToDisplay(
        available.x(), available.y(), available.width(), available.height(), decoration.width(),
        decoration.height(), extra_height, Settings::values.aspect_ratio.GetValue());
    target->resize(fit.width, fit.height);
    target->move(fit.x, fit.y);
}

void MainWindow::ResetWindowSize720() {
    ResetWindowSize(Layout::ScreenUndocked::Width, Layout::ScreenUndocked::Height);
}

void MainWindow::ResetWindowSize1080() {
    ResetWindowSize(Layout::ScreenDocked::Width, Layout::ScreenDocked::Height);
}

void MainWindow::SetGameListMode(Settings::GameListMode mode) {
    ui->action_Grid_View->setChecked(mode == Settings::GameListMode::GridView);
    ui->action_Tree_View->setChecked(mode == Settings::GameListMode::TreeView);
    ui->action_Carousel_View->setChecked(mode == Settings::GameListMode::CarouselView);

    UISettings::values.game_list_mode = mode;
    ui->action_Show_Game_Name->setEnabled(mode != Settings::GameListMode::TreeView);

    SyncIconSizeActions();
    game_list->ResetViewMode();
}

void MainWindow::SetGridView() {
    SetGameListMode(Settings::GameListMode::GridView);
}

void MainWindow::SetTreeView() {
    SetGameListMode(Settings::GameListMode::TreeView);
}

void MainWindow::SetCarouselView() {
    SetGameListMode(Settings::GameListMode::CarouselView);
}

void MainWindow::SetGameIconSize(u32 size) {
    UISettings::GameIconSizeSetting(UISettings::values.game_list_mode.GetValue()).SetValue(size);
    SyncIconSizeActions();
    game_list->UpdateIconSizes();
}

void MainWindow::SyncIconSizeActions() {
    const u32 size = UISettings::GameIconSize();
    const auto actions = game_size_actions->actions();
    for (size_t i = 0; i < default_game_icon_sizes.size(); i++) {
        actions.at(i)->setChecked(default_game_icon_sizes[i].first == size);
    }
}

void MainWindow::ToggleShowGameName() {
    auto& setting = UISettings::values.show_game_name;
    const bool newValue = !setting.GetValue();
    ui->action_Show_Game_Name->setChecked(newValue);
    setting.SetValue(newValue);

    game_list->UpdateIconSizes();
    game_list->RefreshGameDirectory();
}

void MainWindow::OnConfigure() {
    OpenConfigureDialog(false);
}

void MainWindow::OnConfigureProfiles() {
    OpenConfigureDialog(true);
}

void MainWindow::OpenConfigureDialog(bool select_profiles) {
    const auto old_theme = UISettings::values.theme;
    const bool old_discord_presence = UISettings::values.enable_discord_presence.GetValue();
    const auto old_language_index = Settings::values.language_index.GetValue();
    const bool old_gamemode = UISettings::values.enable_gamemode.GetValue();
#ifdef ENABLE_UPDATE_CHECKER
    const auto old_update_channel = UISettings::values.update_channel.GetValue();
#endif
#ifdef __unix__
    const bool old_force_x11 = UISettings::values.gui_force_x11.GetValue();
#endif
#ifdef YUZU_ENABLE_MCP
    const bool old_mcp_enabled = Settings::values.enable_mcp_server.GetValue();
    const std::string old_mcp_address = Settings::values.mcp_address.GetValue();
    const u16 old_mcp_port = Settings::values.mcp_port.GetValue();
    const std::string old_mcp_token = Settings::values.mcp_token.GetValue();
    const bool old_mcp_writes = Settings::values.mcp_allow_writes.GetValue();
#endif

    Settings::SetConfiguringGlobal(true);
    ConfigureDialog configure_dialog(this, hotkey_registry, input_subsystem.get(),
                                     vk_device_records, *QtCommon::system,
                                     !multiplayer_state->IsHostingPublicRoom());
    connect(&configure_dialog, &ConfigureDialog::LanguageChanged, this,
            &MainWindow::OnLanguageChanged);
    connect(&configure_dialog, &ConfigureDialog::ExternalContentDirsChanged, this,
            &MainWindow::OnGameListRefresh);
#ifdef ENABLE_UPDATE_CHECKER
    connect(&configure_dialog, &ConfigureDialog::OpenVersionManagerRequested, this,
            [this] { QTimer::singleShot(0, this, &MainWindow::OnVersionManager); });
    connect(&configure_dialog, &ConfigureDialog::LaunchExperimentalBuildRequested, this,
            [this](const QString& install_dir) {
                QTimer::singleShot(0, this, [this, install_dir] {
                    const auto state = TesterBuild::LoadState(TesterLauncher::StateFile());
                    TesterLauncher::SwitchAndLaunch(
                        TesterBuild::ReadInstallInfo(
                            TesterBuild::PathFromUtf8(install_dir.toStdString()), state),
                        this);
                });
            });
#endif
    connect(&configure_dialog, &ConfigureDialog::RestartEmulatorRequested, this, [this] {
        config->SaveAllValues();
        QTimer::singleShot(0, this, &MainWindow::RestartEmulator);
    });
    connect(&configure_dialog, &ConfigureDialog::RestartGameRequested, this, [this] {
        config->SaveAllValues();
        QTimer::singleShot(0, this, &MainWindow::OnRestartGame);
    });

    if (select_profiles) {
        configure_dialog.SelectProfilesTab();
    }

    const auto result = configure_dialog.exec();
    if (result != QDialog::Accepted && !UISettings::values.configuration_applied &&
        !UISettings::values.reset_to_defaults) {
        return;
    } else if (result == QDialog::Accepted) {
        configure_dialog.ApplyConfiguration();
    } else if (UISettings::values.reset_to_defaults) {
        HideFullscreen();
        LOG_INFO(Frontend, "Resetting all settings to defaults");
        if (!Common::FS::RemoveFile(config->GetConfigFilePath())) {
            LOG_WARNING(Frontend, "Failed to remove configuration file");
        }
        if (!Common::FS::RemoveDirContentsRecursively(
                Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "custom")) {
            LOG_WARNING(Frontend, "Failed to remove custom configuration files");
        }
        if (!Common::FS::RemoveDirRecursively(
                Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "game_list")) {
            LOG_WARNING(Frontend, "Failed to remove game metadata cache files");
        }

        QVector<UISettings::GameDir> old_game_dirs = std::move(UISettings::values.game_dirs);
        QVector<u64> old_favorited_ids = std::move(UISettings::values.favorited_ids);

        Settings::values.disabled_addons.clear();

        config = std::make_unique<QtConfig>();
        UISettings::values.reset_to_defaults = false;

        UISettings::values.game_dirs = std::move(old_game_dirs);
        UISettings::values.favorited_ids = std::move(old_favorited_ids);

        InitializeRecentFileMenuActions();

        SetDefaultUIGeometry();
        RestoreUIState();
    }
    InitializeHotkeys();
#ifdef YUZU_ENABLE_MCP
    ApplyMcpSettings(old_mcp_enabled, old_mcp_address, old_mcp_port, old_mcp_token,
                     old_mcp_writes);
#endif

    if (UISettings::values.theme != old_theme) {
        UpdateUITheme();
        game_list->ApplyThemeBackgroundColor(qApp->palette().color(QPalette::AlternateBase));
    }
    if (UISettings::values.enable_discord_presence.GetValue() != old_discord_presence) {
        SetDiscordEnabled(UISettings::values.enable_discord_presence.GetValue());
    }
    if (UISettings::values.enable_gamemode.GetValue() != old_gamemode) {
        SetGamemodeEnabled(UISettings::values.enable_gamemode.GetValue());
    }
#ifdef __unix__
    if (UISettings::values.gui_force_x11.GetValue() != old_force_x11) {
        GraphicsBackend::SetForceX11(UISettings::values.gui_force_x11.GetValue());
    }
#endif

    if (!multiplayer_state->IsHostingPublicRoom()) {
        multiplayer_state->UpdateCredentials();
    }

    emit UpdateThemedIcons();

    const auto reload = UISettings::values.is_game_list_reload_pending.exchange(false);
    if (reload || Settings::values.language_index.GetValue() != old_language_index) {
        game_list->PopulateAsync(UISettings::values.game_dirs);
    }

    UISettings::values.configuration_applied = false;

    UpdateSessionTimer();
    config->SaveAllValues();

#ifdef ENABLE_UPDATE_CHECKER
    const auto update_channel = UISettings::values.update_channel.GetValue();
    if (update_channel != old_update_channel && update_channel != Settings::UpdateChannel::Unset &&
        UpdateChecker::BuildChannel()) {
        CheckForUpdates(true);
    }
#endif

    if ((UISettings::values.hide_mouse || Settings::values.mouse_panning) && emulation_running) {
        render_window->installEventFilter(render_window);
        render_window->setAttribute(Qt::WA_Hover, true);
    } else {
        render_window->removeEventFilter(render_window);
        render_window->setAttribute(Qt::WA_Hover, false);
    }

    if (UISettings::values.hide_mouse) {
        mouse_hide_timer.start();
    }

    if (emulation_running) {
        render_window->OnFramebufferSizeChanged();
        render_window->FinalizeCamera();
        render_window->InitializeCamera();
    }

    if (!UISettings::values.has_broken_vulkan) {
        renderer_status_button->setEnabled(!emulation_running);
    }

    UpdateStatusButtons();
    controller_dialog->refreshConfiguration();
    QtCommon::system->ApplySettings();
}

void MainWindow::OnConfigureTas() {
    ConfigureTasDialog dialog(this);
    const auto result = dialog.exec();

    if (result != QDialog::Accepted && !UISettings::values.configuration_applied) {
        Settings::RestoreGlobalState(QtCommon::system->IsPoweredOn());
        return;
    } else if (result == QDialog::Accepted) {
        dialog.ApplyConfiguration();
        OnSaveConfig();
    }
}

void MainWindow::OnTasStartStop() {
    if (!emulation_running) {
        return;
    }

    auto* controller =
        QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
    controller->ResetSystemButtons();

    input_subsystem->GetTas()->StartStop();
    OnTasStateChanged();
}

void MainWindow::OnTasRecord() {
    if (!emulation_running) {
        return;
    }
    if (is_tas_recording_dialog_active) {
        return;
    }

    auto* controller =
        QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
    controller->ResetSystemButtons();

    const bool is_recording = input_subsystem->GetTas()->Record();
    if (!is_recording) {
        if (Settings::values.tas_show_recording_dialog.GetValue()) {
            is_tas_recording_dialog_active = true;

            bool answer = question(this, tr("TAS Recording"), tr("Overwrite file of player 1?"),
                                   QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);

            input_subsystem->GetTas()->SaveRecording(answer);
            is_tas_recording_dialog_active = false;
        } else {
            input_subsystem->GetTas()->SaveRecording(true);
        }
    }
    OnTasStateChanged();
}

void MainWindow::OnTasReset() {
    input_subsystem->GetTas()->Reset();
}

void MainWindow::OnToggleDockedMode() {
    const bool is_docked = Settings::IsDockedMode();
    auto* player_1 =
        QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Player1);
    auto* handheld =
        QtCommon::system->HIDCore().GetEmulatedController(Core::HID::NpadIdType::Handheld);

    if (!is_docked && handheld->IsConnected()) {
        QMessageBox::warning(this, tr("Invalid config detected"),
                             tr("Handheld controller can't be used on docked mode. Pro "
                                "controller will be selected."));
        handheld->Disconnect();
        player_1->SetNpadStyleIndex(Core::HID::NpadStyleIndex::Fullkey);
        player_1->Connect();
        controller_dialog->refreshConfiguration();
    }

    Settings::values.use_docked_mode.SetValue(is_docked ? Settings::ConsoleMode::Handheld
                                                        : Settings::ConsoleMode::Docked);
    UpdateDockedButton();
    OnDockedModeChanged(is_docked, !is_docked, *QtCommon::system);
}

void MainWindow::OnToggleGpuAccuracy() {
    switch (Settings::values.gpu_accuracy.GetValue()) {
    case Settings::GpuAccuracy::Low:
        Settings::values.gpu_accuracy.SetValue(Settings::GpuAccuracy::High);
        break;
    case Settings::GpuAccuracy::High:
        Settings::values.gpu_accuracy.SetValue(Settings::GpuAccuracy::Low);
        break;
    }

    QtCommon::system->ApplySettings();
    UpdateGPUAccuracyButton();
}

void MainWindow::OnToggleGraphicsPath() {
    const auto path = Settings::values.graphics_path.GetValue();
    Settings::values.graphics_path.SetValue(path == Settings::GraphicsPath::Hle
                                                ? Settings::GraphicsPath::Emulated
                                                : Settings::GraphicsPath::Hle);
    UpdateGraphicsPathButton();
}

void MainWindow::OnMute() {
    Settings::values.audio_muted = !Settings::values.audio_muted;
    UpdateVolumeUI();
}

void MainWindow::OnDecreaseVolume() {
    Settings::values.audio_muted = false;
    const auto current_volume = static_cast<s32>(Settings::values.volume.GetValue());
    int step = 5;
    if (current_volume <= 30) {
        step = 2;
    }
    if (current_volume <= 6) {
        step = 1;
    }
    Settings::values.volume.SetValue((std::max)(current_volume - step, 0));
    UpdateVolumeUI();
}

void MainWindow::OnIncreaseVolume() {
    Settings::values.audio_muted = false;
    const auto current_volume = static_cast<s32>(Settings::values.volume.GetValue());
    int step = 5;
    if (current_volume < 30) {
        step = 2;
    }
    if (current_volume < 6) {
        step = 1;
    }
    Settings::values.volume.SetValue(current_volume + step);
    UpdateVolumeUI();
}

void MainWindow::OnToggleAdaptingFilter() {
    auto filter = Settings::values.scaling_filter.GetValue();
    filter = Settings::ScalingFilter(u32(filter) + 1);
    if (u32(filter) > u32(Settings::EnumMetadata<Settings::ScalingFilter>::GetLast()))
        filter = Settings::EnumMetadata<Settings::ScalingFilter>::GetFirst();
    Settings::values.scaling_filter.SetValue(filter);
    filter_status_button->setChecked(true);
    UpdateFilterText();
}

void MainWindow::OnToggleGraphicsAPI() {
    auto api = Settings::values.renderer_backend.GetValue();
    switch (api) {
#ifdef HAS_OPENGL
    case Settings::RendererBackend::Vulkan:
        api = Settings::RendererBackend::OpenGL_GLSL;
        break;
    case Settings::RendererBackend::OpenGL_GLSL:
        api = Settings::RendererBackend::OpenGL_GLASM;
        break;
    case Settings::RendererBackend::OpenGL_GLASM:
        api = Settings::RendererBackend::OpenGL_SPIRV;
        break;
    case Settings::RendererBackend::OpenGL_SPIRV:
        api = Settings::RendererBackend::Null;
        break;
#else
    case Settings::RendererBackend::Vulkan:
        api = Settings::RendererBackend::Null;
        break;
#endif
    case Settings::RendererBackend::Null:
        api = Settings::RendererBackend::Vulkan;
        break;
    default:
        break;
    }
    Settings::values.renderer_backend.SetValue(api);
    renderer_status_button->setChecked(api == Settings::RendererBackend::Vulkan);
    UpdateAPIText();
}

void MainWindow::OnConfigurePerGame() {
    const u64 title_id = QtCommon::system->GetApplicationProcessProgramID();
    OpenPerGameConfiguration(title_id, current_game_path.toStdString());
}

void MainWindow::OpenPerGameConfiguration(u64 title_id, const std::string& file_name) {
    const auto v_file = Core::GetGameFileFromPath(QtCommon::vfs, file_name);

    Settings::SetConfiguringGlobal(false);
    ConfigurePerGame dialog(this, title_id, file_name, vk_device_records, *QtCommon::system);
    connect(&dialog, &ConfigurePerGame::RestartEmulatorRequested, this, [this] {
        Settings::RestoreGlobalState(false);
        config->SaveAllValues();
        QTimer::singleShot(0, this, &MainWindow::RestartEmulator);
    });
    connect(&dialog, &ConfigurePerGame::RestartGameRequested, this,
            [this] { QTimer::singleShot(0, this, &MainWindow::OnRestartGame); });
    dialog.LoadFromFile(v_file);

    const auto result = dialog.exec();

    if (result != QDialog::Accepted && !UISettings::values.configuration_applied) {
        Settings::RestoreGlobalState(QtCommon::system->IsPoweredOn());
        return;
    } else if (result == QDialog::Accepted) {
        dialog.ApplyConfiguration();
    }

    const auto reload = UISettings::values.is_game_list_reload_pending.exchange(false);
    if (reload) {
        OnGameListRefresh();
    }

    const bool is_powered_on = QtCommon::system->IsPoweredOn();
    Settings::RestoreGlobalState(is_powered_on);
    QtCommon::system->HIDCore().ReloadInputDevices();
    if (is_powered_on) {
        render_window->OnFramebufferSizeChanged();
    }

    UISettings::values.configuration_applied = false;

    if (!is_powered_on) {
        config->SaveAllValues();
    }
}

void MainWindow::OnLoadAmiibo() {
    if (QtCommon::emu_thread == nullptr || !QtCommon::emu_thread->IsRunning() ||
        is_amiibo_file_select_active)
        return;

    auto* virtual_amiibo = input_subsystem->GetVirtualAmiibo();

    if (virtual_amiibo->GetCurrentState() == InputCommon::VirtualAmiibo::State::TagNearby) {
        virtual_amiibo->CloseAmiibo();
        QMessageBox::warning(this, tr("Amiibo"), tr("The current amiibo has been removed"));
        return;
    }

    if (virtual_amiibo->GetCurrentState() != InputCommon::VirtualAmiibo::State::WaitingForAmiibo) {
        QMessageBox::warning(this, tr("Error"), tr("The current game is not looking for amiibos"));
        return;
    }

    is_amiibo_file_select_active = true;
    const QString extensions{QStringLiteral("*.bin")};
    const QString file_filter = tr("Amiibo File (%1);; All Files (*.*)").arg(extensions);
    const QString filename = QFileDialog::getOpenFileName(this, tr("Load Amiibo"), {}, file_filter);
    is_amiibo_file_select_active = false;

    if (filename.isEmpty()) {
        return;
    }

    LoadAmiibo(filename);
}

bool MainWindow::question(QWidget* parent, const QString& title, const QString& text,
                          QMessageBox::StandardButtons buttons,
                          QMessageBox::StandardButton defaultButton) {
    QMessageBox* box_dialog = new QMessageBox(parent);
    box_dialog->setWindowTitle(title);
    box_dialog->setText(text);
    box_dialog->setStandardButtons(buttons);
    box_dialog->setDefaultButton(defaultButton);

    ControllerNavigation* controller_navigation =
        new ControllerNavigation(QtCommon::system->HIDCore(), box_dialog);
    connect(controller_navigation, &ControllerNavigation::TriggerKeyboardEvent,
            [box_dialog](Qt::Key key) {
                QKeyEvent* event = new QKeyEvent(QEvent::KeyPress, key, Qt::NoModifier);
                QCoreApplication::postEvent(box_dialog, event);
            });
    int res = box_dialog->exec();

    controller_navigation->UnloadController();
    return res == QMessageBox::Yes;
}

void MainWindow::LoadAmiibo(const QString& filename) {
    auto* virtual_amiibo = input_subsystem->GetVirtualAmiibo();
    const QString title = tr("Error loading Amiibo data");
    if (virtual_amiibo->GetCurrentState() == InputCommon::VirtualAmiibo::State::TagNearby) {
        virtual_amiibo->CloseAmiibo();
        QMessageBox::warning(this, tr("Amiibo"), tr("The current amiibo has been removed"));
        return;
    }

    switch (virtual_amiibo->LoadAmiibo(filename.toStdString())) {
    case InputCommon::VirtualAmiibo::Info::NotAnAmiibo:
        QMessageBox::warning(this, title, tr("The selected file is not a valid amiibo"));
        break;
    case InputCommon::VirtualAmiibo::Info::UnableToLoad:
        QMessageBox::warning(this, title, tr("The selected file is already on use"));
        break;
    case InputCommon::VirtualAmiibo::Info::WrongDeviceState:
        QMessageBox::warning(this, title, tr("The current game is not looking for amiibos"));
        break;
    case InputCommon::VirtualAmiibo::Info::Unknown:
        QMessageBox::warning(this, title, tr("An unknown error occurred"));
        break;
    default:
        break;
    }
}

void MainWindow::OnOpenRootDataFolder() {
    QtCommon::Game::OpenRootDataFolder();
}

void MainWindow::OnOpenNANDFolder() {
    QtCommon::Game::OpenNANDFolder();
}

void MainWindow::OnOpenSDMCFolder() {
    QtCommon::Game::OpenSDMCFolder();
}

void MainWindow::OnOpenModFolder() {
    QtCommon::Game::OpenModFolder();
}

void MainWindow::OnOpenLogFolder() {
    QtCommon::Game::OpenLogFolder();
}

void MainWindow::OnVerifyInstalledContents() {
    QtCommon::Content::VerifyInstalledContents();
}

void MainWindow::OnInstallFirmware() {
    QtCommon::Content::InstallFirmware();
    OnCheckFirmwareDecryption();
}

void MainWindow::OnInstallFirmwareFromZIP() {
    QtCommon::Content::InstallFirmwareZip();
    OnCheckFirmwareDecryption();
}

void MainWindow::OnInstallDecryptionKeys() {
    if (QtCommon::emu_thread != nullptr && QtCommon::emu_thread->IsRunning())
        return;

    QtCommon::Content::InstallKeys();

    game_list->PopulateAsync(UISettings::values.game_dirs);
    OnCheckFirmwareDecryption();
}

void MainWindow::OnAbout() {
    AboutDialog aboutDialog(this);
    aboutDialog.exec();
}

void MainWindow::OnReportBug() {
    if (crash_prompt_active || manual_report_active) {
        return;
    }
    manual_report_active = true;
    CrashReports::SessionFacts facts = emulation_running ? crash_facts : CrashReports::SessionFacts{};
    const bool capture_frames =
        emulation_running && !boot_in_progress && QtCommon::emu_thread &&
        QtCommon::emu_thread->IsRunning() && render_window != nullptr &&
        render_window->isVisible() && !render_window->isMinimized();
    CrashReports::ManualReport report;
    report.body = CrashReports::BuildManualReport(facts);
    report.title = facts.game_title;
    report.log = CrashReports::RecentLog();
    report.capture_frames = capture_frames;
    CrashReportDialog dialog(report, this);
    dialog.exec();
    manual_report_active = false;
}

void MainWindow::OnSentCrashReports() {
    SentReportsDialog dialog(this);
    dialog.exec();
}

void MainWindow::ProcessPendingCrashReports() {
    if (!Settings::values.crash_report_offer.GetValue()) {
        for (const auto& report : CrashReports::ReadPendingReports()) {
            CrashReports::DeletePendingReport(report.path);
        }
        return;
    }
    if (emulation_running || boot_in_progress) {
        if (!crash_prompt_scheduled && !close_pending) {
            crash_prompt_scheduled = true;
            QTimer::singleShot(3000, this, [this] {
                crash_prompt_scheduled = false;
                ProcessPendingCrashReports();
            });
        }
        return;
    }
    if (close_pending || crash_prompt_active || manual_report_active) {
        return;
    }
    crash_prompt_active = true;
    const auto reports = CrashReports::ReadPendingReports();
    for (const auto& report : reports) {
        CrashReportDialog dialog(report, this);
        dialog.exec();
        if (dialog.GetOutcome() == CrashReportDialog::Outcome::Deferred) {
            break;
        }
        CrashReports::DeletePendingReport(report.path);
    }
    crash_prompt_active = false;
}

void MainWindow::StartFreezeSession() {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    freeze_session_start_ns = now;
    freeze_last_present_ns = 0;
    freeze_last_count = Common::FrameStats::PresentCount();
    freeze_ever_presented = false;
    freeze_recorded = false;
    freeze_build_active = false;
    freeze_build_start_ns = 0;
}

void MainWindow::ResetFreezeWait() {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    freeze_session_start_ns = now;
    freeze_last_present_ns = 0;
    freeze_last_count = Common::FrameStats::PresentCount();
}

void MainWindow::OnFreezeTick() {
    if (!emulation_running || !Settings::values.crash_report_offer.GetValue()) {
        return;
    }
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    const bool watching = QtCommon::emu_thread && QtCommon::emu_thread->IsRunning() &&
                          !boot_in_progress && !savestate_in_progress && render_window &&
                          loading_screen && render_window->isVisible() &&
                          !render_window->isMinimized() && !loading_screen->isVisible();
    if (!watching) {
        ResetFreezeWait();
        return;
    }
    const u64 count = Common::FrameStats::PresentCount();
    const int building = QtCommon::system->GPU().ShaderNotify().ShadersBuilding();
    if (building > 0) {
        if (!freeze_build_active) {
            freeze_build_active = true;
            freeze_build_start_ns = now;
        }
        if (now - freeze_build_start_ns < 300'000'000'000LL) {
            freeze_last_count = count;
            freeze_last_present_ns = now;
            if (freeze_recorded) {
                Common::CrashRecord::Clear();
                freeze_recorded = false;
                LOG_INFO(Frontend, "Freeze check: recovered while building shaders");
            }
            return;
        }
    } else {
        freeze_build_active = false;
    }
    if (count != freeze_last_count) {
        freeze_last_count = count;
        freeze_ever_presented = true;
        freeze_last_present_ns = now;
        if (freeze_recorded) {
            Common::CrashRecord::Clear();
            freeze_recorded = false;
            LOG_INFO(Frontend, "Freeze check: recovered after presenting frames again");
        }
        return;
    }
    if (freeze_recorded) {
        return;
    }
    const s64 baseline =
        freeze_last_present_ns != 0 ? freeze_last_present_ns : freeze_session_start_ns;
    const s64 waited = now - baseline;
    const s64 threshold = (freeze_ever_presented ? 30LL : 60LL) * 1'000'000'000LL;
    if (waited >= threshold) {
        const int seconds =
            std::min(86400, static_cast<int>(waited / 1'000'000'000LL));
        LOG_WARNING(Frontend,
                    "Freeze check: recorded {} after {} s (presented before: {})",
                    freeze_ever_presented ? "no_frames" : "no_first_frame", seconds,
                    freeze_ever_presented ? "yes" : "no");
        CrashReports::RecordFreeze(crash_facts, seconds, seconds, freeze_ever_presented);
        freeze_recorded = true;
    }
}

void MainWindow::OnEdenDependencies() {
    DepsDialog depsDialog(this);
    depsDialog.exec();
}

void MainWindow::OnDataDialog() {
    DataDialog dataDialog(this);
    dataDialog.exec();

    OnGameListRefresh();
}

void MainWindow::OnToggleFilterBar() {
    game_list->SetFilterVisible(ui->action_Show_Filter_Bar->isChecked());
    if (ui->action_Show_Filter_Bar->isChecked())
        game_list->SetFilterFocus();
    else
        game_list->ClearFilter();
}

void MainWindow::OnToggleStatusBar() {
    if (fullscreen_window == this) {
        const QSignalBlocker blocker{ui->action_Show_Status_Bar};
        ui->action_Show_Status_Bar->setChecked(!ui->action_Show_Status_Bar->isChecked());
        statusBar()->setVisible(!statusBar()->isVisible());
        return;
    }
    statusBar()->setVisible(ui->action_Show_Status_Bar->isChecked());
}

void MainWindow::OnTogglePerfOverlay() {
    if (perf_overlay)
        perf_overlay->setVisible(ui->action_Show_Performance_Overlay->isChecked());
    UpdateShaderStatusOverlay();
}

void MainWindow::UpdateShaderStatusOverlay() {
    if (!shader_status_overlay) {
        return;
    }
    if (ui->action_Show_Shader_Status_Overlay->isChecked() && !shader_building_label->isHidden()) {
        shader_status_overlay->SetStatus(shader_building_label->text(),
                                        perf_overlay ? perf_overlay->VisibleGeometry() : QRect{});
    } else {
        shader_status_overlay->SetStatus({});
    }
}

#ifdef HAS_RESHADE
void MainWindow::OnPostProcessingShaders() {
    if (post_processing_dialog == nullptr) {
        post_processing_dialog = new ConfigurePostProcessing(this);
        connect(post_processing_dialog, &QDialog::finished, post_processing_dialog, [this]() {
            post_processing_dialog->deleteLater();
            post_processing_dialog = nullptr;
            UpdatePostShaderText();
        });
    }

    post_processing_dialog->show();
    post_processing_dialog->raise();
    post_processing_dialog->activateWindow();
}
#endif

void MainWindow::OnGameListRefresh() {
    QtCommon::Game::ResetMetadata(false);
    game_list->RefreshGameDirectory();
    game_list->RefreshExternalContent();
    SetFirmwareVersion();
}

#ifdef EGLANTINE_NX_TOOLS
bool MainWindow::PrepareNxWrite() {
    if (boot_in_progress || close_pending || nx_write_in_progress) {
        return false;
    }
    if (emulation_running || QtCommon::system->IsPoweredOn()) {
        QMessageBox::information(this, tr("NX Archive"),
                                 tr("Stop emulation before changing the archive or its sources."));
        return false;
    }
    nx_write_in_progress = true;
    game_list->SetScanEnabled(false);
    QtCommon::provider->ClearAllEntries();
    return true;
}
#endif

void MainWindow::OnGameListConvertToNup(const std::string& game_path) {
    if (nup_running)
        return;

    const auto root =
        FileSys::Nup::DumpRootFromMain(std::filesystem::path{Common::FS::ToU8String(game_path)});
    if (!root)
        return;
    const QString convert_title = tr("Convert to NUP");
    const auto archive = FileSys::Nup::DefaultArchivePath(*root);
    if (std::filesystem::exists(archive)) {
        QMessageBox::information(
            this, convert_title,
            tr("The target archive already exists:\n%1")
                .arg(QString::fromStdString(Common::FS::PathToUTF8String(archive))));
        return;
    }

    const bool resume = FileSys::Nup::HasResumableJournal(archive);
    bool delete_sources = resume;
    FileSys::Nup::Metadata metadata;
    QString progress_title;
    QPixmap progress_icon;
    if (resume) {
        if (QMessageBox::question(this, tr("Resume Conversion"),
                                  tr("Resume the interrupted conversion?"),
                                  QMessageBox::Yes | QMessageBox::No) != QMessageBox::Yes)
            return;
    } else {
        u64 needed{};
        {
            std::error_code ec;
            for (std::filesystem::recursive_directory_iterator it(*root, ec), end; !ec && it != end;
                 it.increment(ec)) {
                if (it->is_regular_file(ec))
                    needed += it->file_size(ec);
            }
        }
        std::error_code space_error;
        const auto space = std::filesystem::space(archive.parent_path(), space_error);
        NupMetadataDialog dialog(*root, archive, needed, space_error ? 0 : space.available, this);
        if (dialog.exec() != QDialog::Accepted)
            return;
        delete_sources = dialog.DeleteSources();
        metadata = dialog.Metadata();
        progress_title = dialog.DisplayName();
        progress_icon = dialog.CurrentIcon();
    }

    nup_running = true;
    nup_source_path = game_path;
    game_list->SetNupConversionRunning(true);
    nup_cancel = std::make_shared<std::atomic_bool>(false);
    nup_progress =
        new NupProgressDialog(tr("Converting to NUP"), progress_title, progress_icon, this);
    connect(nup_progress, &NupProgressDialog::CancelRequested, this, [this, cancel = nup_cancel] {
        cancel->store(true);
        if (nup_progress)
            nup_progress->SetCancelling();
    });
    nup_progress->show();

    const auto cancel = nup_cancel;
    auto last_update = std::make_shared<std::chrono::steady_clock::time_point>();
    nup_watcher.setFuture(QtConcurrent::run([this, root = *root, archive, delete_sources, metadata,
                                             cancel, last_update] {
        std::string error;
        const auto on_progress = [this, last_update](const FileSys::Nup::PackProgress& progress) {
            const auto now = std::chrono::steady_clock::now();
            if (now - *last_update < std::chrono::milliseconds(200))
                return;
            *last_update = now;
            QMetaObject::invokeMethod(
                this,
                [this, progress] {
                    if (!nup_progress)
                        return;
                    nup_progress->SetProgress(progress);
                },
                Qt::QueuedConnection);
        };
        const auto result = FileSys::Nup::PackDump(
            root, archive, {.delete_sources = delete_sources, .metadata = metadata}, on_progress,
            cancel.get(), &error);
        QMetaObject::invokeMethod(
            this,
            [this, result, delete_sources, error] {
                nup_running = false;
                nup_source_path.clear();
                game_list->SetNupConversionRunning(false);
                if (nup_progress) {
                    nup_progress->Finish();
                    nup_progress->deleteLater();
                    nup_progress = nullptr;
                }
                nup_cancel.reset();
                switch (result) {
                case FileSys::Nup::PackResult::Success:
                    QMessageBox::information(
                        this, tr("Conversion Complete"),
                        delete_sources ? tr("The NUP was created and the loose folder was "
                                            "removed.")
                                       : tr("The NUP was created. You can delete the loose "
                                            "folder if you no longer need it."));
                    OnGameListRefresh();
                    break;
                case FileSys::Nup::PackResult::Cancelled:
                    if (delete_sources)
                        QMessageBox::information(this, tr("Conversion Cancelled"),
                                                 tr("The conversion can be resumed by choosing "
                                                    "Convert to NUP again."));
                    break;
                case FileSys::Nup::PackResult::InvalidSource:
                case FileSys::Nup::PackResult::IoError:
                    QMessageBox::critical(this, tr("Conversion Failed"),
                                          QString::fromStdString(error));
                    break;
                }
            },
            Qt::QueuedConnection);
        return result;
    }));
}

void MainWindow::OnGameListPrepareShaderWarm(u64 program_id, const std::string& game_path) {
    if (shader_warm_dialog) {
        if (shader_warm_dialog->IsRunning()) {
            shader_warm_dialog->raise();
            shader_warm_dialog->activateWindow();
            return;
        }
        shader_warm_dialog->close();
    }
    if (QtCommon::emu_thread != nullptr) {
        QMessageBox::information(this, tr("Pre-compile Shaders"),
                                 tr("Close the running game first."));
        return;
    }
    if (nup_running && game_path == nup_source_path) {
        QMessageBox::information(this, tr("Pre-compile Shaders"),
                                 tr("This game is being converted. Try again when it is done."));
        return;
    }
    auto path = std::filesystem::path{std::u8string{game_path.begin(), game_path.end()}};
    if (std::error_code ec; std::filesystem::is_directory(path, ec)) {
        path /= "main";
    }
    shader_warm_dialog = new ShaderWarmDialog(*QtCommon::system, path, program_id, this);
    shader_warm_dialog->setAttribute(Qt::WA_DeleteOnClose);
    shader_warm_dialog->show();
    shader_warm_dialog->Start();
}

void MainWindow::OnGameListDeleteShaderWarm(u64 program_id) {
    if (shader_warm_dialog && shader_warm_dialog->IsRunning() &&
        shader_warm_dialog->TitleId() == program_id) {
        QMessageBox::information(this, tr("Delete Pre-compiled Shaders"),
                                 tr("This game's shaders are being pre-compiled. Try again when "
                                    "it is done."));
        shader_warm_dialog->raise();
        shader_warm_dialog->activateWindow();
        return;
    }
    if (QMessageBox::question(this, tr("Delete Pre-compiled Shaders"),
                              tr("Delete the pre-compiled shaders of this game? You can "
                                 "pre-compile them again at any time."),
                              QMessageBox::Yes | QMessageBox::No) != QMessageBox::Yes) {
        return;
    }
    std::string error;
    if (!DeleteShaderWarmFiles(program_id, error)) {
        QMessageBox::critical(
            this, tr("Delete Pre-compiled Shaders"),
            tr("The files could not be deleted: %1").arg(QString::fromStdString(error)));
    }
}

void MainWindow::OnGameListExtractNup(const std::string& game_path) {
    if (nup_running) {
        return;
    }
    const auto to_path = [](const std::string& utf8) {
        return std::filesystem::path{std::u8string{utf8.begin(), utf8.end()}};
    };
    const auto archive = to_path(game_path);
    const auto out_dir =
        QFileDialog::getSaveFileName(this, tr("Extract NUP"),
                                     QString::fromStdString(Common::FS::PathToUTF8String(
                                         FileSys::Nup::DefaultExtractPath(archive))));
    if (out_dir.isEmpty()) {
        return;
    }
    const auto out_path = to_path(out_dir.toStdString());
    if (std::filesystem::exists(out_path)) {
        QMessageBox::information(this, tr("Extract NUP"),
                                 tr("The target directory already exists:\n%1").arg(out_dir));
        return;
    }
    const auto probed = FileSys::Nup::ProbeNupMetadata(archive);
    const QString progress_title = QString::fromStdString(probed.title_name).trimmed().isEmpty()
                                       ? tr("Extracting NUP")
                                       : QString::fromStdString(probed.title_name);
    QPixmap progress_icon;
    if (!probed.icon.empty()) {
        progress_icon.loadFromData(probed.icon.data(), static_cast<uint>(probed.icon.size()));
    }

    nup_running = true;
    nup_source_path = game_path;
    game_list->SetNupConversionRunning(true);
    nup_cancel = std::make_shared<std::atomic_bool>(false);
    nup_progress = new NupProgressDialog(tr("Extracting NUP"), progress_title, progress_icon, this);
    connect(nup_progress, &NupProgressDialog::CancelRequested, this, [this, cancel = nup_cancel] {
        cancel->store(true);
        if (nup_progress) {
            nup_progress->SetCancelling();
        }
    });
    nup_progress->show();

    const auto cancel = nup_cancel;
    auto last_update = std::make_shared<std::chrono::steady_clock::time_point>();
    nup_watcher.setFuture(QtConcurrent::run([this, archive, out_path, cancel, last_update] {
        std::string error;
        const auto on_progress = [this, last_update](const FileSys::Nup::PackProgress& progress) {
            const auto now = std::chrono::steady_clock::now();
            if (now - *last_update < std::chrono::milliseconds(200)) {
                return;
            }
            *last_update = now;
            QMetaObject::invokeMethod(
                this,
                [this, progress] {
                    if (!nup_progress) {
                        return;
                    }
                    nup_progress->SetProgress(progress);
                },
                Qt::QueuedConnection);
        };
        const auto result =
            FileSys::Nup::ExtractNup(archive, out_path, on_progress, cancel.get(), &error);
        QMetaObject::invokeMethod(
            this,
            [this, result, error, out_path] {
                nup_running = false;
                nup_source_path.clear();
                game_list->SetNupConversionRunning(false);
                if (nup_progress) {
                    nup_progress->Finish();
                    nup_progress->deleteLater();
                    nup_progress = nullptr;
                }
                nup_cancel.reset();
                switch (result) {
                case FileSys::Nup::ExtractResult::Success:
                    QMessageBox::information(
                        this, tr("Extraction Complete"),
                        tr("The NUP was extracted. You can delete the NUP file if you no longer "
                           "need it."));
                    game_list->RefreshGameDirectory();
                    break;
                case FileSys::Nup::ExtractResult::Cancelled:
                    break;
                case FileSys::Nup::ExtractResult::InvalidSource:
                case FileSys::Nup::ExtractResult::IoError:
                    QMessageBox::critical(this, tr("Extraction Failed"),
                                          QString::fromStdString(error));
                    break;
                }
            },
            Qt::QueuedConnection);
        return FileSys::Nup::PackResult::Success;
    }));
}

void MainWindow::OnGameListExtractMusic(const std::string& game_path) {
    if (nup_running) {
        return;
    }
    FileSys::Music::SourceInfo info;
    if (!FileSys::Music::ScanMusic(game_path, info)) {
        QMessageBox::warning(this, tr("Audio Explorer"),
                             tr("No music could be found in this game. Only NUP archives and "
                                "loose folder dumps are supported."));
        return;
    }
    if (info.stream_count == 0) {
        QMessageBox::information(this, tr("Audio Explorer"),
                                 tr("No music streams were found in this game."));
        return;
    }

    MusicExtractDialog dialog(info, this);
    if (dialog.exec() != QDialog::Accepted) {
        return;
    }
    FileSys::Music::Options options;
    options.out_dir = dialog.OutDir();
    options.layout = dialog.Layout();
    options.encoding = dialog.Encoding();
    options.kinds = dialog.Kinds();
    options.cover_override = dialog.CoverOverride();
    if (options.out_dir.empty()) {
        return;
    }

    const QString progress_title = QString::fromStdString(info.game_title).trimmed().isEmpty()
                                       ? tr("Extracting Music")
                                       : QString::fromStdString(info.game_title);
    nup_running = true;
    nup_source_path = game_path;
    game_list->SetNupConversionRunning(true);
    nup_cancel = std::make_shared<std::atomic_bool>(false);
    nup_progress = new NupProgressDialog(tr("Extracting Music"), progress_title, {}, this);
    connect(nup_progress, &NupProgressDialog::CancelRequested, this, [this, cancel = nup_cancel] {
        cancel->store(true);
        if (nup_progress) {
            nup_progress->SetCancelling();
        }
    });
    nup_progress->show();

    const auto cancel = nup_cancel;
    auto last_update = std::make_shared<std::chrono::steady_clock::time_point>();
    nup_watcher.setFuture(QtConcurrent::run([this, game_path, options, cancel, last_update] {
        std::string error;
        FileSys::Music::Summary summary;
        const auto on_progress = [this, last_update](const FileSys::Music::Progress& progress) {
            const auto now = std::chrono::steady_clock::now();
            if (now - *last_update < std::chrono::milliseconds(200)) {
                return;
            }
            *last_update = now;
            QMetaObject::invokeMethod(
                this,
                [this, progress] {
                    if (!nup_progress) {
                        return;
                    }
                    nup_progress->SetProgress(
                        FileSys::Nup::PackProgress{progress.bytes_done, progress.bytes_total,
                                                   progress.files_done, progress.files_total});
                },
                Qt::QueuedConnection);
        };
        const auto result = FileSys::Music::ExtractMusic(game_path, options, on_progress,
                                                         cancel.get(), &summary, &error);
        QMetaObject::invokeMethod(
            this,
            [this, result, summary, error, out_dir = options.out_dir] {
                nup_running = false;
                nup_source_path.clear();
                game_list->SetNupConversionRunning(false);
                if (nup_progress) {
                    nup_progress->Finish();
                    nup_progress->deleteLater();
                    nup_progress = nullptr;
                }
                nup_cancel.reset();
                switch (result) {
                case FileSys::Music::Result::Success: {
                    QString text =
                        tr("%1 track(s) extracted to:\n%2")
                            .arg(summary.files_ok)
                            .arg(QString::fromStdString(Common::FS::PathToUTF8String(out_dir)));
                    if (summary.duplicates > 0) {
                        text += tr("\n%1 duplicate track(s) were flagged in manifest.csv.")
                                    .arg(summary.duplicates);
                    }
                    if (summary.files_failed > 0) {
                        text += tr("\n%1 stream(s) could not be decoded - see manifest.csv.")
                                    .arg(summary.files_failed);
                    }
                    QMessageBox::information(this, tr("Extraction Complete"), text);
                    break;
                }
                case FileSys::Music::Result::Cancelled:
                    break;
                case FileSys::Music::Result::InvalidSource:
                case FileSys::Music::Result::NoMusic:
                case FileSys::Music::Result::IoError:
                    QMessageBox::critical(this, tr("Extraction Failed"),
                                          QString::fromStdString(error));
                    break;
                }
            },
            Qt::QueuedConnection);
        return FileSys::Nup::PackResult::Success;
    }));
}

void MainWindow::OnGameListEditNupMetadata(const std::string& game_path) {
    if (nup_running) {
        return;
    }
    const auto to_path = [](const std::string& utf8) {
        return std::filesystem::path{std::u8string{utf8.begin(), utf8.end()}};
    };
    const auto archive = to_path(game_path);
    NupEditDialog dialog(archive, this);
    if (dialog.exec() != QDialog::Accepted) {
        return;
    }
    const auto edit = dialog.Edit();
    if (!edit.title_name && !edit.icon && !edit.display_version && !edit.publisher &&
        !edit.localized_titles) {
        return;
    }
    const QString progress_title = dialog.DisplayName();
    const QPixmap progress_icon = dialog.CurrentIcon();

    nup_running = true;
    nup_source_path = game_path;
    game_list->SetNupConversionRunning(true);
    nup_cancel = std::make_shared<std::atomic_bool>(false);
    nup_progress =
        new NupProgressDialog(tr("Editing NUP Metadata"), progress_title, progress_icon, this);
    connect(nup_progress, &NupProgressDialog::CancelRequested, this, [this, cancel = nup_cancel] {
        cancel->store(true);
        if (nup_progress) {
            nup_progress->SetCancelling();
        }
    });
    nup_progress->show();

    const auto cancel = nup_cancel;
    auto last_update = std::make_shared<std::chrono::steady_clock::time_point>();
    nup_watcher.setFuture(QtConcurrent::run([this, archive, edit, cancel, last_update] {
        std::string error;
        const auto on_progress = [this, last_update](const FileSys::Nup::PackProgress& progress) {
            const auto now = std::chrono::steady_clock::now();
            if (now - *last_update < std::chrono::milliseconds(200)) {
                return;
            }
            *last_update = now;
            QMetaObject::invokeMethod(
                this,
                [this, progress] {
                    if (!nup_progress) {
                        return;
                    }
                    nup_progress->SetProgress(progress);
                },
                Qt::QueuedConnection);
        };
        const auto result =
            FileSys::Nup::EditNupMetadata(archive, edit, &error, cancel.get(), on_progress);
        QMetaObject::invokeMethod(
            this,
            [this, result, error] {
                nup_running = false;
                nup_source_path.clear();
                game_list->SetNupConversionRunning(false);
                if (nup_progress) {
                    nup_progress->Finish();
                    nup_progress->deleteLater();
                    nup_progress = nullptr;
                }
                nup_cancel.reset();
                switch (result) {
                case FileSys::Nup::EditResult::Success:
                    QMessageBox::information(this, tr("Edit Complete"),
                                             tr("The NUP metadata was updated."));
                    QtCommon::Game::ResetMetadata(false);
                    game_list->RefreshGameDirectory();
                    break;
                case FileSys::Nup::EditResult::NoChange:
                case FileSys::Nup::EditResult::Cancelled:
                    break;
                case FileSys::Nup::EditResult::InvalidSource:
                case FileSys::Nup::EditResult::IoError:
                    QMessageBox::critical(this, tr("Edit Failed"), QString::fromStdString(error));
                    break;
                }
            },
            Qt::QueuedConnection);
        return FileSys::Nup::PackResult::Success;
    }));
}

bool MainWindow::LaunchFirmwareApplet(u64 raw_program_id,
                                      std::optional<Service::NFP::CabinetMode> cabinet_mode,
                                      bool report_errors) {
    auto const program_id = Service::AM::AppletProgramId(raw_program_id);
    auto result = FirmwareManager::VerifyFirmware(*QtCommon::system.get());
    using namespace QtCommon::StringLookup;
    switch (result) {
    case FirmwareManager::ErrorFirmwareMissing:
        if (report_errors) {
            QMessageBox::warning(this, tr("No firmware available"),
                                 Lookup(FwCheckErrorFirmwareMissing));
        }
        return false;
    case FirmwareManager::ErrorFirmwareCorrupted:
        if (report_errors) {
            QMessageBox::warning(this, tr("Firmware Corrupted"),
                                 Lookup(FwCheckErrorFirmwareCorrupted));
        }
        return false;
    default:
        break;
    }
    auto bis_system = QtCommon::system->GetFileSystemController().GetSystemNANDContents();
    if (auto applet_nca =
            bis_system->GetEntry(u64(program_id), FileSys::ContentRecordType::Program);
        applet_nca) {
        if (auto const applet_id =
                [program_id] {
                    using namespace Service::AM;
                    switch (program_id) {
                    case AppletProgramId::OverlayDisplay:
                        return AppletId::OverlayDisplay;
                    case AppletProgramId::QLaunch:
                        return AppletId::QLaunch;
                    case AppletProgramId::Starter:
                        return AppletId::Starter;
                    case AppletProgramId::Auth:
                        return AppletId::Auth;
                    case AppletProgramId::Cabinet:
                        return AppletId::Cabinet;
                    case AppletProgramId::Controller:
                        return AppletId::Controller;
                    case AppletProgramId::DataErase:
                        return AppletId::DataErase;
                    case AppletProgramId::Error:
                        return AppletId::Error;
                    case AppletProgramId::NetConnect:
                        return AppletId::NetConnect;
                    case AppletProgramId::ProfileSelect:
                        return AppletId::ProfileSelect;
                    case AppletProgramId::SoftwareKeyboard:
                        return AppletId::SoftwareKeyboard;
                    case AppletProgramId::MiiEdit:
                        return AppletId::MiiEdit;
                    case AppletProgramId::Web:
                        return AppletId::Web;
                    case AppletProgramId::Shop:
                        return AppletId::Shop;
                    case AppletProgramId::PhotoViewer:
                        return AppletId::PhotoViewer;
                    case AppletProgramId::Settings:
                        return AppletId::Settings;
                    case AppletProgramId::OfflineWeb:
                        return AppletId::OfflineWeb;
                    case AppletProgramId::LoginShare:
                        return AppletId::LoginShare;
                    case AppletProgramId::WebAuth:
                        return AppletId::WebAuth;
                    case AppletProgramId::MyPage:
                        return AppletId::MyPage;
                    default:
                        return AppletId::None;
                    }
                }();
            applet_id != Service::AM::AppletId::None) {
            QtCommon::system->GetFrontendAppletHolder().SetCurrentAppletId(applet_id);
            if (cabinet_mode)
                QtCommon::system->GetFrontendAppletHolder().SetCabinetMode(*cabinet_mode);
            auto const filename = QString::fromStdString((applet_nca->GetFullPath()));
            UISettings::values.roms_path = QFileInfo(filename).path().toStdString();
            BootGame(filename, LibraryAppletParameters(u64(program_id), applet_id));
            return true;
        } else {
            if (report_errors) {
                QMessageBox::warning(this, tr("Unknown applet"),
                                     tr("Applet doesn't map to a known value."));
            }
        }
    } else {
        if (report_errors) {
            QMessageBox::warning(this, tr("Record not found"),
                                 tr("Applet not found. Please reinstall firmware."));
        }
    }
    return false;
}

void MainWindow::OnCreateHomeMenuDesktopShortcut() {
    QtCommon::Game::CreateHomeMenuShortcut(QtCommon::Game::ShortcutTarget::Desktop);
}

void MainWindow::OnCreateHomeMenuApplicationMenuShortcut() {
    QtCommon::Game::CreateHomeMenuShortcut(QtCommon::Game::ShortcutTarget::Applications);
}

void MainWindow::OnCaptureScreenshot() {
    if (QtCommon::emu_thread == nullptr || !QtCommon::emu_thread->IsRunning())
        return;

    const u64 title_id = QtCommon::system->GetApplicationProcessProgramID();
    const auto screenshot_path =
        QString::fromStdString(Common::FS::GetEdenPathString(Common::FS::EdenPath::ScreenshotsDir));
    const auto date =
        QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd_hh-mm-ss-zzz"));
    QString filename = QStringLiteral("%1/%2_%3.png")
                           .arg(screenshot_path)
                           .arg(title_id, 16, 16, QLatin1Char{'0'})
                           .arg(date);

    if (!Common::FS::CreateDir(screenshot_path.toStdString()))
        return;

#ifdef _WIN32
    if (UISettings::values.enable_screenshot_save_as) {
        OnPauseGame();
        filename = QFileDialog::getSaveFileName(this, tr("Capture Screenshot"), filename,
                                                tr("PNG Image (*.png)"));
        OnStartGame();
        if (filename.isEmpty()) {
            return;
        }
    }
#endif
    render_window->CaptureScreenshot(filename);
}

#ifdef ENABLE_UPDATE_CHECKER
static std::string SkippedUpdateKey(const Common::Net::Release& release) {
    if (release.commit.empty() || !UpdateChecker::ParseDailyTag(release.tag)) {
        return release.tag;
    }
    return release.tag + "@" + release.commit;
}

void MainWindow::CheckForUpdates(bool manual) {
    if (update_check_running) {
        update_check_manual |= manual;
        return;
    }

    update_check_channel =
        UpdateChecker::ChannelOfSetting(UISettings::values.update_channel.GetValue());
    update_check_running = true;
    update_check_manual = manual;
    update_future = QtConcurrent::run(
        [channel = update_check_channel, platform = UpdateChecker::DownloadPlatform(
                                             UISettings::values.update_variant.GetValue())]() {
            return UpdateChecker::Check(channel, platform);
        });
    update_watcher.setFuture(update_future);
}

void MainWindow::OnVersionManager() {
    VersionManagerDialog dialog(this);
    dialog.exec();
}

void MainWindow::OnCheckForUpdates() {
    if (tester_monitor) {
        tester_monitor->CheckNow();
        return;
    }
    if (!UpdateChecker::BuildChannel()) {
        QMessageBox::information(
            this, tr("Check for Updates"),
            tr("This build is not a tagged release or a daily build, so it does not check "
               "for updates."));
        return;
    }
    CheckForUpdates(true);
}

void MainWindow::OnEmulatorUpdateAvailable() {
    const bool manual = std::exchange(update_check_manual, false);
    update_check_running = false;

    const auto result = update_future.result();
    const auto channel = update_check_channel;
    const auto title = tr("Check for Updates");

    if (result.failure != UpdateChecker::Failure::None) {
        LOG_WARNING(Frontend, "Update check failed: {} (HTTP status {})",
                    static_cast<int>(result.failure), result.status);
        if (!manual) {
            return;
        }
        switch (result.failure) {
        case UpdateChecker::Failure::RateLimited:
            QMessageBox::warning(this, title,
                                 tr("GitHub is limiting requests from your network right now. "
                                    "Please try again later."));
            break;
        case UpdateChecker::Failure::Http:
            QMessageBox::warning(this, title,
                                 tr("GitHub answered with HTTP error %1. Please try again later.")
                                     .arg(result.status));
            break;
        case UpdateChecker::Failure::NotReleaseBuild:
            QMessageBox::information(
                this, title,
                tr("This build is not a tagged release or a daily build, so it does not check "
                   "for updates."));
            break;
        default:
            QMessageBox::warning(
                this, title,
                tr("Could not reach GitHub. Check your internet connection and try again."));
            break;
        }
        return;
    }

    if (!result.update) {
        if (manual) {
            QMessageBox::information(
                this, title,
                tr("You are running the newest version on the %1 channel (%2).")
                    .arg(UpdateDialog::ChannelName(channel),
                         QString::fromStdString(Common::BuildDisplayName())));
        }
        return;
    }

    const auto& release = *result.update;
    if (!manual) {
        if (UISettings::values.skipped_update.GetValue() == SkippedUpdateKey(release)) {
            return;
        }
        if (result.channel_switch) {
            return;
        }
    }

    UpdateDialog dialog(release, channel, this);
    if (dialog.exec() == UpdateDialog::SkipVersion) {
        UISettings::values.skipped_update.SetValue(SkippedUpdateKey(release));
        config->SaveAllValues();
    }
}
#endif

void MainWindow::OnApplicationChanged(u64 program_id) {
    if (!emulation_running || program_id == 0)
        return;

    std::string title_name;
    std::string title_version;

    const FileSys::PatchManager pm(program_id, QtCommon::system->GetFileSystemController(),
                                   QtCommon::system->GetContentProvider());
    if (const auto metadata = pm.GetControlMetadata(); metadata.first != nullptr) {
        title_version = metadata.first->GetVersionString();
        title_name = metadata.first->GetApplicationName();
    }
    if (title_name.empty()) {
        title_name = fmt::format("{:016X}", program_id);
    }
    const std::string crash_title = title_name;

    if (const auto* process = QtCommon::system->Kernel().ApplicationProcess(); process != nullptr) {
        const auto instruction_set_suffix = process->Is64Bit() ? tr("(64-bit)") : tr("(32-bit)");
        title_name =
            tr("%1 %2", "%1 is the title name. %2 indicates if the title is 64-bit or 32-bit")
                .arg(QString::fromStdString(title_name), instruction_set_suffix)
                .toStdString();
    }

    LOG_INFO(Frontend, "Now running: {:016X} | {} | {}", program_id, title_name, title_version);

    crash_facts.program_id = program_id;
    crash_facts.game_title = crash_title;
    crash_facts.game_version = title_version;
    crash_facts.loading = false;
    CrashReports::SetSessionContext(crash_facts);

    UpdateWindowTitle(title_name, title_version,
                      QtCommon::system->GPU().Renderer().GetDeviceVendor());

    if (play_time_manager)
        play_time_manager->SetProgramId(program_id);

    UpdateDeleteSaveSlotAction();
}

void MainWindow::UpdateWindowTitle(std::string_view title_name, std::string_view title_version,
                                   std::string_view gpu_vendor) {
    static const std::string build_id = std::string{Common::g_build_id};
    static const std::string yuzu_title = Common::BuildDisplayName();

    const auto override_title =
        fmt::format(fmt::runtime(std::string(Common::g_title_bar_format_idle)), build_id);
    const auto window_title = override_title.empty() ? yuzu_title : override_title;

    if (title_name.empty()) {
        setWindowTitle(QString::fromStdString(window_title));
    } else {
        const auto run_title = [window_title, title_name, title_version, gpu_vendor]() {
            if (title_version.empty()) {
                return fmt::format("{} | {} | {}", window_title, title_name, gpu_vendor);
            }
            return fmt::format("{} | {} | {} | {}", window_title, title_name, title_version,
                               gpu_vendor);
        }();
        setWindowTitle(QString::fromStdString(run_title));
    }
}

std::string MainWindow::CreateTASFramesString(
    std::array<size_t, InputCommon::TasInput::PLAYER_NUMBER> frames) const {
    std::string string = "";
    size_t maxPlayerIndex = 0;
    for (size_t i = 0; i < frames.size(); i++) {
        if (frames[i] != 0) {
            if (maxPlayerIndex != 0)
                string += ", ";
            while (maxPlayerIndex++ != i)
                string += "0, ";
            string += std::to_string(frames[i]);
        }
    }
    return string;
}

QString MainWindow::GetTasStateDescription() const {
    auto [tas_status, current_tas_frame, total_tas_frames] = input_subsystem->GetTas()->GetStatus();
    std::string tas_frames_string = CreateTASFramesString(total_tas_frames);
    switch (tas_status) {
    case InputCommon::TasInput::TasState::Running:
        return tr("TAS state: Running %1/%2")
            .arg(current_tas_frame)
            .arg(QString::fromStdString(tas_frames_string));
    case InputCommon::TasInput::TasState::Recording:
        return tr("TAS state: Recording %1").arg(total_tas_frames[0]);
    case InputCommon::TasInput::TasState::Stopped:
        return tr("TAS state: Idle %1/%2")
            .arg(current_tas_frame)
            .arg(QString::fromStdString(tas_frames_string));
    default:
        return tr("TAS State: Invalid");
    }
}

void MainWindow::OnTasStateChanged() {
    bool is_running = false;
    bool is_recording = false;
    if (emulation_running) {
        const InputCommon::TasInput::TasState tas_status =
            std::get<0>(input_subsystem->GetTas()->GetStatus());
        is_running = tas_status == InputCommon::TasInput::TasState::Running;
        is_recording = tas_status == InputCommon::TasInput::TasState::Recording;
    }

    ui->action_TAS_Start->setText(is_running ? tr("&Stop Running") : tr("&Start"));
    ui->action_TAS_Record->setText(is_recording ? tr("Stop R&ecording") : tr("R&ecord"));

    ui->action_TAS_Start->setEnabled(emulation_running);
    ui->action_TAS_Record->setEnabled(emulation_running);
    ui->action_TAS_Reset->setEnabled(emulation_running);
}

void MainWindow::UpdateStatusBar() {
    if (QtCommon::emu_thread == nullptr || !QtCommon::system->IsPoweredOn()) {
        status_bar_update_timer.stop();
        return;
    }

    if (Settings::values.tas_enable)
        tas_label->setText(GetTasStateDescription());
    else
        tas_label->clear();

    auto results = QtCommon::system->GetAndResetPerfStats();
    auto& shader_notify = QtCommon::system->GPU().ShaderNotify();
    const int shaders_building = shader_notify.ShadersBuilding();

    emit statsUpdated(results, shader_notify);

    if (shaders_building > 0) {
        shader_building_label->setText(tr("Building: %n shader(s)", "", shaders_building));
        shader_building_label->setVisible(true);
    } else {
        shader_building_label->setVisible(false);
    }
    UpdateShaderStatusOverlay();

    const auto res_info = Settings::values.resolution_info;
    const auto res_scale = res_info.up_factor;
    res_scale_label->setText(
        tr("Scale: %1x", "%1 is the resolution scaling factor").arg(res_scale));

    if (Settings::values.use_speed_limit.GetValue()) {
        emu_speed_label->setText(tr("Speed: %1% / %2%")
                                     .arg(results.emulation_speed * 100.0, 0, 'f', 0)
                                     .arg(Settings::SpeedLimit()));
    } else {
        emu_speed_label->setText(tr("Speed: %1%").arg(results.emulation_speed * 100.0, 0, 'f', 0));
    }

    QString fpsText = tr("Game: %1 FPS").arg(std::round(results.average_game_fps), 0, 'f', 0);
    if (!m_fpsSuffix.isEmpty())
        fpsText = fpsText % QStringLiteral(" (%1)").arg(m_fpsSuffix);

    game_fps_label->setText(fpsText);
    UpdateSessionTimer();

    emu_frametime_label->setText(tr("Frame: %1 ms").arg(results.frametime * 1000.0, 0, 'f', 2));

    res_scale_label->setVisible(true);
    emu_speed_label->setVisible(!Settings::values.use_multi_core.GetValue());
    game_fps_label->setVisible(true);
    emu_frametime_label->setVisible(true);
    firmware_label->setVisible(false);
}

void MainWindow::UpdateSessionTimer() {
    if (!session_timer_label) {
        return;
    }

    if (!session_timer.isValid() || !UISettings::values.show_session_timer.GetValue()) {
        session_timer_label->hide();
        return;
    }

    const auto seconds = session_timer.elapsed() / 1000;
    const auto time = QStringLiteral("%1:%2:%3")
                          .arg(seconds / 3600, 2, 10, QLatin1Char('0'))
                          .arg((seconds / 60) % 60, 2, 10, QLatin1Char('0'))
                          .arg(seconds % 60, 2, 10, QLatin1Char('0'));
    session_timer_label->setText(tr("Run: %1").arg(time));
    session_timer_label->show();
}

void MainWindow::UpdateGPUAccuracyButton() {
    const auto gpu_accuracy = Settings::values.gpu_accuracy.GetValue();
    const auto gpu_accuracy_text =
        ConfigurationShared::gpu_accuracy_texts_map.find(gpu_accuracy)->second;
    gpu_accuracy_button->setText(gpu_accuracy_text.toUpper());
    gpu_accuracy_button->setChecked(gpu_accuracy != Settings::GpuAccuracy::Low);
}

void MainWindow::UpdateGraphicsPathButton() {
    const auto path = Settings::values.graphics_path.GetValue();
    graphics_path_button->setText(
        ConfigurationShared::graphics_path_texts_map.find(path)->second.toUpper());
    graphics_path_button->setChecked(path == Settings::GraphicsPath::Hle);
}

void MainWindow::UpdateDockedButton() {
    const auto console_mode = Settings::values.use_docked_mode.GetValue();
    dock_status_button->setChecked(Settings::IsDockedMode());
    dock_status_button->setText(
        ConfigurationShared::use_docked_mode_texts_map.find(console_mode)->second.toUpper());
}

void MainWindow::UpdateAPIText() {
    const auto api = Settings::values.renderer_backend.GetValue();
    const auto renderer_status_text =
        ConfigurationShared::renderer_backend_texts_map.find(api)->second;
    renderer_status_button->setText(renderer_status_text.toUpper());
}

void MainWindow::UpdateFilterText() {
    const auto filter = Settings::values.scaling_filter.GetValue();
    const auto filter_text = ConfigurationShared::scaling_filter_texts_map.find(filter)->second;
    filter_status_button->setText(filter_text.toUpper());
}

void MainWindow::UpdateAAText() {
    const auto aa_mode = Settings::values.anti_aliasing.GetValue();
    const auto aa_text = ConfigurationShared::anti_aliasing_texts_map.find(aa_mode)->second;
    aa_status_button->setChecked(aa_mode != Settings::AntiAliasing::None);
    aa_status_button->setText(aa_mode == Settings::AntiAliasing::None
                                  ? QStringLiteral(QT_TRANSLATE_NOOP("MainWindow", "NO AA"))
                                  : aa_text.toUpper());
}

#ifdef HAS_RESHADE
void MainWindow::UpdatePostShaderText() {
    const bool enabled = Settings::values.post_shader_enabled.GetValue();
    post_shader_status_button->setChecked(enabled);

    if (!enabled) {
        post_shader_status_button->setText(tr("NO FX"));
        return;
    }

    const std::string preset = VideoCore::GetActiveFxPreset();
    if (preset.empty()) {
        post_shader_status_button->setText(tr("FX"));
        return;
    }

    post_shader_status_button->setText(QString::fromStdString(preset).toUpper());
}
#endif

void MainWindow::UpdateVolumeUI() {
    const auto volume_value = static_cast<int>(Settings::values.volume.GetValue());
    volume_slider->setValue(volume_value);
    if (Settings::values.audio_muted) {
        volume_button->setChecked(false);
        volume_button->setText(tr("VOLUME: MUTE"));
    } else {
        volume_button->setChecked(true);
        volume_button->setText(tr("VOLUME: %1%", "Volume percentage (e.g. 50%)").arg(volume_value));
    }
}

void MainWindow::UpdateStatusButtons() {
    renderer_status_button->setChecked(Settings::values.renderer_backend.GetValue() ==
                                       Settings::RendererBackend::Vulkan);
    UpdateAPIText();
    UpdateGPUAccuracyButton();
    UpdateGraphicsPathButton();
    UpdateDockedButton();
    UpdateFilterText();
    UpdateAAText();
    UpdateVolumeUI();
}

void MainWindow::UpdateUISettings() {
    if (!ui->action_Fullscreen->isChecked()) {
        UISettings::values.geometry = saveGeometry();
        UISettings::values.renderwindow_geometry = render_window->saveGeometry();
    }
    UISettings::values.state = saveState();
    UISettings::values.single_window_mode = ui->action_Single_Window_Mode->isChecked();
    UISettings::values.fullscreen = ui->action_Fullscreen->isChecked();
    UISettings::values.show_filter_bar = ui->action_Show_Filter_Bar->isChecked();
    UISettings::values.show_status_bar = ui->action_Show_Status_Bar->isChecked();
    UISettings::values.show_perf_overlay = ui->action_Show_Performance_Overlay->isChecked();
    UISettings::values.show_shader_status_overlay =
        ui->action_Show_Shader_Status_Overlay->isChecked();

    UISettings::values.first_start = false;

    Settings::values.enable_overlay = ui->action_Enable_Overlay_Applet->isChecked();
}

void MainWindow::UpdateInputDrivers() {
    if (!input_subsystem)
        return;
    input_subsystem->PumpEvents();
}

void MainWindow::HideMouseCursor() {
    if (QtCommon::emu_thread == nullptr && UISettings::values.hide_mouse) {
        mouse_hide_timer.stop();
        ShowMouseCursor();
        return;
    }
    render_window->setCursor(QCursor(Qt::BlankCursor));
}

void MainWindow::ShowMouseCursor() {
    render_window->unsetCursor();
    if (QtCommon::emu_thread != nullptr && UISettings::values.hide_mouse)
        mouse_hide_timer.start();
}

void MainWindow::OnMouseActivity() {
    if (!Settings::values.mouse_panning) {
        ShowMouseCursor();
    }
}

void MainWindow::OnCheckFirmwareDecryption(bool prompt) {
    if (!ContentManager::AreKeysPresent() && !prompt) {
        LOG_WARNING(Frontend, "Decryption keys are missing: NCA, NSP and XCI games need them");
    } else if (!ContentManager::AreKeysPresent()) {
        const auto res = QtCommon::Frontend::Warning(
            tr("Derivation Components Missing"),
            tr("Decryption keys are missing. Install them now?"),
            QtCommon::Frontend::StandardButton::Yes | QtCommon::Frontend::StandardButton::No);

        if (res == QtCommon::Frontend::StandardButton::Yes)
            OnInstallDecryptionKeys();
    }

    SetFirmwareVersion();
    UpdateMenuState();
}


bool MainWindow::CheckFirmwarePresence() {
    return FirmwareManager::CheckFirmwarePresence(*QtCommon::system.get());
}

void MainWindow::SetFirmwareVersion() {
    const auto pair = FirmwareManager::GetFirmwareVersion(*QtCommon::system.get());
    const auto firmware_data = pair.first;
    const auto result = pair.second;

    if (result.IsError() || !CheckFirmwarePresence()) {
        LOG_INFO(Frontend, "Installed firmware: No firmware available");
        ui->menu_Applets->setEnabled(false);
        ui->menu_Create_Shortcuts->setEnabled(false);
        firmware_label->setVisible(false);
        return;
    }

    firmware_label->setVisible(true);
    ui->menu_Applets->setEnabled(true);
    ui->menu_Create_Shortcuts->setEnabled(true);

    const std::string display_version(firmware_data.display_version.data());
    const std::string display_title(firmware_data.display_title.data());

    LOG_INFO(Frontend, "Installed firmware: {}", display_version);

    firmware_label->setText(QString::fromStdString(display_version));
    firmware_label->setToolTip(QString::fromStdString(display_title));
}

void MainWindow::SetFPSSuffix() {
    switch (Settings::values.current_speed_mode.GetValue()) {
    case Settings::SpeedMode::Slow:
        m_fpsSuffix = tr("Slow");
        break;
    case Settings::SpeedMode::Turbo:
        m_fpsSuffix = tr("Turbo");
        break;
    case Settings::SpeedMode::Standard:
        const bool limited = Settings::values.use_speed_limit.GetValue();
        m_fpsSuffix = limited ? QString{} : tr("Unlocked");
        break;
    }
}

bool MainWindow::SelectRomFSDumpTarget(const FileSys::ContentProvider& installed, u64 program_id,
                                       u64* selected_title_id, u8* selected_content_record_type) {
    using ContentInfo = std::tuple<u64, FileSys::TitleType, FileSys::ContentRecordType>;
    boost::container::flat_set<ContentInfo> available_title_ids;

    const auto RetrieveEntries = [&](FileSys::TitleType title_type,
                                     FileSys::ContentRecordType record_type) {
        const auto entries = installed.ListEntriesFilter(title_type, record_type);
        for (const auto& entry : entries) {
            if (FileSys::GetBaseTitleID(entry.title_id) == program_id &&
                installed.GetEntry(entry)->GetStatus() == Loader::ResultStatus::Success) {
                available_title_ids.insert({entry.title_id, title_type, record_type});
            }
        }
    };

    RetrieveEntries(FileSys::TitleType::Application, FileSys::ContentRecordType::Program);
    RetrieveEntries(FileSys::TitleType::Application, FileSys::ContentRecordType::HtmlDocument);
    RetrieveEntries(FileSys::TitleType::Application, FileSys::ContentRecordType::LegalInformation);
    RetrieveEntries(FileSys::TitleType::AOC, FileSys::ContentRecordType::Data);

    if (available_title_ids.empty()) {
        return false;
    }

    size_t title_index = 0;

    if (available_title_ids.size() > 1) {
        QStringList list;
        for (auto& [title_id, title_type, record_type] : available_title_ids) {
            const auto hex_title_id = QString::fromStdString(fmt::format("{:X}", title_id));
            if (record_type == FileSys::ContentRecordType::Program) {
                list.push_back(QStringLiteral("Program [%1]").arg(hex_title_id));
            } else if (record_type == FileSys::ContentRecordType::HtmlDocument) {
                list.push_back(QStringLiteral("HTML document [%1]").arg(hex_title_id));
            } else if (record_type == FileSys::ContentRecordType::LegalInformation) {
                list.push_back(QStringLiteral("Legal information [%1]").arg(hex_title_id));
            } else {
                list.push_back(
                    QStringLiteral("DLC %1 [%2]").arg(title_id & 0x7FF).arg(hex_title_id));
            }
        }

        bool ok;
        const auto res = QInputDialog::getItem(
            this, tr("Select RomFS Dump Target"),
            tr("Please select which RomFS you would like to dump."), list, 0, false, &ok);
        if (!ok) {
            return false;
        }

        title_index = list.indexOf(res);
    }

    const auto& [title_id, title_type, record_type] = *available_title_ids.nth(title_index);
    *selected_title_id = title_id;
    *selected_content_record_type = static_cast<u8>(record_type);
    return true;
}

bool MainWindow::ConfirmClose() {
    if (QtCommon::emu_thread == nullptr ||
        UISettings::values.confirm_before_stopping.GetValue() == ConfirmStop::Ask_Never)
        return true;

    if (!QtCommon::system->GetExitLocked() &&
        UISettings::values.confirm_before_stopping.GetValue() == ConfirmStop::Ask_Based_On_Game)
        return true;

    const auto text = tr("Are you sure you want to close Eglantine?");
    return question(this, tr("Eglantine"), text);
}

static void MakeMenuTranslucent(QMenu* menu);

void MainWindow::SetupWindowDecoration() {
#ifdef Q_OS_MACOS
    return;
#else
    if (!UISettings::values.custom_window_decoration.GetValue()) {
        return;
    }
    custom_window_decoration = true;
#ifdef _WIN32
    WindowChrome::MarkDecorated(this);
#endif
    title_bar = new TitleBar(this, this);
    menu_bar_container = new QWidget(this);
    auto* layout = new QVBoxLayout(menu_bar_container);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    layout->addWidget(title_bar);
    layout->addWidget(ui->menubar);
    setMenuWidget(menu_bar_container);
    ui->menubar->show();
#ifndef _WIN32
    setWindowFlag(Qt::FramelessWindowHint, true);
#endif
    WindowChrome::AttachRoundedBackground(this);
    WindowChrome::ApplyRoundedCorners(this);
#endif
}

bool MainWindow::eventFilter(QObject* watched, QEvent* event) {
    if (custom_window_decoration) {
        auto* widget = qobject_cast<QWidget*>(watched);
        if (widget != nullptr && widget->window() == this &&
            !QApplication::activeModalWidget() && WindowChrome::HandleResizeEvent(this, event)) {
            return true;
        }
        if (watched == this && event->type() == QEvent::WindowStateChange) {
            WindowChrome::ApplyRoundedCorners(this);
        }
    }
    if (watched == error_applet && event->type() == QEvent::Close) {
        event->ignore();
        QTimer::singleShot(0, this, &QWidget::close);
        return true;
    }
    if (event->type() == QEvent::Polish) {
        if (auto* menu = qobject_cast<QMenu*>(watched)) {
            MakeMenuTranslucent(menu);
        }
    }
    if (!updating_theme && watched == qApp && event->type() == QEvent::ApplicationPaletteChange &&
        UISettings::values.theme == UISettings::system_theme) {
        QTimer::singleShot(0, this, [this] {
            if (UISettings::values.theme == UISettings::system_theme) {
                UpdateUITheme();
            }
        });
    }
    return QMainWindow::eventFilter(watched, event);
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (savestate_in_progress) {
        event->ignore();
        return;
    }
    if (!close_pending) {
        if (std::exchange(close_confirming, true)) {
            event->ignore();
            return;
        }
        const bool confirmed = restart_pending || ConfirmClose();
        close_confirming = false;
        if (!confirmed || savestate_in_progress) {
            event->ignore();
            return;
        }
    }
    close_pending = true;
    game_list->SetScanEnabled(false);
    if (shader_warm_dialog && shader_warm_dialog->IsRunning()) {
        event->ignore();
        connect(shader_warm_dialog, &ShaderWarmDialog::BuildFinished, this, &MainWindow::close,
                static_cast<Qt::ConnectionType>(Qt::QueuedConnection | Qt::UniqueConnection |
                                                Qt::SingleShotConnection));
        shader_warm_dialog->close();
        return;
    }
    if (boot_in_progress) {
        event->ignore();
        return;
    }
    if (QtCommon::emu_thread && emulation_running) {
        event->ignore();
        if (emu_thread_abandoned) {
            return;
        }
        if (QtCommon::emu_thread->HasStopped()) {
            OnEmulationStopped();
            return;
        }
        if (OnShutdownBegin()) {
            OnShutdownBeginDialog();
        }
        return;
    }
    LOG_INFO(Frontend, "Closing frontend after emulation cleanup");

#ifdef YUZU_ENABLE_MCP
    StopMcpServer();
#endif

    UpdateUISettings();
    game_list->SaveInterfaceLayout();
    UISettings::SaveWindowState();
    hotkey_registry.SaveHotkeys();

    controller_dialog->UnloadController();
    game_list->UnloadController();

    if (QtCommon::emu_thread != nullptr)
        ShutdownGame();

    render_window->close();
    multiplayer_state->Close();
    QtCommon::system->HIDCore().UnloadInputDevices();
    Network::Shutdown();

    QWidget::closeEvent(event);
}

void MainWindow::resizeEvent(QResizeEvent* event) {
    if (custom_window_decoration) {
        WindowChrome::ApplyRoundedCorners(this);
    }
    emit sizeChanged(event->size());
}

void MainWindow::moveEvent(QMoveEvent* event) {
    auto window_frame_height = frameGeometry().height() - geometry().height();
    emit positionChanged(event->pos() - QPoint{0, window_frame_height});
}

static bool IsSingleFileDropEvent(const QMimeData* mime) {
    return mime->hasUrls() && mime->urls().length() == 1;
}

void MainWindow::AcceptDropEvent(QDropEvent* event) {
    if (IsSingleFileDropEvent(event->mimeData())) {
        event->setDropAction(Qt::DropAction::LinkAction);
        event->accept();
    }
}

bool MainWindow::DropAction(QDropEvent* event) {
    if (!IsSingleFileDropEvent(event->mimeData())) {
        return false;
    }

    const QMimeData* mime_data = event->mimeData();
    const QString& filename = mime_data->urls().at(0).toLocalFile();

    if (emulation_running && QFileInfo(filename).suffix() == QStringLiteral("bin")) {
        LoadAmiibo(filename);
    } else {
        if (ConfirmChangeGame()) {
            BootGame(filename, ApplicationAppletParameters());
        }
    }
    return true;
}

void MainWindow::dropEvent(QDropEvent* event) {
    DropAction(event);
}

void MainWindow::dragEnterEvent(QDragEnterEvent* event) {
    AcceptDropEvent(event);
}

void MainWindow::dragMoveEvent(QDragMoveEvent* event) {
    AcceptDropEvent(event);
}

bool MainWindow::ConfirmChangeGame() {
    if (QtCommon::emu_thread == nullptr)
        return true;

    return question(
        this, tr("Eglantine"),
        tr("Are you sure you want to stop the emulation? Any unsaved progress will be lost."),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
}

bool MainWindow::ConfirmForceLockedExit() {
    if (QtCommon::emu_thread == nullptr)
        return true;

    const auto text =
        tr("The currently running application has requested Eglantine to not exit.\n\n"
           "Would you like to bypass this and exit anyway?");

    return question(this, tr("Eglantine"), text);
}

void MainWindow::RequestGameExit() {
    if (!QtCommon::system->IsPoweredOn())
        return;

    QtCommon::system->SetExitRequested(true);
    QtCommon::system->GetAppletManager().RequestExit();
}

#ifdef Q_OS_LINUX
static QString WriteKdeDecorationScheme(const UISettings::Theme& theme, const QPalette& palette) {
    const auto color = [](const QColor& value) {
        return QStringLiteral("%1,%2,%3").arg(value.red()).arg(value.green()).arg(value.blue());
    };

    const QColor window = palette.color(QPalette::Window);
    const QColor alternate = palette.color(QPalette::AlternateBase);
    const QColor text = palette.color(QPalette::WindowText);
    const QColor inactive = palette.color(QPalette::Disabled, QPalette::WindowText);
    const QColor base = palette.color(QPalette::Base);
    const QColor button = palette.color(QPalette::Button);
    const QColor accent = palette.color(QPalette::Highlight);
    const QColor accent_text = palette.color(QPalette::HighlightedText);
    const QColor link = palette.color(QPalette::Link);
    const QColor visited = palette.color(QPalette::LinkVisited);
    const QColor negative(0xda, 0x44, 0x53);
    const QColor neutral(0xf6, 0x9c, 0x2c);
    const QColor positive(0x2e, 0xc4, 0x6b);

    const auto group = [&](const QString& section, const QColor& background,
                           const QColor& background_alt, const QColor& foreground,
                           const QColor& foreground_inactive) {
        QString out = QStringLiteral("[%1]\n").arg(section);
        out += QStringLiteral("BackgroundNormal=") + color(background) + QLatin1Char('\n');
        out += QStringLiteral("BackgroundAlternate=") + color(background_alt) + QLatin1Char('\n');
        out += QStringLiteral("DecorationFocus=") + color(accent) + QLatin1Char('\n');
        out += QStringLiteral("DecorationHover=") + color(accent) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundActive=") + color(accent) + QLatin1Char('\n');
        out +=
            QStringLiteral("ForegroundInactive=") + color(foreground_inactive) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundLink=") + color(link) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundNegative=") + color(negative) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundNeutral=") + color(neutral) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundNormal=") + color(foreground) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundPositive=") + color(positive) + QLatin1Char('\n');
        out += QStringLiteral("ForegroundVisited=") + color(visited) + QLatin1Char('\n');
        return out;
    };

    QString scheme = QStringLiteral("[General]\nName=%1\nColorScheme=%2\n")
                         .arg(QString::fromUtf8(theme.name), QString::fromUtf8(theme.id));
    scheme += QLatin1Char('\n') +
              group(QStringLiteral("Colors:Window"), window, alternate, text, inactive);
    scheme += QLatin1Char('\n') +
              group(QStringLiteral("Colors:Header"), window, alternate, text, inactive);
    scheme += QLatin1Char('\n') + group(QStringLiteral("Colors:Header][Inactive"), window,
                                        alternate, inactive, inactive);
    scheme += QLatin1Char('\n') +
              group(QStringLiteral("Colors:Button"), button, alternate, text, inactive);
    scheme +=
        QLatin1Char('\n') + group(QStringLiteral("Colors:View"), base, alternate, text, inactive);
    scheme += QLatin1Char('\n') +
              group(QStringLiteral("Colors:Selection"), accent, accent, accent_text, accent_text);
    scheme += QLatin1Char('\n') + group(QStringLiteral("Colors:Tooltip"),
                                        palette.color(QPalette::ToolTipBase), alternate,
                                        palette.color(QPalette::ToolTipText), inactive);
    scheme += QStringLiteral("\n[WM]\nactiveBackground=") + color(window) +
              QStringLiteral("\nactiveForeground=") + color(text) +
              QStringLiteral("\ninactiveBackground=") + color(window) +
              QStringLiteral("\ninactiveForeground=") + color(inactive) +
              QStringLiteral("\nframe=") + color(window) + QStringLiteral("\ninactiveFrame=") +
              color(window) + QLatin1Char('\n');

    const QString directory = QString::fromStdString(Common::FS::PathToUTF8String(
                                  Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir))) +
                              QStringLiteral("/kde-color-schemes");
    if (!QDir().mkpath(directory)) {
        return {};
    }
    const QString path =
        directory + QLatin1Char('/') + QString::fromUtf8(theme.id) + QStringLiteral(".colors");
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        return {};
    }
    file.write(scheme.toUtf8());
    if (!file.commit()) {
        return {};
    }
    return path;
}
#endif

static void MakeMenuTranslucent(QMenu* menu) {
    if (!menu->testAttribute(Qt::WA_TranslucentBackground)) {
        menu->setAttribute(Qt::WA_TranslucentBackground);
    }
}

void MainWindow::UpdateUITheme() {
    const QScopedValueRollback guard(updating_theme, true);
    const auto& theme = UISettings::GetTheme(UISettings::values.theme);
    const bool use_system = UISettings::values.theme == UISettings::system_theme;
#if QT_VERSION >= QT_VERSION_CHECK(6, 8, 0)
    QGuiApplication::styleHints()->setColorScheme(use_system   ? Qt::ColorScheme::Unknown
                                                  : theme.dark ? Qt::ColorScheme::Dark
                                                               : Qt::ColorScheme::Light);
#endif
    const QPalette preset_palette = use_system ? QPalette{} : UISettings::MakePalette(theme);
#ifdef Q_OS_LINUX
    const bool kde_desktop = qEnvironmentVariable("XDG_CURRENT_DESKTOP")
                                 .contains(QStringLiteral("KDE"), Qt::CaseInsensitive);
    if (use_system || !kde_desktop) {
        qApp->setProperty("KDE_COLOR_SCHEME_PATH", QVariant());
    } else {
        const QString scheme = WriteKdeDecorationScheme(theme, preset_palette);
        qApp->setProperty("KDE_COLOR_SCHEME_PATH",
                          scheme.isEmpty() ? QVariant{} : QVariant(scheme));
    }
#endif
    qApp->setPalette(preset_palette);
#ifdef Q_OS_LINUX
    if (use_system) {
        auto request = QDBusMessage::createMethodCall(
            QStringLiteral("org.freedesktop.portal.Desktop"),
            QStringLiteral("/org/freedesktop/portal/desktop"),
            QStringLiteral("org.freedesktop.portal.Settings"), QStringLiteral("Read"));
        request << QStringLiteral("org.freedesktop.appearance") << QStringLiteral("color-scheme");
        const QDBusReply<QDBusVariant> reply =
            QDBusConnection::sessionBus().call(request, QDBus::Block, 250);
        auto value = reply.isValid() ? reply.value().variant() : QVariant{};
        while (value.metaType() == QMetaType::fromType<QDBusVariant>()) {
            value = value.value<QDBusVariant>().variant();
        }
        const auto preference = value.toUInt();
        const auto system_palette = qApp->palette();
        const bool palette_dark = qGray(system_palette.color(QPalette::Window).rgb()) <
                                  qGray(system_palette.color(QPalette::WindowText).rgb());
        if ((preference == 1 && !palette_dark) || (preference == 2 && palette_dark)) {
            auto fallback = theme;
            fallback.dark = preference == 1;
            qApp->setPalette(UISettings::MakePalette(fallback));
        }
    }
#endif
    const auto palette = qApp->palette();
    const auto window = palette.color(QPalette::Window);
    const bool dark_check_ink = qGray(palette.color(QPalette::HighlightedText).rgb()) < 128;
    const bool window_color_changed = theme_window_color != window;
    theme_window_color = window;
    QFile stylesheet(QStringLiteral(":/appearance/widgets.qss"));
    if (stylesheet.open(QFile::ReadOnly)) {
        auto rules = QString::fromUtf8(stylesheet.readAll());
        rules.replace(QStringLiteral("@check-ink@"),
                      dark_check_ink ? QStringLiteral("dark") : QStringLiteral("light"));
        rules.replace(QStringLiteral("@menu-bar-background@"), window.name());
        const bool has_badge_tint = theme.gpu_fast_color != 0 && theme.gpu_accurate_color != 0;
        const std::string_view theme_id = theme.id;
        const auto accurate_text = [&theme_id]() -> QString {
            if (theme_id == "default_dark") {
                return QStringLiteral("white");
            }
            if (theme_id == "default_light") {
                return QStringLiteral("black");
            }
            return QStringLiteral("palette(button-text)");
        }();
        rules.replace(QStringLiteral("@gpu-accurate-text@"), accurate_text);
        if (has_badge_tint) {
            rules.replace(QStringLiteral("@gpu-accurate-background@"),
                          QColor(theme.gpu_accurate_color).name());
            rules.replace(QStringLiteral("@gpu-accurate-border@"), QStringLiteral("none"));
            rules.replace(QStringLiteral("@gpu-fast-background@"),
                          QColor(theme.gpu_fast_color).name());
            rules.replace(QStringLiteral("@gpu-fast-border@"), QStringLiteral("none"));
            rules.replace(QStringLiteral("@gpu-fast-text@"),
                          QStringLiteral("palette(button-text)"));
        } else {
            rules.replace(QStringLiteral("@gpu-accurate-background@"),
                          QStringLiteral("transparent"));
            rules.replace(QStringLiteral("@gpu-accurate-border@"),
                          QStringLiteral("2px solid palette(highlight)"));
            rules.replace(QStringLiteral("@gpu-fast-background@"),
                          QStringLiteral("palette(highlight)"));
            rules.replace(QStringLiteral("@gpu-fast-border@"),
                          QStringLiteral("2px solid transparent"));
            rules.replace(QStringLiteral("@gpu-fast-text@"),
                          QStringLiteral("palette(highlighted-text)"));
        }
        if (qApp->styleSheet() != rules) {
            qApp->setStyleSheet(rules);
        }
    }

    if (window_color_changed && isVisible() && windowHandle() &&
        QGuiApplication::platformName().startsWith(QStringLiteral("wayland")) &&
        !qEnvironmentVariable("XDG_CURRENT_DESKTOP")
             .contains(QStringLiteral("KDE"), Qt::CaseInsensitive)) {
        for (QWidget* top_level : QApplication::topLevelWidgets()) {
            auto* native_window = top_level->windowHandle();
            const auto type = top_level->windowType();
            if (!top_level->isVisible() || !native_window || type == Qt::Popup ||
                type == Qt::ToolTip) {
                continue;
            }
            const auto flags = native_window->flags();
            if (!flags.testFlag(Qt::FramelessWindowHint)) {
                native_window->setFlags(flags | Qt::FramelessWindowHint);
                native_window->setFlags(flags);
            }
        }
    }

    for (QWidget* widget : QApplication::allWidgets()) {
        if (auto* menu = qobject_cast<QMenu*>(widget)) {
            MakeMenuTranslucent(menu);
        }
    }

    if (title_bar) {
        title_bar->RefreshTheme();
    }

#ifdef _WIN32
    const bool titlebar_dark =
        qGray(window.rgb()) < qGray(palette.color(QPalette::WindowText).rgb());
    RemoveTitlebarFilter();
    ApplyGlobalDarkTitlebar(titlebar_dark);
#endif
}

void MainWindow::LoadTranslation() {
    bool loaded = false;
    const auto lang = UISettings::values.language.GetValue();
    const QString lang_str = QString::fromStdString(lang);

    for (const auto& dir : GetLanguageSearchDirectories()) {
        const bool is_resource = dir.startsWith(QLatin1Char{':'});
        if (is_resource || QDir(dir).exists()) {
            const QString path = dir.endsWith(QLatin1Char{'/'}) ? dir : dir + QLatin1Char{'/'};
            if (lang.empty()) {
                loaded = translator.load(QLocale(), {}, {}, path);
            } else {
                loaded = translator.load(lang_str, path);
            }
            if (loaded) {
                break;
            }
        }
    }

    if (loaded)
        qApp->installTranslator(&translator);
    else
        UISettings::values.language = std::string("en");
}

void MainWindow::OnLanguageChanged(const QString& locale) {
    if (UISettings::values.language.GetValue() != std::string("en"))
        qApp->removeTranslator(&translator);

    QList<QAction*> actions = game_size_actions->actions();
    for (size_t i = 0; i < default_game_icon_sizes.size(); i++) {
        actions.at(i)->setText(GetTranslatedGameIconSize(i));
    }

    UISettings::values.language = locale.toStdString();
    LoadTranslation();
    ui->retranslateUi(this);
    multiplayer_state->retranslateUi();
    UpdateWindowTitle();
}

void MainWindow::SetDiscordEnabled([[maybe_unused]] bool state) {
#ifdef USE_DISCORD_PRESENCE
    if (state)
        discord_rpc = std::make_unique<DiscordRPC::DiscordImpl>(*QtCommon::system);
    else
        discord_rpc = std::make_unique<DiscordRPC::NullImpl>();
#else
    discord_rpc = std::make_unique<DiscordRPC::NullImpl>();
#endif
    discord_rpc->Update();
}

void MainWindow::SetGamemodeEnabled(bool state) {
    if (emulation_running) {
        if (state)
            Common::FeralGamemode::Start();
        else
            Common::FeralGamemode::Stop();
    }
}

Service::AM::FrontendAppletParameters MainWindow::ApplicationAppletParameters() {
    return Service::AM::FrontendAppletParameters{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
}

Service::AM::FrontendAppletParameters MainWindow::LibraryAppletParameters(
    u64 program_id, Service::AM::AppletId applet_id) {
    return Service::AM::FrontendAppletParameters{
        .program_id = program_id,
        .applet_id = applet_id,
        .applet_type = Service::AM::AppletType::LibraryApplet,
    };
}

void VolumeButton::wheelEvent(QWheelEvent* event) {

    int num_degrees = event->angleDelta().y() / 8;
    int num_steps = (num_degrees / 15) * scroll_multiplier;

    if (num_steps > 0) {
        Settings::values.volume.SetValue(
            (std::min)(200, Settings::values.volume.GetValue() + num_steps));
    } else {
        Settings::values.volume.SetValue(
            (std::max)(0, Settings::values.volume.GetValue() + num_steps));
    }

    scroll_multiplier = (std::min)(MaxMultiplier, scroll_multiplier * 2);
    scroll_timer.start(100);

    emit VolumeChanged();
    event->accept();
}

void VolumeButton::ResetMultiplier() {
    scroll_multiplier = 1;
}

#ifdef main
#undef main
#endif

#if !defined(QT_STATICPLUGIN) || defined(__APPLE__)
#define VMA_IMPLEMENTATION 1
#include "video_core/vulkan_common/vma.h"
#endif
