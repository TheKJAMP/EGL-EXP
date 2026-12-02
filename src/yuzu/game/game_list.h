// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <QLabel>
#include <QLineEdit>
#include <QList>
#include <QPersistentModelIndex>
#include <QPushButton>
#include <QStandardItemModel>
#include <QString>
#include <QVBoxLayout>
#include <QVector>
#include <QWidget>

#include "common/common_types.h"
#include "core/core.h"
#include "frontend_common/play_time_manager.h"
#include "qt_common/config/uisettings.h"
#include "qt_common/game_list/model.h"
#include "qt_common/util/game.h"

class QVariantAnimation;
class QColor;

class GameCard;
class GameListModel;
class GameTree;
class GameGrid;
class GameListSearchField;
class ControllerNavigation;
class GameListWorker;
class GameListDir;
class MainWindow;
enum class AmLaunchType;
enum class StartGameType;

class GameCarousel;
class GameDetailsPanel;
struct GameDetailsInfo;
class HomeBackground;
class HomeCustomizePanel;
class HomeSidePanel;
class HomeSurface;
class QHBoxLayout;
class QPropertyAnimation;
class QThreadPool;
class QTimer;
class QToolButton;
struct GameDetailsInfo;

class QAbstractItemView;
namespace Core {
class System;
}

namespace FileSys {
class ManualContentProvider;
class VfsFilesystem;
} // namespace FileSys

enum class GameListOpenTarget {
    SaveData,
    ModData,
};

enum class DumpRomFSTarget {
    Normal,
    SDMC,
};

class GameList : public QWidget {
    Q_OBJECT

public:
    explicit GameList(std::shared_ptr<FileSys::VfsFilesystem> vfs_,
                      FileSys::ManualContentProvider* provider_,
                      PlayTime::PlayTimeManager& play_time_manager_, Core::System& system_,
                      MainWindow* parent = nullptr);
    ~GameList() override;

    QString GetLastFilterResultItem() const;
    void ClearFilter();
    void SetFilterFocus();
    void SetFilterVisible(bool visibility);
    bool IsEmpty() const;

    void PopulateAsync(QVector<UISettings::GameDir>& game_dirs);
    void SetScanEnabled(bool enabled);

    void SaveInterfaceLayout();
    void LoadInterfaceLayout();

    QStandardItemModel* GetModel() const;

    /// Disables events from the emulated controller
    void UnloadController();

    void ResetViewMode();

    void ShowCustomizePanel(bool show);
    /// Replaces a solid home background with the colour that suits the theme just applied.
    void ApplyThemeBackgroundColor(const QColor& color);
    void ShowGameDetails(const QModelIndex& index);
    void HideGameDetails();
    /// Selects the game with this path and opens its sidebar, now and again after the next
    /// repopulate (which replaces every row).
    void ShowGameDetailsForPath(const QString& path);

public slots:
    void SetNupConversionRunning(bool running);
    void SetNxToolRunning(bool running);
    void RefreshGameDirectory();
    void RefreshExternalContent();
    void UpdateIconSizes();
    void OnPopulate();

signals:
    void BootGame(const QString& game_path, StartGameType type);
    void GameChosen(const QString& game_path, const u64 title_id = 0);
    void OpenFolderRequested(u64 program_id, GameListOpenTarget target,
                             const std::string& game_path);
    void OpenTransferableShaderCacheRequested(u64 program_id);
    void PrepareShaderWarmRequested(u64 program_id, const std::string& game_path);
    void DeleteShaderWarmRequested(u64 program_id);
    void RemoveInstalledEntryRequested(u64 program_id, QtCommon::Game::InstalledEntryType type);
    void RemoveFileRequested(u64 program_id, QtCommon::Game::GameListRemoveTarget target,
                             const std::string& game_path);
    void RemovePlayTimeRequested(u64 program_id);
    void SetPlayTimeRequested(u64 program_id);
    void DumpRomFSRequested(u64 program_id, const std::string& game_path, DumpRomFSTarget target);
    void VerifyIntegrityRequested(const std::string& game_path);
    void ConvertToNupRequested(const std::string& game_path);
    void ExtractNupRequested(const std::string& game_path);
    void ExtractMusicRequested(const std::string& game_path);
    void EditNupMetadataRequested(const std::string& game_path);
    void ConvertToNxRequested(const std::string& game_path);
    void ExtractNxRequested(const std::string& game_path);
    void AddToNxRequested(const std::string& game_path);
    void RemoveFromNxRequested(const std::string& game_path);
    void EditNxMetadataRequested(const std::string& game_path);
    void CopyTIDRequested(u64 program_id);
    void CreateShortcut(u64 program_id, const std::string& game_path,
                        const QtCommon::Game::ShortcutTarget target);
    void OpenPerGameGeneralRequested(const std::string& file);
    void ResetRecommendedSettingsPromptRequested(u64 program_id);
    void LinkToRyujinxRequested(const u64& program_id);
    void OpenDirectory(const QString& directory);
    void AddDirectory();
    void ShowList(bool show);
    void PopulatingCompleted();
    void SaveConfig();
    void GameListModeRequested(Settings::GameListMode mode);
    void GameIconSizeRequested(u32 size);

private slots:
    void OnTextChanged(const QString& new_text);
    void OnFilterCloseClicked();
    void OnPopulatingCompleted(const QStringList& watch_list);

private:
    void SetupViews();
    void SetupScrollAnimation();
    bool eventFilter(QObject* obj, QEvent* event) override;
    void changeEvent(QEvent*) override;
    void resizeEvent(QResizeEvent* event) override;

    void ValidateEntry(const QModelIndex& item);

    void ToggleFavorite(u64 program_id);

    void PopupContextMenu(const QPoint& menu_location);
    void AddGamePopup(QMenu& context_menu, u64 program_id, const std::string& path);
    void AddCustomDirPopup(QMenu& context_menu, QModelIndex selected);
    void AddPermDirPopup(QMenu& context_menu, QModelIndex selected);
    void AddFavoritesPopup(QMenu& context_menu);

    void RetranslateUI();

    void SetupCustomization();
    void SetupGameDetails();
    QPropertyAnimation* MakeSlideAnimation(QWidget* panel);
    void SlidePanel(QWidget* panel, QPropertyAnimation* animation, int width);
    void SetupPanelResize(HomeSidePanel* panel, QPropertyAnimation* animation,
                          Settings::Setting<u32, true>& setting);
    void OnItemClicked(const QModelIndex& index);
    void UpdateGameIcon(u64 program_id);
    QModelIndex FindGame(const QString& path) const;
    bool RevealPendingGame();
    void SetHomeBackground(const QString& path);
    void RemoveRecentBackground(const QString& path);
    void UpdateViewTransparency();
    void LoadGameDetailsExtras(u64 program_id, const QString& path);
    GameDetailsInfo MakeDetailsInfo(const QModelIndex& selected, bool with_icon = true) const;
    /// Wires the carousel's action tiles, which take the sidebar's place in that view.
    void ApplyDisabledAddOns(u64 program_id, const QString& path, const QStringList& disabled);
    /// Re-reads one game's add-ons into its rows instead of rescanning the whole list.
    void RefreshAddOnsRow(u64 program_id, const QString& path);
    void UpdateControllerHints();
    /// Docks the sidebars beside the games, or lays them over the games on narrow windows.
    void UpdatePanelPlacement();
    void RefreshCustomizeButtonIcon();

    friend class GameListSearchField;

    std::shared_ptr<FileSys::VfsFilesystem> vfs;
    FileSys::ManualContentProvider* provider;
    GameListSearchField* search_field = nullptr;
    MainWindow* main_window = nullptr;
    QHBoxLayout* outer_layout = nullptr;
    HomeSurface* surface = nullptr;
    QVBoxLayout* layout = nullptr;
    HomeBackground* background = nullptr;
    HomeCustomizePanel* customize_panel = nullptr;
    QPropertyAnimation* customize_animation = nullptr;
    QToolButton* customize_button = nullptr;
    GameDetailsPanel* details_panel = nullptr;
    QPropertyAnimation* details_animation = nullptr;
    QPersistentModelIndex details_index;
    QTimer* details_timer = nullptr;
    /// Holds a click's details sidebar back until it can no longer become a double-click.
    QTimer* click_timer = nullptr;
    QPersistentModelIndex clicked_index;
    QThreadPool* details_pool = nullptr;
    QLabel* controller_hints = nullptr;
    bool controller_used = false;
    bool panels_overlay = false;
    QString pending_details_path;

    GameTree* tree_view = nullptr;
    GameGrid* grid_view = nullptr;
    GameCarousel* carousel_view = nullptr;
    GameListModel* item_model = nullptr;
    Settings::GameListMode game_list_mode;

    ControllerNavigation* controller_navigation = nullptr;

    QVariantAnimation* vertical_scroll = nullptr;
    QVariantAnimation* horizontal_scroll = nullptr;
    int vertical_scroll_target = 0;
    int horizontal_scroll_target = 0;

    const PlayTime::PlayTimeManager& play_time_manager;
    Core::System& system;

    bool m_isTreeMode = true;
    bool m_populating = false;
    bool nup_conversion_running{};
    bool nx_tool_running{};
    QAbstractItemView* m_currentView = nullptr;
};

class GameListPlaceholder : public QWidget {
    Q_OBJECT
public:
    explicit GameListPlaceholder(MainWindow* parent = nullptr);
    ~GameListPlaceholder();

signals:
    void AddDirectory();

protected:
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    void changeEvent(QEvent* event) override;
    void RetranslateUI();

    QVBoxLayout* layout = nullptr;
    QLabel* image = nullptr;
    QLabel* text = nullptr;
};
