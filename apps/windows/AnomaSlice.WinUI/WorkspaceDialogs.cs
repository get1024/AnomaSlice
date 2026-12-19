using System.Text.Json;
using AnomaSlice.Interop;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.System;

namespace AnomaSlice.WinUI;

// The unpackaged app cannot rely on package-scoped ApplicationData.
internal sealed class WorkspacePreferences
{
    public ElementTheme Appearance { get; set; } = ElementTheme.Default;
    public bool ShowBoxNumbers { get; set; } = true;
    public bool ShowPredictionText { get; set; } = true;

    private static string SettingsFile => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AnomaSlice", "appearance.json");

    public static WorkspacePreferences Load()
    {
        try
        {
            if (File.Exists(SettingsFile))
            {
                var value = JsonSerializer.Deserialize<WorkspacePreferences>(File.ReadAllText(SettingsFile));
                if (value != null && Enum.IsDefined(value.Appearance)) return value;
            }
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException) { }
        return new WorkspacePreferences();
    }

    public void Save()
    {
        var path = SettingsFile;
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, JsonSerializer.Serialize(this));
            File.Move(temporary, path, overwrite: true);
        }
        finally { File.Delete(temporary); }
    }
}

public sealed partial class MainWindow
{
    private static TextBlock SectionHeading(string text) => new()
    {
        Text = text, FontWeight = Microsoft.UI.Text.FontWeights.SemiBold,
        FontSize = 16, Margin = new Thickness(0, 8, 0, 0)
    };

    private static TextBlock Hint(string text) => new()
    {
        Text = text, FontSize = 13, Opacity = 0.8, TextWrapping = TextWrapping.Wrap
    };

    private async void Settings_Click(object sender, RoutedEventArgs e) => await OpenSettingsAsync(false);

    private async void CheckForUpdates_Click(object sender, RoutedEventArgs e) => await OpenSettingsAsync(true);

    private async Task OpenSettingsAsync(bool checkNow)
    {
        using var lifetime = new CancellationTokenSource();
        var appearance = new ComboBox { Header = "外观", HorizontalAlignment = HorizontalAlignment.Stretch };
        appearance.Items.Add("跟随系统");
        appearance.Items.Add("浅色");
        appearance.Items.Add("深色");
        appearance.SelectedIndex = _preferences.Appearance switch
        {
            ElementTheme.Light => 1, ElementTheme.Dark => 2, _ => 0
        };
        var numbers = new CheckBox { Content = "显示标注编号", IsChecked = _preferences.ShowBoxNumbers };
        var predictions = new CheckBox { Content = "显示对照标签文字", IsChecked = _preferences.ShowPredictionText };
        var checkButton = new Button { Content = "检查更新" };
        var releases = new HyperlinkButton { Content = "GitHub 发布页 ↗", NavigateUri = ReleaseUpdateService.ReleasesUri };
        var updateStatus = Hint("仅在点击检查时连接 GitHub，确认后才会下载并安装。");
        var install = new Button { Content = "下载并更新", Visibility = Visibility.Collapsed };
        var cancel = new Button { Content = "取消下载", Visibility = Visibility.Collapsed };
        var progress = new ProgressBar { Maximum = 100, Visibility = Visibility.Collapsed };
        var notes = Hint("");
        var warning = Hint("");
        var discardMasks = new CheckBox { Content = "已完成切图，允许重启后丢弃未保存的掩膜", Visibility = Visibility.Collapsed };
        UpdateAsset? asset = null;
        CancellationTokenSource? download = null;
        bool restarting = false;
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 12 };
        buttons.Children.Add(checkButton);
        buttons.Children.Add(releases);

        var body = new StackPanel { Spacing = 6, MinWidth = 390 };
        body.Children.Add(SectionHeading("通用"));
        body.Children.Add(appearance);
        body.Children.Add(SectionHeading("标注"));
        body.Children.Add(numbers);
        body.Children.Add(predictions);
        body.Children.Add(Hint("只改变画布显示，不修改标签和导出内容。"));
        body.Children.Add(SectionHeading("关于与更新"));
        body.Children.Add(Hint($"AnomaSlice    当前版本 {ReleaseUpdateService.CurrentVersion}"));
        body.Children.Add(buttons);
        body.Children.Add(updateStatus);
        body.Children.Add(progress);
        var actions = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10 };
        actions.Children.Add(install);
        actions.Children.Add(cancel);
        body.Children.Add(warning);
        body.Children.Add(discardMasks);
        body.Children.Add(actions);
        body.Children.Add(notes);
        body.MaxWidth = 470;
        var dialog = new ContentDialog
        {
            Title = "设置",
            Content = new ScrollViewer { Content = body, MaxHeight = 480 },
            CloseButtonText = "完成",
            RequestedTheme = _preferences.Appearance,
            XamlRoot = RootGrid.XamlRoot
        };

        async Task CheckAsync()
        {
            if (!checkButton.IsEnabled) return;
            checkButton.IsEnabled = false;
            install.Visibility = discardMasks.Visibility = Visibility.Collapsed;
            discardMasks.IsChecked = false;
            asset = null;
            notes.Text = warning.Text = "";
            updateStatus.Text = "正在检查更新…";
            releases.NavigateUri = ReleaseUpdateService.ReleasesUri;
            releases.Content = "GitHub 发布页 ↗";
            try
            {
                var release = await ReleaseUpdateService.CheckAsync(lifetime.Token);
                if (lifetime.IsCancellationRequested) return;
                updateStatus.Text = release.UpdateAvailable ? $"发现新版本 {release.LatestVersion}" : "已是最新版本。";
                if (release.UpdateAvailable)
                {
                    releases.Content = "查看新版本 ↗";
                    releases.NavigateUri = release.ReleaseUri;
                    notes.Text = release.Notes;
                    asset = _vm.Engine.SelectUpdate(release);
                    warning.Text = _vm.CanSaveAnnotations
                        ? "更新将保存当前标注、退出并重新启动。若已清空本图，保存会删除对应标签文件。"
                        : "下载校验通过后将退出并重新启动 AnomaSlice。";
                    if (_vm.HasEditedMasks) discardMasks.Visibility = Visibility.Visible;
                    install.Visibility = Visibility.Visible;
                }
            }
            catch (OperationCanceledException) when (lifetime.IsCancellationRequested) { }
            catch (Exception ex) { updateStatus.Text = ex.Message; }
            finally { if (!lifetime.IsCancellationRequested) checkButton.IsEnabled = true; }
        }

        install.Click += async (_, _) =>
        {
            if (asset is not { } selected || download != null) return;
            if (_openingDataset || _slicing || _exporting || _cleaningEmptyLabels || _pendingBoxScene != null || _renamingBoxIndex != null)
            {
                updateStatus.Text = "请先完成当前编辑、数据加载或导出，再更新。";
                return;
            }
            if (_vm.HasEditedMasks && discardMasks.IsChecked != true)
            {
                updateStatus.Text = "切图掩膜尚未保存，请先完成切图或确认丢弃掩膜。";
                return;
            }
            using var source = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            download = source;
            checkButton.IsEnabled = discardMasks.IsEnabled = false;
            install.Visibility = Visibility.Collapsed;
            progress.Value = 0;
            progress.Visibility = cancel.Visibility = Visibility.Visible;
            updateStatus.Text = "正在下载安装包…";
            string? path = null;
            try
            {
                var report = new Progress<int>(value =>
                {
                    if (download != source || source.IsCancellationRequested) return;
                    progress.Value = value;
                    updateStatus.Text = $"正在下载并校验… {value}%";
                });
                path = await ReleaseUpdateService.DownloadAsync(selected, report, source.Token);
                source.Token.ThrowIfCancellationRequested();
                if (_vm.CanSaveAnnotations) _vm.SaveCurrentAnnotations();
                ReleaseUpdateService.LaunchInstaller(path);
                restarting = true;
                dialog.Hide();
            }
            catch (OperationCanceledException)
            {
                updateStatus.Text = source.IsCancellationRequested ? "已取消下载。" : "下载超时，请重试。";
            }
            catch (Exception ex) { updateStatus.Text = $"更新未完成：{ex.Message}"; }
            finally
            {
                download = null;
                if (!restarting)
                {
                    if (path != null) ReleaseUpdateService.RemoveDownload(path);
                    checkButton.IsEnabled = discardMasks.IsEnabled = true;
                    progress.Visibility = cancel.Visibility = Visibility.Collapsed;
                    install.Visibility = Visibility.Visible;
                }
            }
        };
        cancel.Click += (_, _) => download?.Cancel();
        dialog.Closing += (_, _) => download?.Cancel();

        var changed = false;
        void Apply()
        {
            _preferences.Appearance = appearance.SelectedIndex switch
            {
                1 => ElementTheme.Light, 2 => ElementTheme.Dark, _ => ElementTheme.Default
            };
            _preferences.ShowBoxNumbers = numbers.IsChecked == true;
            _preferences.ShowPredictionText = predictions.IsChecked == true;
            RootGrid.RequestedTheme = dialog.RequestedTheme = _preferences.Appearance;
            GpuCanvas.Invalidate();
            changed = true;
        }

        numbers.Click += (_, _) => Apply();
        predictions.Click += (_, _) => Apply();
        appearance.SelectionChanged += (_, _) => Apply();
        checkButton.Click += async (_, _) => await CheckAsync();
        if (checkNow) dialog.Opened += async (_, _) => await CheckAsync();
        await dialog.ShowAsync();
        lifetime.Cancel();
        if (changed)
        {
            try { _preferences.Save(); }
            catch (Exception ex) { _vm.StatusMessage = $"设置仅本次生效，保存失败：{ex.Message}"; }
        }
        if (restarting) Close();
    }

    private async void EditCatalogButton_Click(object sender, RoutedEventArgs e)
    {
        var rows = new StackPanel { Spacing = 8 };
        var fields = new List<(TextBox Name, TextBox Aliases)>();
        var feedback = Hint("");
        feedback.Visibility = Visibility.Collapsed;
        void ShowError(string message)
        {
            feedback.Text = message;
            feedback.Visibility = Visibility.Visible;
        }

        void AddRow(LabelRecordDto record)
        {
            var row = new Grid { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(130) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var name = new TextBox { Text = record.Name, PlaceholderText = "类别名称" };
            var aliases = new TextBox { Text = string.Join(", ", record.Aliases), PlaceholderText = "别名" };
            var remove = new Button { Content = new SymbolIcon(Symbol.Remove) };
            ToolTipService.SetToolTip(remove, "移除此类别");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(remove, "移除此类别");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(name, "类别名称");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(aliases, "别名");
            Grid.SetColumn(aliases, 1);
            Grid.SetColumn(remove, 2);
            row.Children.Add(name);
            row.Children.Add(aliases);
            row.Children.Add(remove);
            rows.Children.Add(row);
            fields.Add((name, aliases));
            remove.Click += (_, _) =>
            {
                rows.Children.Remove(row);
                fields.Remove((name, aliases));
            };
        }

        void Reload(bool defaults)
        {
            try
            {
                // Preview only. Cancel must not reset the live catalog.
                var records = _vm.Engine.GetCatalog(previewDefaults: defaults).Records;
                fields.Clear();
                rows.Children.Clear();
                foreach (var record in records) AddRow(record);
                feedback.Visibility = Visibility.Collapsed;
            }
            catch (Exception ex) { ShowError(ex.Message); }
        }

        var add = new Button { Content = "添加类别" };
        var restore = new Button { Content = "恢复默认四类", HorizontalAlignment = HorizontalAlignment.Right };
        var actions = new Grid();
        actions.Children.Add(add);
        actions.Children.Add(restore);
        var body = new StackPanel { MinWidth = 420, Spacing = 12 };
        body.Children.Add(Hint("多个别名用逗号分隔。输入别名即可确认标注，数字别名不是 YOLO 类别编号。"));
        var headings = new Grid();
        headings.Children.Add(Hint("类别名称"));
        var aliasesHeader = Hint("别名");
        aliasesHeader.Margin = new Thickness(138, 0, 0, 0);
        headings.Children.Add(aliasesHeader);
        body.Children.Add(headings);
        var scroll = new ScrollViewer { Content = rows, MaxHeight = 252 };
        body.Children.Add(scroll);
        body.Children.Add(actions);
        body.Children.Add(feedback);
        var dialog = new ContentDialog
        {
            Title = "缺陷种类与别名",
            Content = body,
            PrimaryButtonText = "保存",
            CloseButtonText = "取消",
            DefaultButton = ContentDialogButton.Primary,
            XamlRoot = RootGrid.XamlRoot
        };
        add.Click += (_, _) =>
        {
            AddRow(new LabelRecordDto("", []));
            var added = fields[^1].Name;
            DispatcherQueue.TryEnqueue(() => added.Focus(FocusState.Programmatic));
        };
        restore.Click += (_, _) => Reload(true);
        dialog.PrimaryButtonClick += (_, args) =>
        {
            try
            {
                var records = fields.Select(pair => new LabelRecordDto(
                    pair.Name.Text.Trim(),
                    pair.Aliases.Text.Split([',', '，'], StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList()
                )).ToList();
                _vm.Engine.SetCatalog(records);
            }
            catch (Exception ex)
            {
                args.Cancel = true;
                ShowError(ex.Message);
            }
        };
        Reload(false);
        await dialog.ShowAsync();
    }
}
