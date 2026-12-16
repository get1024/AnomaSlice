using Microsoft.UI.Xaml;

namespace AnomaSlice.WinUI;

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        if (Environment.GetCommandLineArgs().Contains("--smoke-test"))
        {
            var log = Path.Combine(Path.GetTempPath(), "AnomaSlice-smoke.log");
            UnhandledException += (_, args) => File.AppendAllText(log, $"{args.Message}\n{args.Exception}\n");
            AppDomain.CurrentDomain.UnhandledException += (_, args) => File.AppendAllText(log, $"{args.ExceptionObject}\n");
        }
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        var cmdArgs = Environment.GetCommandLineArgs();
        if (cmdArgs.Length == 3 && cmdArgs[1] == "--update-cache")
            AnomaSlice.Interop.ReleaseUpdateService.CleanupPreviousInstaller(cmdArgs[2]);
        _window = new MainWindow();
        _window.Activate();

        if (cmdArgs.Contains("--smoke-test"))
        {
            _window.DispatcherQueue.TryEnqueue(() =>
            {
                (_window as MainWindow)?.RunSmokeTestAndExit();
            });
        }
    }
}
