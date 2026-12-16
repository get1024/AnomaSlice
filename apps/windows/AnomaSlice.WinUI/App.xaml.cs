using Microsoft.UI.Xaml;

namespace AnomaSlice.WinUI;

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        var cmdArgs = Environment.GetCommandLineArgs();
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
