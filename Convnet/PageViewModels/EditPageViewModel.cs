using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;
using AvaloniaEdit.Document;
using Convnet.Common;
using Convnet.Properties;
using CustomMessageBox.Avalonia;
using Interop;
using System.Linq;
using ReactiveUI;
using System;
using System.Reactive.Linq;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reactive;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using ReactiveUI.Primitives;

namespace Convnet.PageViewModels
{
    [System.Diagnostics.CodeAnalysis.SuppressMessage("Interoperability", "CA1416:Validate platform compatibility", Justification = "<Pending>")]
    public class EditPageViewModel : PageViewModelBase, IDisposable
    {
        private const string ProgramFileName = "Program.cs";
        private const int ScriptReloadDebounceMilliseconds = 100;
        private const int ScriptReadRetryCount = 3;
        private const int ScriptReadRetryDelayMilliseconds = 25;
        private const int ScriptEditorDisableMinimumMilliseconds = 1000;
        private static readonly string ProgramPath = Path.Combine(ScriptsDirectory, ProgramFileName);
        private static readonly string[] separator = [Environment.NewLine];
        private readonly FileSystemWatcher watcher;
        private readonly Timer scriptReloadTimer;
        private readonly object watcherGate = new();
        private volatile bool suppressWatcher = false;
        private volatile bool disposed = false;
        private bool initAction = true;
        private bool scriptDialogBusy = false;
        private bool scriptRunPending = false;
        private bool definitionCheckBusy = false;
        private bool dirty = true;
        private bool isDefinitionEditorEnabled = true;
        private bool isScriptEditorEnabled = true;
        private volatile string? lastOwnWrittenScript;
        private string modelName = Settings.Default.ModelNameActive;
        private string definition = Settings.Default.DefinitionEditing;
        private bool definitionStatus = false;
        private bool canSynchronize = false;
        private TextLocation textLocationDefinition = new TextLocation(Settings.Default.LineDefinition, Settings.Default.ColumnDefinition);
        private int caretOffsetDefinition = Settings.Default.CaretOffsetDefinition;
        private int selectionStartDefinition = Settings.Default.SelectionStartDefinition;
        private int selectionLengthDefinition = Settings.Default.SelectionLengthDefinition;
        private TextLocation textLocationScript = new TextLocation(Settings.Default.LineScript, Settings.Default.ColumnScript);
        private int selectionStartScript = Settings.Default.SelectionStartScript;
        private int selectionLengthScript = Settings.Default.SelectionLengthScript;
        private int caretOffsetScript = Settings.Default.CaretOffsetScript;
        private double verticalOffsetDefinition = Settings.Default.DefinitionOffset;
        private double verticalOffsetScript = Settings.Default.ScriptOffset;
        private string filePath = string.Empty;
        private bool wordWrap = false;
        private bool showLineNumbers = true;
        private string script = Settings.Default.Script;
        private string checkinfo = Settings.Default.CheckInfo;
        private string debuginfo = Settings.Default.DebugInfo;
        private readonly DispatcherTimer clickWaitTimer;
        private PageViewModel? pageVM;
        
        public override string DisplayName => "Edit";
    
        public event EventHandler? Open;

        public event EventHandler? SaveAs;

        public PageViewModel? PageVM
        {
            get => pageVM;
            set => this.RaiseAndSetIfChanged(ref pageVM, value);
        }
        public ReactiveCommand<RxVoid, RxVoid> OpenCommand { get; }

        public ReactiveCommand<RxVoid, RxVoid> SaveAsCommand { get; }

        public ReactiveCommand<RxVoid, RxVoid> CheckCommand { get; }

        public ReactiveCommand<RxVoid, RxVoid> SyncCommand { get; }

        public ReactiveCommand<RxVoid, RxVoid> ScriptsCommand { get; }

        public ReactiveCommand<RxVoid, RxVoid> VisualStudioCommand { get; }

        public EditPageViewModel(PageViewModel pvm) : base()
        {
            PageVM = pvm;

            Directory.CreateDirectory(ScriptsDirectory);

            watcher = new FileSystemWatcher(ScriptsDirectory, ProgramFileName)
            {
                // Only file content writes are relevant. The previous broad filter
                // raised duplicate Changed events (and LastAccess could even be
                // triggered by our own reads of Program.cs).
                NotifyFilter = NotifyFilters.LastWrite,
                IncludeSubdirectories = false
            };

            scriptReloadTimer = new Timer(
                OnScriptReloadTimer,
                null,
                Timeout.Infinite,
                Timeout.Infinite);

            clickWaitTimer = new DispatcherTimer(new TimeSpan(0, 0, 0, 0, 50), DispatcherPriority.Background, Dispatcher.UIThread);
            clickWaitTimer.Tick += MouseWaitTimer_Tick;

            OpenCommand = ReactiveCommand.Create(() => Open?.Invoke(this, EventArgs.Empty)); 
            SaveAsCommand = ReactiveCommand.Create(() => SaveAs?.Invoke(this, EventArgs.Empty)); 
            CheckCommand = ReactiveCommand.Create(() => { _ = CheckDefinitionAsync(); });
            SyncCommand = ReactiveCommand.Create(() => { Synchronize(this, new RoutedEventArgs()); });
            ScriptsCommand = ReactiveCommand.Create(() => { Scripts(this, new RoutedEventArgs()); });
            VisualStudioCommand = ReactiveCommand.Create(() => { VisualStudio(this, new RoutedEventArgs()); });

            AddCommandButtons();

            watcher.Changed += OnChanged;
            watcher.Error += OnError;
            watcher.EnableRaisingEvents = true;
        }

        private void OnChanged(object sender, FileSystemEventArgs e)
        {
            if (e.ChangeType != WatcherChangeTypes.Changed)
                return;

            ScheduleScriptReload();
        }

        private void ScheduleScriptReload()
        {
            if (suppressWatcher || disposed)
                return;

            lock (watcherGate)
            {
                if (suppressWatcher || disposed)
                    return;

                // Coalesce bursts of Changed events into a single file read and UI update.
                scriptReloadTimer.Change(ScriptReloadDebounceMilliseconds, Timeout.Infinite);
            }
        }

        private void OnScriptReloadTimer(object? state)
        {
            if (suppressWatcher || disposed)
                return;

            string scriptText;

            try
            {
                scriptText = ReadScriptFile();
            }
            catch (Exception ex)
            {
                PrintException(ex);
                return;
            }

            var ownScript = lastOwnWrittenScript;

            Dispatcher.UIThread.Post(() =>
            {
                if (disposed)
                    return;

                // A delayed event from our own Program.cs write must not overwrite
                // a script the user edited while the build was running.
                if (ownScript != null &&
                    string.Equals(scriptText, ownScript, StringComparison.Ordinal) &&
                    !string.Equals(Script, scriptText, StringComparison.Ordinal))
                    return;

                Script = scriptText;
            });
        }

        private static string ReadScriptFile()
        {
            for (var attempt = 0; ; attempt++)
            {
                try
                {
                    return File.ReadAllText(ProgramPath);
                }
                catch (IOException) when (attempt < ScriptReadRetryCount)
                {
                    // The writer may still hold the file open while the event fires.
                    Thread.Sleep(ScriptReadRetryDelayMilliseconds);
                }
            }
        }

        private static void OnError(object sender, ErrorEventArgs e) =>
            PrintException(e.GetException());

        private static void PrintException(Exception? ex)
        {
            for (var current = ex; current != null; current = current.InnerException)
            {
                Console.WriteLine($"Message: {current.Message}");
                Console.WriteLine("Stacktrace:");
                Console.WriteLine(current.StackTrace);
                Console.WriteLine();
            }
        }

        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!disposing)
                return;

            lock (watcherGate)
            {
                if (disposed)
                    return;

                disposed = true;
            }

            watcher.EnableRaisingEvents = false;
            watcher.Changed -= OnChanged;
            watcher.Error -= OnError;
            watcher.Dispose();
            scriptReloadTimer.Dispose();

            clickWaitTimer.Stop();
            clickWaitTimer.Tick -= MouseWaitTimer_Tick;
        }

        private void AddCommandButtons()
        {
            var openButton = new Button
            {
                Name = "ButtonOpen",
                Content = ApplicationHelper.LoadFromResource("OpenFile.png"),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = OpenCommand
            };
            ToolTip.SetTip(openButton, "Open");
            
            var saveAsButton = new Button
            {
                Name = "ButtonSaveAs",
                Content = ApplicationHelper.LoadFromResource("SaveAs.png"),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = SaveAsCommand
            };
            ToolTip.SetTip(saveAsButton, "Save As");
            
            var checkButton = new Button
            {
                Name = "ButtonCheck",
                Content = ApplicationHelper.LoadFromResource("SpellCheck.png"),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = CheckCommand
            };
            ToolTip.SetTip(checkButton, "Check Definition");
            
            var synchronizeButton = new Button
            {
                Name = "ButtonSynchronize",
                Content = ApplicationHelper.LoadFromResource("Sync.png"),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = SyncCommand
            };
            ToolTip.SetTip(synchronizeButton, "Synchronize");
            var binding = new Avalonia.Data.Binding("CanSynchronize")
            {
                Converter = new Converters.BooleanToVisibilityConverter(),
                Source = this
            };
            synchronizeButton.Bind(Button.IsVisibleProperty, binding);

            var scriptsButton = new Button
            {
                Name = "ButtonScripts",
                Content = ApplicationHelper.LoadFromResource("Play.png"),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = ScriptsCommand
            };
            ToolTip.SetTip(scriptsButton, "Run Script");
            
            var visualStudioButton = new Button
            {
                Name = "ButtonVisualStudio",
                Content = (RuntimeInformation.IsOSPlatform(OSPlatform.Linux) ? ApplicationHelper.LoadFromResource("vsCode.png") : ApplicationHelper.LoadFromResource("VisualStudio.png")),
                ClickMode = ClickMode.Release,
                Focusable = false,
                Command = VisualStudioCommand
            };
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
                ToolTip.SetTip(visualStudioButton, "Open in VS Code");
            else
                ToolTip.SetTip(visualStudioButton, "Open in Visual Studio");

            CommandToolBar.Add(openButton);
            CommandToolBar.Add(saveAsButton);
            CommandToolBar.Add(checkButton);
            CommandToolBar.Add(synchronizeButton);
            CommandToolBar.Add(scriptsButton);
            CommandToolBar.Add(visualStudioButton);
        }

        public override void Reset()
        {
            DefinitionStatus = false;
        }

        public string Definition
        {
            get => definition; 
            set
            {
                if (value == null || value.Equals(definition) || value.Trim().Length < 3)
                    return;

                Settings.Default.DefinitionEditing = value;
                this.RaiseAndSetIfChanged(ref definition, value);
                
                ModelName = ParseModelName(definition);
                DefinitionStatus = false;
            }
        }

        public string FilePath
        {
            get => filePath;
            set => this.RaiseAndSetIfChanged(ref filePath, value);
        }

        public int CaretOffsetScript
        {
            get => caretOffsetScript;
            set 
            {   if (caretOffsetScript != value) 
                {
                    Settings.Default.CaretOffsetScript = value;
                    this.RaiseAndSetIfChanged(ref caretOffsetScript, value);
                }
            }
        }

        public int CaretOffsetDefinition
        {
            get => caretOffsetDefinition;
            set 
            { 
                if (caretOffsetDefinition != value)
                {
                    Settings.Default.CaretOffsetDefinition = value;
                    this.RaiseAndSetIfChanged(ref caretOffsetDefinition, value);
                }
            }
        }

        public bool WordWrap
        {
            get => wordWrap;
            set => this.RaiseAndSetIfChanged(ref wordWrap, value);
        }

        public bool ShowLineNumbers
        {
            get => showLineNumbers;
            set => this.RaiseAndSetIfChanged(ref showLineNumbers, value);
        }

        public int SelectionStartDefinition
        {
            get => selectionStartDefinition;
            set 
            {
                if (selectionStartDefinition != value)
                {
                    Settings.Default.SelectionStartDefinition = value;
                    this.RaiseAndSetIfChanged(ref selectionStartDefinition, value);
                }
            }
        }

        public int SelectionLengthDefinition
        {
            get => selectionLengthDefinition;
            set
            {
                if (selectionLengthDefinition != value)
                {
                    Settings.Default.SelectionLengthDefinition = value;
                    this.RaiseAndSetIfChanged(ref selectionLengthDefinition, value);
                }
            }
        }

        public int SelectionStartScript
        {
            get => selectionStartScript;
            set
            {
                if (selectionStartScript != value)
                {
                    Settings.Default.SelectionStartScript = value;
                    this.RaiseAndSetIfChanged(ref selectionStartScript, value);
                }
            }
        }

        public int SelectionLengthScript
        {
            get => selectionLengthScript;
            set
            {
                if (selectionLengthScript != value)
                {
                    Settings.Default.SelectionLengthScript = value;
                    this.RaiseAndSetIfChanged(ref selectionLengthScript, value);
                }
            }
        }

        public double VerticalOffsetDefinition
        {
            get => verticalOffsetDefinition;
            set 
            {
                if (value != verticalOffsetDefinition)
                {
                    Settings.Default.DefinitionOffset = value;
                    this.RaiseAndSetIfChanged(ref verticalOffsetDefinition, value);
                }    
            }
        }

        public double VerticalOffsetScript
        {
            get => verticalOffsetScript;
            set
            {
                if (value != verticalOffsetScript)
                {
                    Settings.Default.ScriptOffset = value;
                    this.RaiseAndSetIfChanged(ref verticalOffsetScript, value);
                }
            }
        }

        public TextLocation TextLocationDefinition
        {
            get => textLocationDefinition;
            set 
            {
                if (value != textLocationDefinition)
                {
                    Settings.Default.ColumnDefinition = value.Column;
                    Settings.Default.LineDefinition = value.Line;
                    this.RaiseAndSetIfChanged(ref textLocationDefinition, value);
                    
                }
            }
        }

        public TextLocation TextLocationScript
        {
            get => textLocationScript;
            set
            {
                if (value != textLocationScript)
                {
                    Settings.Default.ColumnScript = value.Column;
                    Settings.Default.LineScript = value.Line;
                    this.RaiseAndSetIfChanged(ref textLocationScript, value);
                }
            }
        }

        public bool DefinitionStatus
        {
            get => definitionStatus;
            set
            {
                if (value != definitionStatus)
                    this.RaiseAndSetIfChanged(ref definitionStatus, value);

                var sameDefinition = string.Equals(Definition, Settings.Default.DefinitionActive, StringComparison.CurrentCultureIgnoreCase);
                CanSynchronize = definitionStatus && !sameDefinition && PageVM != null && PageVM.Model != null && PageVM.Model.TaskState == DNNTaskStates.Stopped;
            }
        }

        public bool CanSynchronize
        {
            get => canSynchronize;
            set => this.RaiseAndSetIfChanged(ref canSynchronize, value);
        }

        public string ModelName
        {
            get => modelName;
            set
            {
                if (value == null || value.Equals(modelName))
                    return;

                if (value.Trim().All(c => char.IsLetterOrDigit(c) || c == '-' || c == '(' || c == ')'))
                    this.RaiseAndSetIfChanged(ref modelName, value.Trim());
            }
        }

        public string Script
        {
            get => script;
            set
            {
                if (value == null || value.Equals(script))
                    return;

                Settings.Default.Script = value;
                this.RaiseAndSetIfChanged(ref script, value);
                
                dirty = true;
            }
        }

        public bool IsDefinitionEditorEnabled
        {
            get => isDefinitionEditorEnabled;
            set => this.RaiseAndSetIfChanged(ref isDefinitionEditorEnabled, value);
        }

        public bool IsScriptEditorEnabled
        {
            get => isScriptEditorEnabled;
            set => this.RaiseAndSetIfChanged(ref isScriptEditorEnabled, value);
        }

        public string CheckInfo
        {
            get => checkinfo;
            set
            {
                if (value == null || value.Equals(checkinfo))
                    return;

                Settings.Default.CheckInfo = value;
                this.RaiseAndSetIfChanged(ref checkinfo, value);
            }
        }

        public string DebugInfo
        {
            get => debuginfo;
            set
            {
                if (value == null || value.Equals(debuginfo))
                    return;

                Settings.Default.DebugInfo = value;
                this.RaiseAndSetIfChanged(ref debuginfo, value);
            }
        }


        [System.Diagnostics.CodeAnalysis.SuppressMessage("Interoperability", "CA1416:Validate platform compatibility", Justification = "<Pending>")]
        private async void Synchronize(object? sender, RoutedEventArgs e)
        {
            if (PageVM?.Model?.TaskState != DNNTaskStates.Stopped)
            {
                await MessageBox.Show("You must stop training or testing before synchronizing.", "Information", MessageBoxButtons.OK);
                return;
            }

            try
            {
                var modelname = ParseModelName(Definition);
                var notSameModelName = modelname != PageVM?.Model?.Name || modelname != ModelName;
                var sameDefinition = string.Equals(Definition, Settings.Default.DefinitionActive, StringComparison.CurrentCultureIgnoreCase);
                var pathDefinition = Path.Combine(DefinitionsDirectory, modelname + ".txt");
                var pathStateDefinition = Path.Combine(StateDirectory, modelname + ".txt");
                var pathWeightsDirectory = Path.Combine(DefinitionsDirectory, modelname);
                var dataset = PageVM?.Model?.Dataset.ToString().ToLower(CultureInfo.CurrentCulture) ?? string.Empty;
                var optimizer = PageVM?.Model?.Optimizer.ToString().ToLower(CultureInfo.CurrentCulture) ?? ((DNNOptimizers)Settings.Default.Optimizer).ToString().ToLower(CultureInfo.CurrentCulture);
                var pathWeights = Settings.Default.PersistOptimizer ? Path.Combine(pathWeightsDirectory, "(" + dataset + ")(" + optimizer + ").bin") : Path.Combine(pathWeightsDirectory, "(" + dataset + ").bin");

                if (notSameModelName || !sameDefinition)
                {
                    var ok = true;
                    if (File.Exists(Path.Combine(DefinitionsDirectory, modelname + ".txt")))
                    {
                        var overwrite = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("File already exists! Overwrite?", "File already exists", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2), DispatcherPriority.Render);
                        ok = overwrite == MessageBoxResult.Yes;
                    }

                    if (ok)
                    {
                        File.WriteAllText(pathDefinition, Definition);
                        File.WriteAllText(pathStateDefinition, Definition);

                        if (!Directory.Exists(pathWeightsDirectory))
                            Directory.CreateDirectory(pathWeightsDirectory);

                        var reloadWeights = false;
                        if (sameDefinition)
                        {
                            var keepWeights = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("Keep model weights?", "Same Model", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button1), DispatcherPriority.Render);
                            if (keepWeights == MessageBoxResult.Yes && PageVM?.Model?.SaveWeights(pathWeights, Settings.Default.PersistOptimizer) == 0)
                                reloadWeights = true;
                        }

                        try
                        {
                            PageVM?.Model?.Dispose();
                            PageVM?.Model = new DNNModel(Definition)
                            {
                                BackgroundColor = Settings.Default.BackgroundColor,
                                BlockSize = (UInt64)Settings.Default.PixelSize,
                                TrainingStrategies = Settings.Default.TrainingStrategies != null ? Settings.Default.TrainingStrategies : new System.Collections.ObjectModel.ObservableCollection<DNNTrainingStrategy>()
                            };
                            PageVM?.Model?.ClearTrainingStrategies();
                            if (Settings.Default.TrainingStrategies != null)
                                foreach (DNNTrainingStrategy strategy in Settings.Default.TrainingStrategies)
                                    PageVM?.Model?.AddTrainingStrategy(strategy);
                            PageVM?.Model?.SetFormat(Settings.Default.PlainFormat);
                            PageVM?.Model?.SetOptimizer((DNNOptimizers)Settings.Default.Optimizer);
                            PageVM?.Model?.SetPersistOptimizer(Settings.Default.PersistOptimizer);
                            PageVM?.Model?.SetUseTrainingStrategy(Settings.Default.UseTrainingStrategy);
                            PageVM?.Model?.SetDisableLocking(Settings.Default.DisableLocking);
                            PageVM?.Model?.SetShuffleCount((ulong)Math.Round(Settings.Default.Shuffle));

                            if (reloadWeights)
                            {
                                PageVM?.Model?.LoadWeights(pathWeights, Settings.Default.PersistOptimizer);
                                if (PageVM?.Model != null)
                                    Settings.Default.Optimizer = (int)PageVM.Model.Optimizer;
                            }

                            ModelName = modelname;
                            Settings.Default.ModelNameActive = PageVM?.Model?.Name;
                            Settings.Default.DefinitionEditing = Definition;
                            Settings.Default.DefinitionActive = Definition;
                            Settings.Default.Script = Script;
                            Settings.Default.ScriptActive = Script;

                            Settings.Default.Save();

                            if (App.MainWindow != null)
                                App.MainWindow.Title = PageVM?.Model?.Name + " - Convnet Explorer";

                            CanSynchronize = false;

                            GC.Collect(GC.MaxGeneration);
                            GC.WaitForFullGCComplete();
                            
                            Dispatcher.UIThread.Post(() => MessageBox.Show("Model synchronized", "Information", MessageBoxButtons.OK));
                        }
                        catch (Exception ex)
                        {
                            Dispatcher.UIThread.Post(() => MessageBox.Show("An error occured during synchronization:\r\n" + ex.ToString(), "Synchronize Debug Information", MessageBoxButtons.OK), DispatcherPriority.Normal);
                        }
                    }
                }

                if (PageVM?.Model != null)
                    Settings.Default.Dataset = PageVM.Model.Dataset.ToString().ToLower(CultureInfo.CurrentCulture);
                Settings.Default.Save();
            }
            catch (Exception ex)
            {
                Dispatcher.UIThread.Post(() => MessageBox.Show("An error occured during synchronization:\r\n" + ex.ToString(), "Synchronize Debug Information", MessageBoxButtons.OK));
            }
        }

        private void MouseWaitTimer_Tick(object? sender, EventArgs e)
        {
            clickWaitTimer.Stop();

            if (disposed || initAction)
                return;

            _ = ScriptDialogAsync();
        }

        private void Scripts(object? sender, RoutedEventArgs e)
        {
            initAction = false;
            clickWaitTimer.Start();
        }

        private void VisualStudio(object? sender, RoutedEventArgs e)
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                var vspath = @"C:\Program Files\Microsoft Visual Studio\18\";
                var version = @"Community";
                const string common = @"\Common7\IDE\";

                if (!Directory.Exists(vspath))
                    vspath = @"C:\Program Files (x86)\Microsoft Visual Studio\2022\";
                if (!Directory.Exists(vspath))
                    vspath = @"C:\Program Files (x86)\Microsoft Visual Studio\2019\";
                if (Directory.Exists(vspath + @"Community" + common))
                    version = "Community";
                else if (Directory.Exists(vspath + @"Professional" + common))
                    version = "Professional";
                else if (Directory.Exists(vspath + @"Enterprise" + common))
                    version = "Enterprise";

                if (version.Length > 1)
                {
                    try
                    {
                        var ProcStartInfo = new ProcessStartInfo(vspath + version + common + "devenv.exe", ScriptsDirectory + Path.DirectorySeparatorChar + "Scripts.csproj")
                        {
                            WorkingDirectory = ScriptsDirectory,
                            Verb = "runas",
                            UseShellExecute = true,
                            CreateNoWindow = true,
                            RedirectStandardError = false,
                            RedirectStandardOutput = false
                        };

                        using var process = Process.Start(ProcStartInfo);
                    }
                    catch (Exception)
                    {
                    }
                }
            }

            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                try
                {
                    var ProcStartInfo = new ProcessStartInfo("code", ScriptsDirectory + Path.DirectorySeparatorChar + "Program.cs")
                    {
                        WorkingDirectory = ScriptsDirectory,
                        Verb = "runas",
                        UseShellExecute = false,
                        CreateNoWindow = false,
                        RedirectStandardError = false,
                        RedirectStandardOutput = false
                    };

                    using var process = Process.Start(ProcStartInfo);
                }
                catch (Exception)
                {
                }
            }
        }

        private async Task RunScriptsProcessAsync()
        {
            await ProcessAsyncHelper.RunAsync(new ProcessStartInfo(Path.Combine(ScriptPath, RuntimeInformation.IsOSPlatform(OSPlatform.Linux) ? "Scripts" : "Scripts.exe")), null);

            var fileName = Path.Combine(ScriptPath, "script.txt");
            var fileInfo = new FileInfo(fileName);

            if (fileInfo.Exists)
            {
                if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                {
                    //#pragma warning disable CA1416 // Validate platform compatibility
                    var security = new FileSecurity(fileInfo.FullName, AccessControlSections.Owner | AccessControlSections.Group | AccessControlSections.Access);
                    //var authorizationRules = security.GetAccessRules(true, true, typeof(NTAccount));
                    var owner = security.GetOwner(typeof(NTAccount));
                    if (owner != null)
                        security.ModifyAccessRule(AccessControlModification.Add, new FileSystemAccessRule(owner, FileSystemRights.Modify, AccessControlType.Allow), out bool modified);
                    //#pragma warning restore CA1416 // Validate platform compatibility
                }

                Definition = File.ReadAllText(fileName);
                ModelName = ParseModelName(Definition);
                await CheckDefinitionAsync();

                fileInfo.Delete();
            }
        }

        private async Task ScriptDialogAsync()
        {
            if (disposed)
                return;

            if (scriptDialogBusy)
            {
                // Remember the request so it is handled when the current operation finishes.
                scriptRunPending = true;
                return;
            }

            scriptDialogBusy = true;

            try
            {
                do
                {
                    scriptRunPending = false;

                    if (dirty)
                    {
                        IsValid = false;
                        IsScriptEditorEnabled = false;
                        DebugInfo = "Building script...";
                        var scriptEditorDisableTimer = Stopwatch.StartNew();
                        var scriptToBuild = Script;
                        suppressWatcher = true;

                        try
                        {
                            var csproj = "<Project Sdk=\"Microsoft.NET.Sdk\">\r\n\r\n  <PropertyGroup>\r\n    <OutputType>Exe</OutputType>\r\n    <TargetFramework>net11.0</TargetFramework>\r\n    <ImplicitUsings>enable</ImplicitUsings>\r\n    <Nullable>enable</Nullable>\r\n  </PropertyGroup>\r\n\r\n</Project>";
                            var logPath = Path.Combine(ScriptsDirectory, "msbuild.log");
                            lastOwnWrittenScript = scriptToBuild;

                            File.WriteAllText(Path.Combine(ScriptsDirectory, "Scripts.csproj"), csproj);
                            File.WriteAllText(ProgramPath, scriptToBuild);

                            var processInfo = new ProcessStartInfo("dotnet", @"build Scripts.csproj -p:Platform=AnyCPU -p:nugetinteractive=true -c:" + Mode + " -fl -flp:logfile=msbuild.log;verbosity=quiet")
                            {
                                WorkingDirectory = ScriptsDirectory,
                                UseShellExecute = RuntimeInformation.IsOSPlatform(OSPlatform.Windows),
                                CreateNoWindow = true,
                                WindowStyle = ProcessWindowStyle.Hidden,
                                Verb = "runas"
                            };

                            File.Delete(logPath);

                            using (var process = Process.Start(processInfo))
                            {
                                if (process != null)
                                    await process.WaitForExitAsync();
                            }

                            var log = File.ReadAllText(logPath);
                            var scriptChangedDuringBuild = !string.Equals(Script, scriptToBuild, StringComparison.Ordinal);
                            dirty = log.Length > 0 || scriptChangedDuringBuild;
                            DebugInfo = log.Length > 0 ? log : "Build successful";

                            IsValid = true;
                        }
                        catch (Exception ex)
                        {
                            dirty = true;
                            IsValid = true;
                            DebugInfo = ex.ToString();

                            Dispatcher.UIThread.Post(() => MessageBox.Show(ex.Message, "Build failed", MessageBoxButtons.OK));
                        }
                        finally
                        {
                            suppressWatcher = false;

                            var remainingDisableTime = TimeSpan.FromMilliseconds(ScriptEditorDisableMinimumMilliseconds) - scriptEditorDisableTimer.Elapsed;
                            if (remainingDisableTime > TimeSpan.Zero)
                                await Task.Delay(remainingDisableTime);

                            IsScriptEditorEnabled = true;
                        }
                    }

                    if (!dirty)
                    {
                        // A request that arrived during the build is satisfied by this run.
                        scriptRunPending = false;

                        try
                        {
                            File.Delete(Path.Combine(ScriptPath, "Scripts.deps.json"));
                            await RunScriptsProcessAsync();
                        }
                        catch (Exception exception)
                        {
                            IsValid = true;
                            Dispatcher.UIThread.Post(() => MessageBox.Show(exception.Message, "Load Assembly", MessageBoxButtons.OK));
                        }
                    }
                }
                while (scriptRunPending && !disposed);
            }
            finally
            {
                scriptDialogBusy = false;
            }
        }

        private static string ParseModelName(string definition)
        {
            var firstLine = definition.Split(separator, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault();
            return firstLine == null
                ? string.Empty
                : firstLine.Trim().Replace("[", "").Replace("]", "").Trim();
        }

        private bool CheckDefinition(out string checkMessage)
        {
            if (PageVM != null && PageVM.Model != null)
            {
                var definition = new StringBuilder(Definition);
                var msg = PageVM.Model.Check(ref definition);

                Definition = msg.Definition;

                if (msg.Error)
                {
                    TextLocationDefinition = new TextLocation((int)msg.Row, (int)msg.Column);
                    checkMessage = "(" + msg.Row.ToString() + "," + msg.Column.ToString() + ") " + msg.Message;
                }
                else
                {
                    checkMessage = "Definition is valid";
                }
                return !msg.Error;
            }

            checkMessage = "Definition is not available";
            return false;
        }

        private async Task CheckDefinitionAsync()
        {
            if (disposed || definitionCheckBusy)
                return;

            definitionCheckBusy = true;

            try
            {
                IsDefinitionEditorEnabled = false;
                CheckInfo = "Checking definition...";
                var definitionCheckDisableTimer = Stopwatch.StartNew();
                var valid = false;
                string checkMessage = "Definition is not available";

                try
                {
                    valid = CheckDefinition(out checkMessage);
                }
                catch (Exception ex)
                {
                    checkMessage = ex.ToString();
                }

                var remainingDisableTime = TimeSpan.FromMilliseconds(ScriptEditorDisableMinimumMilliseconds) - definitionCheckDisableTimer.Elapsed;
                if (remainingDisableTime > TimeSpan.Zero)
                    await Task.Delay(remainingDisableTime);

                CheckInfo = checkMessage;
                DefinitionStatus = valid;
            }
            finally
            {
                IsDefinitionEditorEnabled = true;
                definitionCheckBusy = false;
            }
        }
    }
}
