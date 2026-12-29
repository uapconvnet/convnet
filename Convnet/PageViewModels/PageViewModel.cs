using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Convnet.Common;
using Convnet.Properties;
using CsvHelper;
using CustomMessageBox.Avalonia;
using Interop;
using ReactiveUI;
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Linq;

using Float = System.Single;
using UInt64 = System.UInt64;

namespace Convnet.PageViewModels
{
    public enum ViewModels
    {
        Edit = 0,
        Test = 1,
        Train = 2
    }

    public class PageViewModel : PageViewModelBase, IDisposable
    {
        public event EventHandler? ModelChanged;
        public event EventHandler? PageChange;
        
        private ObservableCollection<DNNCostLayer>? costLayers;
        private int costIndex;
        private DNNDatasets dataset;
        private DNNModel? model;
        private string? sampleRate;
        private string? duration;
        private double progressBarMinimum = 0;
        private double progressBarMaximum = 100;
        private double progressBarValue = 0;
        private double progressValue = 0;
        private double shuffle = Settings.Default.Shuffle;
        private bool disableLocking = Settings.Default.DisableLocking;
        private PageViewModelBase? currentPage;
        private bool openCommandVisible = false;
        private bool saveCommandVisible = false;
        private bool saveAsCommandVisible = false;
        private bool disposed = false;


        public override string DisplayName => "Main";

        public ObservableCollection<DNNCostLayer>? CostLayers
        {
            get => costLayers;
            set => this.RaiseAndSetIfChanged(ref costLayers, value);
        }

        public int CostIndex
        {
            get => costIndex;
            set => this.RaiseAndSetIfChanged(ref costIndex, value);
        }

        public DNNDatasets Dataset
        {
            get => dataset;
            set => this.RaiseAndSetIfChanged(ref dataset, value);
        }

        public DNNModel? Model
        {
            get => model;
            set
            {
                if (model == value)
                    return;

                if (model != null)
                {
                    model.TrainProgress -= TrainProgress;
                    model.TestProgress -= TestProgress;
                }

                this.RaiseAndSetIfChanged(ref model, value);
                if (model != null)
                {
                    Dataset = model.Dataset;
                    CostLayers = model.CostLayers != null ? new ObservableCollection<DNNCostLayer>(model.CostLayers) : null;
                    CostIndex = (int)model.CostIndex;
                    OnModelChanged();
                }
            }
        }

        private void OnModelChanged()
        {
            ModelChanged?.Invoke(this, EventArgs.Empty);
        }

        public bool OpenCommandVisible
        {
            get => openCommandVisible;
            set 
            { 
                this.RaiseAndSetIfChanged(ref openCommandVisible, value); 
            }
        }

        public bool SaveCommandVisible
        {
            get => saveCommandVisible;
            set
            {
                this.RaiseAndSetIfChanged(ref saveCommandVisible, value);
            }
        }

        public bool SaveAsCommandVisible 
        {
            get => saveAsCommandVisible;
            set
            {
                this.RaiseAndSetIfChanged(ref saveAsCommandVisible, value);
            }
        }

        public void DocumentationCommand()
        {
            ApplicationHelper.OpenBrowser("https://github.com/uapconvnet/convnet.git");
        }

        public void ExitCommand()
        {
            App.MainWindow?.Close();
        }

        public void OpenCommand()
        {
            PageVM_Open(this, new EventArgs());
        }

        public void SaveCommand()
        {
            PageVM_Save(this, new EventArgs());
        }

        public void SaveAsCommand()
        {
            PageVM_SaveAs(this, new EventArgs());
        }

        public PageViewModel(DNNModel model) : base()
        {
            Settings.Default.PropertyChanged += Default_PropertyChanged;

            progressBarMinimum = 0.0;
            progressBarMaximum = 100.0;

            if (model != null)
                Model = model;

            if (Model != null)
            {   Model.TrainProgress += TrainProgress;
                Model.TestProgress += TestProgress;

                var EditPageVM = new EditPageViewModel(this);
                EditPageVM.Open += PageVM_Open;
                EditPageVM.SaveAs += PageVM_SaveAs;
                ModelChanged += EditPageVM_ModelChanged;

                var TestPageVM = new TestPageViewModel(this);
                TestPageVM.Open += PageVM_Open;

                var TrainPageVM = new TrainPageViewModel(this);
                TrainPageVM.Open += PageVM_Open;
                TrainPageVM.Save += PageVM_Save;
                TrainPageVM.SaveAs += PageVM_SaveAs;

                Pages = new ReadOnlyCollection<PageViewModelBase?>([EditPageVM, TestPageVM, TrainPageVM]);
                var currentPageIndex = Settings.Default.CurrentPage;
                if (currentPageIndex < 0 || currentPageIndex >= Pages.Count)
                    currentPageIndex = 0;
                CurrentPage = Pages[currentPageIndex];
            }
        }

        private void Default_PropertyChanged(object? sender, System.ComponentModel.PropertyChangedEventArgs e)
        {
            Settings.Default.Save();
        }

        private async void PageVM_Open(object? sender, EventArgs e)
        {
            string? path = null;

            if (Model != null)
            {
                var folder = DefinitionsDirectory;
                if (Directory.Exists(Path.Combine(DefinitionsDirectory, Model.Name)))
                    folder = Path.Combine(DefinitionsDirectory, Model.Name);

                var provider = App.MainWindow?.StorageProvider;

                if (provider != null && provider.CanOpen)
                {
                    var typeWeights = new FilePickerFileType("Weights")
                    {
                        Patterns = ["*.bin"]
                    };
                    var typeLog = new FilePickerFileType("Log")
                    {
                        Patterns = ["*.csv"]
                    };

                    var typeDefinition = new FilePickerFileType("Definition")
                    {
                        Patterns = ["*.txt"]
                    };
                    var typeCSharp = new FilePickerFileType("C#")
                    {
                        Patterns = ["*.cs"]
                    };

                    FilePickerFileType? defaultFileType = null;
                    
                    var title = "Load";

                    var filterList = new List<FilePickerFileType>();
                    if (CurrentPage is TrainPageViewModel)
                    {
                        filterList?.AddRange([typeWeights, typeLog]);

                        defaultFileType = typeWeights;

                        title = "Load";
                    }
                    else if (CurrentPage is TestPageViewModel)
                    {
                        filterList?.Add(typeWeights);

                        defaultFileType = typeWeights;

                        title = "Load";
                    }

                    if (CurrentPage is EditPageViewModel)
                    {
                        filterList?.AddRange([typeDefinition, typeCSharp]);

                        if (Settings.Default.FocusedEditor == 0)
                            defaultFileType = typeDefinition;
                        else
                            defaultFileType = typeCSharp;

                        title = "Open";
                    }

                    IStorageFolder? startingLocation = null;
                    startingLocation = await provider.TryGetFolderFromPathAsync(folder).ConfigureAwait(false);

                    var files = await provider.OpenFilePickerAsync(new FilePickerOpenOptions
                    {
                        AllowMultiple = false,
                        Title = title,
                        SuggestedFileType = defaultFileType,
                        SuggestedStartLocation = startingLocation,
                        FileTypeFilter = filterList
                    }).ConfigureAwait(false); 

                    var file = files?.SingleOrDefault();

                    path = file?.TryGetLocalPath();
                }
                else
                    Dispatcher.UIThread.Post(() => MessageBox.Show("No suitable storage provider found", "Information", MessageBoxButtons.OK));         

                if (path != null)
                {
                    if (path.EndsWith(".csv"))
                    {
                        if (CurrentPage is TrainPageViewModel tpvm)
                        {
                            var backup = Settings.Default.TrainingLog != null ? new ObservableCollection<DNNTrainingResult>(Settings.Default.TrainingLog) : new ObservableCollection<DNNTrainingResult>();
                            var loaded = false;

                            try
                            {
                                using (var csv = CsvReader.FromFile(path, new CsvReaderOptions { HasHeader = true, Separator = ';', FormatProvider = CultureInfo.CurrentUICulture }))
                                {
                                    var records = csv.GetRecords<DNNTrainingResult>();

                                    if (Settings.Default.TrainingLog?.Count > 0)
                                    {
                                        var result = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("Do you really want to clear the log?", "Clear Log", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2)).ConfigureAwait(false);

                                        if (result == MessageBoxResult.Yes)
                                        {
                                            Dispatcher.UIThread.Invoke(() => 
                                            {
                                                Settings.Default.TrainingLog.Clear();
                                                Model?.ClearLog();
                                            });
                                        }
                                    }

                                    Dispatcher.UIThread.Invoke(() => 
                                    {
                                        foreach (var record in records)
                                            Settings.Default.TrainingLog?.Add(record);
                                    });
                                }

                                Model?.LoadLog(path);
                                loaded = true;
                            }
                            catch (Exception ex)
                            {
                                Settings.Default.TrainingLog = backup;
                                Dispatcher.UIThread.Post(() => MessageBox.Show(ex.Message, "Information", MessageBoxButtons.OK));
                            }

                            Settings.Default.Save();

                            tpvm.RefreshTrainingPlot();
                            if (loaded)
                                Dispatcher.UIThread.Post(() => MessageBox.Show(path + " is loaded", "Information", MessageBoxButtons.OK));
                        }
                    }
                    else if (path.EndsWith(".bin"))
                    {
                        if (CurrentPage is TrainPageViewModel tpvm)
                        {
                            if (Model != null)
                            {
                                if (Model.LoadWeights(path, Settings.Default.PersistOptimizer, true) == 0)
                                {
                                    Dispatcher.UIThread.Post(() =>
                                    {
                                        tpvm.Optimizer = Model.Optimizer;
                                        tpvm.RefreshButtonClick(this, null);
                                        MessageBox.Show(path + " is loaded", "Information", MessageBoxButtons.OK);
                                    });
                                }
                                else
                                    Dispatcher.UIThread.Post(() => MessageBox.Show(path + " is incompatible", "Information", MessageBoxButtons.OK));
                            }
                        }
                        else if (CurrentPage is TestPageViewModel)
                        {
                            if (Model != null)
                            {
                                if (Model.LoadWeights(path, Settings.Default.PersistOptimizer, true) == 0)
                                {
                                    Dispatcher.UIThread.Post(() =>
                                    {
                                        Settings.Default.Optimizer = (int)Model.Optimizer;
                                        MessageBox.Show(path + " is loaded", "Information", MessageBoxButtons.OK);
                                    });
                                }
                                else
                                    Dispatcher.UIThread.Post(() => MessageBox.Show(path + " is incompatible", "Information", MessageBoxButtons.OK));
                            }
                        }
                    }
                    else if (path.EndsWith(".txt"))
                    {
                        if (CurrentPage is EditPageViewModel epvm)
                        {
                            if (Model != null)
                            {
                                using var reader = new StreamReader(path, true);
                                var definition = reader.ReadToEnd().Trim();
                                epvm.Definition = definition;
                                Settings.Default.DefinitionEditing = definition;
                                Settings.Default.Save();
                                Dispatcher.UIThread.Post(() => MessageBox.Show(path + " is loaded", "Information", MessageBoxButtons.OK));
                            }
                        }
                    }
                    else if (path.EndsWith(".cs"))
                    {
                        if (CurrentPage is EditPageViewModel epvm)
                        {
                            if (Model != null)
                            {
                                using var reader = new StreamReader(path, true);
                                var script = reader.ReadToEnd().Trim();
                                epvm.Script = script;
                                Settings.Default.Script = script;
                                Settings.Default.Save();
                                Dispatcher.UIThread.Post(() => MessageBox.Show(path + " is loaded", "Information", MessageBoxButtons.OK));
                            }
                        }
                    }
                }
            }
        }

        private async void PageVM_Save(object? sender, EventArgs e)
        {
            if (Model != null)
            {
                var path = Path.Combine(DefinitionsDirectory, Model.Name);
                var shortFileName = @"(" + Model.Dataset.ToString().ToLower() + @")" + (Settings.Default.PersistOptimizer ? @"(" + Model.Optimizer.ToString().ToLower() + @").bin" : @".bin");
                var fileName = Model.Name + @"-" + shortFileName;

                MessageBoxResult result = MessageBoxResult.Yes;
                if (File.Exists(Path.Combine(StateDirectory, fileName)))
                    result = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("Do you want to overwrite the existing file?", "File already exists", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2)).ConfigureAwait(false);
                //public event EventHandler? Save;
                if (result == MessageBoxResult.Yes)
                    if (Model.SaveWeights(Path.Combine(StateDirectory, fileName), Settings.Default.PersistOptimizer) == 0)
                    {
                        Directory.CreateDirectory(path);
                        File.Copy(Path.Combine(StateDirectory, fileName), Path.Combine(path, shortFileName), true);
                        Dispatcher.UIThread.Post(() => MessageBox.Show("Weights are saved", "Information", MessageBoxButtons.OK));
                    }
            }
        }

        private async void PageVM_SaveAs(object? sender, EventArgs e)
        {
            string? path = null;

            if (Model != null)
            {
                var folder = DefinitionsDirectory;
                if (Directory.Exists(Path.Combine(DefinitionsDirectory, Model.Name)))
                    folder = Path.Combine(DefinitionsDirectory, Model.Name);

                var provider = App.MainWindow?.StorageProvider;

                if (provider != null && provider.CanSave)
                {
                    var typeWeights = new FilePickerFileType("Weights")
                    {
                        Patterns = ["*.bin"]
                    };
                    var typeLog = new FilePickerFileType("Log")
                    {
                        Patterns = ["*.csv"]
                    };

                    var typeDefinition = new FilePickerFileType("Definition")
                    {
                        Patterns = ["*.txt"]
                    };
                    var typeCSharp = new FilePickerFileType("C#")
                    {
                        Patterns = ["*.cs"]
                    };
                    
                    string? suggestedFileName = Model.Name + @"-" + @"(" + Model.Dataset.ToString().ToLower() + @")" + (Settings.Default.PersistOptimizer ? @"(" + Model.Optimizer.ToString().ToLower() + @").bin" : @".bin");
                    var filterList = new List<FilePickerFileType>();
                    if (CurrentPage is TrainPageViewModel)
                        filterList?.AddRange([typeWeights, typeLog]);
                    if (CurrentPage is EditPageViewModel)
                    {
                        filterList?.AddRange([typeDefinition, typeCSharp]);
                        if (Settings.Default.FocusedEditor == 0)
                            suggestedFileName = Model.Name + @".txt";
                        else
                            suggestedFileName = @"script.cs";
                    }
                    IStorageFolder? startingLocation = null;
                    startingLocation = await provider.TryGetFolderFromPathAsync(folder).ConfigureAwait(false);

                    var file = await provider.SaveFilePickerAsync(new FilePickerSaveOptions
                    {
                        SuggestedFileName = suggestedFileName,
                        Title = "Save As",
                        SuggestedStartLocation = startingLocation,
                        FileTypeChoices = filterList,
                        ShowOverwritePrompt = true
                    }).ConfigureAwait(false); 

                    path = file?.TryGetLocalPath();

                    MessageBoxResult result = MessageBoxResult.Yes;
                    if (path != null && File.Exists(path))
                        result = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("Do you want to overwrite the existing file?", "File already exists", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2)).ConfigureAwait(false);
        
                    if (result == MessageBoxResult.Yes)
                    {
                        if (CurrentPage is TrainPageViewModel)
                        {
                            if (path != null)
                            {
                                if (path.EndsWith(".bin"))
                                {
                                    if (Model.SaveWeights(path, Settings.Default.PersistOptimizer) == 0)
                                        Dispatcher.UIThread.Post(() => MessageBox.Show("Weights are saved", "Information", MessageBoxButtons.OK));
                                }

                                if (path.EndsWith(".csv"))
                                {
                                    if (Model.SaveLog(path))
                                        Dispatcher.UIThread.Post(() => MessageBox.Show("Log is saved", "Information", MessageBoxButtons.OK));
                                }
                            }
                        }

                        if (CurrentPage is EditPageViewModel)
                        {
                            if (path != null)
                            {
                                if (path.EndsWith(".txt"))
                                {
                                    try
                                    {
                                        File.WriteAllText(path, Settings.Default.DefinitionEditing);
                                        Dispatcher.UIThread.Post(() => MessageBox.Show("Definition is saved", "Information", MessageBoxButtons.OK));
                                    }
                                    catch (Exception ex)
                                    {
                                        Dispatcher.UIThread.Post(() => MessageBox.Show(ex.Message, "Exception", MessageBoxButtons.OK));
                                    }
                                }

                                if (path.EndsWith(".cs"))
                                {
                                    try
                                    {
                                        File.WriteAllText(path, Settings.Default.Script);
                                        Dispatcher.UIThread.Post(() => MessageBox.Show("Script is saved", "Information", MessageBoxButtons.OK));
                                    }
                                    catch (Exception ex)
                                    {
                                        Dispatcher.UIThread.Post(() => MessageBox.Show(ex.Message, "Exception", MessageBoxButtons.OK));
                                    }
                                }
                            }
                        }
                    }
                }
                else
                    Dispatcher.UIThread.Post(() => MessageBox.Show("No suitable storage provider found", "Information", MessageBoxButtons.OK));
            }
        }

        private void TrainProgress(DNNOptimizers Optimizer, UInt64 BatchSize, UInt64 Cycle, UInt64 TotalCycles, UInt64 Epoch, UInt64 TotalEpochs, bool HorizontalMirror, bool VerticalMirror, Float InputDropOut, Float Cutout, bool CutMix, Float AutoAugment, Float ColorCast, UInt64 ColorRadius, Float Distortion, DNNInterpolations Interpolation, Float Scaling, Float Rotation, UInt64 SampleIndex, Float Rate, Float Momentum, Float Beta2, Float Gamma, Float L2Penalty, Float DropOut, Float AvgTrainLoss, Float TrainErrorPercentage, Float TrainAccuracy, UInt64 TrainErrors, Float AvgTestLoss, Float TestErrorPercentage, Float Accuracy, UInt64 TestErrors, DNNStates NetworkState, DNNTaskStates TaskState)
        {
            if (Model != null)
            {
                switch (NetworkState)
                {
                    case DNNStates.Training:
                        ProgressValue = Model.AdjustedTrainSamplesCount > 0 ? (double)(SampleIndex + 1ul) / Model.AdjustedTrainSamplesCount : 0.0;
                        ProgressBarMaximum = Model.AdjustedTrainSamplesCount;
                        break;

                    case DNNStates.Testing:
                        ProgressValue = Model.AdjustedTestSamplesCount > 0 ? (double)(SampleIndex + 1ul) / Model.AdjustedTestSamplesCount : 0.0;
                        ProgressBarMaximum = Model.AdjustedTestSamplesCount;
                        break;

                    default:
                        ProgressValue = 0.0;
                        ProgressBarValue = 0.0;
                        SampleIndex = 0ul;
                        break;
                }

                ProgressBarValue = SampleIndex;
                Duration = Model.DurationString;
                SampleRate = Model.SampleRate.ToString("N1");
            }
        }

        private void TestProgress(UInt64 BatchSize, UInt64 SampleIndex, Float AvgTestLoss, Float TestErrorPercentage, Float Accuracy, UInt64 TestErrors, DNNStates NetworkState, DNNTaskStates TaskState)
        {
            if (Model != null)
            {
                if (NetworkState == DNNStates.Testing)
                {
                    ProgressValue = Model.AdjustedTestSamplesCount > 0 ? (double)(SampleIndex + 1ul) / Model.AdjustedTestSamplesCount : 0.0;
                    ProgressBarMaximum = Model.AdjustedTestSamplesCount;
                }
                else
                {
                    ProgressValue = 0.0;
                    SampleIndex = 0ul;
                }

                ProgressBarValue = SampleIndex;
                Duration = Model.DurationString;
                SampleRate = Model.SampleRate.ToString("N1");
            }
        }

        private void EditPageVM_ModelChanged(object? sender, EventArgs e)
        {
            if (Pages != null && Pages.Count > (int)ViewModels.Train)
            {
                if (Model != null)
                {                    
                    Model.TestProgress += TestProgress;
                    Model.TrainProgress += TrainProgress;
                }
            }
        }

        public ViewModels? CurrentModel
        {
            get => (Pages != null && CurrentPage != null) ? (ViewModels?)Pages.IndexOf(CurrentPage) : null;  
        }


        public string? SampleRate
        {
            get => sampleRate;
            set => this.RaiseAndSetIfChanged(ref sampleRate, value);
        }

        
        public string? Duration
        {
            get => duration;
            set => this.RaiseAndSetIfChanged(ref duration, value);
        }

        public double ProgressBarMinimum
        {
            get => progressBarMinimum;
            set => this.RaiseAndSetIfChanged(ref progressBarMinimum, value);
        }

        public double ProgressBarMaximum
        {
            get => progressBarMaximum;
            set => this.RaiseAndSetIfChanged(ref progressBarMaximum, value);
        }
        
        public double ProgressBarValue
        {
            get => progressBarValue;
            set => this.RaiseAndSetIfChanged(ref progressBarValue, value);
        }

        
        public double ProgressValue
        {
            get => progressValue;
            set => this.RaiseAndSetIfChanged(ref progressValue, value);
        }

        public double Shuffle
        {
            get => shuffle;
            set
            {
                if (value != shuffle)
                {
                    Settings.Default.Shuffle = value;
                    this.RaiseAndSetIfChanged(ref shuffle, value);
                    Model?.SetShuffleCount((ulong)Math.Round(Settings.Default.Shuffle));
                }
            }        
        }

        public bool DisableLocking
        {
            get => disableLocking;
            set
            {
                if (value != disableLocking)
                {
                    this.RaiseAndSetIfChanged(ref disableLocking, value);
                    Settings.Default.DisableLocking = value;
                    Model?.SetDisableLocking(value);
                }
            }        
        }

        public ReadOnlyCollection<PageViewModelBase?>? Pages { get; }

        public PageViewModelBase? CurrentPage
        {
            get => currentPage; 
            set
            {
                if (value == currentPage || value == null)
                    return;

                this.RaiseAndSetIfChanged(ref currentPage, value);
                if (currentPage != null && Pages != null)
                {
                    CommandToolBar = currentPage.CommandToolBar;
                    CommandToolBarVisibility = currentPage.CommandToolBarVisibility;
                    Settings.Default.CurrentPage = Pages.IndexOf(currentPage);
                    Settings.Default.Save();

                    OnPageChange();
                }
            }
        }

        public void OnPageChange()
        {
            PageChange?.Invoke(this, EventArgs.Empty);

            if (Settings.Default.CurrentPage == (int)ViewModels.Edit && Pages != null)
            {
                var vm = Pages[(int)ViewModels.Edit] as EditPageViewModel;
                vm?.CheckCommand.Execute();
            }

            if (Settings.Default.CurrentPage == (int)ViewModels.Test && Pages != null)
            {
                var testPVM = Pages[(int)ViewModels.Test] as TestPageViewModel;

                if (testPVM != null)
                {
                    testPVM.CommandToolBar[0].IsVisible = Model?.TaskState == DNNTaskStates.Stopped;
                    testPVM.CommandToolBar[1].IsVisible = false;
                    testPVM.CommandToolBar[2].IsVisible = false;
                }

                if (CostLayers?.Count > 1)
                    testPVM?.CostLayersComboBox_SelectionChanged(this, null);
            }

            if (Settings.Default.CurrentPage == (int)ViewModels.Train && CostLayers?.Count > 1)
                (Pages?[(int)ViewModels.Train] as TrainPageViewModel)?.CostLayersComboBox_SelectionChanged(this, null);
            
            OnPageTaskStatusChange();
        }
        
        public void OnPageTaskStatusChange()
        {
            switch (Settings.Default.CurrentPage)
            {
                case (int)ViewModels.Edit:
                    OpenCommandVisible = true;
                    SaveCommandVisible = false;
                    SaveAsCommandVisible = true;
                    break;

                case (int)ViewModels.Test:
                    OpenCommandVisible = Model?.TaskState == DNNTaskStates.Stopped;
                    SaveCommandVisible = false;
                    SaveAsCommandVisible = false;
                    break;

                case (int)ViewModels.Train:
                    OpenCommandVisible = Model?.TaskState == DNNTaskStates.Stopped;
                    SaveCommandVisible = true;
                    SaveAsCommandVisible = true;
                    break;
            }
        }

        public override void Reset()
        {
            if (Pages != null)
                foreach (PageViewModelBase? page in Pages)
                    page?.Reset();
        }

        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (disposed || !disposing)
                return;

            disposed = true;

            Settings.Default.PropertyChanged -= Default_PropertyChanged;
            ModelChanged -= EditPageVM_ModelChanged;

            if (Model != null)
            {
                Model.TrainProgress -= TrainProgress;
                Model.TestProgress -= TestProgress;
            }

            if (Pages != null)
            {
                foreach (PageViewModelBase? page in Pages)
                {
                    if (page is EditPageViewModel editPage)
                    {
                        editPage.Open -= PageVM_Open;
                        editPage.SaveAs -= PageVM_SaveAs;
                    }
                    else if (page is TrainPageViewModel trainPage)
                    {
                        trainPage.Open -= PageVM_Open;
                        trainPage.Save -= PageVM_Save;
                        trainPage.SaveAs -= PageVM_SaveAs;
                    }
                    else if (page is TestPageViewModel testPage)
                    {
                        testPage.Open -= PageVM_Open;
                    }

                    (page as IDisposable)?.Dispose();
                }
            }
        }
    }
}
