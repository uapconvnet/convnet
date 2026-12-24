using System;
using System.Data;
using System.Linq;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Interactivity;
using Avalonia.Threading;
using Convnet.Common;
using Convnet.Dialogs;
using Convnet.Properties;
using CustomMessageBox.Avalonia;
using Interop;
using ReactiveUI;
using Float = System.Single;
using UInt64 = System.UInt64;

namespace Convnet.PageViewModels
{
    [System.Diagnostics.CodeAnalysis.SuppressMessage("Interoperability", "CA1416:Validate platform compatibility", Justification = "<Pending>")]
    public class TestPageViewModel : PageViewModelBase, IDisposable
    {
        private static readonly string nwl = Environment.NewLine;

        private readonly string stringTesting          = "Testing" + nwl + 
                                                        " Sample:\t\t\t{0:G}" + nwl + 
                                                        " Batch Size:\t\t{1:G}" + nwl + 
                                                        " Loss:\t\t\t  {2:N7}" + nwl + 
                                                        " Errors:\t\t\t{3:G}" + nwl + 
                                                        " Error:\t\t\t {4:N2} %" + nwl + 
                                                        " Accuracy:\t\t  {5:N2} %";

        private string? progressText;
        private bool showProgress;
        private string? label;
        private bool showSample;
        private DataView? confusionDataView;
        private Avalonia.Media.Imaging.WriteableBitmap? inputSnapshot;
        private ComboBox? dataProviderComboBox;
        private ComboBox? costLayersComboBox;
        private PageViewModel? pageVM;

        public event EventHandler? Open;

        public override string DisplayName => "Test";

        public string? ProgressText
        {
            get => progressText;
            set => this.RaiseAndSetIfChanged(ref progressText, value);
        }

        public bool ShowProgress
        {
            get => showProgress;
            set => this.RaiseAndSetIfChanged(ref showProgress, value);
        }

        public string? Label
        {
            get => label;
            set => this.RaiseAndSetIfChanged(ref label, value);
        }

        public bool ShowSample
        {
            get => showSample;
            set => this.RaiseAndSetIfChanged(ref showSample, value);
        }

        public DataView? ConfusionDataView
        {
            get => confusionDataView;
            set => this.RaiseAndSetIfChanged(ref confusionDataView, value);
        }
        public Avalonia.Media.Imaging.WriteableBitmap? InputSnapshot
        {
            get => inputSnapshot;
            set => this.RaiseAndSetIfChanged(ref inputSnapshot, value);
        }

        public PageViewModel? PageVM
        {
            get => pageVM;
            set => this.RaiseAndSetIfChanged(ref pageVM, value);
        }
        
        public DNNTrainingRate TestRate
        {
            get => Settings.Default.TestRate ?? new DNNTrainingRate(DNNOptimizers.NAG, 0.9f, 0.999f, 0.0005f, 0, 1E-08f, 128, 1, 32, 32, 0, 4, 4, 1, 200, 1, 0.05f, 0.0001f, 0.1f, 0.003f, 1, 1, false, false, 0, 0, false, 0, 0, 0, 0, DNNInterpolations.Cubic, 10, 12);
            private set
            {
                if (value == Settings.Default.TestRate)
                    return;

                Settings.Default.TestRate = value;
                this.RaisePropertyChanged(nameof(TestRate));
            }
        }

        public TestPageViewModel(PageViewModel pvm) : base()
        {
            PageVM = pvm;

            AddCommandButtons();

            confusionDataView = GetConfusionDataView();
            showProgress = false;
            showSample = false;
            
            PageVM?.Model?.TestProgress += TestProgress;
            PageVM?.ModelChanged += TestPageVM_ModelChanged;
            
            //Dispatcher.UIThread.Post(() => LayerIndexChanged(this, null), DispatcherPriority.Render);
        }

        private void AddCommandButtons()
        {
            Button startButton = new Button
            {
                Name = "ButtonStart",
                Content = ApplicationHelper.LoadFromResource("Play.png"),
                ClickMode = ClickMode.Release
            };
            ToolTip.SetTip(startButton, "Start Testing");
            startButton.Click += StartButtonClick;

            Button stopButton = new Button
            {
                Name = "ButtonStop",
                Content = ApplicationHelper.LoadFromResource("Stop.png"),
                ClickMode = ClickMode.Release,
                IsVisible = false
            };
            ToolTip.SetTip(stopButton, "Stop Testing");
            stopButton.Click += StopButtonClick;

            Button pauseButton = new Button
            {
                Name = "ButtonPause",
                Content = ApplicationHelper.LoadFromResource("Pause.png"),
                ClickMode = ClickMode.Release,
                IsVisible = false
            };
            ToolTip.SetTip(pauseButton, "Pause Testing");
            pauseButton.Click += PauseButtonClick;

            dataProviderComboBox = new ComboBox
            {
                Name = "ComboBoxDataSet",
                ItemsSource = Enum.GetValues(typeof(DNNDatasets)).Cast<Enum>().ToList(),
                SelectedIndex = (int)(PageVM != null ? PageVM.Dataset : 0),
                IsEnabled = false
            };
            ToolTip.SetTip(dataProviderComboBox, "Dataset");

            CommandToolBar.Add(startButton);
            CommandToolBar.Add(stopButton);
            CommandToolBar.Add(pauseButton);
            CommandToolBar.Add(new Separator());
            CommandToolBar.Add(dataProviderComboBox);

            if (PageVM != null && PageVM.Model != null && PageVM.Model.CostLayers != null)
            {
                costLayersComboBox = new ComboBox
                {
                    Name = "ComboBoxCostLayers"
                };
                costLayersComboBox.Items.Clear();
                for (uint layer = 0u; layer < PageVM.Model?.CostLayerCount; layer++)
                {
                    ComboBoxItem item = new ComboBoxItem
                    {
                        Name = "CostLayer" + layer.ToString(),
                        Content = PageVM.Model.CostLayers[layer].Name,
                        Tag = layer
                    };
                    costLayersComboBox.Items.Add(item);
                }
                ToolTip.SetTip(costLayersComboBox, "Cost Layer");

                costLayersComboBox.SelectedIndex = (int)((PageVM != null && PageVM.Model != null) ? PageVM.Model.CostIndex : 0);
                costLayersComboBox.IsEnabled = PageVM?.Model?.CostLayerCount > 1;
                costLayersComboBox.IsVisible = PageVM?.Model?.CostLayerCount > 1;
                costLayersComboBox.SelectionChanged += CostLayersComboBox_SelectionChanged;

                CommandToolBar.Add(costLayersComboBox);
            }
        }

        public void CostLayersComboBox_SelectionChanged(object? sender, SelectionChangedEventArgs? e)
        {
            if (PageVM != null && PageVM.Model != null && PageVM.Model.CostLayers != null && costLayersComboBox?.SelectedIndex >= 0)
            {
                var costIndex = (uint)costLayersComboBox.SelectedIndex;
                PageVM.Model?.SetCostIndex(costIndex);
                if (PageVM.Model?.TaskState != DNNTaskStates.Running)
                {
                    PageVM.Model?.GetConfusionMatrix();
                    if (ConfusionDataView != null)
                    {
                        ConfusionDataView.Dispose();
                        ConfusionDataView = null;
                    }
                    ConfusionDataView = GetConfusionDataView();
                    
                    PageVM.Model?.UpdateCostInfo(costIndex);
                    ProgressText = string.Format(stringTesting, 0, PageVM.Model?.BatchSize, PageVM.Model?.CostLayers[costIndex].AvgTestLoss, PageVM.Model?.CostLayers[costIndex].TestErrors, PageVM.Model?.CostLayers[costIndex].TestErrorPercentage, (Float)100 - PageVM.Model?.CostLayers[costIndex].TestErrorPercentage);
                }
            }
        }

        private void TestPageVM_ModelChanged(object? sender, EventArgs e)
        {
            if (PageVM != null && PageVM.Model != null && PageVM.Model.CostLayers != null)
            {
                PageVM.Model.TestProgress += TestProgress;
                ShowProgress = false;
                ShowSample = false;
                ProgressText = string.Empty;
                Label = string.Empty;
                InputSnapshot = null;

                if (ConfusionDataView != null)
                {
                    ConfusionDataView.Dispose();
                    ConfusionDataView = null;
                }
                ConfusionDataView = GetConfusionDataView();

                if (costLayersComboBox != null && dataProviderComboBox != null)
                { 
                    costLayersComboBox.Items.Clear();
                    for (uint layer = 0u; layer < PageVM.Model.CostLayerCount; layer++)
                    {
                        ComboBoxItem item = new ComboBoxItem
                        {
                            Name = "CostLayer" + layer.ToString(),
                            Content = PageVM.Model.CostLayers[layer].Name,
                            Tag = layer
                        };
                        costLayersComboBox.Items.Add(item);
                    }
                    costLayersComboBox.SelectedIndex = (int)PageVM.Model.CostIndex;
                    costLayersComboBox.IsEnabled = PageVM.Model.CostLayerCount > 1;
                    costLayersComboBox.IsVisible = PageVM.Model.CostLayerCount > 1;

                    dataProviderComboBox.SelectedIndex = (int)PageVM.Dataset;
                }
            }
            //Dispatcher.UIThread.Post(() => LayerIndexChanged(this, null), DispatcherPriority.Render);
        }

        private void TestProgress(UInt64 BatchSize, UInt64 SampleIndex, Float AvgTestLoss, Float TestErrorPercentage, Float TestAccuracy, UInt64 TestErrors, DNNStates State, DNNTaskStates TaskState)
        {
            if (State != DNNStates.Completed)
            {
                Dispatcher.UIThread.Invoke(() =>
                {
                    if (PageVM != null && PageVM.Model != null)
                    {
                        ProgressText = string.Format(stringTesting, SampleIndex, PageVM.Model.BatchSize, AvgTestLoss, TestErrors, TestErrorPercentage, 100 - TestErrorPercentage);

                        PageVM.Model.UpdateLayerInfo(0ul, true);
                        InputSnapshot = PageVM.Model.InputSnapshot;
                        Label = PageVM.Model.Label;
                    }
                });
            }
            else
            {
                Dispatcher.UIThread.Invoke(() =>
                {
                    if (PageVM != null && PageVM.Model != null && costLayersComboBox != null)
                    {
                        ProgressText = string.Format(stringTesting, SampleIndex, PageVM.Model.BatchSize, AvgTestLoss, TestErrors, TestErrorPercentage, 100 - TestErrorPercentage);

                        PageVM.Model.Stop();
                        if (costLayersComboBox.SelectedIndex >= 0)
                        {
                            var costIndex = (UInt64)costLayersComboBox.SelectedIndex;
                            PageVM.Model.SetCostIndex(costIndex);
                            PageVM.Model.GetConfusionMatrix();
                            PageVM.Model.UpdateCostInfo(costIndex);
                        }
                        else
                            PageVM.Model.GetConfusionMatrix();
                        
                        if (ConfusionDataView != null)
                        {
                            ConfusionDataView.Dispose();
                            ConfusionDataView = null;
                        }
                        ConfusionDataView = GetConfusionDataView();
                    }

                    ToolTip.SetTip(CommandToolBar[0], "Start Testing");

                    CommandToolBar[0].IsVisible = true;
                    CommandToolBar[1].IsVisible = false;
                    CommandToolBar[2].IsVisible = false;

                    IsValid = true;
                    ShowSample = false;
                    ShowProgress = false;
                    pageVM?.OnPageTaskStatusChange();
                });
            }
        }

        private DataView? GetConfusionDataView()
        {
            if (PageVM != null && PageVM.Model != null && PageVM.Model.LabelsCollection != null)
            {
                var table = new DataTable("ConfusionTable");
                uint classCount = (uint)PageVM.Model.ClassCount;
                uint labelIndex = (uint)PageVM.Model.LabelIndex;

                table.BeginInit();
                table.Columns.Add("RowHeader", typeof(string));
                for (uint c = 0; c < classCount; c++)
                {
                    table.Columns.Add(PageVM.Model.LabelsCollection[labelIndex][c], typeof(uint));
                }
                table.EndInit();

                table.BeginLoadData();
                for (uint r = 0; r < classCount; r++)
                {
                    DataRow row = table.NewRow();
                    row.BeginEdit();
                    object[] rowCollection = new object[classCount + 1];
                    rowCollection[0] = PageVM.Model.LabelsCollection[labelIndex][r].ToString().Replace("_", "__");
                    for (uint c = 0; c < classCount; c++)
                    {
                        rowCollection[c + 1] = (PageVM.Model.ConfusionMatrix == null) ? 0 : PageVM.Model.ConfusionMatrix[r*classCount+c];
                    }

                    row.ItemArray = rowCollection;
                    row.EndEdit();
                    table.Rows.Add(row);
                }
                table.EndLoadData();

                return table.DefaultView;
            }
            
            return null;
        }

        public override void Reset()
        {
            ProgressText = string.Empty;
            Label = string.Empty;
            InputSnapshot = null;
            ShowProgress = false;
            ShowSample = false;
            IsValid = true;
        }

        private void StartButtonClick(object? sender, RoutedEventArgs e)
        {
            Dispatcher.UIThread.Post(async () =>
            {
                if (PageVM?.Model?.TaskState == DNNTaskStates.Running)
                {

                    await MessageBox.Show("You must stop training first.", "Information", MessageBoxButtons.OK);

                    return;
                }

                if (PageVM?.Model?.TaskState == DNNTaskStates.Stopped && App.MainWindow != null)
                {
                    TestParameters dialog = new TestParameters
                    {
                        Model = PageVM.Model,
                        Path = DefinitionsDirectory,
                        IsEnabled = true,
                        Rate = TestRate,
                        tpvm = this,
                    };

                    await dialog.ShowDialog(App.MainWindow);

                    if (dialog.DialogResult && dialog.Rate != null)
                    {
                        IsValid = false;

                        TestRate = dialog.Rate;
                        Settings.Default.Save();

                        PageVM.Model.AddTrainingRate(new DNNTrainingRate(dialog.Rate.Optimizer, dialog.Rate.Momentum, dialog.Rate.Beta2, dialog.Rate.L2Penalty, dialog.Rate.Dropout, dialog.Rate.Eps, dialog.Rate.N, dialog.Rate.D, dialog.Rate.H, dialog.Rate.W, dialog.Rate.PadD, dialog.Rate.PadH, dialog.Rate.PadW, 1, 1, dialog.Rate.EpochMultiplier, dialog.Rate.MaximumRate, dialog.Rate.MinimumRate, dialog.Rate.FinalRate, dialog.Rate.Gamma, dialog.Rate.DecayAfterEpochs, dialog.Rate.DecayFactor, dialog.Rate.HorizontalFlip, dialog.Rate.VerticalFlip, dialog.Rate.InputDropout, dialog.Rate.Cutout, dialog.Rate.CutMix, dialog.Rate.AutoAugment, dialog.Rate.ColorCast, dialog.Rate.ColorAngle, dialog.Rate.Distortion, dialog.Rate.Interpolation, dialog.Rate.Scaling, dialog.Rate.Rotation), true, 1, PageVM.Model.TrainingSamples);
                        if (costLayersComboBox != null && costLayersComboBox.SelectedIndex >= 0)
                            PageVM.Model.SetCostIndex((uint)costLayersComboBox.SelectedIndex);
                        
                        PageVM.Model.Start(false);
                        
                        CommandToolBar[0].IsVisible = false;
                        CommandToolBar[1].IsVisible = true;
                        CommandToolBar[2].IsVisible = true;

                        ShowProgress = true;
                        ShowSample = true;

                        pageVM?.OnPageTaskStatusChange();
                    }
                }
                else
                {
                    if (PageVM?.Model?.TaskState == DNNTaskStates.Paused)
                    {
                        PageVM.Model.Resume();

                        CommandToolBar[0].IsVisible = false;
                        CommandToolBar[1].IsVisible = true;
                        CommandToolBar[2].IsVisible = true;
                    }
                }
            });
        }

        private async void StopButtonClick(object? sender, RoutedEventArgs e)
        {
            if (PageVM?.Model?.TaskState != DNNTaskStates.Stopped)
            {
                var stop = await Dispatcher.UIThread.InvokeAsync(() => MessageBox.Show("Do you really want to stop?", "Stop Testing", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2));
                if (stop == MessageBoxResult.Yes)
                {
                    PageVM?.Model?.Stop();

                    if (PageVM?.Model != null && costLayersComboBox != null)
                    {
                        if (costLayersComboBox.SelectedIndex >= 0)
                        {
                            var costIndex = (UInt64)costLayersComboBox.SelectedIndex;
                            PageVM.Model.SetCostIndex(costIndex);
                            PageVM.Model.GetConfusionMatrix();
                            PageVM.Model.UpdateCostInfo(costIndex);
                        }
                        else
                            PageVM.Model.GetConfusionMatrix();

                        if (ConfusionDataView != null)
                        {
                            ConfusionDataView.Dispose();
                            ConfusionDataView = null;
                        }
                        ConfusionDataView = GetConfusionDataView();
                    }

                    ToolTip.SetTip(CommandToolBar[0], "Start Testing");
                    CommandToolBar[0].IsVisible = true;
                    CommandToolBar[1].IsVisible = false;
                    CommandToolBar[2].IsVisible = false;

                    IsValid = true;
                    ShowProgress = false;
                    ShowSample = false;
                    
                    PageVM?.OnPageTaskStatusChange();
                }
            }
        }

        private void PauseButtonClick(object? sender, RoutedEventArgs e)
        {
            Dispatcher.UIThread.Post(() =>
            {
                if (PageVM?.Model?.TaskState == DNNTaskStates.Running)
                {
                    PageVM.Model.Pause();

                    ToolTip.SetTip(CommandToolBar[0], "Resume Testing");
                    CommandToolBar[0].IsVisible = true;
                    CommandToolBar[1].IsVisible = true;
                    CommandToolBar[2].IsVisible = false;
                }
            });
        }

        private void OpenButtonClick(object? sender, RoutedEventArgs e)
        {
            Open?.Invoke(this, EventArgs.Empty);
        }

        
        #region IDisposable Support
        private bool disposedValue = false; // To detect redundant calls

        protected virtual void Dispose(bool disposing)
        {
            if (!disposedValue)
            {
                if (disposing)
                {
                    // TODO: dispose managed state (managed objects).
                    confusionDataView?.Dispose();
                }

                // TODO: free unmanaged resources (unmanaged objects) and override a finalizer below.
                // TODO: set large fields to null.

                disposedValue = true;
            }
        }

        // TODO: override a finalizer only if Dispose(bool disposing) above has code to free unmanaged resources.
        // ~TestPageViewModel()
        // {
        //   // Do not change this code. Put cleanup code in Dispose(bool disposing) above.
        //   Dispose(false);
        // }

        // This code added to correctly implement the disposable pattern.
        public void Dispose()
        {
            // Do not change this code. Put cleanup code in Dispose(bool disposing) above.
            Dispose(true);
            // TODO: uncomment the following line if the finalizer is overridden above.
            // GC.SuppressFinalize(this);
        }
        #endregion
    }
}
