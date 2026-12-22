using System;
using System.Collections.Generic;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Immutable;
using Avalonia.Threading;
using AvaloniaEdit;
using AvaloniaEdit.Document;
using AvaloniaEdit.Editing;
using AvaloniaEdit.Folding;
using AvaloniaEdit.Rendering;
using Convnet.Properties;

namespace Convnet.Common
{
    internal sealed class CustomMargin : AbstractMargin
    {
        private readonly IBrush _defaultbackgroundBrush = Brushes.Transparent;
        private IBrush _backgroundBrush = new ImmutableSolidColorBrush(new Color(255, 51, 51, 51));
        private readonly IBrush _pointerOverBrush = new ImmutableSolidColorBrush(new Color(192, 80, 80, 80));
        private readonly IPen _pointerOverPen = new ImmutablePen(new ImmutableSolidColorBrush(new Color(192, 37, 37, 37)), 1);
        private readonly IBrush _markerBrush = new ImmutableSolidColorBrush(new Color(255, 195, 81, 92));
        private readonly IPen _markerPen = new ImmutablePen(new ImmutableSolidColorBrush(new Color(255, 240, 92, 104)), 1);

        private readonly List<int> _markedDocumentLines = [];
        private int _pointerOverLine = -1;

        public IBrush BackGroundBrush
        {
            get => _backgroundBrush;
            set
            {
                _backgroundBrush = value;
                InvalidateVisual();
            }
        }

        public void SetDefaultBackgroundBrush()
        {
            _backgroundBrush = _defaultbackgroundBrush;
            InvalidateVisual();
        }

        public CustomMargin()
        {
            Cursor = new Cursor(StandardCursorType.Arrow);
        }

        protected override void OnTextViewChanged(TextView? oldTextView, TextView? newTextView)
        {
            if (oldTextView != null)
            {
                oldTextView.VisualLinesChanged -= OnVisualLinesChanged;
                oldTextView.DocumentChanged -= OnDocumentChanged;
            }

            if (newTextView != null)
            {
                newTextView.VisualLinesChanged += OnVisualLinesChanged;
                newTextView.DocumentChanged += OnDocumentChanged;
            }

            base.OnTextViewChanged(oldTextView, newTextView);
        }

        private void OnVisualLinesChanged(object? sender, EventArgs eventArgs)
        {
            InvalidateVisual();
        }

        private void OnDocumentChanged(object? sender, DocumentChangedEventArgs e)
        {
            _markedDocumentLines.Clear();
            InvalidateVisual();
        }

        protected override Size MeasureOverride(Size availableSize)
        {
            return new Size(20, 0);
        }

        private int GetLineNumber(PointerEventArgs e)
        {
            double visualY = e.GetPosition(TextView).Y + TextView.VerticalOffset;
            VisualLine visualLine = TextView.GetVisualLineFromVisualTop(visualY);
            return (visualLine == null) ? -1 : visualLine.FirstDocumentLine.LineNumber;
        }

        protected override void OnPointerMoved(PointerEventArgs e)
        {
            _pointerOverLine = GetLineNumber(e);
            InvalidateVisual();

            base.OnPointerMoved(e);
        }

        protected override void OnPointerExited(PointerEventArgs e)
        {
            _pointerOverLine = -1;
            InvalidateVisual();

            base.OnPointerExited(e);
        }

        protected override void OnPointerPressed(PointerPressedEventArgs e)
        {
            int line = _pointerOverLine = GetLineNumber(e);

            if (!_markedDocumentLines.Remove(line))
                _markedDocumentLines.Add(line);

            _markedDocumentLines.Sort();
            InvalidateVisual();
            e.Handled = true;

            base.OnPointerPressed(e);
        }

        public override void Render(DrawingContext context)
        {
            context.DrawRectangle(_backgroundBrush, null, Bounds);

            if (TextView?.VisualLinesValid == true)
            {
                foreach (var visualLine in TextView.VisualLines)
                {
                    double y = visualLine.VisualTop - TextView.VerticalOffset + visualLine.Height / 2;

                    if (_markedDocumentLines.Contains(visualLine.FirstDocumentLine.LineNumber))
                        context.DrawEllipse(_markerBrush, _markerPen, new Point(10, y), 8, 8);
                    else if (_pointerOverLine == visualLine.FirstDocumentLine.LineNumber)
                        context.DrawEllipse(_pointerOverBrush, _pointerOverPen, new Point(10, y), 8, 8);
                }
            }

            base.Render(context);
        }
    }
    
    public class CSharpFoldingStrategy
    {
        public void UpdateFoldings(FoldingManager manager, TextDocument document)
        {
            var foldings = CreateNewFoldings(document, out var firstErrorOffset);
            manager.UpdateFoldings(foldings, firstErrorOffset);
        }

        public IEnumerable<NewFolding> CreateNewFoldings(TextDocument document, out int firstErrorOffset)
        {
            firstErrorOffset = -1;
            var newFoldings = new List<NewFolding>();
            var startOffsets = new Stack<int>();

            for (int offset = 0; offset < document.TextLength; offset++)
            {
                char c = document.GetCharAt(offset);
                switch (c)
                {
                    case '{':
                        startOffsets.Push(offset);
                        break;
                    case '}':
                        if (startOffsets.Count > 0)
                        {
                            int startOffset = startOffsets.Pop();
                            // Add a folding if the block spans more than one line
                            int startLine = document.GetLineByOffset(startOffset).LineNumber;
                            int endLine = document.GetLineByOffset(offset).LineNumber;
                            if (startLine < endLine)
                            {
                                newFoldings.Add(new NewFolding(startOffset, offset + 1));
                            }
                        }
                        break;
                }
            }

            newFoldings.Sort((a, b) => a.StartOffset.CompareTo(b.StartOffset));
            return newFoldings;
        }
    }

    public class ScriptEditor : TextEditor
    {
        protected override Type StyleKeyOverride => typeof(TextEditor);

        private readonly FoldingManager foldingManager;
        private readonly CSharpFoldingStrategy foldingStrategy;
        private string script = string.Empty;
        private TextLocation textLocation = new(1, 1);
        private double verticalOffset;
        private int caretOffset;
        private int selectionLength;
        private int selectionStart;
        private int textLocationRequest;
        private int verticalOffsetRequest;
        //private CustomMargin customMargin;

        public ScriptEditor()
        {
            LineNumbersMargin = new Thickness(4,0,0,0); 

            FontSize = 14;
            FontFamily = new FontFamily("Cascadia Code,Consolas,Menlo,Monospace");

            foldingStrategy = new CSharpFoldingStrategy();

            Options = new TextEditorOptions
            {
                IndentationSize = 4,
                ConvertTabsToSpaces = false,
                AllowScrollBelowDocument = true,
                HighlightCurrentLine = true,
                EnableHyperlinks = true,
                EnableEmailHyperlinks = true,
                AcceptsTab = true
                
            };
            TextArea.IndentationStrategy = new AvaloniaEdit.Indentation.CSharp.CSharpIndentationStrategy(Options);
            TextArea.RightClickMovesCaret = true;

            //customMargin = new CustomMargin();
            //TextArea.LeftMargins.Insert(0, customMargin);

            foldingManager = FoldingManager.Install(TextArea);
            foldingStrategy.UpdateFoldings(foldingManager, Document);
            TextChanged += (sender, args) =>
            {
                foldingStrategy.UpdateFoldings(foldingManager, Document);
                SynchronizeText();
                SynchronizeEditorState();
            };
            TextArea.Caret.PositionChanged += (sender, args) => SynchronizeEditorState();
            TextArea.SelectionChanged += (sender, args) => SynchronizeEditorState();
            TextArea.TextView.ScrollOffsetChanged += (sender, args) => SynchronizeVerticalOffset();
            
            var cmdKey = ApplicationHelper.GetPlatformCommandKey();

            var cm = new ContextMenu();

            var cut = new MenuItem { Header = "Cut", InputGesture = new KeyGesture(Key.X, cmdKey) };
            var copy = new MenuItem { Header = "Copy", InputGesture = new KeyGesture(Key.C, cmdKey) };
            var paste = new MenuItem { Header = "Paste", InputGesture = new KeyGesture(Key.V, cmdKey) };
            var delete = new MenuItem { Header = "Delete", InputGesture = new KeyGesture(Key.Delete) };
            var selectAll = new MenuItem { Header = "Select All", InputGesture = new KeyGesture(Key.A, cmdKey) };
            var undo = new MenuItem { Header = "Undo", InputGesture = new KeyGesture(Key.Z, cmdKey) };
            var redo = new MenuItem { Header = "Redo", InputGesture = new KeyGesture(Key.Y, cmdKey) };

            cut.Icon = ApplicationHelper.LoadFromResource("Cut.png");
            paste.Icon = ApplicationHelper.LoadFromResource("Paste.png");
            copy.Icon = ApplicationHelper.LoadFromResource("Copy.png");
            delete.Icon = ApplicationHelper.LoadFromResource("Cancel.png");
            selectAll.Icon = ApplicationHelper.LoadFromResource("SelectAll.png");
            undo.Icon = ApplicationHelper.LoadFromResource("Undo.png");
            redo.Icon = ApplicationHelper.LoadFromResource("Redo.png");

            cut.Command = ApplicationCommands.Cut;
            paste.Command = ApplicationCommands.Paste;
            copy.Command = ApplicationCommands.Copy;
            delete.Command = ApplicationCommands.Delete;
            selectAll.Command = ApplicationCommands.SelectAll;
            undo.Command = ApplicationCommands.Undo;
            redo.Command = ApplicationCommands.Redo;

            cut.Click += (s, e) => { if (CanCut) Dispatcher.UIThread.Post(() => Cut()); };
            paste.Click += (s, e) => { if (CanPaste) Dispatcher.UIThread.Post(() => Paste()); };
            copy.Click += (s, e) => { if (CanCopy) Dispatcher.UIThread.Post(() => Copy()); };
            delete.Click += (s, e) => { if (CanDelete) Dispatcher.UIThread.Post(() => Delete()); };
            selectAll.Click += (s, e) => { if (CanSelectAll) Dispatcher.UIThread.Post(() => SelectAll()); };
            undo.Click += (s, e) => { if (CanUndo) Dispatcher.UIThread.Post(() => Undo()); };
            redo.Click += (s, e) => { if (CanRedo) Dispatcher.UIThread.Post(() => Redo()); };

            cm.Items.Add(cut);
            cm.Items.Add(copy);
            cm.Items.Add(paste);
            cm.Items.Add(delete);
            cm.Items.Add(new Separator
            {
                Width = Double.NaN,
                Height = 1,
                Margin = new Thickness(1)
            });
            cm.Items.Add(selectAll);
            cm.Items.Add(new Separator
            {
                Width = Double.NaN,
                Height = 1,
                Margin = new Thickness(1)
            });
            cm.Items.Add(undo);
            cm.Items.Add(redo);

            ContextMenu = cm;
            SynchronizeProperties();
        }

        public static readonly DirectProperty<ScriptEditor, string> ScriptProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, string>(
            nameof(Script),
            o => o.Script,
            (o, v) => o.Script = v,
            string.Empty,
            Avalonia.Data.BindingMode.TwoWay);

        public string Script
        {
            get => base.Text;
            set
            {
                var text = value ?? string.Empty;
                if (base.Text != text)
                    base.Text = text;
                SynchronizeText();
            }
        }

        public int Length => base.Text.Length;

        public static readonly DirectProperty<ScriptEditor, TextLocation> TextLocationProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, TextLocation>(
            nameof(TextLocation),
            o => o.TextLocation,
            (o, v) => o.TextLocation = v,
            new TextLocation(1, 1),
            Avalonia.Data.BindingMode.TwoWay);

        public TextLocation TextLocation
        {
            get => Document.GetLocation(CaretOffset);
            set
            {
                if (Document is null || value.Line < 1 || value.Line > Document.LineCount || TextLocation.Equals(value))
                    return;

                var request = ++textLocationRequest;
                Dispatcher.UIThread.InvokeAsync(() =>
                {
                    if (request != textLocationRequest || Document is null || value.Line > Document.LineCount)
                        return;

                    TextArea.Caret.Location = value;
                    TextArea.Caret.BringCaretToView();
                    if (Settings.Default.FocusedEditor == 1)
                        TextArea.Caret.Show();
                    ScrollTo(value.Line, value.Column);
                    SynchronizeEditorState();
                }, DispatcherPriority.ContextIdle);
            }
        }

        public static readonly DirectProperty<ScriptEditor, double> VerticalOffsetProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, double>(
            nameof(VerticalOffset),
            o => o.VerticalOffset,
            (o, v) => o.VerticalOffset = v,
            0,
            Avalonia.Data.BindingMode.TwoWay);

        public new double VerticalOffset
        {
            get => TextArea.TextView.VerticalOffset;
            set
            {
                if (double.IsNaN(value) || double.IsInfinity(value) || value < 0 || VerticalOffset.Equals(value))
                    return;

                var request = ++verticalOffsetRequest;
                Dispatcher.UIThread.InvokeAsync(() =>
                {
                    if (request != verticalOffsetRequest)
                        return;
                    ScrollToVerticalOffset(value);
                    SynchronizeVerticalOffset();
                }, DispatcherPriority.ContextIdle);
            }
        }

        public static readonly DirectProperty<ScriptEditor, int> CaretOffsetProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, int>(
            nameof(CaretOffset),
            o => o.CaretOffset,
            (o, v) => o.CaretOffset = v,
            0,
            Avalonia.Data.BindingMode.TwoWay);

        public new int CaretOffset
        {
            get => base.CaretOffset;
            set
            {
                var offset = Math.Clamp(value, 0, Document?.TextLength ?? 0);
                if (base.CaretOffset != offset)
                    base.CaretOffset = offset;
                SynchronizeEditorState();
            }
        }

        public static readonly DirectProperty<ScriptEditor, int> SelectionLengthProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, int>(
            nameof(SelectionLength),
            o => o.SelectionLength,
            (o, v) => o.SelectionLength = v,
            0,
            Avalonia.Data.BindingMode.TwoWay);

        public new int SelectionLength
        {
            get => base.SelectionLength;
            set
            {
                var documentLength = Document?.TextLength ?? 0;
                var start = Math.Clamp(base.SelectionStart, 0, documentLength);
                var length = Math.Clamp(value, 0, documentLength - start);
                if (base.SelectionLength != length)
                    base.Select(start, length);
                SynchronizeEditorState();
            }
        }

        public static readonly DirectProperty<ScriptEditor, int> SelectionStartProperty = AvaloniaProperty.RegisterDirect<ScriptEditor, int>(
            nameof(SelectionStart),
            o => o.SelectionStart,
            (o, v) => o.SelectionStart = v,
            0,
            Avalonia.Data.BindingMode.TwoWay);

        public new int SelectionStart
        {
            get => base.SelectionStart;
            set
            {
                var documentLength = Document?.TextLength ?? 0;
                var start = Math.Clamp(value, 0, documentLength);
                var length = Math.Min(base.SelectionLength, documentLength - start);
                if (base.SelectionStart != start || base.SelectionLength != length)
                    base.Select(start, length);
                SynchronizeEditorState();
            }
        }

        private void SynchronizeProperties()
        {
            SynchronizeText();
            SynchronizeEditorState();
            SynchronizeVerticalOffset();
        }

        private void SynchronizeText() => SetAndRaise(ScriptProperty, ref script, base.Text);

        private void SynchronizeEditorState()
        {
            if (Document is null)
                return;

            SetAndRaise(TextLocationProperty, ref textLocation, TextLocation);
            SetAndRaise(CaretOffsetProperty, ref caretOffset, base.CaretOffset);
            SetAndRaise(SelectionStartProperty, ref selectionStart, base.SelectionStart);
            SetAndRaise(SelectionLengthProperty, ref selectionLength, base.SelectionLength);
        }

        private void SynchronizeVerticalOffset() => SetAndRaise(VerticalOffsetProperty, ref verticalOffset, VerticalOffset);

        public static object? VisualLine { get; private set; }

        //public static readonly StyledProperty<string> FilePathProperty = AvaloniaProperty.Register<ScriptEditor, string>(nameof(FilePath), defaultValue: string.Empty, false, Avalonia.Data.BindingMode.TwoWay);

        //public string FilePath
        //{
        //    get { return GetValue(FilePathProperty); }
        //    set
        //    {
        //        SetValue(FilePathProperty, value);
        //        OnPropertyChanged(nameof(FilePath));
        //    }
        //}
    }
}
