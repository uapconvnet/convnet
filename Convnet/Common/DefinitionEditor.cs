using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Threading;
using AvaloniaEdit;
using AvaloniaEdit.Document;
using AvaloniaEdit.Editing;
using Convnet.Properties;
using System;

namespace Convnet.Common
{
    public class DefinitionEditor : TextEditor
    {
        protected override Type StyleKeyOverride => typeof(TextEditor);

        private string definition = string.Empty;
        private TextLocation textLocation = new(1, 1);
        private double verticalOffset;
        private int caretOffset;
        private int selectionLength;
        private int selectionStart;
        private int textLocationRequest;
        private int verticalOffsetRequest;

        public DefinitionEditor()
        {
            LineNumbersMargin = new Thickness(4,0,18,0); 

            FontSize = 14;
            FontFamily = new FontFamily("Cascadia Code,Consolas,Menlo,Monospace");

            Options = new TextEditorOptions
            {
                IndentationSize = 4,
                ConvertTabsToSpaces = false,
                AllowScrollBelowDocument = true,
                HighlightCurrentLine = true,
                //EnableHyperlinks = true,
                //EnableEmailHyperlinks = true,
                AcceptsTab = true,
                //ShowSpaces = false,
                //ShowTabs = false,
                //ShowEndOfLine = false
            };
            TextArea.IndentationStrategy = new AvaloniaEdit.Indentation.CSharp.CSharpIndentationStrategy(Options);
            TextArea.RightClickMovesCaret = true;
            TextChanged += (sender, args) =>
            {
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

        public static readonly DirectProperty<DefinitionEditor, string> DefinitionProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, string>(
            nameof(Definition),
            o => o.Definition,
            (o, v) => o.Definition = v,
            string.Empty,
            Avalonia.Data.BindingMode.TwoWay);

        public string Definition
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

        public static readonly DirectProperty<DefinitionEditor, TextLocation> TextLocationProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, TextLocation>(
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
                    if (Settings.Default.FocusedEditor == 0)
                        TextArea.Caret.Show();
                    ScrollTo(value.Line, value.Column);
                    SynchronizeEditorState();
                }, DispatcherPriority.ContextIdle);
            }
        }

        public static readonly DirectProperty<DefinitionEditor, double> VerticalOffsetProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, double>(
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

        public static readonly DirectProperty<DefinitionEditor, int> CaretOffsetProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, int>(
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

        public static readonly DirectProperty<DefinitionEditor, int> SelectionLengthProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, int>(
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

        public static readonly DirectProperty<DefinitionEditor, int> SelectionStartProperty = AvaloniaProperty.RegisterDirect<DefinitionEditor, int>(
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

        private void SynchronizeText() => SetAndRaise(DefinitionProperty, ref definition, base.Text);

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

        //public static readonly StyledProperty<string> FilePathProperty = AvaloniaProperty.Register<DefinitionEditor, string>(nameof(FilePath), defaultValue: string.Empty, false, Avalonia.Data.BindingMode.TwoWay);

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
