using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Net.NetworkInformation;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using Avalonia.Styling;
using Avalonia.Threading;

namespace Convnet.Common
{
    public static class ApplicationHelper
    {
#if DEBUG
        const string Mode = "Debug";
#else
        const string Mode = "Release";
#endif
        public static KeyModifiers GetPlatformCommandKey()
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
            {
                return KeyModifiers.Meta;
            }

            return KeyModifiers.Control;
        }

        //public static IRawTheme GetDefaultTheme()
        //{
        //    var themePath = Path.GetFullPath(@"../../" + Mode + @"/net9.0/Resources/dark_vs.json");

        //    using (StreamReader reader = new StreamReader(themePath))
        //    {
        //        return ThemeReader.ReadThemeSync(reader);
        //    }
        //}

        private static readonly List<(WeakReference<Image> Image, string FileName)> themedImages = new();
        private static bool themeSubscriptionAttached;

        private static Uri GetResourceUri(string fileName) =>
            new Uri($"avares://{Assembly.GetExecutingAssembly().GetName().Name}/Assets/{fileName}");

        private static bool IsDarkTheme() =>
            Application.Current?.ActualThemeVariant == ThemeVariant.Dark;

        private static string GetThemeResourceFileName(string fileName, bool darkTheme)
        {
            if (darkTheme)
            {
                var darkFileName = Path.GetFileNameWithoutExtension(fileName) + "Dark" + Path.GetExtension(fileName);
                if (AssetLoader.Exists(GetResourceUri(darkFileName)))
                    return darkFileName;
            }

            return fileName;
        }

        private static bool HasDarkVariant(string fileName)
        {
            var extension = Path.GetExtension(fileName);
            if (!string.Equals(extension, ".png", StringComparison.OrdinalIgnoreCase))
                return false;

            var darkFileName = Path.GetFileNameWithoutExtension(fileName) + "Dark" + extension;
            return AssetLoader.Exists(GetResourceUri(darkFileName));
        }

        private static Bitmap LoadThemeBitmap(string fileName, bool darkTheme) =>
            new Bitmap(AssetLoader.Open(GetResourceUri(GetThemeResourceFileName(fileName, darkTheme))));

        private static void EnsureThemeSubscription()
        {
            if (themeSubscriptionAttached)
                return;

            var app = Application.Current;
            if (app is null)
                return;

            app.ActualThemeVariantChanged += ActualThemeVariantChanged;
            themeSubscriptionAttached = true;
        }

        private static void ActualThemeVariantChanged(object? sender, EventArgs e)
        {
            var darkTheme = IsDarkTheme();
            for (var i = themedImages.Count - 1; i >= 0; i--)
            {
                var entry = themedImages[i];
                if (!entry.Image.TryGetTarget(out var image))
                {
                    themedImages.RemoveAt(i);
                    continue;
                }

                image.Source = LoadThemeBitmap(entry.FileName, darkTheme);
            }
        }

        public static Image LoadFromResource(string fileName)
        {
            var img = new Image
            {
                Source = LoadThemeBitmap(fileName, IsDarkTheme())
            };

            if (HasDarkVariant(fileName))
            {
                EnsureThemeSubscription();
                themedImages.Add((new WeakReference<Image>(img), fileName));
            }

            return img;
        }

        public static async Task<Image?> LoadFromWeb(Uri url)
        {
            using var httpClient = new HttpClient();
            try
            {
                var response = await httpClient.GetAsync(url);
                response.EnsureSuccessStatusCode();
                var data = await response.Content.ReadAsByteArrayAsync();

                var img = new Image
                {
                    Source = new Bitmap(new MemoryStream(data))
                };
                return img;
            }
            catch (HttpRequestException ex)
            {
                Console.WriteLine($"An error occurred while downloading image '{url}' : {ex.Message}");
                return null;
            }
        }

        public static void CopyDir(string sourceDirectory, string targetDirectory)
        {
            var diSource = new DirectoryInfo(sourceDirectory);
            var diTarget = new DirectoryInfo(targetDirectory);

            CopyAll(diSource, diTarget);
        }

        public static void CopyAll(DirectoryInfo source, DirectoryInfo target)
        {
            Directory.CreateDirectory(target.FullName);

            // Copy each file into the new directory.
            foreach (var fi in source.GetFiles())
            {
                //Console.WriteLine(@"Copying {0}\{1}", target.FullName, fi.Name);
                fi.CopyTo(Path.Combine(target.FullName, fi.Name), true);
            }

            // Copy each subdirectory using recursion.
            foreach (var diSourceSubDir in source.GetDirectories())
            {
                DirectoryInfo nextTargetSubDir = target.CreateSubdirectory(diSourceSubDir.Name);
                CopyAll(diSourceSubDir, nextTargetSubDir);
            }
        }

        #region DoEvents
        /// <summary>
        /// Forces the WPF message pump to process all enqueued messages
        /// that are above the input parameter DispatcherPriority.
        /// </summary>
        /// <param name="priority">The DispatcherPriority to use
        /// as the lowest level of messages to get processed</param>
        //[SecurityPermissionAttribute(SecurityAction.Demand, Flags = SecurityPermissionFlag.UnmanagedCode)]
        //public static void DoEvents(DispatcherPriority priority)
        //{
        //    Func<object, object>? functionDelegate = new Func<object, object>(ExitFrameOperation);
        //    DispatcherFrame frame = new DispatcherFrame();
        //    DispatcherOperation dispatcherOperation = Dispatcher.UIThread.InvokeAsync(() => functionDelegate, priority);
        //    Dispatcher.UIThread.PushFrame(frame);

        //    if (dispatcherOperation.Status != DispatcherOperationStatus.Completed)
        //        dispatcherOperation.Abort();
        //}


        /// <summary>
        /// Forces the WPF message pump to process all enqueued messages
        /// that are DispatcherPriority.Background or above
        /// </summary>
        //[SecurityPermissionAttribute(SecurityAction.Demand, Flags = SecurityPermissionFlag.UnmanagedCode)]
        //public static void DoEvents()
        //{
        //    DoEvents(DispatcherPriority.Background);
        //}


        /// <summary>
        /// Stops the dispatcher from continuing
        /// </summary>
        private static object? ExitFrameOperation(object obj)
        {
            ((DispatcherFrame)obj).Continue = false;
            return null;
        }
        #endregion

        public static bool CheckForInternetConnection()
        {
            var result = false;
            using (var p = new Ping())
            {
                try
                {
                    PingReply reply = p.Send(@"https://www.google.com", 3000);
                    if (reply.Status == IPStatus.Success)
                        return true;
                }
                catch { }
            }
            
            return result;
        }

        public static IEnumerable<string> ToCsv<T>(IEnumerable<T> list)
        {
            var fields = typeof(T).GetFields();
            var properties = typeof(T).GetProperties();

            foreach (var @object in list)
            {
                yield return string.Join(",", fields.Select(x => (x.GetValue(@object) ?? string.Empty).ToString()).Concat(properties.Select(p => (p.GetValue(@object, null) ?? string.Empty).ToString())).ToArray());
            }
        }

        public static void OpenBrowser(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch
            {
                // hack because of this: https://github.com/dotnet/corefx/issues/10361
                if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                {
                    url = url.Replace("&", "^&");
                    Process.Start(new ProcessStartInfo("cmd", $"/c start {url}") { CreateNoWindow = true });
                }
                else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
                {
                    Process.Start("xdg-open", url);
                }
                else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
                {
                    Process.Start("open", url);
                }
                else
                {
                    throw;
                }
            }
        }

        /*
        public static bool IsValidFileName(string fileName)
        {
            if (string.IsNullOrWhiteSpace(fileName))
                return false;

            if (Path.GetInvalidFileNameChars().Any(x => fileName.Contains(x)))
                return false;

            return true;
        }

        public static bool IsValidPathName(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return false;

            if (Path.GetInvalidPathChars().Any(x => path.Contains(x)))
                return false;

            return true;
        }
        */
    }
}
