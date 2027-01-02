using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Windows;
using Iris.Lab;
using Microsoft.Win32;

namespace Iris.LabConsole;

/// <summary>
/// "iris-console.exe --install" (started by INSTALUJ-KONZOLU.cmd): puts this console in the place of the one before –
/// or into the user's programs with a shortcut on the desktop –, asks for the key of the console from the server, and
/// keeps the settings. The keys of the version before, which the server no longer takes, leave the key folder.
/// For a trial without a window: --key &lt;file&gt; --quiet yes [--folder &lt;dir&gt;].
/// </summary>
internal static class ConsoleInstall
{
    private const string Title = "IRIS – inštalácia konzoly";

    public static int Run(string[] args)
    {
        LabArguments a;
        try
        {
            a = LabArguments.Parse(args);
        }
        catch (ArgumentException e)
        {
            MessageBox.Show(e.Message, Title, MessageBoxButton.OK, MessageBoxImage.Error);
            return 2;
        }

        var quiet = (a.Value("--quiet") ?? "no") == "yes";
        try
        {
            var text = Install(a.Value("--key"), a.Value("--folder"), quiet);
            if (!quiet)
            {
                MessageBox.Show(text, Title, MessageBoxButton.OK, MessageBoxImage.Information);
            }

            return 0;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException or InvalidOperationException or OperationCanceledException)
        {
            if (quiet)
            {
                Console.Error.WriteLine(e.Message);
            }
            else
            {
                MessageBox.Show($"CHYBA: {e.Message}", Title, MessageBoxButton.OK, MessageBoxImage.Error);
            }

            return 1;
        }
    }

    private static string Install(string? keyFile, string? folder, bool quiet)
    {
        var me = Environment.ProcessPath ?? throw new InvalidOperationException("Program nevie, kde je.");
        keyFile ??= quiet ? throw new FormatException("--key is needed") : ChooseKey();
        var (key, keyName) = ReadKey(keyFile);
        var settings = ConsoleSettings.Load();
        var server = Path.Combine(Path.GetDirectoryName(me)!, "server.txt");
        if (File.Exists(server) && File.ReadLines(server).Select(l => l.Trim()).FirstOrDefault(l => l.Length > 0) is { } line)
        {
            var colon = line.LastIndexOf(':');
            (settings.Hub, settings.Port) = colon > 0 && int.TryParse(line[(colon + 1)..], out var port) ? (line[..colon], port) : (line, settings.Port);
        }

        // in the place of the one before, so that its shortcuts go on; a running one is closed first
        var old = Running(me) ?? Before(settings);
        var target = folder is not null ? Path.Combine(folder, "iris-console.exe")
            : old ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "IRIS Lab", "konzola", "iris-console.exe");
        if (!string.Equals(Path.GetFullPath(target), Path.GetFullPath(me), StringComparison.OrdinalIgnoreCase))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(me, target + ".new", overwrite: true);
            if (!Hash(target + ".new").AsSpan().SequenceEqual(Hash(me)))
            {
                throw new IOException("Program sa neskopíroval celý. Skúste to znova.");
            }

            Replace(target);
        }

        // the key folder beside the program: only the new key in it
        var keys = Path.Combine(Path.GetDirectoryName(target)!, KeyFolder.DefaultName);
        KeyFolder.Make(keys);
        var mine = Path.Combine(keys, (keyName ?? "konzola") + ".key");
        File.Delete(mine + ".new");
        LabKeys.WriteNew(mine + ".new", File.ReadAllText(keyFile)); // safely here before any other goes
        foreach (var before in Directory.GetFiles(keys, "*.key").Where(k => k.EndsWith(".key", StringComparison.OrdinalIgnoreCase)))
        {
            File.Delete(before);
        }

        File.Move(mine + ".new", mine);
        (settings.KeyFile, settings.KeyFolder) = ("", keys);
        settings.Save();
        if (old is null && folder is null)
        {
            Shortcut(target);
        }

        var connected = settings.Hub.Length > 0 && Connects(settings, key, keyName);
        if (!quiet)
        {
            Process.Start(new ProcessStartInfo(target) { UseShellExecute = false, WorkingDirectory = Path.GetDirectoryName(target) });
        }

        return "HOTOVO. Nová konzola je v priečinku " + Path.GetDirectoryName(target) + ".\n\n"
            + (connected ? "K serveru sa pripojila novým kľúčom." : "K serveru sa zatiaľ nepripojila: skontrolujte, či server beží a či je to kľúč tejto konzoly (Nastavenia).")
            + (string.Equals(Path.GetFullPath(mine), Path.GetFullPath(keyFile), StringComparison.OrdinalIgnoreCase) ? "" : $"\n\nKľúč je uložený pri konzole. Pôvodný súbor {Path.GetFileName(keyFile)} zmažte.");
    }

    private static string ChooseKey()
    {
        var dialog = new OpenFileDialog
        {
            Title = "Vyberte nový kľúč konzoly (súbor zo servera)",
            Filter = "Kľúč konzoly (*.key)|*.key",
            CheckFileExists = true,
        };
        return dialog.ShowDialog() == true ? dialog.FileName : throw new OperationCanceledException("Kľúč ste nevybrali, nič sa nezmenilo.");
    }

    private static (byte[] Key, string? Name) ReadKey(string file)
    {
        try
        {
            return LabKeys.ReadNamed(file);
        }
        catch (FormatException)
        {
            throw new FormatException($"Súbor {Path.GetFileName(file)} nie je kľúč konzoly. Nič sa nezmenilo.");
        }
    }

    // the console that runs now, asked to close (never by force: it may hold an open question)
    private static string? Running(string me)
    {
        string? found = null;
        foreach (var process in Process.GetProcessesByName("iris-console").Concat(Process.GetProcessesByName("iris-console-win-x64")))
        {
            using (process)
            {
                string? path;
                try
                {
                    path = process.Id == Environment.ProcessId ? null : process.MainModule?.FileName;
                }
                catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException)
                {
                    continue; // another user's
                }

                if (path is null || string.Equals(path, me, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                process.CloseMainWindow();
                if (!process.WaitForExit(15000))
                {
                    throw new IOException("Konzola je otvorená. Zatvorte ju a spustite inštaláciu znova. Nič sa nezmenilo.");
                }

                found ??= path;
            }
        }

        return found;
    }

    // the console before, found by its key folder (it lies beside the program)
    private static string? Before(ConsoleSettings settings)
    {
        var folder = settings.KeyFolder.Length > 0 && Path.GetFileName(settings.KeyFolder.TrimEnd('\\', '/')) == KeyFolder.DefaultName ? Path.GetDirectoryName(settings.KeyFolder.TrimEnd('\\', '/')) : null;
        return folder is null ? null : new[] { "iris-console.exe", "iris-console-win-x64.exe" }.Select(n => Path.Combine(folder, n)).FirstOrDefault(File.Exists);
    }

    private static void Replace(string target)
    {
        for (var i = 0; ; i++)
        {
            try
            {
                File.Move(target + ".new", target, overwrite: true);
                return;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException && i < 10)
            {
                Thread.Sleep(1000); // the console before ended a moment ago
            }
        }
    }

    private static byte[] Hash(string path)
    {
        using var file = File.OpenRead(path);
        return SHA256.HashData(file);
    }

    private static bool Connects(ConsoleSettings settings, byte[] key, string? name)
    {
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            using var client = Task.Run(() => LabConsoleClient.ConnectAsync(settings.Hub, settings.Port, key, LabKeys.HelloName(name), timeout.Token)).GetAwaiter().GetResult();
            return true;
        }
        catch (Exception e) when (e is IOException or SocketException or LabProtocolException or OperationCanceledException or ArgumentException)
        {
            return false;
        }
    }

    // a shortcut on the desktop, made by Windows itself; without it the console works just the same
    private static void Shortcut(string target)
    {
        try
        {
            if (Type.GetTypeFromProgID("WScript.Shell") is { } type && Activator.CreateInstance(type) is { } shell)
            {
                dynamic link = ((dynamic)shell).CreateShortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "IRIS konzola.lnk"));
                link.TargetPath = target;
                link.WorkingDirectory = Path.GetDirectoryName(target);
                link.Save();
            }
        }
        catch (Exception e) when (e is System.Runtime.InteropServices.COMException or Microsoft.CSharp.RuntimeBinder.RuntimeBinderException or IOException or UnauthorizedAccessException)
        {
        }
    }
}
