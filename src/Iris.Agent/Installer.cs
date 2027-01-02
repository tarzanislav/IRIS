using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text.Json.Nodes;
using Iris.Lab;

namespace Iris.Agent;

/// <summary>An installation that cannot go on, with the reason for the person in front of it.</summary>
internal sealed class InstallException(string message) : Exception(message);

/// <summary>
/// Puts the agent on a computer of the classroom as a Windows service (run as administrator by INSTALUJ.cmd, without a
/// question when the first key of this computer lies in the package). First it finds out whether it can be finished –
/// the server answers and takes a key of this computer – and only then it changes anything: the version before goes
/// with its settings and key, the folder of the data is made anew and open only for the system and administrators, the
/// computer gets its own key from the server, and the program is checked where it will run. Installed again it keeps the
/// key it has. Everything visible in Services as "IRIS – učenie v noci"; uninstall removes all of it.
/// </summary>
[SupportedOSPlatform("windows")]
internal static partial class Installer
{
    public const string ServiceName = "IRIS-Lab";
    private const string KeyFile = "node.key";
    private const string NewKeyFile = "node.key.new"; // got from the server, its confirmation not seen yet

    // the system and administrators, nothing inherited, owned by administrators: the key stays away from students
    private const string OnlyAdministrators = "O:BAG:BAD:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)";

    public static string ProgramFolder => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "IRIS Lab");

    public static string DataFolder => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData), "IRIS Lab");

    public static string KeyPath => Path.Combine(DataFolder, KeyFile);

    // where only administrators write, also before the folders of IRIS exist
    private static string LogPath => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "Logs", "IRIS-instalacia.log");

    /// <summary>Installs from a package; the end is always a line "HOTOVO" or "CHYBA: why", also in the log.</summary>
    public static int Install(string package, string? name, bool quiet)
    {
        var log = new List<string>();
        void Say(string text)
        {
            Console.WriteLine(text);
            log.Add(text);
        }

        int code;
        try
        {
            Install(package, name ?? Environment.MachineName, quiet, Say).GetAwaiter().GetResult();
            Say("");
            Say($"HOTOVO. Počítač {name ?? Environment.MachineName} je zapísaný, pripojený a ukáže sa v konzole.");
            code = 0;
        }
        catch (Exception e) when (e is InstallException or IOException or UnauthorizedAccessException or SocketException or LabProtocolException or OperationCanceledException
            or Win32Exception or FormatException or InvalidOperationException or ArgumentException or SystemException)
        {
            Say("");
            Say("CHYBA: " + e.Message);
            code = 1;
        }

        try
        {
            File.AppendAllLines(LogPath, [$"--- {DateTime.Now:yyyy-MM-dd HH:mm:ss} IRIS {LabUpdates.Version}", .. log.Where(l => l.Length > 0)]);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }

        return code;
    }

    private static async Task Install(string package, string name, bool quiet, Action<string> say)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        var cancel = timeout.Token;
        say("[1/6] Kontrolujem balík…");
        if (!LabNodes.IsName(name))
        {
            throw new InstallException($"Názov počítača „{name}“ má znaky, ktoré IRIS neprijme (len písmená bez diakritiky, číslice, - _ .).");
        }

        var (hub, port) = Server(package);
        var first = FirstKeyIn(package, name);

        say("[2/6] Skúšam spojenie so serverom a kľúč…");
        await Reach(hub, port, cancel);
        var key = await KeyHere(hub, port, name, cancel);
        if (key is null)
        {
            await CheckFirst(hub, port, name, first ??= AskFirst(name, quiet), cancel);
        }

        // from here on it can be finished: the version before goes
        say("[3/6] Odstraňujem starú verziu…");
        await StopService(cancel);
        RequireOurs(DataFolder);
        Remove(ProgramFolder);
        if (key is null)
        {
            Remove(DataFolder);
        }
        else
        {
            foreach (var entry in new DirectoryInfo(DataFolder).EnumerateFileSystemInfos().Where(f => f.Name is not (KeyFile or NewKeyFile)))
            {
                Remove(entry.FullName);
            }
        }

        say("[4/6] Zapisujem počítač na server…");
        if (key is null)
        {
            CreateProtected(DataFolder);
            await Enrol(hub, port, name, first!, cancel);
        }
        else
        {
            SaveKey(key);
            say("      počítač už svoj kľúč má, ostáva");
        }

        File.WriteAllText(Path.Combine(DataFolder, "agent.json"), new JsonObject { ["hub"] = hub, ["port"] = port, ["name"] = name }.ToJsonString());

        say("[5/6] Inštalujem program a službu…");
        var exe = PlaceProgram(package);
        Run("sc.exe", $"create {ServiceName} binPath= \"\\\"{exe}\\\" service\" start= delayed-auto DisplayName= \"IRIS – učenie v noci\"");
        Run("sc.exe", $"description {ServiceName} \"IRIS: učenie čítania textu (OCR) v čase, keď sa počítač nepoužíva. Ovláda ho správca výpočtovej siete IRIS.\"");
        Run("sc.exe", $"failure {ServiceName} reset= 86400 actions= restart/10000/restart/60000/restart/300000");
        Run("sc.exe", $"start {ServiceName}");
        WakeOnLan();

        say("[6/6] Overujem, že služba beží a je pripojená…");
        await Connected(cancel);
        RemoveFirstKey(package, name, say);
    }

    // ---- before anything is changed ----

    private static (string Hub, int Port) Server(string package)
    {
        var path = Path.Combine(package, "server.txt");
        var line = File.Exists(path) ? File.ReadLines(path).Select(l => l.Trim()).FirstOrDefault(l => l.Length > 0) : null;
        if (line is null)
        {
            throw new InstallException("V balíku chýba súbor server.txt s adresou servera.");
        }

        var colon = line.LastIndexOf(':');
        var port = 47620;
        if (colon > 0 && line.IndexOf(':', StringComparison.Ordinal) == colon)
        {
            if (!int.TryParse(line[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out port) || port is < 1 or > 65535)
            {
                throw new InstallException("V súbore server.txt je zlý port.");
            }

            line = line[..colon];
        }

        return Uri.CheckHostName(line) != UriHostNameType.Unknown ? (line, port) : throw new InstallException("V súbore server.txt nie je adresa servera.");
    }

    // the first key of this computer beside the installer; another computer's has no business here
    private static FirstKey? FirstKeyIn(string package, string name)
    {
        FirstKey? found = null;
        foreach (var file in Directory.EnumerateFiles(package, "*" + FirstKey.Extension))
        {
            FirstKey key;
            try
            {
                key = FirstKey.Parse(File.ReadAllText(file));
            }
            catch (FormatException)
            {
                throw new InstallException($"Súbor {Path.GetFileName(file)} nie je prvotný kľúč alebo je poškodený.");
            }

            found = string.Equals(key.Name, name, StringComparison.OrdinalIgnoreCase) ? key
                : throw new InstallException($"V balíku je prvotný kľúč iného počítača ({Path.GetFileName(file)}). Na tento počítač patrí len {name.ToUpperInvariant()}{FirstKey.Extension}.");
        }

        return found;
    }

    private static FirstKey AskFirst(string name, bool quiet)
    {
        var missing = $"Chýba prvotný kľúč. Pridajte do priečinka súbor {name.ToUpperInvariant()}{FirstKey.Extension} zo servera (iris-hub enroll), alebo spustite inštaláciu dvojklikom a vložte kód.";
        for (var i = 0; !quiet && i < 3; i++)
        {
            Console.Write($"      Vložte prvotný kľúč počítača {name} (kód zo servera) a stlačte Enter: ");
            if (Console.ReadLine() is not { } line)
            {
                break;
            }

            try
            {
                return new FirstKey(name, FirstKey.FromCode(line), DateTime.UtcNow.AddHours(1));
            }
            catch (FormatException)
            {
                Console.WriteLine("      To nie je celý kód: má 8 skupín po 4 znakoch.");
            }
        }

        throw new InstallException(missing);
    }

    private static async Task Reach(string hub, int port, CancellationToken cancel)
    {
        using var client = new TcpClient();
        using var soon = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        soon.CancelAfter(TimeSpan.FromSeconds(8));
        try
        {
            await client.ConnectAsync(hub, port, soon.Token);
        }
        catch (Exception e) when (e is SocketException or OperationCanceledException)
        {
            throw new InstallException("Server neodpovedá. Skontrolujte sieť, adresu v server.txt a či server beží. Na počítači sa nič nezmenilo.");
        }
    }

    // the key of an installation before, when its folder is ours and the server takes it
    private static async Task<byte[]?> KeyHere(string hub, int port, string name, CancellationToken cancel)
    {
        if (!Directory.Exists(DataFolder))
        {
            return null;
        }

        RequireOurs(DataFolder);
        foreach (var file in new[] { KeyFile, NewKeyFile }.Select(f => Path.Combine(DataFolder, f)).Where(File.Exists))
        {
            byte[] key;
            try
            {
                key = LabKeys.Read(file);
            }
            catch (FormatException)
            {
                continue;
            }

            if (await LabEnrolment.WorksAsync(hub, port, name, key, cancel))
            {
                return key;
            }
        }

        return null;
    }

    private static async Task CheckFirst(string hub, int port, string name, FirstKey first, CancellationToken cancel)
    {
        if (!await LabEnrolment.TakesAsync(hub, port, name, first.Key, cancel))
        {
            throw new InstallException("Server tento prvotný kľúč neprijal: bol už použitý, uplynulo 24 hodín, alebo patrí inému počítaču. "
                + $"Na serveri vytvorte nový: iris-hub enroll add {name} (ak je počítač už zapísaný, najprv ho v konzole uvoľnite). Na počítači sa nič nezmenilo.");
        }
    }

    // ---- the version before ----

    private static async Task StopService(CancellationToken cancel)
    {
        if (Run("sc.exe", $"query {ServiceName}", allowFailure: true) is null)
        {
            return;
        }

        Run("sc.exe", $"stop {ServiceName}", allowFailure: true);
        for (var i = 0; i < 60; i++)
        {
            var state = Run("sc.exe", $"query {ServiceName}", allowFailure: true);
            if (state is null || state.Contains("STOPPED", StringComparison.Ordinal))
            {
                break;
            }

            await Task.Delay(1000, cancel);
        }

        // the process itself: its program is replaced only when it has ended
        var exe = Path.Combine(ProgramFolder, "iris-agent.exe");
        foreach (var process in Process.GetProcessesByName("iris-agent"))
        {
            using (process)
            {
                if (process.Id != Environment.ProcessId && string.Equals(PathOf(process), exe, StringComparison.OrdinalIgnoreCase) && !process.WaitForExit(15000))
                {
                    process.Kill();
                    process.WaitForExit(15000);
                }
            }
        }

        Run("sc.exe", $"delete {ServiceName}");
        for (var i = 0; i < 20 && Run("sc.exe", $"query {ServiceName}", allowFailure: true) is not null; i++)
        {
            await Task.Delay(500, cancel); // deleted only when nobody holds it open (the window of Services)
        }

        if (Run("sc.exe", $"query {ServiceName}", allowFailure: true) is not null)
        {
            throw new InstallException("Starú službu drží otvorené iné okno (Služby alebo Správca úloh). Zatvorte ho a spustite inštaláciu znova.");
        }
    }

    private static string? PathOf(Process process)
    {
        try
        {
            return process.MainModule?.FileName;
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException)
        {
            return null;
        }
    }

    // a folder that somebody else made is never taken over and never touched
    private static void RequireOurs(string folder)
    {
        var info = new DirectoryInfo(folder);
        if (!info.Exists && !File.Exists(folder))
        {
            return;
        }

        if (!info.Exists || (info.Attributes & FileAttributes.ReparsePoint) != 0 || !IsOurs(info))
        {
            throw new InstallException($"Priečinok {folder} nezaložila inštalácia IRIS. Pozrite sa, čo v ňom je, odstráňte ho a spustite inštaláciu znova. Na počítači sa nič nezmenilo.");
        }
    }

    private static bool IsOurs(DirectoryInfo folder)
    {
        var system = new SecurityIdentifier(WellKnownSidType.LocalSystemSid, null);
        var administrators = new SecurityIdentifier(WellKnownSidType.BuiltinAdministratorsSid, null);
        var security = folder.GetAccessControl(AccessControlSections.Owner | AccessControlSections.Access);
        // the owner is the account of an administrator, also of another one than now, where Windows is set so
        return security.GetOwner(typeof(SecurityIdentifier)) is SecurityIdentifier owner
            && (owner == system || owner == administrators || owner == WindowsIdentity.GetCurrent().User || Administrators().Contains(owner))
            && security.GetAccessRules(true, true, typeof(SecurityIdentifier)).OfType<FileSystemAccessRule>()
                .All(r => r.AccessControlType == AccessControlType.Deny || (r.IdentityReference is SecurityIdentifier who && (who == system || who == administrators)));
    }

    // the accounts that are administrators of this computer themselves (the members of groups among them are not looked up)
    private static unsafe HashSet<SecurityIdentifier> Administrators()
    {
        var found = new HashSet<SecurityIdentifier>();
        var group = (NTAccount)new SecurityIdentifier(WellKnownSidType.BuiltinAdministratorsSid, null).Translate(typeof(NTAccount));
        if (GetLocalGroupMembers(null, group.Value.Split('\\')[^1], 0, out var list, -1, out var count, out _, 0) == 0)
        {
            for (var i = 0; i < count; i++)
            {
                found.Add(new SecurityIdentifier(((nint*)list)[i]));
            }

            _ = FreeGroupMembers(list);
        }

        return found;
    }

    private static void Remove(string path)
    {
        for (var i = 0; ; i++)
        {
            try
            {
                if (Directory.Exists(path))
                {
                    Directory.Delete(path, recursive: true);
                }
                else
                {
                    File.Delete(path);
                }

                return;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                if (i == 10)
                {
                    throw new InstallException($"Nedá sa odstrániť {path}: {e.Message} Reštartujte počítač a spustite inštaláciu znova.");
                }

                Thread.Sleep(1000); // the program ended a moment ago, or an antivirus is still looking at it
            }
        }
    }

    // ---- the new one ----

    private static async Task Enrol(string hub, int port, string name, FirstKey first, CancellationToken cancel)
    {
        byte[]? key = null;
        try
        {
            await LabEnrolment.EnrolAsync(hub, port, name, first.Key, k =>
            {
                LabKeys.WriteNew(Path.Combine(DataFolder, NewKeyFile), Convert.ToBase64String(k) + "\n");
                key = k;
            }, cancel);
        }
        catch (Exception e) when (key is not null && e is IOException or SocketException)
        {
            // the key is here, only its confirmation did not come: its first use confirms it
            if (!await LabEnrolment.WorksAsync(hub, port, name, key!, cancel))
            {
                throw new InstallException("Spojenie sa prerušilo počas zápisu. Spustite inštaláciu znova, prvotný kľúč ešte platí.");
            }
        }
        catch (LabEnrolmentException e)
        {
            throw new InstallException($"Server zápis odmietol ({e.Code}): {e.Message}. Pozrite sa do konzoly, karta Zapísané počítače.");
        }

        SaveKey(key!);
    }

    private static void SaveKey(byte[] key)
    {
        if (!File.Exists(KeyPath) || !LabKeys.Read(KeyPath).AsSpan().SequenceEqual(key))
        {
            File.Delete(KeyPath);
            LabKeys.WriteNew(KeyPath, Convert.ToBase64String(key) + "\n");
        }

        File.Delete(Path.Combine(DataFolder, NewKeyFile));
    }

    // the program that runs now (INSTALUJ.cmd checked it in a folder of administrators) and, when there are, free fonts
    private static string PlaceProgram(string package)
    {
        Directory.CreateDirectory(ProgramFolder);
        var exe = Path.Combine(ProgramFolder, "iris-agent.exe");
        File.Copy(Environment.ProcessPath!, exe);
        if (!Hash(exe).AsSpan().SequenceEqual(Hash(Environment.ProcessPath!)))
        {
            throw new InstallException("Program sa neskopíroval celý. Spustite inštaláciu znova.");
        }

        var fonts = Path.Combine(package, "fonts");
        if (Directory.Exists(fonts))
        {
            foreach (var file in Directory.EnumerateFiles(fonts, "*", SearchOption.AllDirectories))
            {
                var target = Path.Combine(ProgramFolder, "fonts", Path.GetRelativePath(fonts, file));
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.Copy(file, target);
            }
        }

        return exe;
    }

    private static byte[] Hash(string path)
    {
        using var file = File.OpenRead(path);
        return SHA256.HashData(file);
    }

    // waking over the network: fast startup off, the wired cards may wake the computer (what a card cannot do is left)
    private static void WakeOnLan()
    {
        Run("reg.exe", "add \"HKLM\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Power\" /v HiberbootEnabled /t REG_DWORD /d 0 /f", allowFailure: true);
        Run(@"WindowsPowerShell\v1.0\powershell.exe", "-NoProfile -NonInteractive -Command \"Get-NetAdapter -Physical | Where-Object { $_.MediaType -eq '802.3' } | ForEach-Object { "
            + "Set-NetAdapterPowerManagement -Name $_.Name -WakeOnMagicPacket Enabled -NoRestart -ErrorAction SilentlyContinue; powercfg /deviceenablewake $_.InterfaceDescription }\"", allowFailure: true);
    }

    private static async Task Connected(CancellationToken cancel)
    {
        var log = Path.Combine(DataFolder, "agent.log");
        var last = "";
        for (var i = 0; i < 60; i++)
        {
            await Task.Delay(1000, cancel);
            if (File.Exists(log))
            {
                using var reader = new StreamReader(new FileStream(log, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
                var lines = (await reader.ReadToEndAsync(cancel)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
                last = lines.LastOrDefault()?.Trim() ?? "";
                if (lines.Any(l => l.Contains(" connected to ", StringComparison.Ordinal))
                    && Run("sc.exe", $"query {ServiceName}", allowFailure: true)?.Contains("RUNNING", StringComparison.Ordinal) == true)
                {
                    return;
                }
            }
        }

        throw new InstallException($"Služba je nainštalovaná, ale k serveru sa nepripojila{(last.Length > 0 ? $" ({last})" : "")}. Reštartujte počítač a pozrite sa do konzoly.");
    }

    private static void RemoveFirstKey(string package, string name, Action<string> say)
    {
        var file = Path.Combine(package, name.ToUpperInvariant() + FirstKey.Extension);
        try
        {
            if (File.Exists(file))
            {
                File.Delete(file);
                say("      prvotný kľúč je použitý a zmazaný");
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            say($"      prvotný kľúč {Path.GetFileName(file)} sa nedal zmazať – zmažte ho (už neplatí)");
        }
    }

    // the folder comes into being already closed, and only when nobody made one of that name a moment before
    private static void CreateProtected(string folder)
    {
        if (!ConvertStringSecurityDescriptorToSecurityDescriptor(OnlyAdministrators, 1, out var descriptor, 0))
        {
            throw new Win32Exception(Marshal.GetLastPInvokeError());
        }

        try
        {
            var attributes = new SecurityAttributes { Length = Marshal.SizeOf<SecurityAttributes>(), Descriptor = descriptor };
            if (!CreateDirectory(folder, ref attributes))
            {
                throw new InstallException($"Priečinok {folder} sa nedá založiť: {new Win32Exception(Marshal.GetLastPInvokeError()).Message}");
            }
        }
        finally
        {
            LocalFree(descriptor);
        }

        RequireOurs(folder);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SecurityAttributes
    {
        public int Length;
        public nint Descriptor;
        public int Inherit;
    }

    [LibraryImport("advapi32.dll", EntryPoint = "ConvertStringSecurityDescriptorToSecurityDescriptorW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool ConvertStringSecurityDescriptorToSecurityDescriptor(string text, int revision, out nint descriptor, nint size);

    [LibraryImport("kernel32.dll", EntryPoint = "CreateDirectoryW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateDirectory(string path, ref SecurityAttributes attributes);

    [LibraryImport("netapi32.dll", EntryPoint = "NetLocalGroupGetMembers", StringMarshalling = StringMarshalling.Utf16)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static partial int GetLocalGroupMembers(string? server, string group, int level, out nint members, int size, out int read, out int all, nint resume);

    [LibraryImport("netapi32.dll", EntryPoint = "NetApiBufferFree")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static partial int FreeGroupMembers(nint buffer);

    [LibraryImport("kernel32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static partial nint LocalFree(nint memory);

    // ---- removal ----

    public static int Uninstall()
    {
        Run("sc.exe", $"stop {ServiceName}", allowFailure: true);
        Run("sc.exe", $"delete {ServiceName}", allowFailure: true);
        foreach (var folder in new[] { DataFolder, ProgramFolder })
        {
            try
            {
                if (Directory.Exists(folder))
                {
                    Directory.Delete(folder, recursive: true);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"could not remove {folder}: {e.Message} (the running program is removed after a restart)");
            }
        }

        Console.WriteLine($"removed the service {ServiceName}");
        return 0;
    }

    /// <summary>
    /// The uninstall the console asked for, started by the running service itself: a small command of Windows, left
    /// running on its own, stops the service (so the program can be deleted), deletes it, then the program's folder
    /// and the folder with the settings and the key. The agent has already sent its round.
    /// </summary>
    public static void RemoveLater()
    {
        var steps = string.Join(" & ",
            "ping -n 6 127.0.0.1 >nul",
            $"sc.exe stop {ServiceName} >nul",
            "ping -n 16 127.0.0.1 >nul",
            $"sc.exe delete {ServiceName} >nul",
            $"rmdir /s /q \"{ProgramFolder}\"",
            $"rmdir /s /q \"{DataFolder}\"",
            // once more a little later, should the program still have been ending a moment ago
            "ping -n 31 127.0.0.1 >nul",
            $"if exist \"{ProgramFolder}\" rmdir /s /q \"{ProgramFolder}\"",
            $"if exist \"{DataFolder}\" rmdir /s /q \"{DataFolder}\"");
        var start = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "cmd.exe"), $"/d /c \"{steps}\"")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = Environment.SystemDirectory, // not inside a folder that is about to be deleted
        };
        using var _ = Process.Start(start);
    }

    // a program of Windows, always the one in its own folder; null when it failed and may
    private static string? Run(string program, string arguments, bool allowFailure = false)
    {
        var start = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, program), arguments)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = Environment.SystemDirectory,
        };
        using var process = Process.Start(start)!;
        var error = process.StandardError.ReadToEndAsync();
        var output = process.StandardOutput.ReadToEnd() + error.GetAwaiter().GetResult();
        process.WaitForExit();
        return process.ExitCode == 0 ? output : allowFailure ? null : throw new InvalidOperationException($"{program} {arguments}: {output.Trim()}");
    }
}
