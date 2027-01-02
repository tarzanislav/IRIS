using System.Globalization;
using System.Text;
using Iris.Lab;
using Iris.Vision.Training;

// iris-hub – the hub of the IRIS learning in a classroom. Exit codes: 0 done, 1 error, 2 wrong use.
Console.OutputEncoding = Encoding.UTF8;
try
{
    return args switch
    {
        ["run", .. var rest] => await Run(LabArguments.Parse(rest)),
        ["keys", .. var rest] => Keys(LabArguments.Parse(rest)),
        ["update", "--check", .. var rest] => await Update(LabArguments.Parse(rest), check: true),
        ["update", .. var rest] => await Update(LabArguments.Parse(rest), check: false),
        ["verify", .. var rest] => Verify(LabArguments.Parse(rest)),
        ["console-key", "add", var name, .. var rest] => ConsoleKeyAdd(name, LabArguments.Parse(rest)),
        ["console-key", "remove", var name, .. var rest] => ConsoleKeyRemove(name, LabArguments.Parse(rest)),
        ["console-key", "list", .. var rest] => ConsoleKeyList(LabArguments.Parse(rest)),
        ["enroll", "start", .. var rest] => EnrollStart(LabArguments.Parse(rest)),
        ["enroll", "stop", .. var rest] => EnrollStop(LabArguments.Parse(rest)),
        ["enroll", "add", var name, .. var rest] => EnrollAdd(name, LabArguments.Parse(rest)),
        ["enroll", "show", var name, .. var rest] => EnrollShow(name, LabArguments.Parse(rest)),
        ["enroll", "list", .. var rest] => EnrollList(LabArguments.Parse(rest)),
        ["enroll", "release", var name, .. var rest] => EnrollRelease(name, LabArguments.Parse(rest)),
        ["version"] => Version(),
        _ => Usage(),
    };
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine($"iris-hub: {ex.Message}");
    return 2;
}
catch (Exception ex) when (ex is IOException or FormatException or UnauthorizedAccessException or HttpRequestException or TaskCanceledException)
{
    Console.Error.WriteLine($"iris-hub: {ex.Message}");
    return 1;
}

static async Task<int> Run(LabArguments a)
{
    var folder = a.Required("--folder");
    var log = new HubLog(folder, "hub");
    void Say(string text)
    {
        Console.WriteLine(text);
        log.Write(text);
    }

    var model = LabHub.ModelPath(folder);
    LabHub.TakeStartModel(folder, Say);
    foreach (var path in new[] { model, a.Value("--start") }.OfType<string>().Where(File.Exists))
    {
        if (Iris.Privacy.Vault.HoldsPrivate(path))
        {
            // the wall of the vault: the classroom never learns from anything private
            throw new FormatException($"{Path.GetFileName(path)} holds private data – the classroom never learns from it");
        }
    }
    OcrWeights weights;
    OcrLearningState state;
    string source;
    if (File.Exists(model))
    {
        (weights, _, state) = OcrFiles.LoadTraining(model);
        source = Source(model);
    }
    else if (a.Value("--start") is { } start)
    {
        (weights, _, state) = OcrFiles.LoadTraining(start);
        source = Source(start);
    }
    else
    {
        weights = OcrWeights.Create(OcrShape.Default, seed: 1);
        state = new OcrLearningState();
        source = "random (learning from the beginning)";
    }

    var rate = a.Number("--rate");
    var planRounds = (int)(a.Number("--plan-rounds") ?? 600);
    var fromLab = source.StartsWith("IRIS lab", StringComparison.Ordinal);
    if (rate is not null || state.PlanEnd <= state.Step + 0.5 || (!fromLab && state.Step > 0))
    {
        // a new plan of the rate, counted in rounds from here; a model learned elsewhere (its plan counts steps of
        // another learning, not rounds) gets a gentler one – it can already read
        state = state with { PlanStart = state.Step, PlanEnd = state.Step + planRounds, PlanRate = rate ?? (!fromLab && state.Step > 0 ? 1e-4 : 3e-4) };
    }

    var schedule = new LabSchedule(
        TimeOnly.ParseExact(a.Value("--from") ?? "15:00", "HH:mm", CultureInfo.InvariantCulture),
        TimeOnly.ParseExact(a.Value("--until") ?? "06:00", "HH:mm", CultureInfo.InvariantCulture),
        (a.Value("--weekends") ?? "yes") != "no");
    var options = new LabHubOptions
    {
        Folder = folder,
        Port = (int)(a.Number("--port") ?? 47620),
        Backup = a.Value("--backup"),
        RoundMinutes = a.Number("--round") ?? 10,
        Duty = a.Number("--duty") ?? 0.5,
        CoreShare = a.Number("--cores") ?? 0.5,
        Eco = (a.Value("--eco") ?? "yes") != "no",
        Rate = state.PlanRate,
        PlanRounds = planRounds,
        Schedule = schedule,
        Sentences = a.Value("--sentences"),
        AutoWake = (a.Value("--wake") ?? "yes") != "no",
        Fonts = a.Value("--fonts")?.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries) ?? ["/usr/share/fonts", "/usr/local/share/fonts"],
        Log = log.Write,
        ModelSource = source,
    };
    var hub = new LabHub(options, weights, state);
    using var cancel = new CancellationTokenSource();
    Console.CancelKeyPress += (_, e) =>
    {
        e.Cancel = true;
        cancel.Cancel();
    };
    AppDomain.CurrentDomain.ProcessExit += (_, _) => cancel.Cancel();
    Say($"IRIS hub {LabUpdates.Version} on port {options.Port}, model version {state.Step} ({source}), rate {state.PlanRate:0.###e0} over {state.PlanEnd - state.PlanStart:0} rounds, " +
        $"rounds of {options.RoundMinutes} min, learning {schedule.From:HH\\:mm}–{schedule.Until:HH\\:mm}{(schedule.Weekends ? ", weekends all day" : "")}; keys in {folder}");
    await hub.RunAsync(cancel.Token);
    if (hub.RestartAsked)
    {
        // not 0, so that systemd (Restart=on-failure) starts it again
        Say("the hub ends for a restart (asked by the console); its service starts it again");
        return 75;
    }

    Say("the hub ended");
    return 0;
}

// where a model file came from (its provenance)
static string Source(string path)
{
    using var file = Iris.Model.ModelFile.Load(path);
    return file.Provenance["source"]?.GetValue<string>() ?? Path.GetFileName(path);
}


// The updater. "update --check" (systemd, once a day, as the hub's user) only looks: what the newest release on GitHub
// is and whether its signatures are right, into update-check.json for the console. "update" (systemd, as root, when the
// console asks for it) installs: the server's own program goes in place and the service starts again, the programs of
// the computers and the console wait for them in the updater's own folder (LabHub.UpdatesPath), and when the console
// asked for it also the learning file of the release. Root writes only there and into the folder of the program.
static async Task<int> Update(LabArguments a, bool check)
{
    var folder = a.Value("--folder") ?? "/var/lib/iris-hub";
    return check ? await Check(a, folder) : await Install(a, folder);
}

static async Task<int> Check(LabArguments a, string folder)
{
    var path = LabHub.UpdateCheckPath(folder);
    var now = DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture);
    var result = new System.Text.Json.Nodes.JsonObject { ["time"] = now, ["ok"] = false };
    string message;
    var code = 0;
    try
    {
        using var http = LabUpdates.Http();
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(2));
        var latest = LabUpdates.CanVerify ? await LabUpdates.LatestAsync(http, timeout.Token) : null;
        var newer = latest?.Manifest is { } m && LabUpdates.IsNewer(m.Version, LabUpdates.Version);
        result["ok"] = LabUpdates.CanVerify && latest is null or { Manifest: not null };
        result["last_ok"] = now;
        result["newest"] = latest?.Manifest?.Version;
        result["created"] = latest?.Manifest?.Created.ToString("o", CultureInfo.InvariantCulture);
        result["newer"] = newer;
        message = !LabUpdates.CanVerify ? "this build has no keys of the IRIS releases: it never updates itself"
            : latest is null ? "the newest release has no programs of the network"
            : latest.Manifest is null ? "the newest release does not have the right signatures – it is not used"
            : newer ? $"version {latest.Manifest.Version} is ready (the console installs it)" : "up to date";
    }
    catch (Exception e) when (e is HttpRequestException or IOException or TaskCanceledException or System.Text.Json.JsonException or InvalidOperationException)
    {
        message = $"GitHub could not be asked: {e.Message}";
        code = 1;
    }

    result["message"] = message;
    Console.WriteLine($"{LabUpdates.Version}: {message}");
    HubFiles.AsHub(a, () =>
    {
        if (result["ok"]!.GetValue<bool>() != true)
        {
            // the console warns when the last good look is long ago
            try
            {
                result["last_ok"] = File.Exists(path) ? System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(path))?["last_ok"]?.GetValue<string>() : null;
            }
            catch (Exception e) when (e is System.Text.Json.JsonException or InvalidOperationException)
            {
                result["last_ok"] = null;
            }
        }

        File.WriteAllText(path + ".new", result.ToJsonString());
        File.Move(path + ".new", path, overwrite: true);
    });
    return code;
}

static async Task<int> Install(LabArguments a, string folder)
{
    var updates = LabHub.UpdatesPath(folder);
    Directory.CreateDirectory(updates);
    var log = new HubLog(updates, "update");
    var console = Console.Out;
    var errors = Console.Error;
    Console.SetOut(log.Tee(console));
    Console.SetError(log.Tee(errors));
    var result = new System.Text.Json.Nodes.JsonObject
    {
        ["time"] = DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture),
        ["from"] = LabUpdates.Version,
    };
    try
    {
        var code = await UpdateCore(a, folder, updates, result);
        result["ok"] = code == 0;
        return code;
    }
    catch (Exception e)
    {
        Console.Error.WriteLine($"iris-hub update: {e.Message}");
        result["ok"] = false;
        throw;
    }
    finally
    {
        Console.Out.Flush();
        Console.Error.Flush();
        result["message"] = log.Last;
        try
        {
            File.WriteAllText(LabHub.UpdateResultPath(folder), result.ToJsonString());
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }

        Console.SetOut(console);
        Console.SetError(errors);
    }
}

static async Task<int> UpdateCore(LabArguments a, string folder, string updates, System.Text.Json.Nodes.JsonObject result)
{
    var install = a.Value("--install") ?? Path.GetDirectoryName(Environment.ProcessPath) ?? "/opt/iris-hub";
    var service = a.Value("--service") ?? "iris-hub";
    var request = LabHub.UpdateRequestPath(folder);
    var wantModel = false;

    // the request lies in the hub's folder: read and taken away with the rights of the hub, not of root
    HubFiles.AsHub(a, () =>
    {
        if (!File.Exists(request))
        {
            return;
        }

        try
        {
            wantModel = new FileInfo(request).Length < 4096 && System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(request))?["model"]?.GetValue<bool>() == true;
        }
        catch (Exception e) when (e is System.Text.Json.JsonException or InvalidOperationException)
        {
            // a request with something else in it asks for the programs only
        }

        File.Delete(request);
    });

    result["model_asked"] = wantModel;
    if (!LabUpdates.CanVerify)
    {
        Console.WriteLine("this build has no keys of the IRIS releases: it never updates itself");
        return 0;
    }

    using var http = LabUpdates.Http();
    using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(30));
    if (await LabUpdates.LatestAsync(http, timeout.Token) is not { } found)
    {
        Console.WriteLine($"{LabUpdates.Version}: the newest release has no programs of the network");
        return 0;
    }

    if (found.Manifest is not { } manifest)
    {
        Console.WriteLine("the newest release does not have the right signatures – nothing is installed");
        return 1;
    }

    var version = manifest.Version;
    result["newest"] = version;
    var newer = LabUpdates.IsNewer(version, LabUpdates.Version);
    if (!newer && !wantModel)
    {
        Console.WriteLine($"{LabUpdates.Version}: up to date");
        return 0;
    }

    // every file checked against the signed manifest before anything is put in place
    byte[]? program = null;
    if (newer)
    {
        var target = Path.Combine(updates, version);
        Directory.CreateDirectory(target);
        foreach (var name in new[] { UpdateManifest.Hub, UpdateManifest.Agent, UpdateManifest.Console })
        {
            if (manifest.File(name) is not { } file || !found.Files.TryGetValue(name, out var uri))
            {
                continue;
            }

            var data = await LabUpdates.DownloadAsync(http, file, uri, timeout.Token);
            if (name == UpdateManifest.Hub)
            {
                program = data;
            }
            else
            {
                await File.WriteAllBytesAsync(Path.Combine(target, name), data, timeout.Token);
            }
        }

        await File.WriteAllBytesAsync(Path.Combine(target, UpdateManifest.ManifestName), found.Json, timeout.Token);
        await File.WriteAllBytesAsync(Path.Combine(target, UpdateManifest.SignatureName), found.Signature, timeout.Token);
        foreach (var old in Directory.EnumerateDirectories(updates)
            .Where(d => LabUpdates.ParseVersion(Path.GetFileName(d)) is not null)
            .OrderByDescending(d => LabUpdates.ParseVersion(Path.GetFileName(d))).Skip(2))
        {
            Directory.Delete(old, recursive: true); // the two newest sets stay
        }

        Console.WriteLine($"the programs of the computers and the console of {version} wait in {target}");
    }

    byte[]? model = null;
    if (wantModel)
    {
        if (manifest.File(UpdateManifest.Training) is not { } file || !found.Files.TryGetValue(UpdateManifest.Training, out var uri))
        {
            Console.WriteLine($"the release {version} has no signed learning file ({UpdateManifest.Training}) – the model of the classroom stays");
        }
        else
        {
            model = await LabUpdates.DownloadAsync(http, file, uri, timeout.Token);
        }
    }

    if (program is null && model is null)
    {
        return 0;
    }

    // The restart is started before anything is replaced: this program is one bundle file, and the runtime reads parts
    // of it (e.g. what starting a process needs) by its path only when they are first used – after the replacement
    // that path is the new program, and 0.4.1 failed there. So the shell waits for one line on its input and restarts
    // the hub after it; everything a process needs is loaded already.
    System.Diagnostics.Process? restart = null;
    if (OperatingSystem.IsLinux() && Environment.UserName == "root")
    {
        restart = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("/bin/sh", ["-c", "read go && exec systemctl restart \"$0\"", service])
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
        });
    }

    try
    {
        if (model is not null)
        {
            var pending = LabHub.StartModelPath(folder);
            await File.WriteAllBytesAsync(pending + ".new", model, timeout.Token);
            File.Move(pending + ".new", pending, overwrite: true);
            result["model"] = version;
            Console.WriteLine($"the learning file of {version} is ready: the hub starts from it (the model before is kept beside it)");
        }

        if (program is not null)
        {
            LabUpdates.ReplaceProgram(Path.Combine(install, "iris-hub"), program);
            result["installed"] = version;
            Console.WriteLine($"{LabUpdates.Version} → {version}: the server's program is in {install}");
        }
    }
    catch
    {
        restart?.Kill();
        restart?.Dispose();
        throw;
    }

    if (restart is not null)
    {
        using (restart)
        {
            restart.StandardInput.WriteLine("go");
            restart.StandardInput.Close();
            await restart.WaitForExitAsync(timeout.Token);
            Console.WriteLine(restart.ExitCode == 0 ? "the hub started again" : $"the restart of the hub ended with {restart.ExitCode}");
        }
    }

    return 0;
}

// the files of a release in a folder against its signed manifest (e.g. after they were carried here on a disk); --keys:
// other public keys than the built-in ones, to try signatures made with test keys
static int Verify(LabArguments a)
{
    var folder = a.Required("--folder");
    var keys = a.Value("--keys") is { } path ? ReleaseKeys.Parse(File.ReadAllText(path)) : LabUpdates.BuiltInKeys;
    if (keys is null)
    {
        Console.Error.WriteLine("iris-hub verify: there are no keys of the releases in order");
        return 1;
    }

    var (json, signature) = (Path.Combine(folder, UpdateManifest.ManifestName), Path.Combine(folder, UpdateManifest.SignatureName));
    if (LabUpdates.Open(File.ReadAllBytes(json), File.ReadAllBytes(signature), keys) is not { } manifest)
    {
        Console.Error.WriteLine("iris-hub verify: WRONG – the manifest does not have the right signatures");
        return 1;
    }

    Console.WriteLine($"IRIS {manifest.Version}, built from {manifest.Commit}, {manifest.Created:yyyy-MM-dd HH:mm} UTC: both signatures are right");
    var (right, missing, wrong) = (0, 0, 0);
    foreach (var file in manifest.Files)
    {
        var at = Path.Combine(folder, file.Name);
        var state = !File.Exists(at) ? "missing" : new FileInfo(at).Length == file.Size && LabUpdates.Matches(file, File.ReadAllBytes(at)) ? "right" : "WRONG";
        _ = state switch { "right" => right++, "missing" => missing++, _ => wrong++ };
        Console.WriteLine($"  {state,-8} {file.Name}");
    }

    Console.WriteLine($"{right} right, {missing} not here, {wrong} wrong");
    return wrong == 0 && right > 0 ? 0 : 1;
}

// a key of its own for one console (one administrator's computer): taken away alone, without the others' keys
static int ConsoleKeyAdd(string name, LabArguments a)
{
    var folder = a.Value("--folder") ?? "/var/lib/iris-hub";
    var path = "";
    HubFiles.AsHub(a, () => path = LabKeys.CreateConsole(folder, name));
    Console.WriteLine($"the key of the console \"{name}\" is in {path}");
    if (a.Value("--out") is { } copy)
    {
        if (Directory.Exists(copy))
        {
            copy = Path.Combine(copy, name + ".key");
        }

        File.Copy(path, copy, overwrite: false);
        Console.WriteLine($"a copy for the console: {copy} – put it into the console (Settings → key), then delete the copy");
    }
    else
    {
        Console.WriteLine($"copy it to the computer of the console, e.g. --out <folder>, then delete the copy");
    }

    return 0;
}

static int ConsoleKeyRemove(string name, LabArguments a)
{
    var folder = a.Value("--folder") ?? "/var/lib/iris-hub";
    var path = LabKeys.ConsolePath(folder, LabKeys.IsConsoleName(name) ? name : throw new ArgumentException($"\"{name}\" is not a name of a console key"));
    if (!File.Exists(path))
    {
        throw new IOException($"there is no console key \"{name}\"");
    }

    HubFiles.AsHub(a, () => File.Delete(path));
    Console.WriteLine($"the key of the console \"{name}\" is gone: that console is let go at its next request and cannot connect again");
    return 0;
}

static int ConsoleKeyList(LabArguments a)
{
    var folder = a.Value("--folder") ?? "/var/lib/iris-hub";
    Console.WriteLine("console.key (the main key)");
    foreach (var name in LabKeys.Consoles(folder))
    {
        Console.WriteLine(name);
    }

    return 0;
}

static int Version()
{
    Console.WriteLine($"iris-hub {LabUpdates.Version}{(LabUpdates.CanVerify ? "" : " (no key of the releases: no updates)")}");
    return 0;
}

static int Keys(LabArguments a)
{
    var folder = a.Required("--folder");
    HubFiles.AsHub(a, () =>
    {
        LabKeys.ReadOrCreate(Path.Combine(folder, "console.key"));
        File.Delete(Path.Combine(folder, "agent.key")); // the one key for all computers of versions before 0.7.0
    });
    Console.WriteLine($"the key of the console: {Path.Combine(folder, "console.key")} – copy it only to the console, nowhere else");
    Console.WriteLine("the computers get their own keys when they are installed: iris-hub enroll start");
    return 0;
}

// a first key for every computer the hub knows that has no key of its own yet
static int EnrollStart(LabArguments a)
{
    var folder = HubFolder(a);
    var made = new List<FirstKey>();
    HubFiles.AsHub(a, () =>
    {
        foreach (var name in LabNodes.Known(folder))
        {
            if (!LabNodes.IsName(name))
            {
                Console.WriteLine($"  {name}: left out – a computer needs a name of letters without accents, digits, '-', '_' and '.'");
            }
            else if (LabNodes.MakeFirst(folder, name, a.Number("--hours") ?? LabNodes.MaxHours, DateTime.Now) is { } first)
            {
                made.Add(first);
            }
        }
    });

    return Hand(folder, made, a);
}

// a first key for one computer, also one the hub has not met yet
static int EnrollAdd(string name, LabArguments a)
{
    var folder = HubFolder(a);
    FirstKey? first = null;
    HubFiles.AsHub(a, () => first = LabNodes.MakeFirst(folder, name, a.Number("--hours") ?? LabNodes.MaxHours, DateTime.Now));
    return first is null
        ? throw new IOException($"{name} has its own key; release it first: iris-hub enroll release {name}")
        : Hand(folder, [first], a);
}

// the copies for the computers are written outside the hub's folder, by whoever runs the command
static int Hand(string folder, IReadOnlyList<FirstKey> made, LabArguments a)
{
    var target = a.Value("--out");
    if (target is not null)
    {
        if (!Directory.Exists(target))
        {
            throw new IOException($"there is no folder {target}");
        }

        foreach (var first in made)
        {
            var copy = Path.Combine(target, first.FileName);
            if (File.Exists(copy))
            {
                FirstKey.Parse(File.ReadAllText(copy)); // only a first key made before is replaced, never another file
                File.Delete(copy);
            }

            LabKeys.WriteNew(copy, first.ToText());
        }
    }

    foreach (var first in made)
    {
        Console.WriteLine($"  {first.Name,-24} valid until {first.Until.ToLocalTime():d. M. yyyy HH:mm}");
    }

    Console.WriteLine($"{made.Count} computers have a first key, each in a file of its own ({target ?? LabNodes.EnrollFolder(folder)}/<name>{FirstKey.Extension}).");
    Console.WriteLine("Give every computer only its own file, beside INSTALUJ.cmd – or paste its code: iris-hub enroll show <name>.");
    Console.WriteLine("A first key works once. The ones left over: iris-hub enroll stop.");
    return 0;
}

static int EnrollShow(string name, LabArguments a)
{
    var folder = HubFolder(a);
    FirstKey? first = null;
    HubFiles.AsHub(a, () => first = LabNodes.First(folder, name, DateTime.Now)?.First);
    if (first is null)
    {
        throw new IOException($"{name} has no valid first key (iris-hub enroll add {name})");
    }

    Console.WriteLine($"{first.Name}, valid until {first.Until.ToLocalTime():d. M. yyyy HH:mm}:");
    Console.WriteLine(first.Code);
    return 0;
}

static int EnrollStop(LabArguments a)
{
    var folder = HubFolder(a);
    HubFiles.AsHub(a, () => Console.WriteLine($"{LabNodes.StopEnrolment(folder)} unused first keys are gone; {LabNodes.List(folder).Count} computers have their own key"));
    return 0;
}

static int EnrollList(LabArguments a)
{
    var folder = HubFolder(a);
    HubFiles.AsHub(a, () => Nodes(folder)); // looking deletes the first keys whose time is over
    return 0;
}

static void Nodes(string folder)
{
    var nodes = LabNodes.List(folder);
    foreach (var node in nodes)
    {
        Console.WriteLine($"  {node.Name,-24} enrolled {node.Enrolled.ToLocalTime():yyyy-MM-dd HH:mm}  {node.Address}");
    }

    var first = LabNodes.FirstKeys(folder, DateTime.Now);
    var missing = LabNodes.Known(folder).Concat(first.Select(f => f.Name)).Distinct(StringComparer.OrdinalIgnoreCase)
        .Where(n => !nodes.Any(e => string.Equals(e.Name, n, StringComparison.OrdinalIgnoreCase))).Order(StringComparer.OrdinalIgnoreCase).ToList();
    foreach (var name in missing)
    {
        var until = first.FirstOrDefault(f => string.Equals(f.Name, name, StringComparison.OrdinalIgnoreCase))?.Until.ToLocalTime();
        Console.WriteLine($"  {name,-24} not enrolled  {(until is { } u ? $"first key valid until {u:d. M. yyyy HH:mm}" : "no first key")}");
    }

    Console.WriteLine($"{nodes.Count} enrolled, {missing.Count} not enrolled");
}

static int EnrollRelease(string name, LabArguments a)
{
    var folder = HubFolder(a);
    var released = false;
    HubFiles.AsHub(a, () => released = LabNodes.Release(folder, name));
    if (!released)
    {
        throw new IOException($"the computer \"{name}\" has no key");
    }

    Console.WriteLine($"the key of {name} is gone: it is let go at its next message, and its name may be enrolled again");
    return 0;
}

static string HubFolder(LabArguments a)
{
    var folder = a.Value("--folder") ?? "/var/lib/iris-hub";
    return Directory.Exists(folder) ? folder : throw new IOException($"there is no folder {folder} (--folder)");
}

static int Usage()
{
    Console.Error.WriteLine("""
        iris-hub run --folder <dir> [options]   the hub of the classroom learning (Ctrl+C ends it)
            --start <iris-ocr-train.iris>       the model to begin with (when the folder has none yet)
            --port N (47620), --backup <dir>    a copy of the model after each round (e.g. the shared folder)
            --round M (10)                      minutes of a round
            --rate R (0.0003), --plan-rounds N (600)   a new plan of the learning rate
            --duty D (0.5), --cores F (0.5)     share of time and of cores the computers use
            --eco yes|no (yes)                  the efficiency mode of Windows on the computers (cooler, quieter)
            --from HH:mm (15:00), --until HH:mm (06:00), --weekends yes|no (yes)
            --sentences <dir>                   sk.txt, cs.txt, en.txt for the lines
            --wake yes|no (yes)                 wakes the computers that are off when learning begins, and shuts them
                                                down again when it ends (Wake-on-LAN must be on in their BIOS/UEFI)
            --fonts <dir:dir>                   fonts of the server for measuring the model (/usr/share/fonts)
        iris-hub keys --folder <dir>            creates the key of the console (console.key) and shows where it is
        iris-hub enroll start [--hours H (24)] [--out <dir>] [--folder <dir>]
                                                a first key for every computer the hub knows that is not enrolled:
                                                a small file for that computer only, valid once and for H hours; with
                                                it the computer gets a key of its own when it is installed
        iris-hub enroll add <name> [...]        the same for one computer, also a new one
        iris-hub enroll show <name>             its first key as a code to paste
        iris-hub enroll stop                    takes back the first keys that were not used
        iris-hub enroll list                    the computers with a key of their own (since when, from which
                                                address) and the ones without
        iris-hub enroll release <name>          takes the key of a computer away; its name may be enrolled again
        iris-hub update [--check] [--folder <dir>] [--install <dir>] [--service <name>]
                                                installs the programs of the newest IRIS release on GitHub, when both
                                                its signatures are right (as root, by systemd when the console asks):
                                                the server's program is put in place and the service restarted, the
                                                others wait for the console; --check only looks (once a day, not as root)
        iris-hub verify --folder <dir> [--keys <file>]
                                                the files of a release in a folder against its signed manifest
        iris-hub console-key add <name> [--out <file or dir>] [--folder <dir>]
                                                a key of its own for one console; taken away alone with
        iris-hub console-key remove <name>      (the console is let go at once)
        iris-hub console-key list
        iris-hub version
        """);
    return 2;
}

/// <summary>
/// The folder of the hub belongs to its user, who is not root. What a command run by root does there is done with the
/// rights of that user: the files are the hub's from the beginning, and nothing prepared in the folder (a link) can lead
/// root anywhere else.
/// </summary>
internal static partial class HubFiles
{
    /// <summary>Does the work as the user of the hub (--user, iris-hub) when this runs as root, otherwise as it is.</summary>
    public static void AsHub(LabArguments a, Action work)
    {
        var user = a.Value("--user") ?? "iris-hub";
        if (!OperatingSystem.IsLinux() || EffectiveUser() != 0)
        {
            work();
            return;
        }

        var entry = GetPasswordEntry(user);
        if (entry == IntPtr.Zero)
        {
            throw new IOException($"there is no user {user} – is the hub installed here?");
        }

        // struct passwd: two pointers (name, password), then uid and gid; the C library changes all threads at once
        var uid = (uint)System.Runtime.InteropServices.Marshal.ReadInt32(entry, 2 * IntPtr.Size);
        var gid = (uint)System.Runtime.InteropServices.Marshal.ReadInt32(entry, (2 * IntPtr.Size) + 4);
        var groups = new uint[256];
        var count = Groups(groups.Length, groups);
        // the further groups of root go as well
        if (count < 0 || SetGroups(0, []) != 0 || SetEffectiveGroup(gid) != 0 || SetEffectiveUser(uid) != 0)
        {
            throw new IOException($"the rights of {user} could not be taken");
        }

        try
        {
            work();
        }
        finally
        {
            if (SetEffectiveUser(0) != 0 || SetEffectiveGroup(0) != 0 || SetGroups((nuint)count, groups) != 0)
            {
                Environment.FailFast("the rights of root did not come back");
            }
        }
    }

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "getpwnam", StringMarshalling = System.Runtime.InteropServices.StringMarshalling.Utf8)]
    private static partial IntPtr GetPasswordEntry(string name);

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "geteuid")]
    private static partial uint EffectiveUser();

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "seteuid")]
    private static partial int SetEffectiveUser(uint user);

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "setegid")]
    private static partial int SetEffectiveGroup(uint group);

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "getgroups")]
    private static partial int Groups(int size, [System.Runtime.InteropServices.Out] uint[] groups);

    [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "setgroups")]
    private static partial int SetGroups(nuint count, uint[] groups);
}
