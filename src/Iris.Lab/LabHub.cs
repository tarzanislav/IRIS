using System.Collections.Concurrent;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Iris.Vision.Training;

namespace Iris.Lab;

/// <summary>How the hub runs a classroom.</summary>
public sealed record LabHubOptions
{
    public int Port { get; init; } = 47620;

    /// <summary>The folder of the hub: the model, the rounds, the keys.</summary>
    public required string Folder { get; init; }

    /// <summary>A second place for a copy of the model after each round (e.g. the shared folder), or null.</summary>
    public string? Backup { get; init; }

    /// <summary>Minutes of one round (every computer learns this long, then the changes are averaged).</summary>
    public double RoundMinutes { get; init; } = 10;

    /// <summary>Minutes after the deadline that the hub waits for late computers.</summary>
    public double GraceMinutes { get; init; } = 3;

    public LabSchedule Schedule { get; init; } = LabSchedule.Default;

    /// <summary>What the computers get: share of time working, share of cores, batch size.</summary>
    public double Duty { get; init; } = 0.5;

    public double CoreShare { get; init; } = 0.5;

    /// <summary>Whether the computers learn in the efficiency mode of their system (cooler, quieter, less power).</summary>
    public bool Eco { get; init; } = true;

    public int BatchSize { get; init; } = 32;

    /// <summary>The highest rate of a new plan, and the plan in rounds (the rate falls along them by a cosine).</summary>
    public double Rate { get; init; } = 3e-4;

    public int PlanRounds { get; init; } = 600;

    /// <summary>Sentences for the lines (sk.txt, cs.txt, en.txt), sent to every computer; may be null.</summary>
    public string? Sentences { get; init; }

    /// <summary>Folders with fonts on the hub: with them it measures how well the model reads every few rounds (CER).</summary>
    public IReadOnlyList<string>? Fonts { get; init; }

    /// <summary>Every how many rounds the hub tests the model, and on how many lines.</summary>
    public int TestEvery { get; init; } = 6;

    public int TestLines { get; init; } = 300;

    /// <summary>
    /// Wakes the known computers that are off when the time of learning begins (Wake-on-LAN), and at its end shuts
    /// down those it woke – a computer that was on stays on.
    /// </summary>
    public bool AutoWake { get; init; } = true;

    /// <summary>How a computer is woken (tests replace it; by default the magic packet).</summary>
    public Func<string, CancellationToken, Task> Wake { get; init; } = (mac, cancel) => NetworkScanner.WakeAsync(mac, cancel);

    /// <summary>The clock (tests set their own).</summary>
    public Func<DateTime> Now { get; init; } = () => DateTime.Now;

    /// <summary>
    /// Whether a computer that is not connected is on (at its last address): then IRIS does not run there or cannot
    /// connect, and something needs to be fixed. By default a ping, and the ARP answer when pings are dropped.
    /// </summary>
    public Func<string, CancellationToken, Task<bool>> IsOn { get; init; } = NetworkScanner.IsOnAsync;

    /// <summary>
    /// How long a connected computer may be silent before it counts as gone (it sends its state every 10 s; a computer
    /// switched off at the button leaves its connection open without a word).
    /// </summary>
    public TimeSpan AgentSilence { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Where the hub writes what happens (its log, see <see cref="HubLog"/>); null = nowhere.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>Where the model of the classroom came from when the hub started (for the console), or null.</summary>
    public string? ModelSource { get; init; }
}

/// <summary>
/// The hub of the classroom learning: keeps the model, opens rounds while the schedule allows it, sends every
/// computer the model of the round with the rate and the deadline, collects what each learned and averages it into
/// the next model (weighted by lines), saves the model after each round (also to the backup folder), and tells the
/// console everything it knows. Computers come and go as they like: a round closes when all who took part have sent
/// their change, or a few minutes after the deadline with those who did.
/// </summary>
public sealed class LabHub
{
    private const int MaxNodes = 500;
    private const int DaysKept = 7;
    private const int BeginningRounds = 50;         // so long a model changes much
    private const double LinesPerSecond = 1000;     // more no computer learns
    private const int SmallMessage = 1 << 20;       // a state, an inventory, a diagnosis
    private const double MessagesAtOnce = 200;
    private const double MessagesPerSecond = 5;

    private readonly LabHubOptions _options;
    private readonly ConcurrentDictionary<LabChannel, (string Name, byte[] Key)> _consoles = new();
    private readonly ConcurrentDictionary<string, AgentEntry> _agents = new(StringComparer.OrdinalIgnoreCase);
    private readonly LabDoor _door = new();
    private readonly SemaphoreSlim _largeSends = new(8); // models and programs at once: each needs its size in memory
    private readonly Dictionary<string, PendingCommand> _pending = new(StringComparer.Ordinal);
    private readonly Lock _gate = new();
    private readonly List<JsonObject> _rounds = [];
    private readonly Dictionary<string, string[]> _sentences;
    private readonly LabHistory _history;
    private readonly List<JsonObject> _tests = [];
    private readonly Lazy<(OcrNetwork Network, List<TrainingLine> Known, List<TrainingLine> Unseen)?> _tester;
    private OcrWeights _weights;
    private OcrLearningState _state;
    private readonly HashSet<string> _woken = new(StringComparer.OrdinalIgnoreCase);
    private Round? _round;
    private TcpListener? _listener;
    private readonly LabSchedules _schedules;
    private readonly Lock _plansGate = new();
    private readonly Dictionary<string, CachedPlan> _plans = new(StringComparer.OrdinalIgnoreCase);
    private DateTime _lastDrop = DateTime.MinValue;
    private DateTime _lastUpdateLook = DateTime.MinValue;
    private AvailableUpdate? _update;
    private readonly LabConfig _config;
    private readonly DateTime _started;
    private readonly Lazy<int> _fontFiles;
    private CancellationTokenSource? _stop;
    private TestRun? _test;
    private long _came; // connections since the start
    private long _strangers; // enrolments refused under names that wait for no computer
    private List<float[]>? _change;
    private int _enrolling;
    private readonly HashSet<string> _enrolments = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, JsonObject> _alerts = new(StringComparer.OrdinalIgnoreCase);
    private readonly EfficiencyLog _efficiency;
    private readonly LabModels _models;
    private readonly StewardState _steward;

    public LabHub(LabHubOptions options, OcrWeights weights, OcrLearningState state)
    {
        _options = options;
        Directory.CreateDirectory(options.Folder);
        LabKeys.ReadOrCreate(Path.Combine(options.Folder, "console.key"));
        RoundParts.Clean(PartsFolder);
        _weights = weights;
        _state = state;
        _sentences = LineTexts.ReadSentences(options.Sentences);
        _history = new LabHistory(Path.Combine(options.Folder, "history"));
        _efficiency = new EfficiencyLog(options.Folder, options.Now);
        _models = new LabModels(options.Folder, weights);
        _steward = StewardState.Load(StewardPath);
        _config = LabConfig.Load(ConfigPath);
        _schedules = LabSchedules.Load(SchedulesPath, options.Schedule);
        _tester = new(MakeTester);
        _started = options.Now();
        _fontFiles = new(CountFonts);
        var tests = Path.Combine(options.Folder, "tests.jsonl");
        if (File.Exists(tests))
        {
            _tests.AddRange(File.ReadLines(tests).TakeLast(200).Select(l => JsonNode.Parse(l) as JsonObject).OfType<JsonObject>());
        }

        LoadKnown();
        var log = Path.Combine(options.Folder, "rounds.jsonl");
        if (File.Exists(log))
        {
            _rounds.AddRange(File.ReadLines(log).TakeLast(200).Select(l => JsonNode.Parse(l) as JsonObject).OfType<JsonObject>());
        }
    }

    /// <summary>The model file the hub keeps (iris-ocr-train) in its folder.</summary>
    public static string ModelPath(string folder) => Path.Combine(folder, "lab-model.iris");

    private string ConfigPath => Path.Combine(_options.Folder, "lab-config.json");

    private string StewardPath => Path.Combine(_options.Folder, "plan-auto.json");

    /// <summary>The schedules of learning, their normal choices and the periods of the calendar (see <see cref="LabSchedules"/>).</summary>
    private string SchedulesPath => Path.Combine(_options.Folder, "schedules.json");

    /// <summary>The port it listens on (useful when 0 was asked for).</summary>
    public int Port => (_listener?.LocalEndpoint as IPEndPoint)?.Port ?? _options.Port;

    public int Version => _state.Step;

    public OcrWeights Weights => _weights;

    /// <summary>Whether a console asked the hub to start again (it then ends; its service starts it again).</summary>
    public bool RestartAsked { get; private set; }

    /// <summary>
    /// The folder of the server's updater, beside the hub's (/var/lib/iris-hub-updates): the signed programs, a learning
    /// file, the updater's log and result. Only root writes there, the hub only reads – and root writes nowhere in the
    /// hub's own folder.
    /// </summary>
    public static string UpdatesPath(string folder) => Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder)) + "-updates";

    /// <summary>The file the server's updater leaves for the hub: the learning file of a release to start from.</summary>
    public static string StartModelPath(string folder) => Path.Combine(UpdatesPath(folder), "start-model.iris");

    /// <summary>What the hub keeps about the learning file it took last, so that it takes each only once.</summary>
    private static string TakenModelPath(string folder) => Path.Combine(folder, "start-model.taken");

    /// <summary>What the console asks the server's updater for (systemd watches for this file and runs it as root).</summary>
    public static string UpdateRequestPath(string folder) => Path.Combine(folder, "update-request");

    /// <summary>What the updater did last time (written by it, shown by the console).</summary>
    public static string UpdateResultPath(string folder) => Path.Combine(UpdatesPath(folder), "update-result.json");

    /// <summary>What the daily look at GitHub found (written without the rights of root, shown by the console).</summary>
    public static string UpdateCheckPath(string folder) => Path.Combine(folder, "update-check.json");

    /// <summary>The learning file the updater left (asked by the console): checked, the model before kept beside it (the
    /// three newest), then in place. Called by the hub before it loads its model.</summary>
    public static void TakeStartModel(string folder, Action<string> say)
    {
        var given = StartModelPath(folder);
        var file = new FileInfo(given);
        if (!file.Exists)
        {
            return;
        }

        // the file is the updater's (root's): the hub cannot take it away, so it notes which one it has taken
        var mark = string.Create(CultureInfo.InvariantCulture, $"{file.Length} {file.LastWriteTimeUtc.Ticks}");
        var taken = TakenModelPath(folder);
        if (File.Exists(taken) && File.ReadAllText(taken).Trim() == mark)
        {
            return;
        }

        var pending = Path.Combine(folder, "start-model.new.iris");
        File.Copy(given, pending, overwrite: true);
        File.WriteAllText(taken, mark + "\n");
        if (Iris.Privacy.Vault.HoldsPrivate(pending))
        {
            // the wall of the vault: the classroom never learns from anything private
            File.Delete(pending);
            say("the start model holds private data – the classroom never learns from it; the model stays");
            return;
        }

        try
        {
            OcrFiles.LoadTraining(pending);
        }
        catch (Exception e) when (e is IOException or FormatException or InvalidDataException or ArgumentException)
        {
            File.Delete(pending);
            say($"the learning file from the release cannot be read ({e.Message}) – the model stays");
            return;
        }

        var model = ModelPath(folder);
        if (File.Exists(model))
        {
            var before = Path.Combine(folder, $"lab-model-before-{DateTime.Now:yyyyMMdd-HHmm}.iris");
            File.Move(model, before, overwrite: true);
            say($"the model before is kept as {Path.GetFileName(before)}");
            foreach (var old in Directory.EnumerateFiles(folder, "lab-model-before-*.iris").Order(StringComparer.Ordinal).SkipLast(3))
            {
                File.Delete(old); // the three newest stay
            }
        }

        File.Move(pending, model);
        LabModels.Forget(folder); // the average and the best model belong to the model before
        say("the model of the classroom starts from the learning file of the release");
    }

    /// <summary>Starts listening; returns when cancelled, or when a console asked for a restart.</summary>
    public async Task RunAsync(CancellationToken outer)
    {
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(outer);
        _stop = stop;
        var cancel = stop.Token;
        _listener = new TcpListener(IPAddress.Any, _options.Port);
        _listener.Start();
        var timer = Task.Run(() => Tick(cancel), cancel);
        try
        {
            while (!cancel.IsCancellationRequested)
            {
                var client = await _listener.AcceptTcpClientAsync(cancel);
                _ = Task.Run(() => Serve(client, cancel), cancel);
            }
        }
        catch (OperationCanceledException)
        {
        }
        finally
        {
            _listener.Stop();
            try
            {
                await timer;
            }
            catch (OperationCanceledException)
            {
            }
        }
    }

    /// <summary>Everything the hub knows now (for the console).</summary>
    public JsonObject Snapshot()
    {
        lock (_gate)
        {
            var now = _options.Now();
            var agents = new JsonArray();
            foreach (var a in _agents.Values.OrderBy(a => a.Name, StringComparer.OrdinalIgnoreCase))
            {
                agents.Add((JsonNode)new JsonObject
                {
                    ["name"] = a.Name,
                    ["address"] = a.Address,
                    ["mac"] = a.Mac,
                    ["woken"] = _woken.Contains(a.Name),
                    ["test"] = InTest(a, now),
                    ["connected"] = a.Channel is not null,
                    ["on"] = a.Channel is not null ? true : a.On,
                    ["state"] = a.Uninstalled && a.Channel is null ? "uninstalled" : a.State,
                    ["leaving"] = a.Leaving,
                    ["seen"] = a.Seen.ToString("o", CultureInfo.InvariantCulture),
                    ["rounds"] = a.Rounds,
                    ["lines"] = a.Lines,
                    ["version"] = a.Version,
                    ["alias"] = _config.Aliases.GetValueOrDefault(a.Name),
                    ["group"] = _config.GroupOf(a.Name, Model(a)),
                    ["model"] = Model(a),
                    ["settings"] = SettingsOf(a),
                    ["plan"] = LabSchedules.PlanJson(PlanOf(a, now)),
                    ["inventory"] = a.Inventory?.DeepClone(),
                    ["status"] = a.Status?.DeepClone(),
                });
            }

            return new JsonObject
            {
                ["version"] = _state.Step,
                ["minutes"] = Math.Round(_state.Minutes),
                ["plan"] = Plan(),
                // for consoles before 0.6.1: the state of all computers and its times in the old form
                ["open"] = PlanFor("*", null, null, now).Open,
                ["auto_wake"] = _options.AutoWake,
                ["schedule"] = Legacy("*", null, null, now),
                ["schedules"] = SchedulesJson(now),
                ["hub_version"] = LabUpdates.Version,
                ["test"] = _test is { } t && now < t.Until ? t.ToJson() : null,
                ["consoles"] = new JsonArray([.. _consoles.Values.Select(c => c.Name.StartsWith('@') ? c.Name[1..] : "").Order(StringComparer.OrdinalIgnoreCase).Select(n => (JsonNode?)n)]),
                ["nodes"] = NodesJson(),
                ["config"] = ConfigJson(),
                ["update"] = _update is { } u ? new JsonObject
                {
                    ["version"] = u.Manifest.Version,
                    ["agent"] = u.Manifest.File(UpdateManifest.Agent) is not null,
                    ["console"] = u.Manifest.File(UpdateManifest.Console) is not null,
                } : null,
                ["round"] = _round is null ? null : new JsonObject
                {
                    ["number"] = _round.Number,
                    ["deadline"] = _round.Deadline.ToString("o", CultureInfo.InvariantCulture),
                    ["rate"] = _round.Rate,
                    ["taking_part"] = _round.Participants.Count,
                    ["done"] = _round.Done.Count,
                },
                ["agents"] = agents,
                ["rounds"] = new JsonArray([.. _rounds.TakeLast(200).Select(r => (JsonNode?)r.DeepClone())]),
                ["tests"] = new JsonArray([.. _tests.TakeLast(200).Select(r => (JsonNode?)r.DeepClone())]),
            };
        }
    }

    // the clock of rounds: opens a round when computers wait, closes it when all are done or the time is over
    private async Task Tick(CancellationToken cancel)
    {
        while (!cancel.IsCancellationRequested)
        {
            try
            {
                await Step(cancel);
            }
            catch (Exception e) when (!cancel.IsCancellationRequested)
            {
                // whatever it was, the rounds go on with the next step
                Note($"a step of the rounds failed: {e.Message}");
            }

            await Task.Delay(TimeSpan.FromSeconds(Math.Min(2, _options.RoundMinutes * 60 / 10)), cancel);
        }
    }

    internal async Task Step(CancellationToken cancel)
    {
        var now = _options.Now();
        List<AgentEntry> toStart = [];
        List<(AgentEntry Agent, DateTime? Next)> toWait = [];
        List<string> toWake = [];
        List<AgentEntry> toReturn = [];
        List<AgentEntry> toUpdate = [];
        List<AgentEntry> testOver = [];
        List<AgentEntry> toLook = [];
        lock (_gate)
        {
            // the computers that are not connected: on (IRIS does not run) or off – a look at a few every step
            toLook.AddRange(_agents.Values.Where(a => a.Channel is null && a.Address.Length > 0 && !a.Looking && now - a.Looked > TimeSpan.FromMinutes(1))
                .OrderBy(a => a.Looked).Take(8));
            foreach (var a in toLook)
            {
                a.Looking = true;
            }

            if (_test is { } test && now >= test.Until)
            {
                // the test is over: the computers get their own settings again and wait for the time of learning
                testOver.AddRange(_agents.Values.Where(a => a.Channel is not null && test.Includes(a.Name)));
                _test = null;
                Note($"the test of {test.Console} is over");
            }

            var waiting = LabNodes.FirstKeys(_options.Folder, now).Count; // looking deletes the ones whose time is over
            if (_enrolling != waiting)
            {
                Note($"{waiting} first keys wait for their computers ({LabNodes.List(_options.Folder).Count} computers have their own key)");
                _enrolling = waiting;
            }

            if (now - _lastUpdateLook > TimeSpan.FromMinutes(5))
            {
                _lastUpdateLook = now;
                FindUpdate();
            }

            // a newer program for the computers the console chose, when they are not in a round: a few at a time, each at
            // most every 15 minutes; never by itself
            if (_update is { } update && update.Manifest.File(UpdateManifest.Agent) is not null)
            {
                foreach (var a in _agents.Values.Where(a => a.Channel is not null && a.Version is { } v && LabUpdates.IsNewer(update.Manifest.Version, v) &&
                    a.UpdateWanted && a.State is "idle" or "waiting" && now - a.UpdateSent > TimeSpan.FromMinutes(15)).Take(3))
                {
                    a.UpdateSent = now;
                    a.UpdateWanted = false;
                    a.State = "updating";
                    toUpdate.Add(a);
                }
            }

            // every computer by its own schedule: the hub looks only at the times it cached, a change is rare
            if (now - _lastDrop > TimeSpan.FromHours(1))
            {
                _lastDrop = now;
                DropPastPeriods(now);
            }

            var openNow = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
            List<AgentEntry> opened = [];
            List<AgentEntry> closed = [];
            foreach (var a in _agents.Values)
            {
                var open = PlanOf(a, now).Open;
                openNow[a.Name] = open;
                if (a.WasOpen == false && open)
                {
                    opened.Add(a);
                }
                else if (a.WasOpen == true && !open)
                {
                    closed.Add(a);
                }

                a.WasOpen = open;
            }

            bool Open(AgentEntry a) => openNow.GetValueOrDefault(a.Name);
            if (_options.AutoWake)
            {
                if (opened.Count > 0)
                {
                    // the time of learning of these computers begins: wake the ones that are off, and remember which
                    var wake = opened.Where(a => a.Channel is null && a.Mac is not null && Switch(a, "wake")).ToList();
                    foreach (var a in wake)
                    {
                        _woken.Add(a.Name);
                        a.WakeStarted = now;
                        a.LastWake = now;
                        a.WakeReported = false;
                        toWake.Add(a.Mac!);
                    }

                    var noCard = opened.Where(a => a.Channel is null && a.Mac is null && Switch(a, "wake")).Select(a => a.Name).Order(StringComparer.OrdinalIgnoreCase).ToList();
                    Note($"the time of learning begins for {Names(opened)} ({Labels(opened, now)}): waking {wake.Count} computers" +
                         (wake.Count > 0 ? $" ({Names(wake)})" : "") + (noCard.Count > 0 ? $"; without a known card (cannot be woken): {string.Join(", ", noCard)}" : ""));
                    SaveKnown();
                }

                // once more every five minutes for those that did not wake yet; half an hour later: which never came
                List<string> missing = [];
                var reported = false;
                foreach (var a in _agents.Values.Where(a => !a.WakeReported && _woken.Contains(a.Name)))
                {
                    if (now - a.WakeStarted >= TimeSpan.FromMinutes(30))
                    {
                        a.WakeReported = true;
                        reported = true;
                        if (a.Channel is null)
                        {
                            missing.Add(a.Name);
                        }
                    }
                    else if (a.Channel is null && a.Mac is not null && now - a.LastWake > TimeSpan.FromMinutes(5))
                    {
                        a.LastWake = now;
                        toWake.Add(a.Mac);
                    }
                }

                if (reported)
                {
                    Note(missing.Count == 0
                        ? "all woken computers came"
                        : $"woken but not here after 30 min (check Wake-on-LAN in the BIOS, Deep Sleep, fast startup of Windows): {string.Join(", ", missing.Order(StringComparer.OrdinalIgnoreCase))}");
                }

                if (closed.Count > 0)
                {
                    // the time of learning of these computers ends: the ones IRIS woke go off again (also when the
                    // switch "wake" was turned off meanwhile); a computer that was on stays on
                    var back = closed.Where(a => _woken.Contains(a.Name) && a.Channel is not null).ToList();
                    toReturn.AddRange(back);
                    Note($"the time of learning ends for {Names(closed)}: {back.Count} woken computers are shut down again" + (back.Count > 0 ? $" ({Names(back)})" : ""));
                    foreach (var a in closed)
                    {
                        _woken.Remove(a.Name);
                        a.WakeReported = true;
                    }

                    SaveKnown();
                }
            }

            // a round is over when no connected computer learns for it any more, or a few minutes after its deadline
            if (_round is { } round && (!_agents.Values.Any(a => a.Channel is not null && a.State == "learning") ||
                                        now > round.Deadline.AddMinutes(_options.GraceMinutes)))
            {
                Close(round, now);
            }

            // a round goes on with the computers whose time it is; the others wait until their own next change
            var idle = _agents.Values.Where(a => a.Channel is not null && a.State is "idle" or "waiting" && (Switch(a, "learn") || InTest(a, now))).ToList();
            if (_round is null && idle.Any(a => Open(a) || InTest(a, now)))
            {
                var number = (_rounds.LastOrDefault()?["round"]?.GetValue<int>() ?? 0) + 1;
                var rate = RateNow();
                _round = new Round(number, now.AddMinutes(_options.RoundMinutes), rate, TensorPack.Pack(_weights), new RoundParts(_weights, PartsFolder));
                Note($"round {number} opened (model version {_state.Step}, rate {rate:0.###e0})");
            }

            foreach (var a in idle)
            {
                // a computer joins the round (or, after a new connection, joins it again) while a third of it is left
                if ((Open(a) || InTest(a, now)) && _round is { } r && !r.Done.Contains(a.Name) && r.Deadline - now > TimeSpan.FromMinutes(_options.RoundMinutes / 3))
                {
                    r.Participants.Add(a.Name);
                    a.State = "learning";
                    toStart.Add(a);
                }
                else if (!Open(a) && !InTest(a, now) && a.State != "waiting")
                {
                    a.State = "waiting";
                    toWait.Add((a, PlanOf(a, now).Next));
                }
            }
        }

        foreach (var mac in toWake)
        {
            await WakeQuietly(mac, cancel);
        }

        foreach (var a in toLook)
        {
            _ = Task.Run(async () =>
            {
                try
                {
                    var on = await _options.IsOn(a.Address, cancel);
                    lock (_gate)
                    {
                        if (a.Channel is null)
                        {
                            if (on && a.On != true)
                            {
                                Note($"{a.Name} is on at {a.Address}, but IRIS does not connect (is the service IRIS-Lab running?)");
                            }

                            a.On = on;
                        }
                    }
                }
                catch (Exception e) when (e is OperationCanceledException or IOException or System.Net.Sockets.SocketException)
                {
                }
                finally
                {
                    lock (_gate)
                    {
                        a.Looking = false;
                        a.Looked = _options.Now();
                    }
                }
            }, cancel);
        }

        foreach (var a in testOver)
        {
            await Send(a, new LabMessage(MessageKind.Settings, Settings(a)), cancel);
        }

        foreach (var a in toUpdate)
        {
            await SendUpdate(a, cancel);
        }

        foreach (var a in toReturn)
        {
            await Send(a, new LabMessage(MessageKind.Command, new JsonObject { ["command"] = LabCommands.Shutdown }), cancel);
        }

        foreach (var a in toStart)
        {
            await SendModel(a, cancel);
        }

        foreach (var (a, next) in toWait)
        {
            // until its own next change (a week at most, as before; the agents wait for the hub anyway)
            var seconds = Math.Clamp(((next ?? now.AddDays(7)) - now).TotalSeconds, 1, TimeSpan.FromDays(7).TotalSeconds);
            await Send(a, new LabMessage(MessageKind.Wait, new JsonObject { ["seconds"] = Math.Round(seconds) }), cancel);
        }
    }

    private async Task SendModel(AgentEntry agent, CancellationToken cancel)
    {
        Round round;
        lock (_gate)
        {
            round = _round!;
        }

        var seconds = Math.Max(Math.Min(30, _options.RoundMinutes * 60 / 3), (round.Deadline - _options.Now()).TotalSeconds);
        var header = new JsonObject
        {
            ["round"] = round.Number,
            ["version"] = _state.Step,
            ["rate"] = round.Rate,
            ["seconds"] = Math.Round(seconds),
            ["shape"] = _weights.Shape.ToJson(),
            ["layout"] = round.Pack.Layout.DeepClone(),
        };
        await Send(agent, new LabMessage(MessageKind.Model, header, round.Pack.Data), cancel);
    }

    // the mean of the changes into the model, saved; the next round starts with the next tick
    private void Close(Round round, DateTime now)
    {
        _round = null; // whatever happens below, this round is over, and its computers are free for the next one
        try
        {
            Learn(round, now);
        }
        finally
        {
            foreach (var name in round.Participants)
            {
                if (_agents.TryGetValue(name, out var a) && a.State == "learning")
                {
                    a.State = "idle";
                }
            }
        }
    }

    private void Learn(Round round, DateTime now)
    {
        var result = round.Parts.Apply(_weights, Scratch(), UsualNorm(round.Rate), _state.Step < BeginningRounds);
        var applied = result.Weights is not null;
        if (result.Weights is { } learned)
        {
            foreach (var (mine, theirs) in TensorPack.Tensors(_weights).Zip(TensorPack.Tensors(learned)))
            {
                theirs.Values.CopyTo(mine.Values, 0);
            }

            _state = _state with { Step = _state.Step + 1, Minutes = _state.Minutes + _options.RoundMinutes };
            Save();
            var version = _state.Step;
            var copy = _weights.Copy();
            var test = _options.Fonts is { Count: > 0 } && version % Math.Max(1, _options.TestEvery) == 0;
            _ = Task.Run(() =>
            {
                // the server's share: the average moves, and every few versions both are read
                try
                {
                    _models.Add(copy, version);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    Note($"the average of the model was not saved: {e.Message}");
                }

                if (test)
                {
                    Test(copy, version);
                }
            });
        }

        var entry = new JsonObject
        {
            ["round"] = round.Number,
            ["version"] = _state.Step,
            ["closed"] = now.ToString("o", CultureInfo.InvariantCulture),
            ["rate"] = round.Rate,
            ["computers"] = round.Parts.Count,
            ["lines"] = result.Lines,
            ["norm"] = applied ? result.Norm : null,
            ["loss"] = round.Losses.Count > 0 ? Math.Round(round.Losses.Average(), 4) : null,
            ["applied"] = applied,
        };
        _rounds.Add(entry);
        if (applied)
        {
            Steer(now);
        }

        if (result.Refused is { } why)
        {
            Note($"round {round.Number}: the new model was not taken ({why}); the one before stays");
        }

        if (result.Held.Count > 0)
        {
            Note($"round {round.Number}: held within the usual bounds: {string.Join(", ", result.Held)}");
        }

        Note($"round {round.Number} closed: {round.Parts.Count} computers, {result.Lines} lines" +
             (round.Losses.Count > 0 ? $", loss {round.Losses.Average():0.####}" : "") + (applied ? $", model version {_state.Step}" : ", nothing learned"));
        File.AppendAllText(Path.Combine(_options.Folder, "rounds.jsonl"), entry.ToJsonString() + "\n");
    }

    private string PartsFolder => Path.Combine(_options.Folder, "round");

    // one set of arrays for all changes (under the gate)
    private List<float[]> Scratch() => _change ??= [.. TensorPack.Tensors(_weights).Select(t => new float[t.Values.Length])];

    // the middle size of a change in the last rounds, at this rate of learning (null: too few are known); a change goes
    // with the rate, so a new plan is measured fairly
    private double? UsualNorm(double rate)
    {
        static double Of(JsonNode? node) => node is JsonValue v && v.TryGetValue(out double n) ? n : 0;
        var norms = _rounds.TakeLast(20).Select(r => Of(r["rate"]) is > 0 and var before ? Of(r["norm"]) / before * rate : 0).Where(n => n > 0).Order().ToList();
        return norms.Count >= 3 ? norms[norms.Count / 2] : null;
    }

    public static string DayPath(string folder, DateTime day) => Path.Combine(folder, $"lab-model-day-{day.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture)}.iris");

    // the model as it was before the first round of the day, seven days back: no round writes over these copies
    private void KeepDay()
    {
        try
        {
            var model = ModelPath(_options.Folder);
            var day = DayPath(_options.Folder, _options.Now());
            if (!File.Exists(model) || File.Exists(day))
            {
                return;
            }

            File.Copy(model, day + ".new", overwrite: true);
            File.Move(day + ".new", day);
            foreach (var old in Directory.GetFiles(_options.Folder, "lab-model-day-*.iris").Order(StringComparer.Ordinal).SkipLast(DaysKept))
            {
                File.Delete(old);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Note($"the copy of the day was not made: {e.Message}");
        }
    }

    private void Save()
    {
        if (!RoundParts.IsSound(_weights))
        {
            Note("the model is not saved: a number in it is none");
            return;
        }

        KeepDay();
        var provenance = new JsonObject { ["source"] = "IRIS lab: learned on the computers of a classroom", ["version"] = _state.Step };
        OcrFiles.SaveTraining(ModelPath(_options.Folder), _weights, new AdamW(), _state, provenance);
        OcrFiles.SaveReader(Path.Combine(_options.Folder, "iris-ocr.iris"), _weights, provenance);
        if (_options.Backup is { } backup)
        {
            try
            {
                Directory.CreateDirectory(backup);
                File.Copy(ModelPath(_options.Folder), Path.Combine(backup, "lab-model.iris"), overwrite: true);
                File.Copy(Path.Combine(_options.Folder, "iris-ocr.iris"), Path.Combine(backup, "iris-ocr.iris"), overwrite: true);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // the backup is a copy; the model is safe in the hub's folder
                Note($"the backup into {backup} failed: {e.Message}");
            }
        }
    }

    private async Task Serve(TcpClient client, CancellationToken cancel)
    {
        using var _ = client;
        var came = Interlocked.Increment(ref _came);
        client.NoDelay = true;
        var remote = (client.Client.RemoteEndPoint as IPEndPoint)?.Address;
        var address = (remote is { IsIPv4MappedToIPv6: true } ? remote.MapToIPv4() : remote)?.ToString() ?? "";
        LabChannel channel;
        byte[] usedKey = []; // what this connection proved to know: everything after is bound to it
        if (!_door.Enter(address))
        {
            return; // too many connections that have not said who they are
        }

        try
        {
            channel = await LabChannel.AcceptAsync(client.GetStream(), (role, name) =>
            {
                var key = KeyOf(role, name);
                usedKey = key ?? [];
                return key;
            }, cancel);
        }
        catch (Exception e) when (e is IOException or LabProtocolException or OperationCanceledException or JsonException)
        {
            if (e is LabUnknownKeyException { Role: LabRole.Enroll } refused)
            {
                // also a first key that was used already: the name has its own key by then
                // a name that waits for no computer is only counted: it says nothing of a computer of this network
                if (LabNodes.Key(_options.Folder, refused.Name) is not null || refused.Known)
                {
                    AlertOf(refused.Name, address, refused.Known ? "key" : "used");
                }
                else
                {
                    Interlocked.Increment(ref _strangers);
                }
            }

            if (e is LabProtocolException && !cancel.IsCancellationRequested && _door.Tell(address, e is LabUnknownKeyException { Known: false } ? "unknown" : e.Message))
            {
                Note($"a connection from {address} was refused: {e.Message}");
            }

            return;
        }
        finally
        {
            _door.Leave(address);
        }

        using (channel)
        {
            if (channel.PeerRole == LabRole.Enroll)
            {
                await Enrol(channel, usedKey, address, cancel);
                return;
            }

            if (channel.PeerRole == LabRole.Console)
            {
                _consoles[channel] = (channel.PeerName, usedKey);
                Note($"console {ConsoleName(channel)} connected from {address}");
                try
                {
                    await ServeConsole(channel, cancel);
                }
                finally
                {
                    _consoles.TryRemove(channel, out var _);
                    Note($"console {ConsoleName(channel)} left");
                }

                return;
            }

            var agent = _agents.AddOrUpdate(channel.PeerName, name => new AgentEntry(name), (_, existing) => existing);
            if (!agent.Connects.Take())
            {
                if (_door.Tell(address, "connects"))
                {
                    Note($"{agent.Name} connects again and again: let in only every half a minute");
                }

                return;
            }

            if (LabNodes.Key(_options.Folder, channel.PeerName) is null && LabNodes.Take(_options.Folder, channel.PeerName, usedKey, _options.Now(), address))
            {
                // its confirmation did not come, but it uses the key it was offered: that is the confirmation
                Note($"{agent.Name} enrolled from {address} (by using its new key)");
            }

            bool StillItsKey() => LabNodes.Key(_options.Folder, channel.PeerName) is { } current && CryptographicOperations.FixedTimeEquals(current, usedKey);
            if (!StillItsKey())
            {
                return; // released, or another key offered, just while it was logging in
            }

            var messages = new Allowance(MessagesAtOnce, MessagesPerSecond);
            channel.ReceiveLimit = SmallMessage; // a large one only after it got a model to learn from
            var outbox = new LabOutbox(channel, SmallMessage, _largeSends, cancel);
            lock (_gate)
            {
                if (came < agent.Came)
                {
                    outbox.Close();
                    return; // it has connected again since: the newer connection stays
                }

                agent.Came = came;
                agent.Channel?.Dispose(); // the same computer again: its connection before is over
                agent.Channel = channel;
                agent.Outbox = outbox;
                agent.Address = address;
                agent.Seen = _options.Now();
                agent.State = "idle";
                agent.Uninstalled = false; // it is here again (installed anew, or it could not remove itself)
            }

            Note($"{agent.Name} connected from {address}");
            if (agent.Mac is null && NetworkScanner.ArpTable().TryGetValue(address, out var seen))
            {
                // the computer did not tell its card (an older agent): the hub sees it in its ARP table
                lock (_gate)
                {
                    agent.Mac = seen;
                    SaveKnown();
                }

                Note($"{agent.Name}: card {seen} from the ARP table of the server");
            }

            try
            {
                await Send(agent, new LabMessage(MessageKind.Settings, Settings(agent)), cancel);
                if (_sentences.Count > 0)
                {
                    var sentences = new JsonObject();
                    foreach (var (language, lines) in _sentences)
                    {
                        sentences[language] = new JsonArray([.. lines.Select(l => (JsonNode?)l)]);
                    }

                    await Send(agent, new LabMessage(MessageKind.Settings, new JsonObject { ["sentences"] = sentences }), cancel);
                }

                if (agent.Leaving)
                {
                    // asked while it was off
                    await Send(agent, new LabMessage(MessageKind.Command, new JsonObject { ["command"] = LabCommands.Uninstall }), cancel);
                }

                while (!cancel.IsCancellationRequested)
                {
                    // a computer tells how it is every few seconds; one that is silent much longer is gone, even
                    // when its connection was never closed (switched off at the button, the cable pulled)
                    using var silence = CancellationTokenSource.CreateLinkedTokenSource(cancel);
                    silence.CancelAfter(_options.AgentSilence);
                    LabMessage message;
                    try
                    {
                        // a large message over a slow network is no silence: every part that comes counts
                        message = await channel.ReceiveAsync(silence.Token, () => silence.CancelAfter(_options.AgentSilence));
                    }
                    catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
                    {
                        Note($"{agent.Name} was silent for {_options.AgentSilence.TotalSeconds:0} s: taken as gone");
                        break;
                    }

                    if (!StillItsKey())
                    {
                        Note($"{agent.Name}: its key was released – it is let go");
                        break;
                    }

                    if (!messages.Take())
                    {
                        Note($"{agent.Name} sends too many messages: its connection is ended");
                        break;
                    }

                    lock (_gate)
                    {
                        agent.Seen = _options.Now();
                    }

                    var leaving = false;
                    switch (message.Kind)
                    {
                        case MessageKind.Status:
                            var status = LabReports.Status(message.Header);
                            lock (_gate)
                            {
                                agent.Status = status;
                                agent.Version = LabReports.TextOf(status["version"]);
                                if (LabReports.TextOf(status["state"]) == "uninstalling" && !agent.Uninstalled)
                                {
                                    if (agent.Leaving)
                                    {
                                        // the removal a console confirmed: its key goes too, the name may be enrolled again
                                        LabNodes.Release(_options.Folder, agent.Name);
                                        leaving = true;
                                    }

                                    agent.Leaving = false;
                                    agent.Uninstalled = true;
                                    SaveKnown();
                                }
                                if (agent.State == "updating" && _options.Now() - agent.UpdateSent > TimeSpan.FromMinutes(2))
                                {
                                    agent.State = "idle"; // it did not take the program (it says why in its log)
                                }
                                if (LabReports.TextOf(status["mac"]) is { } mac && mac != agent.Mac && mac != agent.OtherMac)
                                {
                                    // the card the server itself sees at its address, when it can see it
                                    if (NetworkScanner.ArpTable().TryGetValue(address, out var there) && LabReports.Card(there) is { } real && real != mac)
                                    {
                                        agent.OtherMac = mac;
                                    }
                                    else
                                    {
                                        agent.Mac = mac;
                                        SaveKnown();
                                    }
                                }
                            }

                            _history.Record(agent.Name, status, _options.Now());
                            if (leaving)
                            {
                                return; // the last it had to say
                            }

                            break;
                        case MessageKind.Delta:
                            outbox.Answered();
                            Receive(agent, message);
                            break;
                        case MessageKind.Diagnosis:
                            KeepDiagnosis(agent.Name, LabReports.Diagnosis(message.Header));
                            break;
                        case MessageKind.Inventory:
                            lock (_gate)
                            {
                                agent.Inventory = LabReports.Inventory(message.Header);
                                SaveKnown();
                            }

                            // its model may put it into another group
                            await Send(agent, new LabMessage(MessageKind.Settings, Settings(agent)), cancel);
                            break;
                        default:
                            break;
                    }
                }
            }
            catch (Exception e) when (e is IOException or OperationCanceledException or SocketException or ObjectDisposedException)
            {
            }
            catch (Exception e)
            {
                // something this computer should not send: only its own connection ends
                if (_door.Tell(agent.Name, e.Message))
                {
                    Note($"{agent.Name}: its connection was ended – {e.Message}");
                }
            }
            finally
            {
                outbox.Close();
                lock (_gate)
                {
                    if (agent.Channel == channel)
                    {
                        agent.Channel = null;
                        agent.Outbox = null;
                        agent.State = "gone";
                        agent.On = null; // looked at in a minute: a computer that shuts down is still on for a while
                        agent.Looked = _options.Now();
                        Note($"{agent.Name} left");
                    }
                }
            }
        }
    }

    private void Receive(AgentEntry agent, LabMessage message)
    {
        lock (_gate)
        {
            var header = LabReports.Change(message.Header);
            var number = header["round"]?.GetValue<long>() ?? -1;
            if (_round is not { } round || round.Number != number || !round.Participants.Contains(agent.Name) || round.Done.Contains(agent.Name))
            {
                return; // a change of a closed round is too old to use
            }

            var lines = Math.Clamp(header["lines"]?.GetValue<long>() ?? 0, 0, (long)Math.Max(1, (_options.RoundMinutes + _options.GraceMinutes) * 60 * LinesPerSecond));
            header["lines"] = lines;
            var change = Scratch();
            TensorPack.Unpack(message.Header["layout"] as JsonArray ?? throw new LabProtocolException("a change without its layout"), message.Data,
                TensorPack.Tensors(_weights).Select((t, i) => (t.Name, change[i])));
            var norm = round.Parts.Measure(change);
            Account(agent, round, header, used: norm is not null);
            round.Done.Add(agent.Name);
            if (norm is null)
            {
                Note($"{agent.Name}: its change of round {number} has a number that is none and is left out");
                return; // a fault on that computer
            }

            round.Parts.Add(agent.Name, message.Data, change, lines, norm.Value);
            if (header["loss"]?.GetValue<double>() is { } loss)
            {
                round.Losses.Add(loss);
            }

            agent.Rounds++;
            agent.Lines += lines;
            agent.State = "idle";
        }
    }

    // the line of the log of efficiency for this computer and round: what it says of its round (agents from 0.4.7
    // add their load and strain) with its group and hardware
    private void Account(AgentEntry agent, Round round, JsonObject header, bool used)
    {
        var receipt = header["receipt"] as JsonObject;
        double? Of(string key) => receipt?[key] is JsonValue v && v.TryGetValue<double>(out var d) ? d : null;
        var model = Model(agent);
        _efficiency.Add(new JsonObject
        {
            ["round"] = round.Number,
            ["computer"] = agent.Name,
            ["name"] = _config.Aliases.GetValueOrDefault(agent.Name),
            ["group"] = _config.GroupOf(agent.Name, model),
            ["model"] = model,
            ["cpu"] = LabReports.TextOf(agent.Inventory?["cpu"]?["name"]),
            ["logical"] = Of("logical") is { } logical ? (int)logical : null,
            ["lines"] = header["lines"]?.GetValue<long>() ?? 0,
            ["seconds"] = header["seconds"]?.GetValue<double>(),
            ["asked"] = Of("asked"),
            ["stopped"] = receipt?["stopped"]?.GetValue<bool>(),
            ["used"] = used,
            ["threads"] = Of("threads"),
            ["duty"] = Of("duty"),
            ["eco"] = receipt?["eco"]?.GetValue<bool>(),
            ["moving"] = receipt?["moving"]?.GetValue<bool>(),
            ["moving_level"] = Of("moving_level"),
            ["moving_ups"] = Of("moving_ups"),
            ["moving_backs"] = Of("moving_backs"),
            ["moving_held"] = receipt?["moving_held"]?.GetValue<string>(),
            ["per_thread"] = Of("per_thread"),
            ["cpu_own"] = Of("cpu_own"),
            ["cpu_total"] = Of("cpu_total"),
            ["cpu_others"] = Of("cpu_others"),
            ["strain"] = Of("strain"),
            ["reasons"] = receipt?["reasons"]?.GetValue<string>(),
            ["loss"] = header["loss"]?.GetValue<double>() is { } loss && double.IsFinite(loss) ? Math.Round(loss, 4) : null,
        });
    }

    private async Task Answer(LabChannel channel, LabMessage message, CancellationToken cancel)
    {
        switch (message.Kind)
        {
            case MessageKind.Snapshot:
                await channel.SendAsync(new LabMessage(MessageKind.Snapshot, Snapshot()), cancel);
                break;
            case MessageKind.History:
                var now = _options.Now();
                var from = message.Header["from"]?.GetValue<DateTime>() ?? now.AddHours(-12);
                var to = message.Header["to"]?.GetValue<DateTime>() ?? now;
                var history = _history.Query(from, to, message.Header["agent"]?.GetValue<string>(), message.Header["bucket"]?.GetValue<int>() ?? 5);
                await channel.SendAsync(new LabMessage(MessageKind.History, history), cancel);
                break;
            case MessageKind.Scan:
                var devices = await NetworkScanner.ScanAsync(cancel);
                var found = new JsonArray();
                foreach (var d in devices)
                {
                    var json = d.ToJson();
                    json["computer"] = _agents.Values.FirstOrDefault(a => (d.Mac is not null && string.Equals(a.Mac, d.Mac, StringComparison.OrdinalIgnoreCase)) || a.Address == d.Address)?.Name;
                    found.Add((JsonNode)json);
                }

                await channel.SendAsync(new LabMessage(MessageKind.Scan, new JsonObject { ["devices"] = found, ["time"] = _options.Now().ToString("o", CultureInfo.InvariantCulture) }), cancel);
                break;
            case MessageKind.Command:
                var target = message.Header["target"]?.GetValue<string>() ?? "";
                var command = message.Header["command"]?.GetValue<string>() ?? "";
                var sent = 0;
                if (message.Header["confirm"]?.GetValue<string>() is { } token)
                {
                    await channel.SendAsync(new LabMessage(MessageKind.Note, await Confirmed(channel, token, cancel)), cancel);
                    break;
                }

                if (LabCommands.Confirmed.Contains(command))
                {
                    // never at once: the hub says for which computers it is, the console asks the user
                    await channel.SendAsync(new LabMessage(MessageKind.Note, Prepare(channel, command, message.Header)), cancel);
                    break;
                }

                if (command == "wake")
                {
                    // a computer of the classroom by its name, all that are off ("*"), or any card by its MAC
                    var macs = target.StartsWith("mac:", StringComparison.Ordinal) ? [target[4..]]
                        : _agents.Values.Where(a => a.Mac is not null && a.Channel is null && (target == "*" || string.Equals(a.Name, target, StringComparison.OrdinalIgnoreCase))).Select(a => a.Mac!).ToList();
                    foreach (var mac in macs.Where(m => NetworkScanner.ParseMac(m) is not null))
                    {
                        await WakeQuietly(mac, cancel);
                        sent++;
                    }
                }
                else if (command == LabCommands.Stay)
                {
                    sent = await Leave([target], leaving: false, cancel);
                }
                else if (LabCommands.All.Contains(command))
                {
                    foreach (var a in _agents.Values.Where(a => a.Channel is not null && (target == "*" || string.Equals(a.Name, target, StringComparison.OrdinalIgnoreCase))))
                    {
                        await Send(a, new LabMessage(MessageKind.Command, new JsonObject { ["command"] = command }), cancel);
                        sent++;
                    }
                }

                Note($"console {ConsoleName(channel)}: {command} for {(target == "*" ? "all" : target)} – {sent} computers");
                await channel.SendAsync(new LabMessage(MessageKind.Note, new JsonObject { ["sent"] = sent, ["command"] = command }), cancel);
                break;
            case MessageKind.Update:
                if (message.Header["what"]?.GetValue<string>() is "agents" or "hub")
                {
                    Note($"console {ConsoleName(channel)}: update of {(message.Header["what"]!.GetValue<string>() == "hub" ? "the server" : "the computers")}");
                }

                await channel.SendAsync(UpdateRequest(message.Header), cancel);
                break;
            case MessageKind.Configure:
                if (message.Header.Count > 0)
                {
                    Note($"console {ConsoleName(channel)} changed the configuration: {Shorten(message.Header.ToJsonString())}");
                }

                await Configure(message.Header, cancel);
                await channel.SendAsync(new LabMessage(MessageKind.Configure, ConfigJson()), cancel);
                break;
            case MessageKind.Server when message.Header["what"]?.GetValue<string>() == "efficiency-table":
                // the lines of the last days as a table (Excel), to be saved by the console
                var days = Math.Clamp(message.Header["days"]?.GetValue<double>() ?? 7, 0.04, EfficiencyLog.Days);
                LabMessage table;
                try
                {
                    var rows = _efficiency.Since(_options.Now().AddDays(-days));
                    table = new LabMessage(MessageKind.Server, new JsonObject { ["rows"] = rows.Count, ["days"] = days }, EfficiencyLog.Table(rows));
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    // an answer in any case: a failure here must not cut the console off
                    Note($"the table of efficiency failed: {e.Message}");
                    table = new LabMessage(MessageKind.Server, new JsonObject { ["rows"] = 0, ["error"] = e.Message });
                }

                await channel.SendAsync(table, cancel);
                break;
            case MessageKind.Server when message.Header["what"]?.GetValue<string>() == "best-model":
                // the best model the tests have seen, as a reader file for IRIS (none: an empty answer)
                var bestFile = _models.BestFile();
                await channel.SendAsync(new LabMessage(MessageKind.Server, _models.Best ?? new JsonObject { ["none"] = true }, bestFile ?? []), cancel);
                break;
            case MessageKind.Server when message.Header["what"]?.GetValue<string>() == "schedules":
                await channel.SendAsync(new LabMessage(MessageKind.Server, SchedulesRequest(message.Header, ConsoleName(channel))), cancel);
                break;
            case MessageKind.Server when message.Header["what"]?.GetValue<string>() is "test" or "test-stop":
                await Test(channel, message.Header, cancel);
                break;
            case MessageKind.Server:
                var what = message.Header["what"]?.GetValue<string>() ?? "";
                await channel.SendAsync(new LabMessage(MessageKind.Server, ServerRequest(what, message.Header, ConsoleName(channel))), cancel);
                if (what == "restart" && RestartAsked)
                {
                    // the answer is out; the service starts the hub again (Restart=on-failure, the end code is 75)
                    await Task.Delay(300, CancellationToken.None);
                    _stop?.Cancel();
                }

                break;
            default:
                break;
        }
    }

    private async Task ServeConsole(LabChannel channel, CancellationToken cancel)
    {
        try
        {
            while (!cancel.IsCancellationRequested)
            {
                var message = await channel.ReceiveAsync(cancel);
                if (!_consoles.TryGetValue(channel, out var known) || LabKeys.ConsoleKey(_options.Folder, channel.PeerName) is not { } current
                    || !System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(current, known.Key))
                {
                    // the console's own key was taken away (or made anew) on the server: it is let go at its next request
                    return;
                }

                var sent = channel.Sent;
                try
                {
                    await Answer(channel, message, cancel);
                }
                catch (Exception e) when (e is not (IOException or LabProtocolException or OperationCanceledException or ObjectDisposedException or SocketException))
                {
                    Note($"console {ConsoleName(channel)}: a request ({message.Kind}) failed: {e.Message}");
                    if (channel.Sent == sent)
                    {
                        // it waits for one answer to each of its requests
                        await channel.SendAsync(new LabMessage(MessageKind.Note, new JsonObject { ["error"] = e.Message }), cancel);
                    }
                }
            }
        }
        catch (Exception e) when (e is IOException or LabProtocolException or OperationCanceledException or JsonException or SocketException)
        {
        }
    }

    // the newest set of programs in the folder of updates whose signatures are right (the server's updater puts them there)
    private void FindUpdate()
    {
        try
        {
            var root = UpdatesPath(_options.Folder);
            var previous = _update;
            _update = null;
            if (!Directory.Exists(root))
            {
                return;
            }

            foreach (var folder in Directory.EnumerateDirectories(root).Where(f => LabUpdates.ParseVersion(Path.GetFileName(f)) is not null)
                .OrderByDescending(f => LabUpdates.ParseVersion(Path.GetFileName(f))))
            {
                var json = Path.Combine(folder, UpdateManifest.ManifestName);
                var signature = Path.Combine(folder, UpdateManifest.SignatureName);
                if (File.Exists(json) && File.Exists(signature) && LabUpdates.Open(File.ReadAllBytes(json), File.ReadAllBytes(signature)) is { } manifest &&
                    manifest.Version == Path.GetFileName(folder))
                {
                    if (previous?.Manifest.Version != manifest.Version)
                    {
                        Note($"signed programs of {manifest.Version} are ready for the computers and the console");
                    }

                    _update = new AvailableUpdate(manifest, File.ReadAllBytes(json), File.ReadAllBytes(signature), folder);
                    return;
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    // a program of the set, read and checked against the signed manifest (null when missing or changed)
    private static LabMessage? Program(AvailableUpdate update, string name)
    {
        try
        {
            var path = Path.Combine(update.Folder, name);
            if (update.Manifest.File(name) is not { } file || !File.Exists(path))
            {
                return null;
            }

            var data = File.ReadAllBytes(path);
            if (!LabUpdates.Matches(file, data))
            {
                return null;
            }

            return new LabMessage(MessageKind.Update, new JsonObject
            {
                ["version"] = update.Manifest.Version,
                ["file"] = name,
                ["manifest"] = Convert.ToBase64String(update.Json),
                ["signature"] = Convert.ToBase64String(update.Signature),
            }, data);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private async Task SendUpdate(AgentEntry agent, CancellationToken cancel)
    {
        AvailableUpdate? update;
        lock (_gate)
        {
            update = _update;
        }

        if (update is not null && Program(update, UpdateManifest.Agent) is { } message)
        {
            await Send(agent, message, cancel);
        }
    }

    // what the console asks: the computers updated, the server updated (by its updater), or the console's program
    private LabMessage UpdateRequest(JsonObject header)
    {
        var what = header["what"]?.GetValue<string>() ?? "";
        var target = header["target"]?.GetValue<string>() ?? "*";
        AvailableUpdate? update;
        lock (_gate)
        {
            update = _update;
        }

        switch (what)
        {
            case "agents":
                var marked = 0;
                lock (_gate)
                {
                    foreach (var a in _agents.Values.Where(a => target == "*" || string.Equals(a.Name, target, StringComparison.OrdinalIgnoreCase)))
                    {
                        a.UpdateWanted = true;
                        a.UpdateSent = DateTime.MinValue;
                        marked++;
                    }
                }

                return new LabMessage(MessageKind.Note, new JsonObject { ["marked"] = marked, ["version"] = update?.Manifest.Version });
            case "hub":
                try
                {
                    // the updater of the server (systemd, as root) watches for this file, checks GitHub and installs
                    File.WriteAllText(UpdateRequestPath(_options.Folder), new JsonObject { ["time"] = _options.Now().ToString("o", CultureInfo.InvariantCulture) }.ToJsonString());
                    return new LabMessage(MessageKind.Note, new JsonObject { ["requested"] = true });
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    return new LabMessage(MessageKind.Note, new JsonObject { ["requested"] = false, ["error"] = e.Message });
                }

            case "console":
                return update is not null && Program(update, UpdateManifest.Console) is { } program
                    ? program
                    : new LabMessage(MessageKind.Note, new JsonObject { ["error"] = "the server has no newer console" });
            default:
                return new LabMessage(MessageKind.Note, new JsonObject { ["error"] = $"unknown request '{what}'" });
        }
    }

    // ---- the computers' own keys ----

    private byte[]? KeyOf(LabRole role, string name) => role switch
    {
        // the key offered to a computer counts from the moment it has it, should its confirmation get lost
        LabRole.Agent => LabNodes.Key(_options.Folder, name) ?? LabNodes.First(_options.Folder, name, _options.Now())?.Offered,
        LabRole.Console => LabKeys.ConsoleKey(_options.Folder, name),
        LabRole.Enroll => LabNodes.Key(_options.Folder, name) is null ? LabNodes.First(_options.Folder, name, _options.Now())?.First.Key : null,
        _ => null,
    };

    // gives a computer its own key: made here, kept by the computer first, valid only after it said so or used it
    private async Task Enrol(LabChannel channel, byte[] firstKey, string address, CancellationToken cancel)
    {
        channel.ReceiveLimit = 4096;
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        var name = channel.PeerName;
        async Task<bool> Said(string step) =>
            await channel.ReceiveAsync(timeout.Token) is { Kind: MessageKind.Enroll } m && m.Header["step"]?.GetValue<string>() == step;
        async Task Refuse(string code, string error)
        {
            AlertOf(name, address, code);
            Note($"enrolment of {name} from {address} refused: {error}");
            await channel.SendAsync(new LabMessage(MessageKind.Enroll, new JsonObject { ["step"] = "refused", ["code"] = code, ["error"] = error }), timeout.Token);
        }

        var asked = false;
        var first = false;
        try
        {
            if (!await Said("ask"))
            {
                return;
            }

            asked = true;
            lock (_gate)
            {
                first = _enrolments.Add(name);
            }

            if (!first)
            {
                await Refuse("busy", "another computer uses the same first key just now");
                return;
            }

            if (LabNodes.List(_options.Folder).Count >= MaxNodes)
            {
                await Refuse("full", $"the hub has {MaxNodes} computers");
                return;
            }

            if (LabNodes.First(_options.Folder, name, _options.Now()) is not { } open || !CryptographicOperations.FixedTimeEquals(open.First.Key, firstKey))
            {
                await Refuse("late", "the first key is not valid any more");
                return;
            }

            var key = RandomNumberGenerator.GetBytes(32);
            LabNodes.SetOffer(_options.Folder, open.First, key);
            var answer = LabEnrolment.Step("key");
            answer.Header["key"] = Convert.ToBase64String(key);
            await channel.SendAsync(answer, timeout.Token);
            if (!await Said("saved"))
            {
                return;
            }

            if (!LabNodes.Take(_options.Folder, name, key, _options.Now(), address))
            {
                await Refuse("late", "the first key is not valid any more");
                return;
            }

            Note($"{name} enrolled from {address} ({LabNodes.List(_options.Folder).Count} computers have their own key)");
            await channel.SendAsync(LabEnrolment.Step("done"), timeout.Token);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or LabProtocolException or OperationCanceledException or InvalidOperationException or SocketException)
        {
            if (asked && !cancel.IsCancellationRequested) // else it only asked whether its first key is valid
            {
                Note($"enrolment of {name} from {address} did not finish ({e.Message}); its first key stays valid");
            }
        }
        finally
        {
            if (first)
            {
                lock (_gate)
                {
                    _enrolments.Remove(name);
                }
            }
        }
    }

    // a refused enrolment for the console: the last one of each name, a hundred names at most
    private void AlertOf(string name, string address, string reason)
    {
        if (!LabNodes.IsName(name))
        {
            return;
        }

        lock (_gate)
        {
            if (_alerts.Count >= 100 && !_alerts.ContainsKey(name))
            {
                return;
            }

            _alerts[name] = new JsonObject
            {
                ["name"] = name,
                ["address"] = address,
                ["reason"] = reason,
                ["time"] = _options.Now().ToUniversalTime().ToString("o", CultureInfo.InvariantCulture),
                ["count"] = (_alerts.GetValueOrDefault(name)?["count"]?.GetValue<int>() ?? 0) + 1,
            };
        }
    }

    // for the console (under the gate): the enrolled computers, the ones without a key with the time their first key
    // is valid, and the refused enrolments
    private JsonObject NodesJson()
    {
        var nodes = LabNodes.List(_options.Folder);
        var first = LabNodes.FirstKeys(_options.Folder, _options.Now());
        var missing = _agents.Values.Where(a => !a.Uninstalled).Select(a => a.Name).Concat(first.Select(f => f.Name)).Distinct(StringComparer.OrdinalIgnoreCase)
            .Where(n => !nodes.Any(e => string.Equals(e.Name, n, StringComparison.OrdinalIgnoreCase))).Order(StringComparer.OrdinalIgnoreCase);
        return new JsonObject
        {
            ["list"] = new JsonArray([.. nodes.Select(n => (JsonNode?)new JsonObject
            {
                ["name"] = n.Name,
                ["enrolled"] = n.Enrolled.ToString("o", CultureInfo.InvariantCulture),
                ["address"] = n.Address,
            })]),
            ["missing"] = new JsonArray([.. missing.Select(n => (JsonNode?)new JsonObject
            {
                ["name"] = n,
                ["until"] = first.FirstOrDefault(f => string.Equals(f.Name, n, StringComparison.OrdinalIgnoreCase))?.Until.ToString("o", CultureInfo.InvariantCulture),
            })]),
            ["strangers"] = Interlocked.Read(ref _strangers),
            ["alerts"] = new JsonArray([.. _alerts.Values.OrderByDescending(a => a["time"]!.GetValue<string>(), StringComparer.Ordinal).Select(a => (JsonNode?)a.DeepClone())]),
        };
    }

    private JsonObject ReleaseNode(string name, string console)
    {
        if (!LabNodes.Release(_options.Folder, name))
        {
            return new JsonObject { ["error"] = "this computer has no key" };
        }

        Note($"console {console}: the key of {name} released");
        lock (_gate)
        {
            if (_agents.TryGetValue(name, out var agent))
            {
                agent.Channel?.Dispose();
            }
        }

        return new JsonObject { ["ok"] = true };
    }

    // ---- commands that need a confirmation ----

    // the computers the command would go to now, and a word with which the same console confirms it within two minutes
    private JsonObject Prepare(LabChannel channel, string command, JsonObject header)
    {
        var wanted = header["targets"] is JsonArray list ? [.. list.Select(t => t?.GetValue<string>() ?? "")]
            : new HashSet<string>([header["target"]?.GetValue<string>() ?? ""], StringComparer.OrdinalIgnoreCase);
        wanted = new HashSet<string>(wanted, StringComparer.OrdinalIgnoreCase);
        var uninstall = command == LabCommands.Uninstall;
        lock (_gate)
        {
            // an uninstall is for one computer at a time (never "*"), also one that is off: it is kept until it connects
            List<string> computers = [.. _agents.Values.Where(a => wanted.Contains(a.Name) || (!uninstall && wanted.Contains("*")))
                .Where(a => uninstall || a.Channel is not null).Select(a => a.Name).Order(StringComparer.OrdinalIgnoreCase)];
            if (computers.Count == 0 || (uninstall && computers.Count != 1))
            {
                return new JsonObject { ["computers"] = new JsonArray(), ["sent"] = 0 };
            }

            foreach (var old in _pending.Where(p => p.Value.Channel == channel || p.Value.Until < DateTime.UtcNow).Select(p => p.Key).ToList())
            {
                _pending.Remove(old);
            }

            var token = Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(16));
            _pending[token] = new PendingCommand(channel, command, computers, header["now"]?.GetValue<bool>() == true, header["force"]?.GetValue<bool>() == true, DateTime.UtcNow.AddMinutes(2));
            return new JsonObject { ["confirm"] = token, ["command"] = command, ["computers"] = new JsonArray([.. computers.Select(c => (JsonNode?)c)]), ["sent"] = 0 };
        }
    }

    private async Task<JsonObject> Confirmed(LabChannel channel, string token, CancellationToken cancel)
    {
        PendingCommand? order;
        lock (_gate)
        {
            if (!_pending.Remove(token, out order) || order.Channel != channel || order.Until < DateTime.UtcNow)
            {
                return new JsonObject { ["sent"] = 0, ["error"] = "nothing to confirm (it is valid for two minutes)" };
            }
        }

        var sent = 0;
        if (order.Command == LabCommands.Uninstall)
        {
            sent = await Leave(order.Computers, leaving: true, cancel);
        }
        else
        {
            foreach (var name in order.Computers)
            {
                if (_agents.TryGetValue(name, out var agent) && agent.Channel is not null)
                {
                    await Send(agent, new LabMessage(MessageKind.Command, new JsonObject { ["command"] = order.Command, ["now"] = order.Now, ["force"] = order.Force }), cancel);
                    sent++;
                }
            }
        }

        Note($"console {ConsoleName(channel)}: {order.Command} confirmed for {string.Join(", ", order.Computers)} – {sent} computers");
        return new JsonObject { ["sent"] = sent, ["command"] = order.Command };
    }

    // an uninstall asked for, or called off; a computer that is off gets it when it connects
    private async Task<int> Leave(IReadOnlyList<string> names, bool leaving, CancellationToken cancel)
    {
        List<AgentEntry> chosen;
        lock (_gate)
        {
            chosen = [.. _agents.Values.Where(a => names.Contains(a.Name, StringComparer.OrdinalIgnoreCase))];
            foreach (var a in chosen)
            {
                a.Leaving = leaving;
            }

            if (chosen.Count > 0)
            {
                SaveKnown();
            }
        }

        foreach (var a in chosen.Where(a => a.Channel is not null))
        {
            await Send(a, new LabMessage(MessageKind.Command, new JsonObject { ["command"] = leaving ? LabCommands.Uninstall : LabCommands.Stay }), cancel);
        }

        return chosen.Count;
    }

    // what the console asks of the server itself
    private JsonObject ServerRequest(string what, JsonObject header, string console)
    {
        try
        {
            switch (what)
            {
                case "status":
                    return ServerState();
                case "log":
                    var name = header["name"]?.GetValue<string>() ?? "hub";
                    var count = header["lines"]?.GetValue<int>() ?? 500;
                    return new JsonObject
                    {
                        ["name"] = name,
                        ["lines"] = new JsonArray([.. HubLog.Tail(name == "update" ? UpdatesPath(_options.Folder) : _options.Folder, name, count).Select(l => (JsonNode?)l)]),
                    };
                case "efficiency":
                    // what every computer and group did over the last days (1–60)
                    var days = Math.Clamp(header["days"]?.GetValue<double>() ?? 7, 0.04, EfficiencyLog.Days);
                    var lines = _efficiency.Since(_options.Now().AddDays(-days));
                    Dictionary<string, string> aliases;
                    lock (_gate)
                    {
                        aliases = new Dictionary<string, string>(_config.Aliases, StringComparer.OrdinalIgnoreCase);
                    }

                    var summary = EfficiencyLog.Summary(lines, n => aliases.GetValueOrDefault(n));
                    summary["days"] = days;
                    return summary;
                case "plan":
                    // a new plan of the learning rate from this version on: its highest rate and its rounds
                    var rate = header["rate"]?.GetValue<double>() ?? 1e-4;
                    var rounds = header["rounds"]?.GetValue<int>() ?? 600;
                    if (!(rate >= MinPlanRate && rate <= MaxPlanRate) || rounds is < 30 or > 3000)
                    {
                        return new JsonObject { ["error"] = $"a plan needs a rate of {MinPlanRate:0.#####}–{MaxPlanRate:0.####} and 30–3000 rounds" };
                    }

                    lock (_gate)
                    {
                        _state = _state with { PlanStart = _state.Step, PlanEnd = _state.Step + rounds, PlanRate = rate };
                        Save();
                    }

                    Note($"console {console}: a new plan of the learning – rate {rate:0.#####} over {rounds} rounds from version {_state.Step}");
                    return new JsonObject { ["ok"] = true, ["plan"] = Plan() };
                case "plan-auto":
                    // the steward on or off (on: every plan that ends is judged and the next one starts by itself)
                    lock (_gate)
                    {
                        _steward.On = header["on"]?.GetValue<bool>() ?? _steward.On;
                        _steward.Save(StewardPath);
                    }

                    Note($"console {console}: the automatic plan of the learning {(_steward.On ? "on" : "off")}");
                    return new JsonObject { ["ok"] = true, ["plan"] = Plan() };
                case "diagnoses":
                    // the last diagnosis of every computer (or of one), as they came
                    return Diagnoses(header["computer"]?.GetValue<string>());
                case "node-release":
                    return ReleaseNode(header["name"]?.GetValue<string>() ?? "", console);
                case "node-alerts-seen":
                    lock (_gate)
                    {
                        _alerts.Clear();
                        Interlocked.Exchange(ref _strangers, 0);
                    }

                    return new JsonObject { ["ok"] = true };
                case "restart":
                    RestartAsked = true;
                    Note($"console {console}: restart of the hub");
                    return new JsonObject { ["ok"] = true };
                case "model":
                    // the updater (root) takes the learning file of the newest signed release, checks it and leaves it
                    // for the hub, which starts from it (the model before is kept beside it)
                    File.WriteAllText(UpdateRequestPath(_options.Folder), new JsonObject
                    {
                        ["time"] = _options.Now().ToString("o", CultureInfo.InvariantCulture),
                        ["model"] = true,
                        ["console"] = console,
                    }.ToJsonString());
                    Note($"console {console}: the model of the classroom from the learning file of the newest release");
                    return new JsonObject { ["requested"] = true };
                default:
                    return new JsonObject { ["error"] = $"unknown request '{what}'" };
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return new JsonObject { ["error"] = e.Message };
        }
    }

    private string DiagnosesFolder => Path.Combine(_options.Folder, "diagnoses");

    // the file of a computer's last diagnosis: its name only of safe characters (a name comes from the computer)
    private string DiagnosisPath(string computer) =>
        Path.Combine(DiagnosesFolder, new string([.. computer.Select(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' ? c : '_')]) + ".json");

    // the last diagnosis of a computer, kept on the server (also across its restarts) until the next one replaces it
    private void KeepDiagnosis(string computer, JsonObject report)
    {
        try
        {
            Directory.CreateDirectory(DiagnosesFolder);
            var entry = new JsonObject
            {
                ["computer"] = computer,
                ["received"] = _options.Now().ToString("o", CultureInfo.InvariantCulture),
                ["report"] = report.DeepClone(),
            };
            var path = DiagnosisPath(computer);
            File.WriteAllText(path + ".new", entry.ToJsonString());
            File.Move(path + ".new", path, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Note($"diagnosis of {computer} not kept: {e.Message}");
        }
    }

    private JsonObject Diagnoses(string? computer)
    {
        var list = new JsonArray();
        if (Directory.Exists(DiagnosesFolder))
        {
            var files = computer is { Length: > 0 } ? [DiagnosisPath(computer)] : Directory.GetFiles(DiagnosesFolder, "*.json");
            foreach (var file in files.Where(File.Exists))
            {
                try
                {
                    if (JsonNode.Parse(File.ReadAllText(file)) is JsonObject entry)
                    {
                        list.Add((JsonNode)entry);
                    }
                }
                catch (JsonException)
                {
                    // a damaged file: the next diagnosis writes it again
                }
            }
        }

        return new JsonObject { ["diagnoses"] = list };
    }

    // the end of a plan: the steward judges it by the tests and starts the next one (when it is on)
    private void Steer(DateTime now)
    {
        if (!_steward.On || _state.Step < _state.PlanEnd)
        {
            return;
        }

        var tests = _tests.Select(PlanTest.From).OfType<PlanTest>().ToList();
        var decision = LearningSteward.Next(_state.PlanRate, (int)Math.Round(_state.PlanEnd - _state.PlanStart), (int)Math.Round(_state.PlanStart), _state.Step, tests, _steward.Plateaus);
        if (decision.FromAverage)
        {
            // the average of the model read better: the next plan starts from it
            var average = _models.Average();
            foreach (var (target, source) in TensorPack.Tensors(_weights).Zip(TensorPack.Tensors(average)))
            {
                source.Values.CopyTo(target.Values, 0);
            }
        }

        _state = _state with { PlanStart = _state.Step, PlanEnd = _state.Step + decision.Rounds, PlanRate = decision.Rate };
        _steward.Plateaus = decision.Plateaus;
        _steward.Last = decision.ToJson(now, _state.Step);
        try
        {
            Save();
            _steward.Save(StewardPath);
            File.AppendAllText(Path.Combine(_options.Folder, "plans.jsonl"), _steward.Last.ToJsonString() + "\n");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Note($"the steward's plan was not saved: {e.Message}");
        }

        Note($"the steward: {decision.Kind} – {decision.Reason}; a new plan of rate {decision.Rate:0.#######} over {decision.Rounds} rounds from version {_state.Step}"
             + (decision.FromAverage ? ", from the average of the model" : ""));
    }

    /// <summary>The least and the most highest rate a plan of the learning may have.</summary>
    public const double MinPlanRate = 1e-5;

    public const double MaxPlanRate = 1e-3;

    // the plan of the learning rate: rounds done of all, the highest rate, the rate now and whether it has ended
    // (then the learning goes on at the lowest rate, 2 % – it hardly changes the model any more)
    private JsonObject Plan()
    {
        var rounds = _state.PlanEnd - _state.PlanStart;
        var done = _state.Step - _state.PlanStart;
        return new JsonObject
        {
            ["rounds"] = Math.Round(rounds),
            ["done"] = Math.Round(done),
            ["left"] = Math.Max(0, Math.Round(rounds - done)),
            ["rate"] = _state.PlanRate,
            ["now"] = RateNow(),
            ["ended"] = done >= rounds,
            ["auto"] = _steward.On,
            ["last_decision"] = _steward.Last?.DeepClone(),
        };
    }

    // the rate of the next round: down the cosine of the plan, never below 2 % of its highest
    private double RateNow()
    {
        var phase = Math.Clamp((_state.Step - _state.PlanStart) / Math.Max(1, _state.PlanEnd - _state.PlanStart), 0, 1);
        return _state.PlanRate * (0.02 + 0.98 * 0.5 * (1 + Math.Cos(Math.PI * phase)));
    }

    /// <summary>What the server is like now: program, time, model, disk, memory, fonts, the updater's last result.</summary>
    public JsonObject ServerState()
    {
        var now = _options.Now();
        var folder = Path.GetFullPath(_options.Folder);
        JsonObject? disk = null;
        try
        {
            var drive = new DriveInfo(folder);
            disk = new JsonObject { ["free_mb"] = drive.AvailableFreeSpace / (1024 * 1024), ["total_mb"] = drive.TotalSize / (1024 * 1024) };
        }
        catch (Exception e) when (e is IOException or ArgumentException or UnauthorizedAccessException)
        {
        }

        var lastUpdate = Written(UpdateResultPath(folder));
        var lastCheck = Written(UpdateCheckPath(folder));
        var model = ModelPath(folder);
        lock (_gate)
        {
            return new JsonObject
            {
                ["hub_version"] = LabUpdates.Version,
                ["system"] = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
                ["started"] = _started.ToString("o", CultureInfo.InvariantCulture),
                ["now"] = DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture),
                ["uptime_minutes"] = Math.Round((now - _started).TotalMinutes),
                ["model"] = new JsonObject
                {
                    ["version"] = _state.Step,
                    ["minutes"] = Math.Round(_state.Minutes),
                    ["rate"] = _state.PlanRate,
                    ["plan_rounds"] = Math.Round(_state.PlanEnd - _state.PlanStart),
                    ["plan_done"] = Math.Round(_state.Step - _state.PlanStart),
                    ["source"] = _options.ModelSource,
                    ["file_mb"] = File.Exists(model) ? Math.Round(new FileInfo(model).Length / 1048576.0, 1) : null,
                    ["best"] = _models.Best,
                },
                ["disk"] = disk,
                ["memory_mb"] = Environment.WorkingSet / (1024 * 1024),
                ["processors"] = Environment.ProcessorCount,
                ["fonts"] = _fontFiles.Value,
                ["update_waiting"] = File.Exists(UpdateRequestPath(folder)),
                ["last_update"] = lastUpdate,
                ["last_check"] = lastCheck,
            };
        }
    }

    // what the updater or the daily look wrote, or null
    private static JsonNode? Written(string path)
    {
        try
        {
            return File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private int CountFonts()
    {
        var count = 0;
        foreach (var dir in _options.Fonts ?? [])
        {
            try
            {
                if (Directory.Exists(dir))
                {
                    count += Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
                        .Count(f => f.EndsWith(".ttf", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".otf", StringComparison.OrdinalIgnoreCase));
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }

        return count;
    }

    private bool InTest(AgentEntry agent, DateTime now) => _test is { } t && now < t.Until && t.Includes(agent.Name);

    // the test mode from the console: the chosen computers learn now (also outside the time of learning) with the
    // chosen load, for a few minutes; what they learn is kept. A new choice while it runs changes the load at once
    // (with "keep_time" the end stays). "test-stop" ends it gently: a round that runs is finished and used.
    private async Task Test(LabChannel channel, JsonObject header, CancellationToken cancel)
    {
        var console = ConsoleName(channel);
        var now = _options.Now();
        List<AgentEntry> affected;
        JsonObject answer;
        lock (_gate)
        {
            var before = _test;
            if (header["what"]!.GetValue<string>() == "test-stop")
            {
                _test = null;
                // their own settings again; a computer in a round finishes it (its part is used), then it waits
                affected = [.. _agents.Values.Where(a => a.Channel is not null && before is not null && before.Includes(a.Name))];
                Note($"console {console} stopped the test (the round that runs is finished)");
                answer = new JsonObject { ["stopped"] = before is not null };
            }
            else
            {
                var minutes = Math.Clamp(header["minutes"]?.GetValue<double>() ?? 20, 0.1, 240);
                HashSet<string>? computers = header["computers"] is JsonArray list
                    ? new HashSet<string>(list.Select(n => n?.GetValue<string>() ?? "").Where(n => _agents.ContainsKey(n)), StringComparer.OrdinalIgnoreCase)
                    : null;
                if (computers is { Count: 0 })
                {
                    answer = new JsonObject { ["error"] = "no known computer was chosen" };
                    affected = [];
                }
                else
                {
                    var keep = before is not null && header["keep_time"]?.GetValue<bool>() == true;
                    _test = new TestRun(keep ? before!.Started : now, keep ? before!.Until : now.AddMinutes(minutes), computers,
                        Math.Clamp(header["duty"]?.GetValue<double>() ?? 0.5, 0.05, 1), Math.Clamp(header["cores"]?.GetValue<double>() ?? 0.5, 0.05, 1),
                        header["eco"]?.GetValue<bool>() ?? true, console);
                    affected = [.. _agents.Values.Where(a => a.Channel is not null && ((before?.Includes(a.Name) ?? false) || _test.Includes(a.Name)))];
                    Note($"console {console} {(keep ? "changed the test (until " + _test.Until.ToString("HH:mm", CultureInfo.InvariantCulture) + ")" : before is not null ? "started the test anew for " + minutes.ToString("0", CultureInfo.InvariantCulture) + " min" : "started a test of " + minutes.ToString("0", CultureInfo.InvariantCulture) + " min")} on {(computers is null ? "all computers" : string.Join(", ", computers.Order(StringComparer.OrdinalIgnoreCase)))}: " +
                         $"{_test.Duty:P0} of the time on {_test.Cores:P0} of the cores, efficiency mode {(_test.Eco ? "on" : "off")}");
                    answer = new JsonObject { ["test"] = _test.ToJson(), ["computers"] = affected.Count(a => _test.Includes(a.Name)) };
                }
            }
        }

        await channel.SendAsync(new LabMessage(MessageKind.Server, answer), cancel);
        foreach (var a in affected)
        {
            await Send(a, new LabMessage(MessageKind.Settings, Settings(a)), cancel);
        }

    }

    private void Note(string text) => _options.Log?.Invoke(text);

    private static string ConsoleName(LabChannel channel) => channel.PeerName.StartsWith('@') ? channel.PeerName[1..] : "(main key)";

    private static string Shorten(string text) => text.Length <= 300 ? text : text[..300] + "…";

    private async Task WakeQuietly(string mac, CancellationToken cancel)
    {
        try
        {
            await _options.Wake(mac, cancel);
        }
        catch (Exception e) when (e is SocketException or ArgumentException or IOException)
        {
        }
    }

    // the computers the hub has met (name, MAC, address) and the ones it woke, kept across restarts of the hub
    private void LoadKnown()
    {
        var path = Path.Combine(_options.Folder, "computers.json");
        JsonObject? json = null;
        try
        {
            json = File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : null;
        }
        catch (Exception e) when (e is JsonException or IOException)
        {
            Note($"the list of computers cannot be read ({e.Message}): they come onto it again as they connect");
        }

        foreach (var item in (json?["computers"] as JsonArray)?.OfType<JsonObject>() ?? [])
        {
            if (LabReports.TextOf(item["name"]) is not { Length: > 0 } name)
            {
                continue;
            }

            _agents[name] = new AgentEntry(name)
            {
                Mac = LabReports.Card(LabReports.TextOf(item["mac"])),
                Address = LabReports.TextOf(item["address"]) ?? "",
                State = "gone",
                Inventory = item["inventory"] is JsonObject inventory ? LabReports.Inventory(inventory) : null,
                Leaving = LabReports.FlagOf(item["leaving"]) ?? false,
                Uninstalled = LabReports.FlagOf(item["uninstalled"]) ?? false,
            };
        }

        foreach (var name in (json?["woken"] as JsonArray)?.Select(LabReports.TextOf).OfType<string>() ?? [])
        {
            _woken.Add(name);
        }
    }

    private void SaveKnown()
    {
        try
        {
            var json = new JsonObject
            {
                ["computers"] = new JsonArray([.. _agents.Values.Select(a => (JsonNode?)new JsonObject
                {
                    ["name"] = a.Name,
                    ["mac"] = a.Mac,
                    ["address"] = a.Address,
                    ["inventory"] = a.Inventory?.DeepClone(),
                    ["leaving"] = a.Leaving ? true : null,
                    ["uninstalled"] = a.Uninstalled ? true : null,
                })]),
                ["woken"] = new JsonArray([.. _woken.Select(n => (JsonNode?)n)]),
            };
            File.WriteAllText(Path.Combine(_options.Folder, "computers.json"), json.ToJsonString());
        }
        catch (IOException)
        {
        }
    }

    // the test sets of the hub, drawn once (fonts it learns from, and Caladea when the server has it, never learned)
    private (OcrNetwork Network, List<TrainingLine> Known, List<TrainingLine> Unseen)? MakeTester()
    {
        var faces = LineArtist.FindFonts(_options.Fonts ?? [], _weights.Shape.Charset, ["Math", "Display", "Unifont", "Symbol"]);
        if (faces.Count == 0)
        {
            return null;
        }

        var unseenFaces = faces.Where(f => f.Name.Contains("Caladea", StringComparison.OrdinalIgnoreCase)).ToList();
        var knownFaces = faces.Except(unseenFaces).ToList();
        List<TrainingLine> Draw(List<Iris.Vision.Fonts.FontFace> list, int seed, int count)
        {
            var lines = new List<TrainingLine>();
            if (list.Count == 0)
            {
                return lines;
            }

            var artist = new LineArtist(list);
            var texts = new LineTexts(_weights.Shape, _sentences, seed);
            var random = new Random(seed);
            while (lines.Count < count)
            {
                if (artist.Line(texts.Next(), _weights.Shape, random) is { } line)
                {
                    lines.Add(line);
                }
            }

            return lines;
        }

        return (new OcrNetwork(new OcrWeights(_weights.Shape)) { Threads = Math.Max(1, Environment.ProcessorCount / 2) },
            Draw(knownFaces.Count > 0 ? knownFaces : faces, 7777, _options.TestLines), Draw(unseenFaces, 8888, _options.TestLines / 2));
    }

    private void Test(OcrWeights weights, int version)
    {
        try
        {
            if (_tester.Value is not { } tester)
            {
                return;
            }

            lock (tester.Network)
            {
                foreach (var (target, source) in TensorPack.Tensors(tester.Network.Weights).Zip(TensorPack.Tensors(weights)))
                {
                    source.Values.CopyTo(target.Values, 0);
                }

                var time = _options.Now();
                var cer = Math.Round(OcrTrainer.Cer(tester.Network, tester.Known), 2);
                double? cerUnseen = tester.Unseen.Count > 0 ? Math.Round(OcrTrainer.Cer(tester.Network, tester.Unseen), 2) : null;
                var best = _models.Offer(weights, version, "model", cer, cerUnseen, time);

                // the average of the last versions, read the same way
                var average = _models.Average();
                foreach (var (target, source) in TensorPack.Tensors(tester.Network.Weights).Zip(TensorPack.Tensors(average)))
                {
                    source.Values.CopyTo(target.Values, 0);
                }

                var averageCer = Math.Round(OcrTrainer.Cer(tester.Network, tester.Known), 2);
                double? averageUnseen = tester.Unseen.Count > 0 ? Math.Round(OcrTrainer.Cer(tester.Network, tester.Unseen), 2) : null;
                best |= _models.Offer(average, version, "average", averageCer, averageUnseen, time);
                var entry = new JsonObject
                {
                    ["version"] = version,
                    ["time"] = time.ToString("o", CultureInfo.InvariantCulture),
                    ["cer"] = cer,
                    ["cer_unseen"] = cerUnseen,
                    ["average_cer"] = averageCer,
                    ["average_cer_unseen"] = averageUnseen,
                };
                lock (_gate)
                {
                    _tests.Add(entry);
                }

                Note($"test of model version {version}: CER {cer} %" + (cerUnseen is { } u ? $", unseen font {u} %" : "") +
                     $"; the average {averageCer} %" + (averageUnseen is { } au ? $", unseen font {au} %" : "") + (best ? " – the best so far is kept" : ""));

                File.AppendAllText(Path.Combine(_options.Folder, "tests.jsonl"), entry.ToJsonString() + "\n");
            }
        }
        catch (Exception e) when (e is IOException or InvalidOperationException or ArgumentException)
        {
            Note($"the test of model version {version} failed: {e.Message}");
        }
    }

    // ------------------------------------------------------------------ the schedules of learning

    // what applies to a computer now (its group may change with its model or by hand)
    private SchedulePlan PlanOf(AgentEntry agent, DateTime now) => PlanFor("c:" + agent.Name, agent.Name, _config.GroupOf(agent.Name, Model(agent)), now);

    private SchedulePlan PlanFor(string key, string? computer, string? group, DateTime now) => Cached(key, computer, group, now).Plan;

    // the plan of a computer ("c:…"), a group ("g:…") or all ("*"), made again only when it no longer holds: at its next
    // change (or of its period), after a change of the schedules, of its group, or when the clock went back by hours
    // (an hour back at the end of summer time keeps the plan – no learning twice in the repeated hour)
    private CachedPlan Cached(string key, string? computer, string? group, DateTime now)
    {
        group = string.IsNullOrEmpty(group) ? null : group;
        lock (_plansGate)
        {
            if (_plans.TryGetValue(key, out var cached) && cached.Version == _schedules.Version && string.Equals(cached.Group, group, StringComparison.OrdinalIgnoreCase) &&
                now >= cached.At.AddHours(-2) && (cached.Plan.ValidUntil is not { } valid || now < valid))
            {
                return cached;
            }

            var fresh = new CachedPlan(_schedules.Version, group, now, _schedules.Plan(computer, group, now));
            _plans[key] = fresh;
            return fresh;
        }
    }

    // the old form of the schedule (from, until, weekends) that consoles before 0.6.1 show: the hub's own times while
    // "Pracovný týždeň" applies without a period, otherwise the next start and end ("00:00"–"00:00" = always)
    private JsonObject Legacy(string key, string? computer, string? group, DateTime now)
    {
        var cached = Cached(key, computer, group, now);
        lock (_plansGate)
        {
            if (cached.Legacy is null)
            {
                var plan = cached.Plan;
                if (plan.Schedule.Id == WeeklySchedule.School && plan.Period is null)
                {
                    cached.Legacy = _options.Schedule.ToJson();
                }
                else
                {
                    var after = plan.Next is { } next ? _schedules.NextChange(computer, string.IsNullOrEmpty(group) ? null : group, next) : null;
                    var (from, until) = plan.Open ? (after, plan.Next) : (plan.Next, after);
                    string Clock(DateTime? time) => time is { } t ? t.ToString("HH:mm", CultureInfo.InvariantCulture) : plan.Open ? "00:00" : "--:--";
                    cached.Legacy = new JsonObject { ["from"] = Clock(from), ["until"] = Clock(until), ["weekends"] = plan.Open && plan.Next is null };
                }
            }

            return (JsonObject)cached.Legacy.DeepClone();
        }
    }

    // the schedules for the console: the list, the normal choices, the periods, and what applies to all and to each group
    private JsonObject SchedulesJson(DateTime now)
    {
        JsonObject json;
        List<string> groups;
        lock (_plansGate)
        {
            json = _schedules.ToJson(now);
            groups = [.. _schedules.NormalGroups.Keys];
        }

        groups.AddRange(_agents.Values.Select(a => _config.GroupOf(a.Name, Model(a))).Where(g => g.Length > 0));
        json["all"] = LabSchedules.PlanJson(PlanFor("*", null, null, now));
        json["groups"] = new JsonObject(groups.Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase)
            .Select(g => KeyValuePair.Create(g, (JsonNode?)LabSchedules.PlanJson(PlanFor("g:" + g, null, g, now)))));
        return json;
    }

    // a change of the schedules from the console: checked, saved, written into the log with the console's name
    internal JsonObject SchedulesRequest(JsonObject header, string console)
    {
        var now = _options.Now();
        if (header["action"] is null)
        {
            return new JsonObject { ["schedules"] = SchedulesJson(now) };
        }

        ScheduleChange change;
        lock (_plansGate)
        {
            change = _schedules.Apply(header, console, now, name => _agents.ContainsKey(name));
            if (change.Ok && !SaveSchedules())
            {
                change.Answer["warning"] = "not saved";
            }
        }

        Note(change.Ok ? $"console {console}: {change.Log}" : $"console {console}: a change of the schedules was refused – {change.Log}");
        change.Answer["schedules"] = SchedulesJson(now);
        return change.Answer;
    }

    // inside the lock of the plans
    private bool SaveSchedules()
    {
        try
        {
            _schedules.Save(SchedulesPath);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Note($"the schedules were not saved: {e.Message}");
            return false;
        }
    }

    private void DropPastPeriods(DateTime now)
    {
        lock (_plansGate)
        {
            if (_schedules.DropPast(now))
            {
                SaveSchedules();
            }
        }
    }

    private static string Names(IEnumerable<AgentEntry> agents) => string.Join(", ", agents.Select(a => a.Name).Order(StringComparer.OrdinalIgnoreCase));

    // what begins for these computers: the schedules and periods by name (for the log)
    private string Labels(IEnumerable<AgentEntry> agents, DateTime now) => string.Join("; ", agents.Select(a => PlanOf(a, now))
        .Select(p => p.Period is { } period ? $"period \"{period.Name}\", {p.Schedule.Name}" : $"schedule \"{p.Schedule.Name}\"")
        .Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal));

    // what every computer gets unless the console set something else
    private JsonObject Defaults() => new()
    {
        ["duty"] = _options.Duty,
        ["cores"] = _options.CoreShare,
        ["moving"] = false,
        ["duty_max"] = 1.0,
        ["cores_max"] = 1.0,
        ["eco"] = _options.Eco,
        ["hot"] = 90.0,
        ["learn"] = true,
        ["wake"] = _options.AutoWake,
    };

    private static string? Model(AgentEntry agent) => LabReports.TextOf(agent.Inventory?["model"]) is { Length: > 0 } model ? model : null;

    private JsonObject SettingsOf(AgentEntry agent) => _config.Effective(Defaults(), agent.Name, Model(agent));

    private bool Switch(AgentEntry agent, string name) => SettingsOf(agent)[name]?.GetValue<bool>() ?? true;

    // the settings message of a computer: its own settings, the batch and the schedule
    private JsonObject Settings(AgentEntry agent)
    {
        var settings = SettingsOf(agent);
        if (_test is { } test && InTest(agent, _options.Now()))
        {
            // the test mode: the load the console chose, for the time of the test
            settings["duty"] = test.Duty;
            settings["cores"] = test.Cores;
            settings["moving"] = false;
            settings["eco"] = test.Eco;
            settings["learn"] = true;
        }

        settings["batch"] = _options.BatchSize;
        settings["schedule"] = Legacy("c:" + agent.Name, agent.Name, _config.GroupOf(agent.Name, Model(agent)), _options.Now());
        return settings;
    }

    private JsonObject ConfigJson()
    {
        var json = _config.ToJson();
        json["defaults"] = Defaults();
        return json;
    }

    // a change from the console: saved, and every connected computer gets its settings again
    private async Task Configure(JsonObject change, CancellationToken cancel)
    {
        List<AgentEntry> connected;
        lock (_gate)
        {
            if (change["forget"]?["computer"]?.GetValue<string>() is { Length: > 0 } forget)
            {
                // a computer that is not connected leaves the list with its name, group and own settings (its
                // history stays); a connected one is kept
                if (!_agents.TryGetValue(forget, out var gone) || gone.Channel is not null || !_agents.TryRemove(forget, out _))
                {
                    return;
                }

                _woken.Remove(forget);
                SaveKnown();
                _config.Forget(forget);
                lock (_plansGate)
                {
                    if (_schedules.Forget(forget))
                    {
                        SaveSchedules();
                    }
                }
            }
            else if (!_config.Apply(change))
            {
                return;
            }

            try
            {
                _config.Save(ConfigPath);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }

            connected = [.. _agents.Values.Where(a => a.Channel is not null)];
        }

        foreach (var a in connected)
        {
            await Send(a, new LabMessage(MessageKind.Settings, Settings(a)), cancel);
        }
    }

    // never waits for the computer: what it gets goes out behind its own back (see LabOutbox)
    private static Task Send(AgentEntry agent, LabMessage message, CancellationToken cancel)
    {
        if (!cancel.IsCancellationRequested)
        {
            agent.Outbox?.Add(message);
        }

        return Task.CompletedTask;
    }

    private sealed record PendingCommand(LabChannel Channel, string Command, IReadOnlyList<string> Computers, bool Now, bool Force, DateTime Until);

    private sealed class AgentEntry(string name)
    {
        public string Name { get; } = name;

        public LabChannel? Channel { get; set; }

        /// <summary>Which of all connections its newest one is, in the order they came.</summary>
        public long Came { get; set; }

        /// <summary>What goes out to it, while it is connected.</summary>
        public LabOutbox? Outbox { get; set; }

        /// <summary>How often it may connect: ten times at once, then every half a minute.</summary>
        public Allowance Connects { get; } = new(10, 1 / 30.0);

        /// <summary>While not connected: whether the computer is on (null: not looked at yet).</summary>
        public bool? On { get; set; }

        public bool Looking { get; set; }

        public DateTime Looked { get; set; } = DateTime.MinValue;

        public string Address { get; set; } = "";

        public string? Mac { get; set; }

        /// <summary>A card it told that is not the one the server sees at its address.</summary>
        public string? OtherMac { get; set; }

        public DateTime Seen { get; set; }

        /// <summary>idle, learning, waiting (outside the schedule), gone.</summary>
        public string State { get; set; } = "idle";

        public JsonObject? Status { get; set; }

        public int Rounds { get; set; }

        public long Lines { get; set; }

        /// <summary>The version of its program (null: an agent too old to be updated by the hub).</summary>
        public string? Version { get; set; }

        public DateTime UpdateSent { get; set; } = DateTime.MinValue;

        public bool UpdateWanted { get; set; }

        /// <summary>What the computer is (from its firmware), as it last told.</summary>
        public JsonObject? Inventory { get; set; }

        /// <summary>Asked to uninstall itself; a computer that is off gets the command when it connects.</summary>
        public bool Leaving { get; set; }

        /// <summary>It said it removes itself (until it connects again, e.g. installed anew).</summary>
        public bool Uninstalled { get; set; }

        /// <summary>Whether its time of learning was on at the last step (null: not looked at yet since the hub started).</summary>
        public bool? WasOpen { get; set; }

        /// <summary>When the hub woke it at the start of its time of learning, and sent the last magic packet.</summary>
        public DateTime WakeStarted { get; set; }

        public DateTime LastWake { get; set; }

        /// <summary>Whether the hub already told if it came after being woken.</summary>
        public bool WakeReported { get; set; } = true;
    }

    // a plan of the schedules with the moment it was made (it holds until its state, schedule or period changes)
    private sealed class CachedPlan(int version, string? group, DateTime at, SchedulePlan plan)
    {
        public int Version { get; } = version;

        public string? Group { get; } = group;

        public DateTime At { get; } = at;

        public SchedulePlan Plan { get; } = plan;

        public JsonObject? Legacy { get; set; }
    }

    private sealed record TestRun(DateTime Started, DateTime Until, HashSet<string>? Computers, double Duty, double Cores, bool Eco, string Console)
    {
        public bool Includes(string name) => Computers is null || Computers.Contains(name);

        public JsonObject ToJson() => new()
        {
            ["started"] = Started.ToString("o", CultureInfo.InvariantCulture),
            ["until"] = Until.ToString("o", CultureInfo.InvariantCulture),
            ["computers"] = Computers is null ? null : new JsonArray([.. Computers.Order(StringComparer.OrdinalIgnoreCase).Select(c => (JsonNode?)c)]),
            ["duty"] = Duty,
            ["cores"] = Cores,
            ["eco"] = Eco,
            ["console"] = Console,
        };
    }

    private sealed record AvailableUpdate(UpdateManifest Manifest, byte[] Json, byte[] Signature, string Folder);

    private sealed class Round(int number, DateTime deadline, double rate, (JsonArray Layout, byte[] Data) pack, RoundParts parts)
    {
        public int Number { get; } = number;

        public DateTime Deadline { get; } = deadline;

        public double Rate { get; } = rate;

        public (JsonArray Layout, byte[] Data) Pack { get; } = pack;

        public RoundParts Parts { get; } = parts;

        public HashSet<string> Participants { get; } = new(StringComparer.OrdinalIgnoreCase);

        public HashSet<string> Done { get; } = new(StringComparer.OrdinalIgnoreCase);

        public List<double> Losses { get; } = [];
    }
}

/// <summary>The only commands an agent carries out – nothing else, never a program or a script.</summary>
public static class LabCommands
{
    public const string Pause = "pause";
    public const string Resume = "resume";
    public const string Shutdown = "shutdown";
    public const string Restart = "restart";

    /// <summary>The agent finishes its round, then removes itself: the service, its program, settings and key.</summary>
    public const string Uninstall = "uninstall";

    /// <summary>An uninstall asked for is called off (while the agent is still finishing its round).</summary>
    public const string Stay = "stay";

    /// <summary>The agent sends its diagnosis (agents from 0.5.3; older ones let it pass).</summary>
    public const string Diagnose = "diagnose";

    /// <summary>The commands a hub carries out only after the console confirmed for which computers they are.</summary>
    public static readonly IReadOnlySet<string> Confirmed = new HashSet<string>(StringComparer.Ordinal) { Shutdown, Restart, Uninstall };

    public static readonly IReadOnlySet<string> All = new HashSet<string>(StringComparer.Ordinal) { Pause, Resume, Shutdown, Restart, Uninstall, Stay, Diagnose };
}
