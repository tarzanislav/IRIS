using System.Globalization;
using System.Net.Sockets;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>A command the hub has prepared: the computers it is for and the word that confirms it.</summary>
public sealed record LabConfirmation(string Token, IReadOnlyList<string> Computers);

/// <summary>
/// The console's connection to the hub (with the console key): what the hub knows now, the history of a span, and
/// the fixed commands for one computer or all of them. One request at a time.
/// </summary>
public sealed class LabConsoleClient : IDisposable
{
    private readonly TcpClient _client;
    private readonly LabChannel _channel;
    private readonly SemaphoreSlim _gate = new(1, 1);

    private LabConsoleClient(TcpClient client, LabChannel channel) => (_client, _channel) = (client, channel);

    public static Task<LabConsoleClient> ConnectAsync(string hub, int port, byte[] key, CancellationToken cancel) =>
        ConnectAsync(hub, port, key, LabKeys.HelloName(null), cancel);

    /// <summary>Connects with a key; <paramref name="name"/> is <see cref="LabKeys.HelloName"/> of the key file.</summary>
    public static async Task<LabConsoleClient> ConnectAsync(string hub, int port, byte[] key, string name, CancellationToken cancel)
    {
        var client = new TcpClient { NoDelay = true };
        try
        {
            await client.ConnectAsync(hub, port, cancel);
            var channel = await LabChannel.ConnectAsync(client.GetStream(), LabRole.Console, name, key, cancel);
            return new LabConsoleClient(client, channel);
        }
        catch
        {
            client.Dispose();
            throw;
        }
    }

    public Task<JsonObject> SnapshotAsync(CancellationToken cancel) => Ask(new LabMessage(MessageKind.Snapshot, []), cancel);

    public Task<JsonObject> HistoryAsync(DateTime from, DateTime to, string? agent, int bucketMinutes, CancellationToken cancel) =>
        Ask(new LabMessage(MessageKind.History, new JsonObject
        {
            ["from"] = from.ToString("s", CultureInfo.InvariantCulture),
            ["to"] = to.ToString("s", CultureInfo.InvariantCulture),
            ["agent"] = agent,
            ["bucket"] = bucketMinutes,
        }), cancel);

    /// <summary>What the hub finds in the network (it takes some seconds).</summary>
    public async Task<JsonObject> ScanAsync(CancellationToken cancel) => await Ask(new LabMessage(MessageKind.Scan, []), cancel);

    /// <summary>Wakes a computer of the classroom ("*" = all that are off) or any card ("mac:AA-BB-…"); returns how many.</summary>
    public Task<int> WakeAsync(string target, CancellationToken cancel) => CommandAsync(target, "wake", cancel);

    /// <summary>
    /// Sends one of <see cref="LabCommands"/> to a computer ("*" = all); returns to how many it went. The ones that
    /// need a confirmation (<see cref="LabCommands.Confirmed"/>) go only by <see cref="PrepareAsync"/> and
    /// <see cref="ConfirmAsync"/>.
    /// </summary>
    public async Task<int> CommandAsync(string target, string command, CancellationToken cancel)
    {
        if (LabCommands.Confirmed.Contains(command))
        {
            throw new ArgumentException($"{command} needs a confirmation");
        }

        var answer = await Ask(new LabMessage(MessageKind.Command, new JsonObject { ["target"] = target, ["command"] = command }), cancel);
        return answer["sent"]?.GetValue<int>() ?? 0;
    }

    /// <summary>
    /// The first half of a shutdown, restart or uninstall: for which computers the hub would carry it out now. Nothing
    /// happens until <see cref="ConfirmAsync"/> – with no computers there is nothing to confirm.
    /// </summary>
    public async Task<LabConfirmation> PrepareAsync(IEnumerable<string> targets, string command, CancellationToken cancel, bool now = false, bool force = false)
    {
        var answer = await Ask(new LabMessage(MessageKind.Command, new JsonObject
        {
            ["targets"] = new JsonArray([.. targets.Select(t => (JsonNode?)t)]),
            ["command"] = command,
            ["now"] = now,
            ["force"] = force,
        }), cancel);
        return new LabConfirmation(answer["confirm"]?.GetValue<string>() ?? "", [.. answer["computers"]?.AsArray().Select(c => c?.GetValue<string>() ?? "") ?? []]);
    }

    /// <summary>Confirms what was prepared (within two minutes, once); returns to how many computers it went.</summary>
    public async Task<int> ConfirmAsync(LabConfirmation prepared, CancellationToken cancel) =>
        (await Ask(new LabMessage(MessageKind.Command, new JsonObject { ["confirm"] = prepared.Token }), cancel))["sent"]?.GetValue<int>() ?? 0;

    /// <summary>Takes the key of a computer away: it is let go at once and its name may be enrolled again.</summary>
    public async Task<bool> ReleaseNodeAsync(string name, CancellationToken cancel) =>
        (await Server("node-release", new JsonObject { ["name"] = name }, cancel))["ok"]?.GetValue<bool>() ?? false;

    /// <summary>The refused enrolments were seen: the hub forgets them (its log keeps them).</summary>
    public async Task<bool> NodeAlertsSeenAsync(CancellationToken cancel) =>
        (await Server("node-alerts-seen", [], cancel))["ok"]?.GetValue<bool>() ?? false;

    /// <summary>
    /// Asks the hub to give a newer program to the computers ("*" = all, or one by name) between rounds; returns how
    /// many it marked.
    /// </summary>
    public async Task<int> UpdateComputersAsync(string target, CancellationToken cancel) =>
        (await Ask(new LabMessage(MessageKind.Update, new JsonObject { ["what"] = "agents", ["target"] = target }), cancel))["marked"]?.GetValue<int>() ?? 0;

    /// <summary>Asks the server to update itself now (its updater looks at GitHub); returns whether the request was left.</summary>
    public async Task<bool> UpdateServerAsync(CancellationToken cancel) =>
        (await Ask(new LabMessage(MessageKind.Update, new JsonObject { ["what"] = "hub" }), cancel))["requested"]?.GetValue<bool>() ?? false;

    /// <summary>The newer program of the console from the hub, with its signed manifest – checked here; null when there is none.</summary>
    public async Task<(UpdateManifest Manifest, byte[] Data)?> ConsoleProgramAsync(CancellationToken cancel)
    {
        var answer = await AskMessage(new LabMessage(MessageKind.Update, new JsonObject { ["what"] = "console" }), cancel);
        if (answer.Kind != MessageKind.Update)
        {
            return null;
        }

        var manifest = LabUpdates.Open(Convert.FromBase64String(answer.Header["manifest"]?.GetValue<string>() ?? ""),
            Convert.FromBase64String(answer.Header["signature"]?.GetValue<string>() ?? ""));
        return manifest?.File(UpdateManifest.Console) is { } file && LabUpdates.Matches(file, answer.Data) ? (manifest, answer.Data) : null;
    }

    /// <summary>
    /// Changes the configuration (a name, a group or settings – see <see cref="LabConfig.Apply"/>), or only reads it
    /// with an empty change; returns the configuration as it is now, with the hub's defaults.
    /// </summary>
    public Task<JsonObject> ConfigureAsync(JsonObject change, CancellationToken cancel) => Ask(new LabMessage(MessageKind.Configure, change), cancel);

    /// <summary>What the server is like now (program, time, model, disk, memory, fonts, the updater's last result) – hubs from 0.4.3.</summary>
    public Task<JsonObject> ServerStatusAsync(CancellationToken cancel) => Server("status", [], cancel);

    /// <summary>The last lines of the log of the hub ("hub") or of its updater ("update") – hubs from 0.4.3.</summary>
    public async Task<IReadOnlyList<string>> ServerLogAsync(string name, int lines, CancellationToken cancel) =>
        [.. (await Server("log", new JsonObject { ["name"] = name, ["lines"] = lines }, cancel))["lines"]?.AsArray().Select(l => l?.GetValue<string>() ?? "") ?? []];

    /// <summary>What every computer and group did over the last days: lines, share, hours, speed, load, strain (hubs from 0.4.7).</summary>
    public Task<JsonObject> EfficiencyAsync(double days, CancellationToken cancel) => Server("efficiency", new JsonObject { ["days"] = days }, cancel);

    /// <summary>The log of efficiency of the last days as a table for Excel (UTF-8, semicolons) and its number of rows.</summary>
    public async Task<(byte[] Table, int Rows)> EfficiencyTableAsync(double days, CancellationToken cancel)
    {
        var answer = await AskMessage(new LabMessage(MessageKind.Server, new JsonObject { ["what"] = "efficiency-table", ["days"] = days }), cancel);
        return (answer.Data, answer.Header["rows"]?.GetValue<int>() ?? 0);
    }

    /// <summary>The best model the server's tests have seen (a reader file for IRIS) with what is known of it; no file while there is none.</summary>
    public async Task<(byte[] File, JsonObject About)> BestModelAsync(CancellationToken cancel)
    {
        var answer = await AskMessage(new LabMessage(MessageKind.Server, new JsonObject { ["what"] = "best-model" }), cancel);
        return (answer.Data, answer.Header);
    }

    /// <summary>A new plan of the learning rate from the present version: its highest rate and its rounds.</summary>
    public Task<JsonObject> NewPlanAsync(double rate, int rounds, CancellationToken cancel) =>
        Server("plan", new JsonObject { ["rate"] = rate, ["rounds"] = rounds }, cancel);

    /// <summary>The automatic plan of the learning on or off (hubs from 0.5.3); the answer has the plan as it is now.</summary>
    public Task<JsonObject> PlanAutoAsync(bool on, CancellationToken cancel) => Server("plan-auto", new JsonObject { ["on"] = on }, cancel);

    /// <summary>The last diagnosis of every computer, or of one (hubs from 0.5.3): {"diagnoses": [{computer, received, report}, …]}.</summary>
    public Task<JsonObject> DiagnosesAsync(string? computer, CancellationToken cancel) =>
        Server("diagnoses", new JsonObject { ["computer"] = computer }, cancel);

    /// <summary>Starts the hub again (a round that runs is lost); its service brings it back in about half a minute.</summary>
    public async Task<bool> RestartServerAsync(CancellationToken cancel) =>
        (await Server("restart", [], cancel))["ok"]?.GetValue<bool>() ?? false;

    /// <summary>
    /// Asks the server to start the classroom from the learning file of the newest signed release (its updater takes
    /// it, checks it and restarts the hub; the model before is kept beside it); returns whether the request was left.
    /// </summary>
    public async Task<bool> ServerModelFromReleaseAsync(CancellationToken cancel) =>
        (await Server("model", [], cancel))["requested"]?.GetValue<bool>() ?? false;

    /// <summary>
    /// The test mode: the chosen computers (null = all) learn now for some minutes with this load (shares of the time
    /// and of the cores, the efficiency mode of Windows), also outside the time of learning – hubs from 0.4.4.
    /// </summary>
    public Task<JsonObject> StartTestAsync(IEnumerable<string>? computers, double minutes, double duty, double cores, bool eco, CancellationToken cancel, bool keepTime = false) =>
        Server("test", new JsonObject
        {
            ["keep_time"] = keepTime,
            ["computers"] = computers is null ? null : new JsonArray([.. computers.Select(c => (JsonNode?)c)]),
            ["minutes"] = minutes,
            ["duty"] = duty,
            ["cores"] = cores,
            ["eco"] = eco,
        }, cancel);

    /// <summary>Ends the test mode gently: a round that runs is finished and used, then the computers wait.</summary>
    public Task<JsonObject> StopTestAsync(CancellationToken cancel) => Server("test-stop", [], cancel);

    /// <summary>
    /// The schedules of learning (hubs from 0.6.1): only read them (null), or one change built by
    /// <see cref="ScheduleRequests"/>. The answer has "schedules" as they are after it, "ok" and "id" when it was taken,
    /// "error" and "code" (and "used" for a schedule in use) when it was refused. Older hubs answer "unknown request".
    /// </summary>
    public Task<JsonObject> SchedulesAsync(JsonObject? change, CancellationToken cancel) =>
        Server("schedules", change?.DeepClone() as JsonObject ?? [], cancel);

    /// <summary>"Učiť hneď do…": the computers (all; a group; or chosen ones) learn from now until the time.</summary>
    public Task<JsonObject> LearnNowAsync(DateTime until, string? group, IEnumerable<string>? computers, CancellationToken cancel) =>
        SchedulesAsync(ScheduleRequests.LearnNow(until, group, computers), cancel);

    private Task<JsonObject> Server(string what, JsonObject header, CancellationToken cancel)
    {
        header["what"] = what;
        return Ask(new LabMessage(MessageKind.Server, header), cancel);
    }

    public void Dispose()
    {
        _channel.Dispose();
        _client.Dispose();
        _gate.Dispose();
    }

    private async Task<JsonObject> Ask(LabMessage message, CancellationToken cancel) => (await AskMessage(message, cancel)).Header;

    private async Task<LabMessage> AskMessage(LabMessage message, CancellationToken cancel)
    {
        await _gate.WaitAsync(cancel);
        try
        {
            await _channel.SendAsync(message, cancel);
            return await _channel.ReceiveAsync(cancel);
        }
        finally
        {
            _gate.Release();
        }
    }
}
