using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text.Json.Nodes;
using Iris.Lab;
using Iris.Vision.Training;

namespace Iris.Tests;

/// <summary>The classroom learning: the signed channel, the averaging, the schedule, and a hub with two computers.</summary>
public static partial class LabTests
{
    [Test]
    public static async Task ChannelSignsEveryMessage()
    {
        var agentKey = new byte[32];
        new Random(1).NextBytes(agentKey);
        var consoleKey = new byte[32];
        new Random(2).NextBytes(consoleKey);

        // a good connection: both ways, in order
        var (server, client) = await Pair(agentKey, agentKey, consoleKey);
        Assert.Equal(LabRole.Agent, server.PeerRole, "role");
        Assert.Equal("PC-07", server.PeerName, "name");
        await client.SendAsync(new LabMessage(MessageKind.Status, new JsonObject { ["cpu"] = 41.5 }, [1, 2, 3]), default);
        var received = await server.ReceiveAsync(default);
        Assert.Equal(MessageKind.Status, received.Kind, "kind");
        Assert.Equal(41.5, received.Header["cpu"]!.GetValue<double>(), "header");
        Assert.Sequence(new byte[] { 1, 2, 3 }, received.Data, "data");
        await server.SendAsync(new LabMessage(MessageKind.Command, new JsonObject { ["command"] = "pause" }), default);
        Assert.Equal("pause", (await client.ReceiveAsync(default)).Header["command"]!.GetValue<string>(), "command");
        server.Dispose();
        client.Dispose();

        // a wrong key never gets in; the console key does not open the agent's door
        await Assert.ThrowsAsync<LabProtocolException>(() => Pair(agentKey, consoleKey, consoleKey), "a wrong key");

        // a changed byte on the way ends the connection
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var port = ((IPEndPoint)listener.LocalEndpoint).Port;
        var accept = Task.Run(async () =>
        {
            var socket = await listener.AcceptTcpClientAsync();
            return await LabChannel.AcceptAsync(socket.GetStream(), _ => agentKey, default);
        });
        using var raw = new TcpClient();
        await raw.ConnectAsync(IPAddress.Loopback, port);
        var tamper = new TamperStream(raw.GetStream());
        using var sender = await LabChannel.ConnectAsync(tamper, LabRole.Agent, "PC-07", agentKey, default);
        using var hub = await accept;
        tamper.FlipNextWrite = true;
        await sender.SendAsync(new LabMessage(MessageKind.Command, new JsonObject { ["command"] = "resume" }), default);
        await Assert.ThrowsAsync<LabProtocolException>(() => hub.ReceiveAsync(default), "a changed message");
        listener.Stop();
    }

    [Test]
    public static void AverageWeighsByLines()
    {
        var shape = OcrTrainingTests.Tiny();
        var weights = OcrWeights.Create(shape, 1);
        var before = weights.Copy();
        var tensors = TensorPack.Tensors(weights).ToList();
        var average = new RoundAverage(weights);
        average.Add([.. tensors.Select(t => Enumerable.Repeat(1f, t.Values.Length).ToArray())], lines: 300);
        average.Add([.. tensors.Select(t => Enumerable.Repeat(-1f, t.Values.Length).ToArray())], lines: 100);
        average.Add([.. tensors.Select(t => Enumerable.Repeat(99f, t.Values.Length).ToArray())], lines: 0); // learned nothing
        Assert.True(average.ApplyTo(weights), "applied");
        foreach (var (after, old) in TensorPack.Tensors(weights).Zip(TensorPack.Tensors(before)))
        {
            for (var i = 0; i < after.Values.Length; i++)
            {
                Assert.Near(old.Values[i] + 0.5, after.Values[i], 1e-5, after.Name);
            }
        }

        var (layout, data) = TensorPack.Pack(weights);
        var copy = new OcrWeights(shape);
        TensorPack.Unpack(layout, data, copy);
        Assert.Sequence(weights.OutWeight, copy.OutWeight, "packed and unpacked");
    }

    [Test]
    public static void ScheduleOpensAfternoonsNightsAndWeekends()
    {
        var s = LabSchedule.Default;
        var monday = new DateTime(2026, 11, 2);
        Assert.True(!s.IsOpen(monday.AddHours(10)), "Monday 10:00 – lessons");
        Assert.True(s.IsOpen(monday.AddHours(15)), "Monday 15:00");
        Assert.True(s.IsOpen(monday.AddHours(23.5)), "Monday 23:30");
        Assert.True(s.IsOpen(monday.AddDays(1).AddHours(5.9)), "Tuesday 5:54");
        Assert.True(!s.IsOpen(monday.AddDays(1).AddHours(6)), "Tuesday 6:00");
        Assert.True(s.IsOpen(monday.AddDays(5).AddHours(11)), "Saturday 11:00");
        Assert.True(!s.IsOpen(monday.AddDays(7).AddHours(6.5)), "next Monday 6:30");
        Assert.Equal(TimeSpan.FromHours(5), s.UntilChange(monday.AddHours(10)), "from 10:00 to the start at 15:00");
        Assert.Equal(TimeSpan.FromHours(3), s.UntilChange(monday.AddDays(7).AddHours(3)), "Monday 3:00 → 6:00");
        Assert.True(s.UntilChange(monday.AddDays(4).AddHours(15)).TotalHours > 62, "Friday afternoon → Monday morning");
    }

    [Test]
    public static async Task HubAndTwoComputersLearnTogether()
    {
        var fonts = new[] { "/usr/share/fonts/truetype/dejavu", @"C:\Windows\Fonts" }.Where(Directory.Exists).ToArray();
        if (fonts.Length == 0)
        {
            throw new SkipException("no fonts on this computer");
        }

        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-test-{Environment.ProcessId}");
        try
        {
            var shape = OcrTrainingTests.Tiny(8, 8);
            var weights = OcrWeights.Create(shape, 5);
            var start = weights.Copy();
            var options = new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                RoundMinutes = 0.06, // 3.6 s
                GraceMinutes = 0.1,
                Duty = 1,
                CoreShare = 0.5,
                BatchSize = 8,
                Schedule = new LabSchedule(new TimeOnly(0, 0), new TimeOnly(0, 0), true), // always
                Fonts = fonts,
                TestEvery = 1,
                TestLines = 16,
            };
            // the second computer with the moving load (set as the console saves it)
            Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder, "lab-config.json"), """{ "settings": { "computers": { "PC-02": { "moving": true, "duty_max": 1.0, "cores_max": 0.75, "unknown": 1 } } } }""");
            var hub = new LabHub(options, weights, new OcrLearningState { PlanStart = 0, PlanEnd = 2, PlanRate = 1e-3 });
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(90));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            var powered = new List<string>();
            var left = new List<string>();
            var agents = new[] { "PC-01", "PC-02" }.Select(name => new LabAgent(new LabAgentOptions
            {
                Hub = "127.0.0.1",
                Port = hub.Port,
                Name = name,
                Key = ChannelTests.Enrolled(folder, name),
                Fonts = fonts,
                StatusSeconds = 1,
                OthersLimit = 101,
                Power = command => { lock (powered) { powered.Add(name + " " + command); } },
                Leave = () => { lock (left) { left.Add(name); } },
            }).RunAsync(stop.Token)).ToArray();

            while (hub.Version < 2 && !stop.IsCancellationRequested)
            {
                await Task.Delay(200);
            }

            Assert.True(hub.Version >= 2, $"two rounds were averaged (version {hub.Version})");
            var rounds = File.ReadAllLines(Path.Combine(folder, "rounds.jsonl")).Select(l => JsonNode.Parse(l)!).ToList();
            Assert.True(rounds.Any(r => r["computers"]!.GetValue<int>() == 2), "a round with both computers");
            Assert.True(!hub.Weights.OutWeight.SequenceEqual(start.OutWeight), "the model changed");
            Assert.True(File.Exists(Path.Combine(folder, "iris-ocr.iris")) && File.Exists(LabHub.ModelPath(folder)), "the model is saved");

            // the console: what the hub knows, the history, and a command to one computer
            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), default);
            var snapshot = await console.SnapshotAsync(default);
            Assert.Equal(2, snapshot["agents"]!.AsArray().Count, "the hub knows both computers");

            // the log of efficiency: a line per computer and round, with what the computer measured while it learned
            var efficiency = await console.EfficiencyAsync(1, default);
            var computers = efficiency["computers"]!.AsArray().OfType<JsonObject>().ToList();
            Assert.Equal(2, computers.Count, "both computers");
            Assert.True(efficiency["lines"]!.GetValue<double>() > 0 && Math.Abs(computers.Sum(c => c["share"]!.GetValue<double>()) - 100) < 0.1, "their shares make the whole");
            Assert.True(computers.All(c => c["per_thread"]?.GetValue<double>() > 0 && c["hours"]!.GetValue<double>() > 0 && c["used"]!.GetValue<int>() > 0), "speed per thread, hours, rounds used");
            Assert.True(computers.All(c => c["threads"]?.GetValue<double>() >= 1), "with the load they had");
            Assert.True(computers.Single(c => c["key"]!.GetValue<string>() == "PC-02")["moving"]?["level"] is not null, "the moving load is measured where it runs");
            Assert.True(computers.Single(c => c["key"]!.GetValue<string>() == "PC-01")["moving"] is null, "and not where it does not");
            var (table, rows) = await console.EfficiencyTableAsync(1, default);
            var text = System.Text.Encoding.UTF8.GetString(table).TrimStart('\uFEFF').Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal(rows + 1, text.Length, "a heading and a row per computer and round");
            Assert.True(text[0].StartsWith("time;round;computer;", StringComparison.Ordinal) && text[1].Split(';').Length == EfficiencyLog.Columns.Count, "the columns for Excel");
            Assert.True(snapshot["agents"]!.AsArray().All(a => a!["status"]?["machine"]?["cores"] is not null), "with their measurements");
            for (var i = 0; i < 100 && (await console.SnapshotAsync(default))["tests"]!.AsArray().Count == 0; i++)
            {
                await Task.Delay(100);
            }

            var test = (await console.SnapshotAsync(default))["tests"]!.AsArray();
            Assert.True(test.Count > 0 && test[0]!["cer"]!.GetValue<double>() >= 0, "the hub measured how well the model reads");
            Assert.True(test[0]!["average_cer"]!.GetValue<double>() >= 0, "and how well the average of its versions reads");
            var server = await console.ServerStatusAsync(default);
            Assert.True(server["model"]?["best"]?["version"]?.GetValue<int>() > 0, "the best model is kept");
            var (bestFile, about) = await console.BestModelAsync(default);
            Assert.True(bestFile.Length > 1000 && about["kind"] is not null, "the console can save the best model");
            var steered = (await console.SnapshotAsync(default))["plan"]!;
            Assert.True(steered["auto"]!.GetValue<bool>() && steered["last_decision"]?["kind"]?.GetValue<string>() == "repeat"
                        && steered["rounds"]!.GetValue<double>() == LearningSteward.MinRounds && steered["ended"]!.GetValue<bool>() == false,
                "the plan ended and the steward started the next one by itself");
            Assert.True(File.ReadAllLines(Path.Combine(folder, "plans.jsonl")).Length >= 1, "and wrote down why");
            Assert.True(!(await console.PlanAutoAsync(false, default))["plan"]!["auto"]!.GetValue<bool>(), "the console switches it off");
            Assert.True((await console.PlanAutoAsync(true, default))["plan"]!["auto"]!.GetValue<bool>(), "and on");
            var plan = await console.NewPlanAsync(2e-4, 300, default);
            Assert.True(plan["ok"] is not null, "the console starts a new plan of the learning");
            var planNow = (await console.SnapshotAsync(default))["plan"]!;
            Assert.True(planNow["rate"]!.GetValue<double>() == 2e-4 && planNow["rounds"]!.GetValue<double>() == 300 && planNow["done"]!.GetValue<double>() == 0
                        && planNow["ended"]!.GetValue<bool>() == false, "from this version, with its rate and rounds");
            Assert.True((await console.NewPlanAsync(0.5, 300, default))["error"] is not null, "a rate out of bounds is refused");
            var history = await console.HistoryAsync(DateTime.Now.AddMinutes(-5), DateTime.Now.AddMinutes(1), null, 1, default);
            Assert.True(history["series"]!.AsObject().Count == 2, "a history of both computers");
            Assert.True(history["series"]!["PC-01"]!.AsArray().Any(r => r!["agent_mb"]?.GetValue<double>() > 0), "with the memory of the agent");

            // the diagnosis: asked for by the console, answered by the computer, kept by the server
            Assert.Equal(0, (await console.DiagnosesAsync(null, default))["diagnoses"]!.AsArray().Count, "no diagnosis before");
            Assert.Equal(2, await console.CommandAsync("*", LabCommands.Diagnose, default), "asked of both computers");
            JsonArray diagnoses = [];
            for (var i = 0; i < 50 && diagnoses.Count < 2; i++)
            {
                await Task.Delay(100);
                diagnoses = (await console.DiagnosesAsync(null, default))["diagnoses"]!.AsArray();
            }

            Assert.Equal(2, diagnoses.Count, "both answered");
            var pc02 = (await console.DiagnosesAsync("PC-02", default))["diagnoses"]!.AsArray().Single()!;
            Assert.True(pc02["computer"]!.GetValue<string>() == "PC-02" && pc02["received"] is not null, "one computer's, with the time it came");
            Assert.True(pc02["report"]!["agent"]!["private_mb"]!.GetValue<double>() > 0 && pc02["report"]!["status"]!["moving"] is not null, "its memory and what it does");
            Assert.True(File.Exists(Path.Combine(folder, "diagnoses", "PC-02.json")), "kept on the server");
            Assert.Equal(0, (await console.DiagnosesAsync("../lab-config", default))["diagnoses"]!.AsArray().Count, "a name never reaches other files");
            Assert.Equal(1, await ChannelTests.Command(console, "PC-02", LabCommands.Shutdown, default), "the command went to one computer");
            Assert.Equal(0, await console.CommandAsync("*", "format c:", default), "anything else is not a command");
            for (var i = 0; i < 50 && powered.Count == 0; i++)
            {
                await Task.Delay(100);
            }

            Assert.Sequence(["PC-02 shutdown"], powered, "the computer was told to shut down");
            Assert.Equal(1, await ChannelTests.Command(console, "PC-02", LabCommands.Restart, default, now: true, force: true), "a restart at once, by force");
            for (var i = 0; i < 50 && powered.Count < 2; i++)
            {
                await Task.Delay(100);
            }

            Assert.Sequence(["PC-02 shutdown", "PC-02 restart now force"], powered, "with the console's choice");

            // uninstall: never to all at once; one computer finishes its round, says so and removes itself
            Assert.Equal(0, await ChannelTests.Command(console, "*", LabCommands.Uninstall, default), "uninstall is never sent to all");
            Assert.Equal(1, await ChannelTests.Command(console, "PC-01", LabCommands.Uninstall, default), "uninstall went to one computer");
            for (var i = 0; i < 150 && left.Count == 0; i++)
            {
                await Task.Delay(100);
            }

            Assert.Sequence(["PC-01"], left, "the computer removed itself after its round");
            JsonObject? pc01 = null;
            for (var i = 0; i < 50 && Ui(pc01) != "uninstalling"; i++)
            {
                await Task.Delay(100);
                pc01 = (await console.SnapshotAsync(default))["agents"]!.AsArray().OfType<JsonObject>().First(a => a["name"]!.GetValue<string>() == "PC-01");
            }

            Assert.Equal("uninstalling", Ui(pc01), "the console sees it going");
            Assert.True(pc01!["leaving"]!.GetValue<bool>() == false, "the command is not kept any more");
            Assert.True(JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "computers.json")))!["computers"]!.AsArray()
                .Any(c => c!["name"]!.GetValue<string>() == "PC-01" && c["uninstalled"]?.GetValue<bool>() == true), "the hub remembers it removed itself");

            // a computer that is connected is never taken off the list
            await console.ConfigureAsync(new JsonObject { ["forget"] = new JsonObject { ["computer"] = "PC-02" } }, default);
            Assert.Equal(2, (await console.SnapshotAsync(default))["agents"]!.AsArray().Count, "a connected computer stays on the list");
            stop.Cancel();
            await Task.WhenAll(agents.Append(hubTask));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task HubWakesTheComputersThatAreOffAndReturnsThem()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-wake-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "computers.json"), """
                {"computers":[{"name":"PC-01","mac":"00-11-22-33-44-01","address":"10.0.0.101"},{"name":"PC-02","mac":"00-11-22-33-44-02","address":"10.0.0.102"},{"name":"PC-03","address":"10.0.0.103"}],"woken":[]}
                """);
            var clock = new DateTime(2026, 11, 2, 14, 50, 0); // a Monday, before the time of learning
            var woken = new List<string>();
            var hub = new LabHub(new LabHubOptions
            {
                Folder = folder,
                Now = () => clock,
                Wake = (mac, _) =>
                {
                    woken.Add(mac);
                    return Task.CompletedTask;
                },
            }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            await hub.Step(default);
            Assert.Equal(0, woken.Count, "nothing is woken during lessons");
            clock = clock.AddMinutes(11); // 15:01
            await hub.Step(default);
            Assert.Sequence(["00-11-22-33-44-01", "00-11-22-33-44-02"], woken.Order(), "both computers with a known card are woken");
            Assert.True(hub.Snapshot()["agents"]!.AsArray().Count(a => a!["woken"]!.GetValue<bool>()) == 2, "the hub remembers which it woke");
            clock = clock.AddMinutes(6);
            await hub.Step(default);
            Assert.Equal(4, woken.Count, "once more after five minutes for those still off");
            clock = new DateTime(2026, 11, 3, 6, 1, 0);
            await hub.Step(default);
            Assert.True(hub.Snapshot()["agents"]!.AsArray().All(a => !a!["woken"]!.GetValue<bool>()), "at the end of the time it forgets them");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task HubGivesTheComputersASignedProgram()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-update-{Environment.ProcessId}");
        var program = Path.Combine(folder, "agent", "iris-agent.exe");
        Directory.CreateDirectory(Path.GetDirectoryName(program)!);
        File.WriteAllText(program, "the old program");
        using var key = new TestSigner();
        using var spare = new TestSigner();
        LabUpdates.KeysOverride = key.With(spare);
        try
        {
            var agentProgram = Enumerable.Range(0, 70000).Select(i => (byte)(i % 251)).ToArray();
            var consoleProgram = Enumerable.Range(0, 30000).Select(i => (byte)(i % 13)).ToArray();
            Put(folder, key, "9.9.9", (UpdateManifest.Agent, agentProgram), (UpdateManifest.Console, consoleProgram));
            using var stranger = new TestSigner();
            Put(folder, stranger, "10.0.0", (UpdateManifest.Agent, [1, 2, 3])); // newer, but not signed by the keys
            var hub = new LabHub(new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Schedule = new LabSchedule(new TimeOnly(10, 0), new TimeOnly(10, 0), false), // never learning
                AutoWake = false,
            }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(60));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            // the computer takes part in no round, so it is free for the update at once
            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), default);
            await console.ConfigureAsync(JsonNode.Parse("""{"settings":{"scope":"all","values":{"learn":false}}}""")!.AsObject(), default);
            var restarted = new TaskCompletionSource();
            var agent = new LabAgent(new LabAgentOptions
            {
                Hub = "127.0.0.1",
                Port = hub.Port,
                Name = "PC-07",
                Key = ChannelTests.Enrolled(folder, "PC-07"),
                Fonts = [],
                StatusSeconds = 1,
                Program = program,
                Restart = () => restarted.TrySetResult(),
            }).RunAsync(stop.Token);
            for (var i = 0; i < 100 && (await console.SnapshotAsync(default)) is var now && (now["update"] is null || now["agents"]!.AsArray().Count == 0 || now["agents"]![0]!["version"] is null); i++)
            {
                await Task.Delay(100);
            }

            await Task.Delay(TimeSpan.FromSeconds(5)); // two steps of the hub
            Assert.Equal("the old program", File.ReadAllText(program), "nothing is installed by itself");
            Assert.Equal(1, await console.UpdateComputersAsync("PC-07", default), "the console asks for one computer");
            await restarted.Task.WaitAsync(stop.Token);
            Assert.Sequence(agentProgram, File.ReadAllBytes(program), "the program of the computer is the signed one now");

            var snapshot = await console.SnapshotAsync(default);
            Assert.Equal("9.9.9", snapshot["update"]?["version"]?.GetValue<string>(), "the console sees the signed version, not the stranger's");
            var (consoleManifest, data) = await console.ConsoleProgramAsync(default) ?? throw new InvalidOperationException("no console program");
            Assert.True(consoleManifest.Version == "9.9.9" && data.SequenceEqual(consoleProgram), "the console gets its program, checked");

            // the computer told what it is; the console names it and gives it its own settings
            for (var i = 0; i < 50 && (await console.SnapshotAsync(default))["agents"]![0]!["inventory"] is null; i++)
            {
                await Task.Delay(100);
            }

            Assert.True((await console.SnapshotAsync(default))["agents"]![0]!["inventory"]?["cpu"]?["logical"] is not null, "the inventory arrived");
            var config = await console.ConfigureAsync(JsonNode.Parse("""{"settings":{"scope":"computer","name":"PC-07","values":{"duty":0.25,"learn":false}}}""")!.AsObject(), default);
            Assert.True(config["settings"]?["computers"]?["PC-07"]?["duty"]?.GetValue<double>() == 0.25, "the hub keeps the setting");
            await console.ConfigureAsync(JsonNode.Parse("""{"alias":{"computer":"PC-07","name":"Okno 3"}}""")!.AsObject(), default);
            var agentInSnapshot = (await console.SnapshotAsync(default))["agents"]![0]!;
            Assert.True(agentInSnapshot["alias"]?.GetValue<string>() == "Okno 3" && agentInSnapshot["settings"]?["learn"]?.GetValue<bool>() == false, "the snapshot shows the name and the settings");
            for (var i = 0; i < 50 && (await console.SnapshotAsync(default))["agents"]![0]!["status"]?["duty"]?.GetValue<double>() != 0.25; i++)
            {
                await Task.Delay(100);
            }

            Assert.True((await console.SnapshotAsync(default))["agents"]![0]!["status"]?["duty"]?.GetValue<double>() == 0.25, "the computer works with its new share of time");
            stop.Cancel();
            await Task.WhenAll(hubTask, agent);
        }
        finally
        {
            LabUpdates.KeysOverride = null;
            Directory.Delete(folder, recursive: true);
            Directory.Delete(LabHub.UpdatesPath(folder), recursive: true);
        }
    }

    [Test]
    public static async Task EachConsoleCanHaveItsOwnKey()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-consoles-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            var school = LabKeys.CreateConsole(folder, "notebook-a");
            var home = LabKeys.CreateConsole(folder, "notebook-b");
            Assert.True(LabKeys.ReadNamed(school).Name == "notebook-a" && LabKeys.ReadNamed(Path.Combine(folder, "consoles", "notebook-b.key")).Name == "notebook-b", "the key file knows its name");
            Assert.Throws<IOException>(() => LabKeys.CreateConsole(folder, "notebook-a"), "a key is never overwritten");
            Assert.Throws<ArgumentException>(() => LabKeys.CreateConsole(folder, "../x"), "a name cannot leave the folder");
            Assert.Sequence(["notebook-a", "notebook-b"], LabKeys.Consoles(folder), "the keys are listed");

            var hub = new LabHub(new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Schedule = new LabSchedule(new TimeOnly(10, 0), new TimeOnly(10, 0), false),
                AutoWake = false,
            }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(60));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            async Task<LabConsoleClient> Connect(string file)
            {
                var (key, name) = LabKeys.ReadNamed(file);
                return await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, key, LabKeys.HelloName(name), stop.Token);
            }

            using var main = await Connect(Path.Combine(folder, "console.key"));
            using var first = await Connect(school);
            using var second = await Connect(home);
            // the hub registers a console a moment after its hello is answered: ask again for a little while
            List<string> consoles = [];
            for (var tries = 0; tries < 40 && consoles.Count < 3; tries++)
            {
                consoles = [.. (await main.SnapshotAsync(stop.Token))["consoles"]!.AsArray().Select(c => c!.GetValue<string>())];
                if (consoles.Count < 3)
                {
                    await Task.Delay(50, stop.Token);
                }
            }

            Assert.Sequence(["", "notebook-a", "notebook-b"], consoles, "the hub shows which consoles are connected (\"\" = the main key)");

            // a key under another console's name does not fit
            var (schoolKey, _) = LabKeys.ReadNamed(school);
            await AssertFails(() => LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, schoolKey, LabKeys.HelloName("notebook-b"), stop.Token), "a key under another name");
            await AssertFails(() => LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, schoolKey, LabKeys.HelloName(null), stop.Token), "an own key as the main one");

            // taking one key away lets that console go at once, the others stay
            var (homeKey, _) = LabKeys.ReadNamed(home);
            File.Delete(home);
            await AssertFails(() => second.SnapshotAsync(stop.Token), "the console whose key is gone");
            Assert.True((await first.SnapshotAsync(stop.Token))["consoles"]!.AsArray().Count == 2, "the other consoles go on");
            LabKeys.CreateConsole(folder, "notebook-b");
            await AssertFails(() => LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, homeKey, LabKeys.HelloName("notebook-b"), stop.Token), "the old key of a name made anew");
            stop.Cancel();
            await hubTask;
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task AComputerThatIsOffIsUninstalledLaterOrForgotten()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-leave-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "computers.json"), """
                {"computers":[{"name":"PC-01","address":"10.0.0.101"},{"name":"PC-02","address":"10.0.0.102"}],"woken":[]}
                """);
            var options = new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Schedule = new LabSchedule(new TimeOnly(10, 0), new TimeOnly(10, 0), false),
                AutoWake = false,
                IsOn = (address, _) => Task.FromResult(address == "10.0.0.101"), // PC-01 is on, but its IRIS does not connect
            };
            var hub = new LabHub(options, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(60));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), stop.Token);
            JsonNode? On(JsonObject snapshot, string name) => snapshot["agents"]!.AsArray().First(a => a!["name"]!.GetValue<string>() == name)!["on"];
            var looked = await console.SnapshotAsync(stop.Token);
            for (var i = 0; i < 50 && (On(looked, "PC-01") is null || On(looked, "PC-02") is null); i++)
            {
                await Task.Delay(100);
                looked = await console.SnapshotAsync(stop.Token);
            }

            Assert.True(On(looked, "PC-01")?.GetValue<bool>() == true, "on, but IRIS does not run there");
            Assert.True(On(looked, "PC-02")?.GetValue<bool>() == false, "off");
            await console.ConfigureAsync(new JsonObject { ["alias"] = new JsonObject { ["computer"] = "PC-02", ["name"] = "Pri okne" } }, stop.Token);
            Assert.Equal(1, await ChannelTests.Command(console, "PC-01", LabCommands.Uninstall, stop.Token), "an uninstall waits for a computer that is off");
            var saved = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "computers.json")))!["computers"]!.AsArray();
            Assert.True(saved.Any(c => c!["name"]!.GetValue<string>() == "PC-01" && c["leaving"]?.GetValue<bool>() == true), "kept across restarts of the hub");
            Assert.Equal(1, await console.CommandAsync("PC-01", LabCommands.Stay, stop.Token), "and can be called off");
            Assert.True((await console.SnapshotAsync(stop.Token))["agents"]!.AsArray().All(a => a!["leaving"]!.GetValue<bool>() == false), "nothing waits any more");

            // a computer that left the classroom: off the list with its name in the console
            await console.ConfigureAsync(new JsonObject { ["forget"] = new JsonObject { ["computer"] = "PC-02" } }, stop.Token);
            var snapshot = await console.SnapshotAsync(stop.Token);
            Assert.Sequence(["PC-01"], snapshot["agents"]!.AsArray().Select(a => a!["name"]!.GetValue<string>()), "the computer is off the list");
            Assert.True(snapshot["config"]!["aliases"]!.AsObject().Count == 0, "with its name in the console");
            Assert.True(!File.ReadAllText(Path.Combine(folder, "computers.json")).Contains("PC-02", StringComparison.Ordinal), "and the hub's file");
            stop.Cancel();
            await hubTask;
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task TheConsoleWorksAfterAPowerCut()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-power-{Environment.ProcessId}");
        Directory.CreateDirectory(Path.Combine(folder, "history"));
        try
        {
            // what a power cut leaves: a line that ends in the middle, zeros where the text should be, the next lines after them
            var cut = new string('\0', 300);
            var now = DateTime.Now;
            string Minute(string name, int ago) => $$"""{"t":"{{now.AddMinutes(-ago).ToString("yyyy-MM-ddTHH:mm", CultureInfo.InvariantCulture)}}","pc":"{{name}}","cpu":20,"lps":6.5}""";
            foreach (var day in new[] { now.AddDays(-1), now })
            {
                File.WriteAllText(
                    Path.Combine(folder, "history", day.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) + ".jsonl"),
                    $"{Minute("PC-01", 3)}\n{Minute("PC-01", 2)[..30]}{cut}{Minute("PC-02", 2)}\n\n[1]\n{{\"pc\":7}}\n{{\"t\":\"x\",\"pc\":\"PC-03\"}}\n{Minute("PC-02", 1)}\n");
            }

            File.WriteAllText(Path.Combine(folder, "rounds.jsonl"), $"{{\"version\":1}}\n{{\"vers{cut}\n{{\"version\":2}}\n{cut}");
            File.WriteAllText(Path.Combine(folder, "tests.jsonl"), $"{cut}{{\"version\":1}}\n{{\"version\":2}}\n{{\"ver");
            File.WriteAllText(Path.Combine(folder, "efficiency.jsonl"), $"{{\"time\":{cut}\n");
            foreach (var name in new[] { "computers.json", "lab-config.json", "plan-auto.json", "schedules.json", "update-check.json", "best.json" })
            {
                File.WriteAllText(Path.Combine(folder, name), cut);
            }

            var hub = new LabHub(new LabHubOptions { Folder = folder, Port = 0, AutoWake = false }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(60));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), stop.Token);
            var snapshot = await console.SnapshotAsync(stop.Token);
            Assert.Sequence([1, 2], snapshot["rounds"]!.AsArray().Select(r => r!["version"]!.GetValue<int>()), "the whole rounds are kept");
            Assert.Sequence([2], snapshot["tests"]!.AsArray().Select(r => r!["version"]!.GetValue<int>()), "the whole tests are kept");
            var history = await console.HistoryAsync(now.AddHours(-12), now, null, 5, stop.Token);
            Assert.Sequence(["PC-01", "PC-02"], history["series"]!.AsObject().Select(c => c.Key), "the charts have every line that is whole");
            Assert.True((await console.SnapshotAsync(stop.Token))["rounds"] is JsonArray, "and the console stays connected");
            stop.Cancel();
            await hubTask;
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task TheConsoleSeesTheServerItsLogAndCanRestartIt()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-server-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            var log = new HubLog(folder, "hub");
            var options = new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Schedule = new LabSchedule(new TimeOnly(10, 0), new TimeOnly(10, 0), false),
                AutoWake = false,
                Fonts = [],
                Log = log.Write,
                ModelSource = "a test",
                AgentSilence = TimeSpan.FromSeconds(1),
            };
            var hub = new LabHub(options, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState { Step = 7 });
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(60));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), stop.Token);
            Directory.CreateDirectory(LabHub.UpdatesPath(folder));
            File.WriteAllText(LabHub.UpdateResultPath(folder), """{"ok":false,"message":"GitHub did not answer"}""");
            File.WriteAllText(LabHub.UpdateCheckPath(folder), """{"ok":true,"newest":"9.9.9","newer":true}""");
            new HubLog(LabHub.UpdatesPath(folder), "update").Write("the updater says");
            var state = await console.ServerStatusAsync(stop.Token);
            Assert.Equal(LabUpdates.Version, state["hub_version"]!.GetValue<string>(), "the program");
            Assert.Equal(7, state["model"]!["version"]!.GetValue<int>(), "the model");
            Assert.Equal("a test", state["model"]!["source"]!.GetValue<string>(), "where it came from");
            Assert.Equal(0, state["fonts"]!.GetValue<int>(), "no fonts: no measuring (the console says so)");
            Assert.True(DateTimeOffset.Parse(state["now"]!.GetValue<string>(), System.Globalization.CultureInfo.InvariantCulture) > DateTimeOffset.Now.AddMinutes(-1), "the server's clock");
            Assert.True(state["disk"]?["free_mb"]?.GetValue<long>() > 0, "free space");
            Assert.Equal("GitHub did not answer", state["last_update"]!["message"]!.GetValue<string>(), "the updater's last result");
            Assert.Equal("9.9.9", state["last_check"]!["newest"]!.GetValue<string>(), "what the daily look found");
            Assert.True((await console.ServerLogAsync("update", 10, stop.Token))[^1].EndsWith("the updater says", StringComparison.Ordinal), "the log of the updater is in its own folder");

            await console.ConfigureAsync(new JsonObject { ["alias"] = new JsonObject { ["computer"] = "PC-02", ["name"] = "Pri okne" } }, stop.Token);
            var lines = await console.ServerLogAsync("hub", 100, stop.Token);
            Assert.True(lines.Any(l => l.Contains("console (main key) connected", StringComparison.Ordinal)), "the log has the console");
            Assert.True(lines.Any(l => l.Contains("changed the configuration", StringComparison.Ordinal) && l.Contains("Pri okne", StringComparison.Ordinal)), "and what it changed");
            Assert.Equal(0, (await console.ServerLogAsync("../console.key", 10, stop.Token)).Count, "only the hub's own logs");

            // the model from the release: a request for the updater (root), which the hub never runs itself
            Assert.True(await console.ServerModelFromReleaseAsync(stop.Token), "the request is left");
            Assert.True(JsonNode.Parse(File.ReadAllText(LabHub.UpdateRequestPath(folder)))!["model"]!.GetValue<bool>(), "for the updater");
            Assert.True((await console.ServerStatusAsync(stop.Token))["update_waiting"]!.GetValue<bool>(), "the console sees it waiting");

            // a computer switched off without closing its connection: silent, so after a while gone
            using (var raw = new TcpClient())
            {
                await raw.ConnectAsync(IPAddress.Loopback, hub.Port, stop.Token);
                using var quiet = await LabChannel.ConnectAsync(raw.GetStream(), LabRole.Agent, "PC-77", ChannelTests.Enrolled(folder, "PC-77"), stop.Token);
                JsonNode? Connected(JsonObject snapshot) => snapshot["agents"]!.AsArray().FirstOrDefault(a => a!["name"]!.GetValue<string>() == "PC-77")?["connected"];
                var seen = await console.SnapshotAsync(stop.Token);
                for (var i = 0; i < 20 && Connected(seen)?.GetValue<bool>() != true; i++)
                {
                    await Task.Delay(50);
                    seen = await console.SnapshotAsync(stop.Token);
                }

                Assert.True(Connected(seen)?.GetValue<bool>() == true, "it came");
                await Task.Delay(2500);
                Assert.True(Connected(await console.SnapshotAsync(stop.Token))?.GetValue<bool>() == false, "silent: gone, although its connection is open");
            }

            Assert.True(await console.RestartServerAsync(stop.Token), "a restart");
            await hubTask.WaitAsync(TimeSpan.FromSeconds(20));
            Assert.True(hub.RestartAsked && !stop.IsCancellationRequested, "the hub ended by itself (its service starts it again)");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(LabHub.UpdatesPath(folder), recursive: true);
        }
    }

    [Test]
    public static async Task TheTestModeLetsTheChosenComputersLearnNow()
    {
        var fonts = new[] { "/usr/share/fonts/truetype/dejavu", @"C:\Windows\Fonts" }.Where(Directory.Exists).ToArray();
        if (fonts.Length == 0)
        {
            throw new SkipException("no fonts on this computer");
        }

        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-testmode-{Environment.ProcessId}");
        try
        {
            // a Wednesday morning: outside the time of learning (15:00–06:00, no weekends)
            var t0 = DateTime.Now;
            var log = new List<string>();
            var options = new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                RoundMinutes = 0.06,
                GraceMinutes = 0.1,
                BatchSize = 8,
                Schedule = new LabSchedule(new TimeOnly(15, 0), new TimeOnly(6, 0), false),
                AutoWake = false,
                Now = () => new DateTime(2026, 11, 4, 10, 0, 0) + (DateTime.Now - t0),
                Log = line => { lock (log) { log.Add(line); } },
            };
            var hub = new LabHub(options, OcrWeights.Create(OcrTrainingTests.Tiny(8, 8), 5), new OcrLearningState { PlanStart = 0, PlanEnd = 50, PlanRate = 1e-3 });
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(90));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            var agents = new[] { "PC-01", "PC-02" }.Select(name => new LabAgent(new LabAgentOptions
            {
                Hub = "127.0.0.1",
                Port = hub.Port,
                Name = name,
                Key = ChannelTests.Enrolled(folder, name),
                Fonts = fonts,
                StatusSeconds = 1,
                OthersLimit = 101,
            }).RunAsync(stop.Token)).ToArray();
            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), stop.Token);
            JsonObject Agent(JsonObject snapshot, string name) => snapshot["agents"]!.AsArray().OfType<JsonObject>().First(a => a["name"]!.GetValue<string>() == name);
            while (!stop.IsCancellationRequested && (await console.SnapshotAsync(stop.Token))["agents"]!.AsArray().Count(a => a!["state"]!.GetValue<string>() == "waiting") < 2)
            {
                await Task.Delay(200);
            }

            await Task.Delay(1500);
            Assert.Equal(0, hub.Version, "outside the time of learning nothing is learned");

            var answer = await console.StartTestAsync(["PC-01", "PC-99"], 0.25, 1, 0.5, eco: false, stop.Token);
            Assert.Equal(1, answer["computers"]!.GetValue<int>(), "only the known computer that was chosen");
            var snapshot = await console.SnapshotAsync(stop.Token);
            Assert.True(snapshot["test"] is JsonObject, "the console sees the test");
            Assert.True(Agent(snapshot, "PC-01")["test"]!.GetValue<bool>() && !Agent(snapshot, "PC-02")["test"]!.GetValue<bool>(), "and on which computer");
            while (hub.Version < 1 && !stop.IsCancellationRequested)
            {
                await Task.Delay(200);
            }

            Assert.True(hub.Version >= 1, "the chosen computer learned now, and it is kept");
            Assert.True(File.ReadAllLines(Path.Combine(folder, "rounds.jsonl")).All(l => JsonNode.Parse(l)!["computers"]!.GetValue<int>() == 1), "alone");
            var status = Agent(await console.SnapshotAsync(stop.Token), "PC-01")["status"]!;
            Assert.Equal(1.0, status["duty"]!.GetValue<double>(), "with the load of the test");

            // the time of the test runs out by itself; the other computer never took part
            while (!stop.IsCancellationRequested && (await console.SnapshotAsync(stop.Token))["test"] is JsonObject)
            {
                await Task.Delay(200);
            }

            // the hub's next step notes the end
            for (var i = 0; i < 50 && !stop.IsCancellationRequested; i++)
            {
                lock (log)
                {
                    if (log.Any(l => l.Contains("is over", StringComparison.Ordinal)))
                    {
                        break;
                    }
                }

                await Task.Delay(100);
            }

            snapshot = await console.SnapshotAsync(stop.Token);
            Assert.Equal(0, Agent(snapshot, "PC-02")["rounds"]!.GetValue<int>(), "the computer that was not chosen waited");
            lock (log)
            {
                Assert.True(log.Any(l => l.Contains("started a test", StringComparison.Ordinal)) && log.Any(l => l.Contains("is over", StringComparison.Ordinal)), "the log has the test");
            }

            // a test of all: the load changed while it runs (the end stays), then ended gently
            var all = await console.StartTestAsync(null, 30, 0.25, 0.25, eco: true, stop.Token);
            Assert.Equal(2, all["computers"]!.GetValue<int>(), "all connected");
            var changed = await console.StartTestAsync(null, 5, 0.75, 0.5, eco: true, stop.Token, keepTime: true);
            Assert.Equal(all["test"]!["until"]!.GetValue<string>(), changed["test"]!["until"]!.GetValue<string>(), "the end stays");
            Assert.Equal(0.75, changed["test"]!["duty"]!.GetValue<double>(), "the new load");
            Assert.True((await console.StopTestAsync(stop.Token))["stopped"]!.GetValue<bool>(), "stopped");
            Assert.True((await console.SnapshotAsync(stop.Token))["test"] is null, "no test any more");
            stop.Cancel();
            await hubTask;
            await Task.WhenAll(agents);
        }
        finally
        {
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
                // a file still held by a computer that is ending; the temporary folder goes with the next cleanup
            }
        }
    }

    [Test]
    public static void TheStrainOfAComputerIsJudgedByItsOwnMeasure()
    {
        var judge = new StrainJudge();
        MachineSample Busy(double cpu = 70, double others = 5, double memoryUsed = 50) => new(cpu, cpu - others, memoryUsed, 16, null, null, 8);
        var fine = new StrainSignals(Performance: 104, Limit: 100, Queue: 1, FreeMb: 8000, PagesIn: 0, DiskBusy: 5);
        for (var i = 0; i < 20; i++)
        {
            Assert.Equal(0, judge.Judge(Busy(), fine, eco: false, learning: true).Level, "a computer that copes");
        }

        Assert.True(judge.UsualPerformance(false) is > 100 and < 110, "its usual speed is learned");

        // the processor slows down to 70 % of its usual speed (heat): one sample is no struggle, a few are
        var hot = fine with { Performance = 73 };
        Assert.Equal(0, judge.Judge(Busy(), hot, false, true).Level, "one sample is not enough");
        Assert.Equal(0, judge.Judge(Busy(), hot, false, true).Level, "two neither");
        var strain = judge.Judge(Busy(), hot, false, true);
        Assert.Equal(2, strain.Level, "it struggles");
        Assert.True(strain.Reasons.Any(r => r.Code == "slow" && r.Value is > 65 and < 75), "because it is slow (share of the usual)");
        for (var i = 0; i < 6; i++)
        {
            judge.Judge(Busy(), fine, false, true);
        }

        Assert.Equal(0, judge.Judge(Busy(), fine, false, true).Level, "and it recovers");

        // the efficient mode has its own measure: a slower clock there is the purpose, not a struggle
        for (var i = 0; i < 8; i++)
        {
            Assert.Equal(0, judge.Judge(Busy(), fine with { Performance = 55 }, eco: true, learning: true).Level, "eco is slower on purpose");
        }

        // the firmware lowers the ceiling, threads wait, memory runs out, others take the processor
        var other = new StrainJudge();
        Strain Last(StrainSignals signals, MachineSample sample)
        {
            Strain result = new(0, []);
            for (var i = 0; i < 6; i++)
            {
                result = other.Judge(sample, signals, false, true);
            }

            return result;
        }

        Assert.True(Last(fine with { Limit = 70 }, Busy()) is { Level: 2 } a && a.Reasons.Any(r => r.Code == "limit"), "the firmware's ceiling");
        Assert.True(Last(fine with { Queue = 12 }, Busy()) is { Level: 1 } b && b.Reasons.Any(r => r.Code == "queue"), "threads wait");
        Assert.True(Last(fine with { FreeMb = 250, PagesIn = 150 }, Busy()) is { Level: 2 } c && c.Reasons.Any(r => r.Code == "memory") && c.Reasons.Any(r => r.Code == "paging"), "memory is short");
        Assert.Equal(0, Last(fine with { FreeMb = 8600, PagesIn = 500 }, Busy(cpu: 1, others: 1)).Level, "files read with free memory (an idle computer after an update) are no struggle");
        Assert.True(Last(fine, Busy(cpu: 97, others: 65)) is { Level: 1 } d && d.Reasons.Any(r => r.Code == "others") && d.Reasons.Any(r => r.Code == "full"), "someone else takes it: busy, not struggling");

        // a ceiling the power plan keeps the whole time is this computer's usual one, not a struggle
        var plan = new StrainJudge();
        for (var i = 0; i < 20; i++)
        {
            plan.Judge(Busy(), fine with { Limit = 85 }, false, true);
        }

        Assert.Equal(0, plan.Judge(Busy(), fine with { Limit = 85 }, false, true).Level, "the power plan's ceiling");
        Strain lower = new(0, []);
        for (var i = 0; i < 4; i++)
        {
            lower = plan.Judge(Busy(), fine with { Limit = 55 }, false, true);
        }

        Assert.True(lower.Level == 2 && lower.Reasons.Any(r => r.Code == "limit"), "but a fall below it is");
        Assert.Equal(0, new StrainJudge().Judge(Busy(cpu: 2, others: 1), fine with { Limit = 40 }, false, false).Level, "an idle computer is never slow");

        // a computer that just started: one bad sample is no struggle (three of six are needed)
        var start = new StrainJudge();
        Assert.Equal(0, start.Judge(Busy(), fine with { FreeMb = 200 }, false, false).Level, "the first sample alone");

        // the learning slows down against what this computer usually learns
        var learning = new StrainJudge();
        foreach (var speed in new[] { 10.0, 10.2, 9.9, 10.1 })
        {
            learning.Round(speed, eco: false, threads: 4, duty: 0.5);
        }

        learning.Round(5, eco: false, threads: 4, duty: 0.5);
        Strain slow = new(0, []);
        for (var i = 0; i < 4; i++)
        {
            slow = learning.Judge(Busy(), fine, false, learning: true, threads: 4, duty: 0.5);
        }

        Assert.True(slow.Level == 2 && slow.Reasons.Any(r => r.Code == "learning" && r.Value is > 45 and < 55), "half of its usual speed");

        // with more threads (a test at full load) every thread learns slower by nature: compared only with the same
        var more = new StrainJudge();
        foreach (var speed in new[] { 10.0, 10.2, 9.9, 10.1 })
        {
            more.Round(speed, eco: false, threads: 4, duty: 0.5);
        }

        more.Round(5.5, eco: false, threads: 8, duty: 1);
        Strain full = new(0, []);
        for (var i = 0; i < 4; i++)
        {
            full = more.Judge(Busy(), fine, false, learning: true, threads: 8, duty: 1);
        }

        Assert.Equal(0, full.Level, "a new load has no measure yet, so no struggle");
        Assert.Equal(2, slow.ToJson()["level"]!.GetValue<int>(), "for the console");
    }

    [Test]
    public static void TheServerKeepsTheAverageAndTheBestModel()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-models-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            var shape = OcrTrainingTests.Tiny();
            var start = OcrWeights.Create(shape, 1);
            var models = new LabModels(folder, start);
            var next = OcrWeights.Create(shape, 2);
            models.Add(next, 1);
            var average = models.Average();
            var (a, s, n) = (average.OutWeight[3], start.OutWeight[3], next.OutWeight[3]);
            Assert.Near(LabModels.Keep * s + (1 - LabModels.Keep) * n, a, 1e-6, "nine tenths of the average, a tenth of the new version");
            Assert.Near(LabModels.Keep * start.Convs[0].Mean[1] + (1 - LabModels.Keep) * next.Convs[0].Mean[1], average.Convs[0].Mean[1], 1e-6, "the running statistics too");
            Assert.Equal(a, new LabModels(folder, start).Average().OutWeight[3], "the average is kept on disk");

            var time = new DateTime(2026, 11, 6, 20, 0, 0);
            Assert.True(models.Best is null && models.BestFile() is null, "no best before a test");
            Assert.True(models.Offer(next, 6, "model", 1.4, 0.9, time), "the first tested model is the best");
            Assert.True(!models.Offer(average, 6, "average", 1.5, 0.9, time), "a worse one is not");
            Assert.True(models.Offer(average, 12, "average", 1.2, 1.0, time), "the mean of both CER decides: (1.2 + 1.0) / 2 < (1.4 + 0.9) / 2");
            Assert.Equal("average", models.Best!["kind"]!.GetValue<string>(), "which one is the best");
            Assert.True(models.BestFile() is { Length: > 1000 }, "the best as a reader file");
            Assert.Equal(12, new LabModels(folder, start).Best!["version"]!.GetValue<int>(), "the best is remembered");
            LabModels.Forget(folder);
            Assert.True(new LabModels(folder, start).Best is null && !File.Exists(LabModels.AveragePath(folder)), "a new start forgets both");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    [Test]
    public static void TheMovingLoadFindsTheLoadThatLearnsMost()
    {
        // a small processor: more load learns more up to half the way, past it fewer lines (it slows down when hot)
        static double LinesPerSecond(double level) => level <= 0.5 ? 50 + (60 * level) : 80 - (80 * (level - 0.5));
        var control = new LoadControl();
        var t = new DateTime(2026, 11, 12, 15, 0, 0, DateTimeKind.Utc);
        double lines = 0;
        var levels = new List<double>();
        for (var s = 0; s < 3 * 3600; s += 10)
        {
            lines += 10 * LinesPerSecond(control.Level);
            control.Look(t.AddSeconds(s), 0, 2, null, 90, null, (long)lines);
            levels.Add(control.Level);
        }

        Assert.Equal(0.5, control.Level, "it stays where it learns most");
        Assert.Equal(0.5, control.Top, "and does not go past it for a while");
        Assert.Equal("slower", control.Holding, "because higher learns fewer lines");
        Assert.True(levels.Max() <= 0.625, "it tried one step higher, no more");
        Assert.True(control.Speed is > 75, $"it measures the lines per second ({control.Speed})");
    }

    [Test]
    public static void TheEfficiencyComparesTheMovingLoadWithTheFixedOne()
    {
        System.Text.Json.Nodes.JsonObject Line(int round, bool moving, double lines, double threads, double duty, string? held = null) => new()
        {
            ["time"] = "2026-11-06T20:00:00",
            ["round"] = round,
            ["computer"] = "PC-01",
            ["group"] = "A",
            ["lines"] = lines,
            ["seconds"] = 600.0,
            ["threads"] = threads,
            ["duty"] = duty,
            ["moving"] = moving,
            ["moving_level"] = moving ? 0.5 : null,
            ["moving_backs"] = moving ? 2.0 : null,
            ["moving_held"] = held,
            ["cpu_own"] = moving ? 40.0 : 25.0,
            ["strain"] = 0.0,
        };
        var summary = EfficiencyLog.Summary([Line(1, false, 30_000, 10, 0.5), Line(2, true, 54_000, 12, 0.75, "warm:3,strain:1"), Line(3, true, 54_000, 12, 0.75, "warm:1")]);
        var m = summary["computers"]![0]!["moving"]!;
        Assert.Equal(2, m["rounds"]!.GetValue<int>(), "rounds with the moving load");
        Assert.Equal(1, m["fixed_rounds"]!.GetValue<int>(), "rounds with the fixed load");
        Assert.Equal(90.0, m["per_second"]!.GetValue<double>(), "lines per second of a round, moving");
        Assert.Equal(50.0, m["per_second_fixed"]!.GetValue<double>(), "and fixed");
        Assert.Equal(10.0, m["per_thread"]!.GetValue<double>(), "per working thread: 108 000 lines / (1200 s · 0.75 · 12)");
        Assert.Equal("warm", m["held"]![0]!["code"]!.GetValue<string>(), "what held it most");
        Assert.Equal(4, m["held"]![0]!["looks"]!.GetValue<int>(), "in how many looks");
        Assert.True(summary["moving"] is not null && summary["groups"]![0]!["moving"] is not null, "for all and for the group too");
        Assert.True(EfficiencyLog.Summary([Line(1, false, 30_000, 10, 0.5)])["moving"] is null, "nothing where it never ran");
    }

    [Test]
    public static void TheMovingLoadAddsWhileCalmAndGivesBackAtTrouble()
    {
        var control = new LoadControl();
        var t = new DateTime(2026, 11, 6, 18, 0, 0, DateTimeKind.Utc);
        bool Calm(double minutes) => control.Look(t.AddMinutes(minutes), 0, 3, 60, 90, null);
        Assert.True(!Calm(0), "not at once");
        Assert.True(!Calm(1.5), "calm for two minutes first");
        Assert.True(Calm(2) && control.Level == LoadControl.Up, "an eighth of the way after two calm minutes");
        Assert.True(!Calm(3), "two minutes between additions");
        Assert.True(Calm(4) && control.Level == 2 * LoadControl.Up, "another eighth");
        Assert.True(control.Look(t.AddMinutes(4.5), 1, 3, 60, 90, null) && control.Level == LoadControl.Up && control.Holding == "strain", "strain gives back half");
        Assert.True(!control.Look(t.AddMinutes(4.6), 1, 3, 60, 90, null), "at most every half minute");
        Assert.True(!Calm(7) && !Calm(9), "five minutes of waiting after giving back");
        Assert.True(Calm(9.5) && control.Level == 2 * LoadControl.Up && control.Holding is null, "then it adds again");
        Assert.True(control.Look(t.AddMinutes(10), 0, 3, 83, 90, null) && control.Holding == "warm", "near the limit of temperature it gives back");
        Assert.True(control.Look(t.AddMinutes(11), 0, 20, 60, 90, null) && control.Holding == "others", "other programs");
        control.Look(t.AddMinutes(12), 0, 3, 60, 90, 30);
        Assert.True(control.Holding == "user" && control.Level == 0, "someone at the keyboard: back to the set load");
        for (var m = 20; m < 60; m += 2)
        {
            Calm(m);
        }

        Assert.Equal(1.0, control.Level, "at most the whole way");

        var settings = LoadSettings.From(new System.Text.Json.Nodes.JsonObject { ["duty"] = 0.5, ["cores"] = 0.5, ["moving"] = true, ["duty_max"] = 1.0, ["cores_max"] = 1.0 });
        Assert.Equal((1.0, 14), control.Load(settings, 20, 14), "the most: all the time, but not past the physical cores");
        Assert.Equal((1.0, 20), control.Load(settings, 20, null), "unknown cores: the share asked for");
        control.Reset();
        Assert.Equal((0.5, 10), control.Load(settings, 20, 14), "the set load is the floor");
        Assert.Equal((0.5, 12), control.Load(settings with { Cores = 0.6, CoresMax = 0.6 }, 20, 8), "a floor above the physical cores stays");
        for (var m = 60; m < 90; m += 2)
        {
            Calm(m);
        }

        Assert.Equal((1.0, 3), control.Load(settings, 4, 4), "cores without a second thread: one left for drawing the lines");
        var low = LoadSettings.From(new System.Text.Json.Nodes.JsonObject { ["duty"] = 0.6, ["duty_max"] = 0.3 });
        Assert.Equal(0.6, low.DutyMax, "the most is never below the set load");
    }

    [Test]
    public static void TheOtherProgramsThatTakeTheProcessorAreNamed()
    {
        if (!OperatingSystem.IsLinux() || !File.Exists("/bin/sh"))
        {
            throw new SkipException("a busy program of the test needs /bin/sh");
        }

        var machine = new Machine();
        using var busy = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("/bin/sh", ["-c", "while :; do :; done"]) { UseShellExecute = false })!;
        try
        {
            machine.Others();
            Thread.Sleep(1500);
            var others = machine.Others();
            var named = string.Join(", ", others.Select(o => $"{o.Name} {o.Share:0.0}"));
            Assert.True(others.Any(o => o.Name == "sh" && o.Share > 100.0 / Environment.ProcessorCount / 2), $"the busy program is named with its share ({named})");
            Assert.True(others.Zip(others.Skip(1)).All(p => p.First.Share >= p.Second.Share), "the busiest first");
        }
        finally
        {
            busy.Kill();
        }
    }

    [Test]
    public static void TheHubStartsFromTheLearningFileTheUpdaterLeft()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-start-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        Directory.CreateDirectory(LabHub.UpdatesPath(folder));
        try
        {
            var said = new List<string>();
            LabHub.TakeStartModel(folder, said.Add);
            Assert.Equal(0, said.Count, "nothing left: nothing changes");

            var lab = OcrWeights.Create(OcrTrainingTests.Tiny(), 1);
            OcrFiles.SaveTraining(LabHub.ModelPath(folder), lab, new AdamW(), new OcrLearningState { Step = 40 }, new JsonObject { ["source"] = "IRIS lab: learned on the computers of a classroom" });
            var release = OcrWeights.Create(OcrTrainingTests.Tiny(), 2);
            OcrFiles.SaveTraining(LabHub.StartModelPath(folder), release, new AdamW(), new OcrLearningState { Step = 83080 }, new JsonObject { ["source"] = "tools/ocr/train.py checkpoint, step 83080" });
            LabHub.TakeStartModel(folder, said.Add);
            Assert.Equal(83080, OcrFiles.LoadTraining(LabHub.ModelPath(folder)).State.Step, "the model is the release's");
            Assert.True(File.Exists(LabHub.StartModelPath(folder)), "the updater's file stays where it is (the hub may only read there)");
            var before = Directory.GetFiles(folder, "lab-model-before-*.iris");
            Assert.Equal(1, before.Length, "the model before is kept");
            Assert.Equal(40, OcrFiles.LoadTraining(before[0]).State.Step, "as it was");

            var words = said.Count;
            LabHub.TakeStartModel(folder, said.Add);
            Assert.Equal(words, said.Count, "the same file is taken only once");

            // a broken file changes nothing
            File.WriteAllText(LabHub.StartModelPath(folder), "not a model");
            LabHub.TakeStartModel(folder, said.Add);
            Assert.Equal(83080, OcrFiles.LoadTraining(LabHub.ModelPath(folder)).State.Step, "the model stays");
            Assert.Equal(0, Directory.GetFiles(folder, "start-model*.iris").Length, "nothing of it is left");
            Assert.True(said[^1].Contains("cannot be read", StringComparison.Ordinal), "and said");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(LabHub.UpdatesPath(folder), recursive: true);
        }
    }

    [Test]
    public static void TheLogStaysSmallAndItsEndIsRead()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-lab-log-{Environment.ProcessId}");
        try
        {
            var log = new HubLog(folder, "update");
            var line = new string('x', 1000);
            for (var i = 0; i < 2200; i++)
            {
                log.Write($"{i} {line}");
            }

            Assert.True(File.Exists(Path.Combine(folder, "logs", "update.1.log")), "an older part");
            Assert.True(new FileInfo(log.FilePath).Length < HubLog.Limit, "a small new part");
            var tail = HubLog.Tail(folder, "update", 3);
            Assert.Equal(3, tail.Count, "three lines");
            Assert.True(tail[^1].Contains("2199 ", StringComparison.Ordinal), "the newest last");
            Assert.True(tail[0].Contains("2197 ", StringComparison.Ordinal), "in order");

            var writer = new StringWriter();
            var tee = log.Tee(writer);
            tee.WriteLine("the updater says\nin two lines");
            tee.Write("and a last one");
            tee.Flush();
            Assert.True(writer.ToString().StartsWith("the updater says", StringComparison.Ordinal), "the output goes on");
            Assert.Equal("and a last one", log.Last, "the last line for the result");
            Assert.True(HubLog.Tail(folder, "update", 3)[0].EndsWith("  the updater says", StringComparison.Ordinal), "every line with the time");
        }
        finally
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }
    }

    private static string? Ui(JsonObject? agent) => agent?["status"]?["state"]?.GetValue<string>();

    private static async Task AssertFails<T>(Func<Task<T>> action, string what)
    {
        try
        {
            await action();
        }
        catch (Exception e) when (e is IOException or LabProtocolException or System.Net.Sockets.SocketException)
        {
            return;
        }

        throw new InvalidOperationException($"{what}: should have failed");
    }

    // a signed set of programs in the folder of the server's updater
    private static void Put(string folder, TestSigner key, string version, params (string Name, byte[] Data)[] files)
    {
        var target = Path.Combine(LabHub.UpdatesPath(folder), version);
        Directory.CreateDirectory(target);
        var (json, signature) = key.Manifest(version, files);
        File.WriteAllBytes(Path.Combine(target, UpdateManifest.ManifestName), json);
        File.WriteAllBytes(Path.Combine(target, UpdateManifest.SignatureName), signature);
        foreach (var (name, data) in files)
        {
            File.WriteAllBytes(Path.Combine(target, name), data);
        }
    }

    [Test]
    public static void FirmwareTablesAreRead()
    {
        // an invented computer: maker, model, service tag, BIOS, case, processor, two memory modules and an empty slot
        var system = new byte[23];
        system[0] = 1; // maker
        system[1] = 2; // model
        system[2] = 3; // version: a placeholder
        system[3] = 4; // serial
        for (var i = 0; i < 16; i++)
        {
            system[4 + i] = (byte)(i + 1);
        }

        system[22] = 5; // family
        var processor = new byte[0x2A - 4];
        processor[0x04 - 4] = 1;
        processor[0x07 - 4] = 2;
        processor[0x10 - 4] = 3;
        BitConverter.GetBytes((ushort)4800).CopyTo(processor, 0x14 - 4);
        processor[0x18 - 4] = 0x41; // populated, enabled
        processor[0x23 - 4] = 14;
        processor[0x25 - 4] = 20;
        byte[] Module(ushort megabytes, byte slot)
        {
            var m = new byte[0x22 - 4];
            BitConverter.GetBytes(megabytes).CopyTo(m, 0x0C - 4);
            m[0x10 - 4] = slot;
            m[0x12 - 4] = 0x1A; // DDR4
            BitConverter.GetBytes((ushort)3200).CopyTo(m, 0x15 - 4);
            m[0x1A - 4] = 2;
            BitConverter.GetBytes((ushort)3200).CopyTo(m, 0x20 - 4);
            return m;
        }

        var table = Concat(
            Structure(0, [1, 2, 0, 0, 3], "Example BIOS Ltd.", "1.23.0", "05/06/2026"),
            Structure(1, system, "Example Corp", "Desk 3000", "To Be Filled By O.E.M.", "TEST0001", "Desk"),
            Structure(3, [1, 6, 0, 2, 0], "Example Corp", "TEST0001"),
            Structure(4, processor, "SOCKET 0", "Example Chips", "Example Core 9 900"),
            Structure(17, Module(8192, 1), "DIMM 1", "PART-8G"),
            Structure(17, Module(0, 1), "DIMM 2"),
            Structure(17, Module(8192, 1), "DIMM 3", "PART-8G"),
            Structure(127, []));
        var json = SmBios.Parse(table);
        Assert.Equal("Example Corp", json["maker"]?.GetValue<string>(), "maker");
        Assert.Equal("Desk 3000", json["model"]?.GetValue<string>(), "model");
        Assert.Equal("TEST0001", json["serial"]?.GetValue<string>(), "service tag");
        Assert.True(json["version"] is null, "a placeholder of the firmware counts as missing");
        Assert.Equal("1.23.0", json["bios"]?["version"]?.GetValue<string>(), "BIOS");
        Assert.Equal("mini tower", json["chassis"]?["type"]?.GetValue<string>(), "case");
        Assert.Equal("Example Core 9 900", json["cpu"]?["name"]?.GetValue<string>(), "processor");
        Assert.Equal(14, json["cpu"]?["cores"]?.GetValue<int>() ?? 0, "cores");
        Assert.Equal(20, json["cpu"]?["threads"]?.GetValue<int>() ?? 0, "threads");
        var modules = json["memory_modules"]!.AsArray();
        Assert.Equal(2, modules.Count, "two modules, the empty slot left out");
        Assert.True(modules.All(m => m!["size_gb"]!.GetValue<double>() == 8 && m["type"]!.GetValue<string>() == "DDR4" && m["speed"]!.GetValue<int>() == 3200), "8 GB DDR4-3200 each");
        Assert.True(json["uuid"]?.GetValue<string>() is { Length: 36 }, "the UUID");
        Assert.True(SmBios.Parse([1, 2, 3]).Count == 0 && SmBios.Parse(Structure(1, [9, 9], "x")).Count == 0, "broken tables give nothing, no exception");
        var here = Inventory.Collect();
        Assert.True(here["cpu"]?["logical"]?.GetValue<int>() == Environment.ProcessorCount, "the inventory of this computer has its processor");

        static byte[] Structure(byte type, byte[] fields, params string[] strings)
        {
            var bytes = new List<byte> { type, (byte)(4 + fields.Length), 0, 0 };
            bytes.AddRange(fields);
            foreach (var text in strings)
            {
                bytes.AddRange(System.Text.Encoding.Latin1.GetBytes(text));
                bytes.Add(0);
            }

            bytes.Add(0);
            if (strings.Length == 0)
            {
                bytes.Add(0);
            }

            return [.. bytes];
        }

        static byte[] Concat(params byte[][] parts) => [.. parts.SelectMany(p => p)];
    }

    [Test]
    public static void SettingsGoFromAllToTheGroupToTheComputer()
    {
        var config = new LabConfig();
        var defaults = new JsonObject { ["duty"] = 0.5, ["cores"] = 0.5, ["eco"] = true, ["hot"] = 90.0, ["learn"] = true };
        Assert.True(config.Apply(JsonNode.Parse("""{"settings":{"scope":"all","values":{"duty":0.7,"cores":3,"evil":"rm -rf"}}}""")!.AsObject()), "all");
        Assert.True(config.Apply(JsonNode.Parse("""{"settings":{"scope":"group","name":"Desk 3000","values":{"cores":0.25,"eco":false}}}""")!.AsObject()), "a hardware group");
        Assert.True(config.Apply(JsonNode.Parse("""{"settings":{"scope":"computer","name":"PC-02","values":{"duty":0.3}}}""")!.AsObject()), "one computer");
        Assert.True(config.Apply(JsonNode.Parse("""{"alias":{"computer":"PC-02","name":"Miesto 2"}}""")!.AsObject()), "a name");
        Assert.True(!config.Apply(JsonNode.Parse("""{"command":"format"}""")!.AsObject()), "nothing else");
        var first = config.Effective(defaults, "PC-01", "Desk 3000");
        Assert.True(first["duty"]!.GetValue<double>() == 0.7 && first["cores"]!.GetValue<double>() == 0.25 && !first["eco"]!.GetValue<bool>(), "PC-01: all, then its model's group");
        Assert.True(first["evil"] is null, "unknown settings are dropped");
        var second = config.Effective(defaults, "PC-02", "Desk 3000");
        Assert.True(second["duty"]!.GetValue<double>() == 0.3 && second["cores"]!.GetValue<double>() == 0.25, "PC-02: its own share of time wins");
        Assert.True(config.Effective(defaults, "PC-09", "Other 1")["cores"]!.GetValue<double>() == 1, "cores are held at most 1 (100 %)");
        config.Apply(JsonNode.Parse("""{"group":{"computer":"PC-01","name":"Rad A"}}""")!.AsObject());
        Assert.Equal("Rad A", config.GroupOf("PC-01", "Desk 3000"), "a group set by hand wins over the model");
        Assert.True(config.Effective(defaults, "PC-01", "Desk 3000")["eco"]!.GetValue<bool>(), "and the model's settings no longer apply");
        var path = Path.Combine(Path.GetTempPath(), $"iris-lab-config-{Environment.ProcessId}.json");
        try
        {
            config.Save(path);
            var again = LabConfig.Load(path);
            Assert.Equal("Miesto 2", again.Aliases["PC-02"], "names are kept");
            Assert.True(again.Effective(defaults, "PC-02", "Desk 3000").ToJsonString() == second.ToJsonString(), "settings are kept");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public static void TheMovingLoadIsSetForAGroupOrManyComputersAtOnce()
    {
        var config = new LabConfig();
        var defaults = new JsonObject { ["duty"] = 0.5, ["cores"] = 0.5, ["moving"] = false, ["duty_max"] = 1.0, ["cores_max"] = 1.0 };
        Assert.True(config.Apply(JsonNode.Parse("""{"settings":{"scope":"computer","name":"PC-03","values":{"moving":false,"hot":80}}}""")!.AsObject()), "an own setting before");

        // the whole group on with 75/70; the computer that set the moving load itself follows the group again
        Assert.True(config.Apply(JsonNode.Parse("""
            {"merge":[{"scope":"group","names":["Desk 3000"],"set":{"moving":true,"duty_max":0.75,"cores_max":0.7}},
                      {"scope":"computer","names":["PC-03"],"remove":["moving","duty_max","cores_max"]}]}
            """)!.AsObject()), "a group and its computers in one change");
        foreach (var pc in new[] { "PC-01", "PC-02", "PC-03" })
        {
            var effective = config.Effective(defaults, pc, "Desk 3000");
            Assert.True(effective["moving"]!.GetValue<bool>() && effective["duty_max"]!.GetValue<double>() == 0.75 && effective["cores_max"]!.GetValue<double>() == 0.7, $"{pc}: on with 75/70");
        }

        Assert.True(config.ComputerSettings["PC-03"]["hot"]!.GetValue<double>() == 80, "its other own settings stay");

        // two computers off, one back to the group
        Assert.True(config.Apply(JsonNode.Parse("""{"merge":[{"scope":"computer","names":["PC-01","PC-02"],"set":{"moving":false}}]}""")!.AsObject()), "the ticked ones off");
        Assert.True(!config.Effective(defaults, "PC-01", "Desk 3000")["moving"]!.GetValue<bool>() && config.Effective(defaults, "PC-02", "Desk 3000")["duty_max"]!.GetValue<double>() == 0.75, "off, the bounds of the group kept");
        Assert.True(config.Apply(JsonNode.Parse("""{"merge":[{"scope":"computer","names":["PC-02"],"remove":["moving"]}]}""")!.AsObject()), "back to the group");
        Assert.True(config.Effective(defaults, "PC-02", "Desk 3000")["moving"]!.GetValue<bool>() && !config.ComputerSettings.ContainsKey("PC-02"), "follows the group, nothing of its own left");

        // all or nothing: a wrong part refuses the whole change
        Assert.True(!config.Apply(JsonNode.Parse("""{"merge":[{"scope":"group","names":["Desk 3000"],"set":{"moving":false}},{"scope":"all","names":["x"]}]}""")!.AsObject()), "an unknown scope");
        Assert.True(!config.Apply(JsonNode.Parse("""{"merge":[{"scope":"computer","names":[""],"set":{"moving":false}}]}""")!.AsObject()), "an empty name");
        Assert.True(config.Effective(defaults, "PC-03", "Desk 3000")["moving"]!.GetValue<bool>(), "nothing of a refused change applied");
        Assert.True(config.Apply(JsonNode.Parse("""{"merge":[{"scope":"group","names":["Desk 3000"],"set":{"duty_max":7,"evil":1},"remove":["format"]}]}""")!.AsObject()), "values cleaned");
        Assert.True(config.GroupSettings["Desk 3000"]["duty_max"]!.GetValue<double>() == 1 && config.GroupSettings["Desk 3000"]["evil"] is null, "held in range, unknown dropped");
    }

    [Test]
    public static void TheStewardStartsTheNextPlanByWhatTheLastOneBrought()
    {
        // tests every 6 versions; the plan ran from version 600 to 1200; the best before it read 1.00 % (mean)
        static List<PlanTest> Tests(double during, double? average = null) =>
        [
            new(594, 1.2, 0.8, 1.25, 0.85),
            .. Enumerable.Range(1, 10).Select(i => new PlanTest(600 + (i * 60), during + 0.2, during - 0.2, average is { } a ? a + 0.2 : null, average is { } b ? b - 0.2 : null)),
        ];

        var good = LearningSteward.Next(1e-4, 600, 600, 1200, Tests(0.95), plateaus: 2);
        Assert.True(good.Kind == "keep" && good.Rate == 1e-4 && good.Rounds == 600 && good.Plateaus == 0, $"5 % better: the same again ({good.Kind})");
        var some = LearningSteward.Next(1e-4, 600, 600, 1200, Tests(0.99), plateaus: 0);
        Assert.True(some.Kind == "lower" && Math.Abs(some.Rate - 6e-5) < 1e-12, $"1 % better: a lower rate ({some.Kind} {some.Rate})");
        var flat = LearningSteward.Next(1e-4, 600, 600, 1200, Tests(1.0), plateaus: 0);
        Assert.True(flat.Kind == "plateau" && flat.Rate == 5e-5 && flat.Rounds == 900 && flat.Plateaus == 1, $"no progress: half the rate on a longer plan ({flat.Kind})");
        var third = LearningSteward.Next(5e-5, 900, 600, 1500, Tests(1.0), plateaus: 2);
        Assert.True(third.Kind == "explore" && third.Rate == 1e-4 && third.Plateaus == 3, $"the third plateau explores at twice the rate ({third.Kind})");
        var floor = LearningSteward.Next(LearningSteward.MinRate, 900, 600, 1500, Tests(1.0), plateaus: 0);
        Assert.True(floor.Kind == "saturated" && floor.Rate == LearningSteward.MinRate && floor.Rounds == LearningSteward.MaxRounds, $"at the lowest rate it is saturated ({floor.Kind})");
        var worse = LearningSteward.Next(2e-4, 600, 600, 1200, Tests(1.2, average: 1.1), plateaus: 1);
        Assert.True(worse.Kind == "repair" && worse.Rate == 1e-4 && worse.FromAverage && worse.Plateaus == 1, $"worse: half the rate, from the average that reads better ({worse.Kind})");
        var few = LearningSteward.Next(1e-4, 600, 600, 1200, [new(594, 1.2, 0.8, null, null), new(700, 1.0, 0.6, null, null)], plateaus: 0);
        Assert.True(few.Kind == "repeat" && few.Rate == 1e-4 && few.Rounds == 600, "too few tests: the plan again");
        var high = LearningSteward.Next(1e-3, 50, 600, 650, Tests(0.9), plateaus: 0);
        Assert.True(high.Rate == LearningSteward.MaxRate && high.Rounds == LearningSteward.MinRounds, "held in its bounds");
        Assert.True(!LearningSteward.Next(1e-4, 600, 600, 1200, Tests(0.95, average: 0.949), 0).FromAverage, "the average only when clearly better");

        var path = Path.Combine(Path.GetTempPath(), $"iris-steward-{Environment.ProcessId}.json");
        try
        {
            new StewardState { On = false, Plateaus = 2, Last = good.ToJson(DateTime.Now, 1200) }.Save(path);
            var again = StewardState.Load(path);
            Assert.True(!again.On && again.Plateaus == 2 && again.Last?["kind"]?.GetValue<string>() == "keep", "kept across restarts");
            Assert.True(StewardState.Load(path + ".none").On, "on unless switched off");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public static void ADiagnosisTellsTheMemoryOfTheAgentAndTheComputer()
    {
        var report = Diagnosis.Take(DateTime.Now);
        var agent = report["agent"]!;
        Assert.True(agent["private_mb"]!.GetValue<double>() > 0 && agent["working_set_mb"]!.GetValue<double>() > 0, "what the system counts for the agent");
        Assert.True(agent["heap_mb"]!.GetValue<double>() >= 0 && agent["native_mb"]!.GetValue<double>() >= 0 && agent["threads"]!.GetValue<int>() > 0, "its heap, native memory and threads");
        Assert.True(report["system"]?["total_mb"]?.GetValue<double>() > 0, "the memory of the computer");
        var programs = report["programs"]!.AsArray();
        Assert.True(programs.Count is > 0 and <= Diagnosis.Programs, "the programs with most memory");
        Assert.True(programs.Select(p => p!["private_mb"]!.GetValue<double>()).SequenceEqual(programs.Select(p => p!["private_mb"]!.GetValue<double>()).OrderDescending()), "the biggest first");
        Assert.True(programs.All(p => p!.AsObject().Select(k => k.Key).Order().SequenceEqual(["count", "name", "private_mb", "working_set_mb"])), "of a program only its name and sizes");
    }

    [Test]
    public static void NetworkNamesAndCardsAreRead()
    {
        Assert.Sequence(new byte[] { 0x00, 0x1A, 0x2B, 0x3C, 0x4D, 0x5E }, NetworkScanner.ParseMac("00-1a-2b-3c-4d-5e")!, "a MAC with dashes");
        Assert.Sequence(new byte[] { 0x00, 0x1A, 0x2B, 0x3C, 0x4D, 0x5E }, NetworkScanner.ParseMac("00:1A:2B:3C:4D:5E")!, "a MAC with colons");
        Assert.True(NetworkScanner.ParseMac("00-1a-2b") is null, "too short");
        Assert.True(new NetworkDevice("10.0.0.5", "DA-A1-19-00-00-01", null, null, null, null).LocalMac, "a private (software) MAC");
        Assert.True(!new NetworkDevice("10.0.0.5", "00-1A-2B-3C-4D-5E", null, null, null, null).LocalMac, "a maker's MAC");

        // a NetBIOS node status answer with the computer name and the workgroup
        var answer = new byte[12 + 34 + 10 + 1 + 3 * 18 + 6];
        answer[56] = 3;
        void Name(int i, string text, byte type, bool group)
        {
            var at = 57 + 18 * i;
            System.Text.Encoding.ASCII.GetBytes(text.PadRight(15)).CopyTo(answer, at);
            answer[at + 15] = type;
            answer[at + 16] = group ? (byte)0x80 : (byte)0;
        }

        Name(0, "STROJ-PC-07", 0x00, false);
        Name(1, "DIELNA", 0x00, true);
        Name(2, "STROJ-PC-07", 0x20, false);
        Assert.Equal(("STROJ-PC-07", (string?)"DIELNA"), NetworkScanner.ParseNodeStatus(answer)!.Value, "name and workgroup");
    }

    private static async Task<(LabChannel Server, LabChannel Client)> Pair(byte[] serverAgentKey, byte[] clientKey, byte[] serverConsoleKey)
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        try
        {
            var port = ((IPEndPoint)listener.LocalEndpoint).Port;
            var accept = Task.Run(async () =>
            {
                var socket = await listener.AcceptTcpClientAsync();
                return await LabChannel.AcceptAsync(socket.GetStream(), role => role == LabRole.Agent ? serverAgentKey : serverConsoleKey, default);
            });
            var tcp = new TcpClient();
            await tcp.ConnectAsync(IPAddress.Loopback, port);
            var connect = LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, "PC-07", clientKey, default);
            try
            {
                var server = await accept;
                return (server, await connect);
            }
            catch (LabProtocolException)
            {
                tcp.Dispose();
                throw;
            }
        }
        finally
        {
            listener.Stop();
        }
    }

    // flips a bit of the next write, as a fault or an attacker on the way would
    private sealed class TamperStream(Stream inner) : Stream
    {
        public bool FlipNextWrite { get; set; }

        public override bool CanRead => true;

        public override bool CanSeek => false;

        public override bool CanWrite => true;

        public override long Length => throw new NotSupportedException();

        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override void Flush() => inner.Flush();

        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) => inner.ReadAsync(buffer, cancellationToken);

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => WriteAsync(buffer.AsMemory(offset, count)).AsTask().GetAwaiter().GetResult();

        public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (FlipNextWrite && buffer.Length > 20)
            {
                FlipNextWrite = false;
                var copy = buffer.ToArray();
                copy[20] ^= 0x01;
                return inner.WriteAsync(copy, cancellationToken);
            }

            return inner.WriteAsync(buffer, cancellationToken);
        }
    }
}
