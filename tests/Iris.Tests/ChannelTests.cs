using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Iris.Lab;
using Iris.Vision.Training;

namespace Iris.Tests;

/// <summary>The encrypted channel of the classroom, the computers' own keys with their enrolment, and the limits of one computer.</summary>
public static class ChannelTests
{
    /// <summary>A key of its own for a computer of a test hub, as if it had been enrolled.</summary>
    internal static byte[] Enrolled(string folder, string name)
    {
        var key = RandomNumberGenerator.GetBytes(32);
        return LabNodes.Add(folder, name, key, DateTime.Now, "127.0.0.1") ? key : LabNodes.Key(folder, name)!;
    }

    /// <summary>A command with its confirmation, as the console does it after the user agreed.</summary>
    internal static async Task<int> Command(LabConsoleClient console, string target, string command, CancellationToken cancel, bool now = false, bool force = false)
    {
        var prepared = await console.PrepareAsync([target], command, cancel, now, force);
        return prepared.Computers.Count == 0 ? 0 : await console.ConfirmAsync(prepared, cancel);
    }

    [Test]
    public static async Task ChannelIsEncryptedBothWays()
    {
        using var pair = await Wire.Connect();
        await pair.Client.SendAsync(Say("tajna-veta-tam", [7, 7, 7, 7, 7, 7, 7, 7]), default);
        await pair.Server.SendAsync(Say("tajna-veta-spat"), default);
        var there = await pair.Server.ReceiveAsync(default);
        Assert.Equal("tajna-veta-tam", there.Header["text"]!.GetValue<string>(), "there");
        Assert.Sequence(new byte[] { 7, 7, 7, 7, 7, 7, 7, 7 }, there.Data, "data");
        Assert.Equal("tajna-veta-spat", (await pair.Client.ReceiveAsync(default)).Header["text"]!.GetValue<string>(), "back");
        foreach (var said in new[] { pair.FromClient, pair.FromServer })
        {
            var all = Encoding.Latin1.GetString([.. said.SelectMany(f => f)]);
            Assert.True(!all.Contains("tajna", StringComparison.Ordinal) && !all.Contains("\u0007\u0007\u0007\u0007", StringComparison.Ordinal), "nothing readable on the way");
        }

        // the same words are sealed differently every time, and differently in each direction
        await pair.Client.SendAsync(Say("x"), default);
        await pair.Client.SendAsync(Say("x"), default);
        await pair.Server.SendAsync(Say("x"), default);
        Assert.True(!pair.FromClient[^1].SequenceEqual(pair.FromClient[^2]) && !pair.FromClient[^1].SequenceEqual(pair.FromServer[^1]), "never the same bytes");
    }

    [Test]
    public static async Task EveryChangeOnTheWayEndsTheConnection()
    {
        // one bit anywhere in the message: the sealed part, the tag – and the length
        for (var part = 0; part < 4; part++)
        {
            using var pair = await Wire.Connect();
            pair.ChangeClient = f =>
            {
                var changed = f.ToArray();
                changed[part switch { 0 => 4, 1 => f.Length / 2, 2 => f.Length - 1, _ => 0 }] ^= 1;
                return [changed, new byte[64]];
            };
            await pair.Client.SendAsync(Say("x", new byte[40]), default);
            await Assert.ThrowsAsync<LabProtocolException>(() => pair.Server.ReceiveAsync(default), $"a changed bit ({part})");
        }

        // repeated
        using (var pair = await Wire.Connect())
        {
            pair.ChangeClient = f => [f, f];
            await pair.Client.SendAsync(Say("x"), default);
            await pair.Server.ReceiveAsync(default);
            await Assert.ThrowsAsync<LabProtocolException>(() => pair.Server.ReceiveAsync(default), "a repeated message");
        }

        // left out, and in another order
        using (var pair = await Wire.Connect())
        {
            pair.ChangeClient = _ => [];
            await pair.Client.SendAsync(Say("1"), default);
            pair.ChangeClient = null;
            await pair.Client.SendAsync(Say("2"), default);
            await Assert.ThrowsAsync<LabProtocolException>(() => pair.Server.ReceiveAsync(default), "a message left out");
        }

        using (var pair = await Wire.Connect())
        {
            byte[] kept = [];
            pair.ChangeClient = f => { kept = f; return []; };
            await pair.Client.SendAsync(Say("1"), default);
            pair.ChangeClient = f => [f, kept];
            await pair.Client.SendAsync(Say("2"), default);
            await Assert.ThrowsAsync<LabProtocolException>(() => pair.Server.ReceiveAsync(default), "another order");
        }

        // turned back to who sent it: both are message number 0, but each direction has its own key
        using (var pair = await Wire.Connect())
        {
            await pair.Client.SendAsync(Say("x"), default);
            await pair.Inject(toClient: true, pair.FromClient[^1]);
            await Assert.ThrowsAsync<LabProtocolException>(() => pair.Client.ReceiveAsync(default), "the reversed direction");
        }

        // cut off in the middle
        using (var pair = await Wire.Connect())
        {
            pair.ChangeClient = f => [f[..^5]];
            await pair.Client.SendAsync(Say("x"), default);
            pair.Cut();
            await Assert.ThrowsAsync<IOException>(() => pair.Server.ReceiveAsync(default), "a message cut off");
        }

        // a message from another connection with the same key
        using (var first = await Wire.Connect())
        using (var second = await Wire.Connect())
        {
            await first.Client.SendAsync(Say("x"), default);
            await second.Inject(toClient: false, first.FromClient[^1]);
            await Assert.ThrowsAsync<LabProtocolException>(() => second.Server.ReceiveAsync(default), "a message of another connection");
        }
    }

    [Test]
    public static async Task TheStartNeedsTheKeyTheVersionAndTheName()
    {
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(clientKey: new byte[32])).Dispose(), "a foreign key");
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(name: "PC\n07")).Dispose(), "a name with a control character");
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(name: new string('x', 300))).Dispose(), "a name too long");

        // the role and the name belong to what is proved: changed on the way, they do not fit
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(change: f => { f[10] = (byte)LabRole.Console; return [f]; })).Dispose(), "another role");
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(change: f => { f[14] ^= 1; return [f]; })).Dispose(), "another name");

        // the whole start of one connection said again in another one
        byte[] recorded = [];
        using (var pair = await Wire.Connect())
        {
            recorded = pair.FromClient[0];
        }

        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(change: _ => [recorded])).Dispose(), "a start said again");

        // an older program on either side: said so that a person understands
        var old = new byte[42];
        "IRISLAB1"u8.CopyTo(old);
        old[8] = 1;
        try
        {
            await LabChannel.ConnectAsync(new MemoryStream(old), LabRole.Agent, "PC-07", new byte[32], default);
            throw new AssertionException("an old server was taken");
        }
        catch (LabProtocolException e)
        {
            Assert.True(e.Message.Contains("older version", StringComparison.Ordinal), e.Message);
        }

        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(change: f => { old.AsSpan(0, 10).CopyTo(f); return [f]; })).Dispose(), "an old computer");
        await Assert.ThrowsAsync<LabProtocolException>(async () => (await Wire.Connect(change: f => { f[8] = 3; return [f]; })).Dispose(), "a version not known yet");
        await Assert.ThrowsAsync<LabSilentException>(async () => (await Wire.Connect(change: _ => null)).Dispose(), "one that leaves without a word");
    }

    [Test]
    public static async Task OnlyAsLargeAsTheOtherSideTakes()
    {
        using var pair = await Wire.Connect();
        pair.Server.ReceiveLimit = 1000;
        await pair.Client.SendAsync(Say("x", new byte[500]), default);
        await pair.Server.ReceiveAsync(default);
        await pair.Client.SendAsync(Say("x", new byte[1000]), default);
        await Assert.ThrowsAsync<LabProtocolException>(() => pair.Server.ReceiveAsync(default), "too large");
    }

    [Test]
    public static void KeysOfComputersAreTheirOwn()
    {
        using var folder = new Folder("nodes");
        Assert.True(LabNodes.Key(folder.Path, "PC-01") is null, "no key before the enrolment");
        var key = Enrolled(folder.Path, "PC-01");
        Assert.Sequence(key, LabNodes.Key(folder.Path, "pc-01")!, "the name without regard to case");
        Assert.True(!LabNodes.Add(folder.Path, "Pc-01", new byte[32], DateTime.Now, ""), "a name has one key");
        Assert.True(!key.SequenceEqual(Enrolled(folder.Path, "PC-02")), "every computer another one");
        foreach (var bad in new[] { "", "../PC", "PC/1", ".x", "PC 1", "PC-Č1", "x.", new string('a', 64) })
        {
            Assert.True(!LabNodes.IsName(bad) && LabNodes.Key(folder.Path, bad) is null && !LabNodes.Release(folder.Path, bad), $"not a name: {bad}");
        }

        Assert.Sequence(["PC-01", "PC-02"], LabNodes.List(folder.Path).Select(n => n.Name), "the list");
        if (!OperatingSystem.IsWindows())
        {
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(Path.Combine(folder.Path, "nodes", "PC-01.key")), "only for the hub");
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute, File.GetUnixFileMode(Path.Combine(folder.Path, "nodes")), "the folder too");
        }

        Assert.True(LabNodes.Release(folder.Path, "pc-01") && LabNodes.Key(folder.Path, "PC-01") is null && !LabNodes.Release(folder.Path, "PC-01"), "released once");

        var now = new DateTime(2027, 1, 4, 10, 0, 0, DateTimeKind.Utc);
        Assert.True(LabNodes.First(folder.Path, "PC-01", now) is null, "no first key");
        Assert.Throws<ArgumentException>(() => LabNodes.MakeFirst(folder.Path, "PC-01", 0, now), "no time");
        Assert.Throws<ArgumentException>(() => LabNodes.MakeFirst(folder.Path, "PC-01", 25, now), "more than a day");
        Assert.Throws<ArgumentException>(() => LabNodes.MakeFirst(folder.Path, "../PC", 1, now), "not a name");
        Assert.True(LabNodes.MakeFirst(folder.Path, "PC-02", 24, now) is null, "it has its own key");
        var first = LabNodes.MakeFirst(folder.Path, "PC-01", 24, now)!;
        Assert.Sequence(first.Key, LabNodes.MakeFirst(folder.Path, "pc-01", 24, now.AddHours(1))!.Key, "one that is valid stays");
        Assert.True(first.Until == now.AddHours(24) && !first.Key.SequenceEqual(LabNodes.MakeFirst(folder.Path, "PC-03", 24, now)!.Key), "every computer another one");
        Assert.Sequence(["PC-01", "PC-03"], LabNodes.FirstKeys(folder.Path, now.AddHours(23.9)).Select(f => f.Name), "waiting");
        Assert.True(LabNodes.First(folder.Path, "PC-01", now.AddHours(24)) is null && !File.Exists(Path.Combine(folder.Path, "enroll", "PC-01.prvotny")), "over: deleted");
        Assert.True(LabNodes.StopEnrolment(folder.Path) == 1 && LabNodes.FirstKeys(folder.Path, now).Count == 0, "the rest taken back");

        // the code and the file
        Assert.True(first.Code.Length == 39 && first.Code.Split('-').Length == 8, first.Code);
        Assert.Sequence(first.Key, FirstKey.FromCode(first.Code), "the code");
        Assert.Sequence(first.Key, FirstKey.FromCode("  " + first.Code.ToLowerInvariant().Replace('-', ' ') + "\r\n"), "as a person types it");
        Assert.Throws<FormatException>(() => FirstKey.FromCode(first.Code[..^1]), "a letter short");
        Assert.Throws<FormatException>(() => FirstKey.FromCode("1" + first.Code[1..]), "a letter that is none");
        var read = FirstKey.Parse(first.ToText().Replace("\n", "\r\n", StringComparison.Ordinal));
        Assert.True(read.Name == "PC-01" && read.Until == first.Until && read.Key.SequenceEqual(first.Key), "the file");
        LabKeys.ReadOrCreate(Path.Combine(folder.Path, "console.key"));
        Assert.Throws<FormatException>(() => FirstKey.Parse(File.ReadAllText(Path.Combine(folder.Path, "console.key"))), "another key is no first key");
    }

    [Test]
    public static async Task AComputerIsEnrolledOnceWithItsFirstKey()
    {
        using var folder = new Folder("enrol");
        var log = new List<string>();
        var clock = new DateTime(2027, 1, 4, 10, 0, 0);
        await using var hub = await RunningHub.Start(folder.Path, () => clock, log);
        Task<byte[]> Enrol(string name, byte[] key, Action<byte[]>? keep = null) => LabEnrolment.EnrolAsync("127.0.0.1", hub.Port, name, key, keep ?? (_ => { }), hub.Stop);
        Task<bool> Works(string name, byte[] key) => LabEnrolment.WorksAsync("127.0.0.1", hub.Port, name, key, hub.Stop);
        FirstKey First(string name) => LabNodes.MakeFirst(folder.Path, name, 24, clock)!;
        using var console = await hub.Console();
        async Task<string> Alert(string name) =>
            (await console.SnapshotAsync(hub.Stop))["nodes"]!["alerts"]!.AsArray().SingleOrDefault(a => a!["name"]!.GetValue<string>() == name)?["reason"]?.GetValue<string>() ?? "";

        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-01", new byte[20]), "no first key for it");
        Assert.Equal("none", await Alert("PC-01"), "the console sees it");
        var first = First("PC-01");
        var second = First("PC-02");
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-01", new byte[20]), "a foreign key");
        Assert.Equal("key", await Alert("PC-01"), "the console sees it");
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-02", first.Key), "the first key of another computer");
        byte[] kept = [];
        var key = await Enrol("PC-01", first.Key, k => { Assert.True(LabNodes.Key(folder.Path, "PC-01") is null, "not valid before the computer has it"); kept = k; });
        Assert.True(key.SequenceEqual(kept) && key.SequenceEqual(LabNodes.Key(folder.Path, "PC-01")!), "the same key on both sides");
        Assert.True(!File.Exists(Path.Combine(folder.Path, "enroll", "PC-01.prvotny")), "the first key is gone");
        Assert.True(await Works("PC-01", key), "it logs in with its own");
        Assert.True(!await Works("PC-02", key), "but not under another name");
        Assert.True(!await Works("PC-01", first.Key) && !await Works("PC-02", second.Key), "a first key is no key of a computer");

        // the first key a second time
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-01", first.Key), "used");
        Assert.Equal("used", await Alert("PC-01"), "the console sees that it was used twice");
        Assert.True(await console.NodeAlertsSeenAsync(hub.Stop) && await Alert("PC-01") == "", "seen");

        // two computers with the same first key at once: the second is refused, the first goes on
        await Enrol("PC-02", second.Key, _ =>
        {
            try
            {
                Enrol("PC-02", second.Key).GetAwaiter().GetResult();
                throw new AssertionException("both were taken");
            }
            catch (LabEnrolmentException e)
            {
                Assert.Equal("busy", e.Code, "at once");
            }
        });
        Assert.Equal("busy", await Alert("PC-02"), "the console sees it");

        // the connection ends before the confirmation: nothing stored here – the first key works again
        var third = First("PC-03");
        byte[] lost = [];
        await Assert.ThrowsAsync<IOException>(() => Enrol("PC-03", third.Key, k => { lost = k; throw new IOException("full"); }), "not stored");
        Assert.True(LabNodes.Key(folder.Path, "PC-03") is null, "not valid");
        await Until(() => LabNodes.First(folder.Path, "PC-03", clock)?.Offered is not null, "the offer is kept");
        byte[] again = [];
        await EnrolAgain(async () => again = await Enrol("PC-03", third.Key));
        Assert.True(!again.SequenceEqual(lost) && !await Works("PC-03", lost), "with a new key, the lost one is none");

        // … or stored here and only the confirmation got lost: the first use of the new key finishes it
        var fourth = First("PC-04");
        await Assert.ThrowsAsync<IOException>(() => Enrol("PC-04", fourth.Key, k => { lost = k; throw new IOException("the cable"); }), "broken off");
        Assert.True(await Works("PC-04", lost), "its own key works");
        await Until(() => LabNodes.Key(folder.Path, "PC-04")?.SequenceEqual(lost) == true && LabNodes.First(folder.Path, "PC-04", clock) is null, "enrolled by using it, the first key is gone");
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-04", fourth.Key), "and does not work any more");

        // the console: who is enrolled and who is not, and a released computer is let go and may be enrolled again
        First("PC-05");
        var nodes = (await console.SnapshotAsync(hub.Stop))["nodes"]!;
        Assert.Sequence(["PC-01", "PC-02", "PC-03", "PC-04"], nodes["list"]!.AsArray().Select(n => n!["name"]!.GetValue<string>()), "enrolled");
        Assert.Sequence(["PC-05"], nodes["missing"]!.AsArray().Select(n => n!["name"]!.GetValue<string>()), "not enrolled");
        Assert.True(nodes["list"]![0]!["enrolled"] is not null && nodes["missing"]![0]!["until"] is not null, "with the times");
        Assert.True(!nodes.ToJsonString().Contains(LabNodes.First(folder.Path, "PC-05", clock)!.Value.First.Code, StringComparison.Ordinal), "never with a key");
        using (var tcp = new TcpClient())
        {
            await tcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
            using var here = await LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, "PC-01", key, hub.Stop);
            await here.ReceiveAsync(hub.Stop);
            Assert.True(await console.ReleaseNodeAsync("PC-01", hub.Stop) && !await console.ReleaseNodeAsync("PC-01", hub.Stop), "released once");
            await Ended(here, hub.Stop);
        }

        Assert.True(!await Works("PC-01", key), "the released key is no key");
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-01", first.Key), "nor is the old first key");
        Assert.True(!(await Enrol("PC-01", First("PC-01").Key)).SequenceEqual(key), "enrolled again with a new first key");

        // the time is over
        var fifth = First("PC-05");
        clock = clock.AddHours(24);
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("PC-05", fifth.Key), "after a day");
        Assert.True(!File.Exists(Path.Combine(folder.Path, "enroll", "PC-05.prvotny")), "it is deleted");
        lock (log)
        {
            Assert.True(log.Any(l => l.Contains("PC-01 enrolled from 127.0.0.1", StringComparison.Ordinal)), "the log says who was enrolled");
            Assert.True(!log.Any(l => l.Contains(Convert.ToBase64String(key), StringComparison.Ordinal) || l.Contains(first.Code, StringComparison.Ordinal)), "never a key");
        }

        // the hub notices a broken connection a moment later than the computer
        async Task EnrolAgain(Func<Task> action)
        {
            for (var i = 0; ; i++)
            {
                try
                {
                    await action();
                    return;
                }
                catch (LabEnrolmentException e) when (e.Code == "busy" && i < 50)
                {
                    await Task.Delay(20);
                }
            }
        }
    }

    [Test]
    public static async Task ShutdownAndUninstallNeedAConfirmation()
    {
        using var folder = new Folder("confirm");
        await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, []);
        using var tcp = new TcpClient();
        await tcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
        using var node = await LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, "PC-01", Enrolled(folder.Path, "PC-01"), hub.Stop);
        await node.ReceiveAsync(hub.Stop); // its settings: it is on the list
        using var console = await hub.Console();
        using var other = await hub.Console();

        async Task<string> Next()
        {
            while (true)
            {
                var m = await node.ReceiveAsync(hub.Stop);
                if (m.Kind == MessageKind.Command)
                {
                    return m.Header["command"]!.GetValue<string>();
                }
            }
        }

        await Assert.ThrowsAsync<ArgumentException>(() => console.CommandAsync("*", LabCommands.Shutdown, hub.Stop), "never without a confirmation");
        var prepared = await console.PrepareAsync(["*"], LabCommands.Shutdown, hub.Stop, force: true);
        Assert.Sequence(["PC-01"], prepared.Computers, "the hub says for which computers");
        Assert.Equal(0, await other.ConfirmAsync(prepared, hub.Stop), "another console cannot confirm it");
        prepared = await console.PrepareAsync(["*"], LabCommands.Shutdown, hub.Stop);
        Assert.Equal(1, await console.ConfirmAsync(prepared, hub.Stop), "confirmed");
        Assert.Equal(0, await console.ConfirmAsync(prepared, hub.Stop), "once");
        Assert.Equal(0, await console.ConfirmAsync(new LabConfirmation("00", []), hub.Stop), "nothing prepared");
        Assert.Equal(0, (await console.PrepareAsync(["*"], LabCommands.Uninstall, hub.Stop)).Computers.Count, "an uninstall is never for all");
        Assert.Equal(1, await console.CommandAsync("*", LabCommands.Pause, hub.Stop), "the others go at once");
        Assert.Equal("shutdown", await Next(), "the first command that came is the confirmed one");
        Assert.Equal("pause", await Next(), "then the pause");

        // the removal a console confirmed takes the key too: the computer may be enrolled again
        Assert.Equal(1, await Command(console, "PC-01", LabCommands.Uninstall, hub.Stop), "uninstall");
        Assert.Equal("uninstall", await Next(), "it came");
        await node.SendAsync(new LabMessage(MessageKind.Status, new JsonObject { ["state"] = "uninstalling" }), hub.Stop);
        await Ended(node, hub.Stop);
        Assert.True(LabNodes.Key(folder.Path, "PC-01") is null, "its key is gone");
    }

    [Test]
    public static async Task OneComputerCannotSilenceTheOthers()
    {
        using var folder = new Folder("limits");
        await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, []);
        var key = Enrolled(folder.Path, "PC-01");
        async Task<(TcpClient, LabChannel)> Connect()
        {
            var tcp = new TcpClient();
            await tcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
            return (tcp, await LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, "PC-01", key, hub.Stop));
        }

        // too many messages
        var (client, channel) = await Connect();
        await AssertEnds(async () =>
        {
            for (var i = 0; i < 2000; i++)
            {
                await channel.SendAsync(new LabMessage(MessageKind.Status, []), hub.Stop);
            }
        }, channel, hub.Stop, "too many messages");
        client.Dispose();

        // a large message without a model to answer
        (client, channel) = await Connect();
        await AssertEnds(() => channel.SendAsync(new LabMessage(MessageKind.Status, [], new byte[2 << 20]), hub.Stop), channel, hub.Stop, "a large message");
        client.Dispose();

        // what has another form than it should is left out: the hub and the console go on, also after a start
        (client, channel) = await Connect();
        await channel.SendAsync(new LabMessage(MessageKind.Inventory, JsonNode.Parse("""{"model":5,"maker":"Example","cpu":{"name":[1]}}""")!.AsObject()), hub.Stop);
        await channel.SendAsync(new LabMessage(MessageKind.Status, JsonNode.Parse("""{"version":7,"state":"idle","too_hot":"x"}""")!.AsObject()), hub.Stop);
        using (var look = await hub.Console())
        {
            JsonNode? told = null;
            for (var i = 0; i < 100 && told?["status"] is null; i++)
            {
                await Task.Delay(50);
                told = (await look.SnapshotAsync(hub.Stop))["agents"]![0];
            }

            Assert.Equal("""{"maker":"Example","cpu":{}}""", told!["inventory"]!.ToJsonString(), "the inventory");
            Assert.Equal("""{"state":"idle"}""", told["status"]!.ToJsonString(), "the state");
        }

        client.Dispose();

        // again and again: after some tries only now and then; the console works all the time
        var refused = false;
        for (var i = 0; i < 20 && !refused; i++)
        {
            (client, channel) = await Connect();
            try
            {
                await channel.ReceiveAsync(hub.Stop);
            }
            catch (IOException)
            {
                refused = true;
            }

            client.Dispose();
        }

        Assert.True(refused, "connecting again and again");
        using var console = await hub.Console();
        Assert.True((await console.SnapshotAsync(hub.Stop))["agents"]!.AsArray().Count == 1, "the hub goes on");

        // many connections that say nothing do not keep a computer or a console out from another address; here only the count
        var door = new LabDoor(fromOne: 2, together: 3);
        Assert.True(door.Enter("a") && door.Enter("a") && !door.Enter("a") && door.Enter("b") && !door.Enter("c"), "two from one address, three together");
        door.Leave("a");
        Assert.True(door.Enter("c"), "a place is free again");
        Assert.True(door.Tell("a", "x") && !door.Tell("a", "x") && door.Tell("a", "y"), "a reason once an hour");
    }

    [Test]
    public static async Task AWholeClassroomComesAtOnceAndOneStuckComputerHoldsNobody()
    {
        const int Count = 26;
        using var folder = new Folder("many");
        var log = new List<string>();
        var port = 0;
        var keys = new byte[Count][];
        var first = Enumerable.Range(0, Count).Select(i => LabNodes.MakeFirst(folder.Path, $"PC-{i:00}", 24, DateTime.Now)!).ToArray();
        // every computer from an address of its own, as in a real network
        static IPAddress Address(int i) => IPAddress.Parse($"127.0.1.{i + 1}");
        async Task<LabChannel> Login(int i, LabRole role, byte[] key, CancellationToken cancel)
        {
            var tcp = new TcpClient(new IPEndPoint(Address(i), 0)) { NoDelay = true };
            await tcp.ConnectAsync("127.0.0.1", port, cancel);
            return await LabChannel.ConnectAsync(tcp.GetStream(), role, $"PC-{i:00}", key, cancel);
        }

        for (var start = 0; start < 2; start++)
        {
            // the first time they are all enrolled at once; then the hub starts again and all come back at once
            await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, log, learning: true);
            port = hub.Port;
            if (start == 0)
            {
                await Task.WhenAll(Enumerable.Range(0, Count).Select(i => Task.Run(async () =>
                {
                    using var channel = await Login(i, LabRole.Enroll, first[i].Key, hub.Stop);
                    await channel.SendAsync(LabEnrolment.Step("ask"), hub.Stop);
                    keys[i] = Convert.FromBase64String((await channel.ReceiveAsync(hub.Stop)).Header["key"]!.GetValue<string>());
                    await channel.SendAsync(LabEnrolment.Step("saved"), hub.Stop);
                    Assert.Equal("done", (await channel.ReceiveAsync(hub.Stop)).Header["step"]!.GetValue<string>(), $"PC-{i:00}");
                })));
                Assert.Equal(Count, LabNodes.List(folder.Path).Count, "all enrolled");
            }

            // the first one logs in and then takes nothing at all from the network
            using var stuck = await Login(0, LabRole.Agent, keys[0], hub.Stop);
            var watch = System.Diagnostics.Stopwatch.StartNew();
            await Task.WhenAll(Enumerable.Range(1, Count - 1).Select(i => Task.Run(async () =>
            {
                using var channel = await Login(i, LabRole.Agent, keys[i], hub.Stop);
                for (var rounds = 0; rounds < 2;)
                {
                    var message = await channel.ReceiveAsync(hub.Stop);
                    if (message.Kind == MessageKind.Model)
                    {
                        rounds++;
                        var header = new JsonObject { ["round"] = message.Header["round"]!.DeepClone(), ["lines"] = 100, ["layout"] = message.Header["layout"]!.DeepClone() };
                        await channel.SendAsync(new LabMessage(MessageKind.Delta, header, new byte[message.Data.Length]), hub.Stop);
                    }
                }
            })));
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(25), $"two rounds of the others took {watch.Elapsed.TotalSeconds:0} s");
        }
    }

    [Test]
    public static void OneComputerCannotPullTheModel()
    {
        var limits = new RoundLimits();
        Assert.Equal(60_000L, limits.Lines("PC-X", long.MaxValue, 60), "not more than a computer can learn in the time");
        limits = new RoundLimits();
        Assert.Equal(0L, limits.Lines("PC-X", -5, 60), "never less than nothing");
        limits.Lines("PC-1", 1000, 600);
        limits.Lines("PC-2", 1200, 600);
        limits.Lines("PC-3", 4000, 600);
        Assert.Equal(4000L, limits.Lines("PC-3", 4000, 600), "two others say too little about the rest");
        Assert.Equal(4800L, limits.Lines("PC-4", 500_000, 600), "four times the middle one of the others");
        Assert.Equal(900L, limits.Lines("PC-4", 900, 600), "an honest one as it is");

        var weights = OcrWeights.Create(OcrTrainingTests.Tiny(), 1);
        var change = TensorPack.Tensors(weights).Select(t => new float[t.Values.Length]).ToList();
        change[0][0] = 0.01f;
        Assert.True(limits.Take("PC-1", 1, change, weights), "a usual change");
        change[0][0] = float.NaN;
        Assert.True(!limits.Take("PC-1", 1, change, weights), "not a number");
        change[0][0] = 1e6f;
        Assert.True(!limits.Take("PC-1", 1, change, weights), "a change larger than the model");
    }

    [Test]
    public static void AModelStaysGoodWhateverOneComputerSends()
    {
        var weights = OcrWeights.Create(OcrTrainingTests.Tiny(), 1);
        var learnable = weights.Learnable().Count();
        static double Size(IEnumerable<float[]> tensors) => Math.Sqrt(tensors.Sum(t => t.Sum(v => (double)v * v)));
        // a change that goes a part of the size of the model, and statistics that move a little
        List<float[]> Change(Func<int, int, float, float> value) =>
            [.. TensorPack.Tensors(weights).Select((t, i) => t.Values.Select((v, k) => value(i, k, v)).ToArray())];
        float Honest(int computer, int i, int k, float v) => i < learnable ? 1e-3f * MathF.Sin((computer * 7) + (i * 3) + k) : -0.02f * MathF.Abs(MathF.Cos(computer + k));

        // the bad one comes first or last, in the first round of a hub that just started or in a later one
        foreach (var (what, bad) in new (string, Func<int, int, float, float>)[]
                 {
                     ("the weights turned around", (i, k, v) => i < learnable ? -2.9f * v : 0),
                     ("statistics far below zero", (i, k, v) => i < learnable ? 0 : -1e4f),
                     ("statistics far above", (i, k, v) => i < learnable ? 0 : 1e4f),
                 })
        {
            foreach (var first in new[] { true, false })
            {
                var limits = new RoundLimits();
                var model = weights;
                for (var round = 1; round <= 4; round++)
                {
                    var average = new RoundAverage(model);
                    for (var n = 0; n < 26; n++)
                    {
                        var computer = first ? n : 25 - n;
                        var change = computer == 0 ? Change(bad) : Change((i, k, v) => Honest(computer, i, k, v));
                        var lines = limits.Lines($"PC-{computer:00}", computer == 0 ? 1_000_000_000 : 1000, 600, round);
                        if (limits.Take($"PC-{computer:00}", round, change, model))
                        {
                            average.Add(change, lines);
                        }
                    }

                    var next = limits.Settle(round, model, average);
                    Assert.True(next is not null || (round == 1 && first), $"{what}, round {round}: the honest ones are never held up for long");
                    model = next ?? model;
                }

                var moved = Size(TensorPack.Difference(model, weights).Take(learnable).Select(d => d.Values));
                var honest = Size(Change((i, k, v) => i < learnable ? Honest(1, i, k, v) : 0));
                Assert.True(moved < 4 * 3 * honest, $"{what}: the weights moved {moved / honest:0.0} times what an honest computer changes in a round");
                foreach (var t in model.Statistics().Where(t => t.Name.EndsWith(".var", StringComparison.Ordinal)))
                {
                    Assert.True(t.Values.All(v => v > 0 && v < 1e3f), $"{what}: {t.Name}");
                }
            }
        }

        // honest computers alone: the plain mean, to the bit
        var plain = new RoundAverage(weights);
        var same = new RoundLimits();
        for (var n = 1; n <= 25; n++)
        {
            var change = Change((i, k, v) => Honest(n, i, k, v));
            var before = change.Select(c => (float[])c.Clone()).ToList();
            Assert.True(same.Take($"PC-{n:00}", 1, change, weights), "taken");
            Assert.True(change.Zip(before).All(c => c.First.AsSpan().SequenceEqual(c.Second)), "an honest change as it is");
            plain.Add(change, 1000);
        }

        var mean = weights.Copy();
        plain.ApplyTo(mean);
        var settled = same.Settle(1, weights, plain)!;
        Assert.True(TensorPack.Tensors(mean).Zip(TensorPack.Tensors(settled)).All(t => t.First.Values.AsSpan().SequenceEqual(t.Second.Values)), "the same model");
    }

    [Test]
    public static void WhatAComputerTellsIsReadInItsKnownFormOnly()
    {
        var odd = JsonNode.Parse("""{"model":5,"maker":["x"],"cpu":{"name":{"a":1},"cores":6},"disks":"none","gpu":["card",7],"more":{"deep":true}}""")!.AsObject();
        Assert.Equal("""{"cpu":{"cores":6},"gpu":["card"]}""", Told.Inventory(odd).ToJsonString(), "the rest is left out");
        odd = JsonNode.Parse("""{"state":"learning","too_hot":"x","round":"y","strain":{"level":1.5,"reasons":[{"code":"cpu","value":3}]},"machine":{"cpu":1e300}}""")!.AsObject();
        Assert.Equal("""{"state":"learning","machine":{},"strain":{"reasons":[{"code":"cpu","value":3}]}}""", Told.Status(odd).ToJsonString(), "a status");
        var longText = Told.Status(new JsonObject { ["state"] = new string('a', 900_000) + "\n" });
        Assert.Equal(200, longText["state"]!.GetValue<string>().Length, "a text has an end");

        // what this computer really tells is all known
        static string Without(JsonNode? node) => node switch
        {
            JsonObject o => "{" + string.Join(',', o.Where(p => p.Value is not null).OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => p.Key + ":" + Without(p.Value))) + "}",
            JsonArray a => "[" + string.Join(',', a.Where(v => v is not null).Select(Without)) + "]",
            _ => node?.ToJsonString() ?? "",
        };
        var real = JsonNode.Parse(Iris.Lab.Inventory.Collect().ToJsonString())!.AsObject();
        Assert.Equal(Without(real), Without(Told.Inventory(real)), "the inventory");
        real = JsonNode.Parse(Iris.Lab.Diagnosis.Take(DateTime.Now).ToJsonString())!.AsObject();
        Assert.Equal(Without(real), Without(Told.Diagnosis(real)), "the diagnosis");
    }

    private static LabMessage Say(string text, byte[]? data = null) => new(MessageKind.Status, new JsonObject { ["text"] = text }, data ?? []);

    private static async Task Until(Func<bool> condition, string what)
    {
        for (var i = 0; i < 100 && !condition(); i++)
        {
            await Task.Delay(20);
        }

        Assert.True(condition(), what);
    }

    private static async Task Ended(LabChannel channel, CancellationToken cancel)
    {
        try
        {
            while (true)
            {
                await channel.ReceiveAsync(cancel);
            }
        }
        catch (Exception e) when (e is IOException or SocketException)
        {
        }
    }

    private static async Task AssertEnds(Func<Task> action, LabChannel channel, CancellationToken cancel, string what)
    {
        try
        {
            await action();
        }
        catch (Exception e) when (e is IOException or SocketException)
        {
            return; // it ended while it was still sending
        }

        await Ended(channel, cancel).WaitAsync(TimeSpan.FromSeconds(10), cancel);
        Assert.True(!cancel.IsCancellationRequested, what);
    }

    private sealed class Folder : IDisposable
    {
        public Folder(string name) => Directory.CreateDirectory(Path);

        public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"iris-channel-{Guid.NewGuid():N}");

        public void Dispose()
        {
            for (var i = 0; ; i++)
            {
                try
                {
                    Directory.Delete(Path, recursive: true);
                    return;
                }
                catch (IOException) when (i < 20)
                {
                    Thread.Sleep(100); // a hub that ended just now still wrote its last line
                }
            }
        }
    }

    private sealed class RunningHub : IAsyncDisposable
    {
        private readonly CancellationTokenSource _stop = new(TimeSpan.FromSeconds(60));
        private readonly LabHub _hub;
        private readonly string _folder;
        private readonly Task _task;

        private RunningHub(string folder, Func<DateTime> now, List<string> log, bool learning)
        {
            _folder = folder;
            _hub = new LabHub(new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Schedule = new LabSchedule(new TimeOnly(9, 0), new TimeOnly(9, 0), learning),
                RoundMinutes = learning ? 0.1 : 10,
                GraceMinutes = learning ? 0.05 : 3,
                AutoWake = false,
                Now = now,
                IsOn = (_, _) => Task.FromResult(false),
                Log = line => { lock (log) { log.Add(line); } },
            }, OcrWeights.Create(learning ? OcrShape.Default : OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            _task = _hub.RunAsync(_stop.Token);
        }

        public int Port => _hub.Port;

        public CancellationToken Stop => _stop.Token;

        public static async Task<RunningHub> Start(string folder, Func<DateTime> now, List<string> log, bool learning = false)
        {
            var hub = new RunningHub(folder, now, log, learning);
            while (hub.Port == 0)
            {
                await Task.Delay(20);
            }

            return hub;
        }

        public Task<LabConsoleClient> Console() => LabConsoleClient.ConnectAsync("127.0.0.1", Port, LabKeys.Read(System.IO.Path.Combine(_folder, "console.key")), Stop);

        public async ValueTask DisposeAsync()
        {
            _stop.Cancel();
            await _task;
            _stop.Dispose();
        }
    }

    // a server and a client joined by a wire the test holds in its hand: it sees every message and may change it
    private sealed class Wire : IDisposable
    {
        private readonly Half _toServer = new();
        private readonly Half _toClient = new();

        public LabChannel Server { get; private set; } = null!;

        public LabChannel Client { get; private set; } = null!;

        public List<byte[]> FromClient => _toServer.Said;

        public List<byte[]> FromServer => _toClient.Said;

        public Func<byte[], byte[][]?>? ChangeClient { set => _toServer.Change = value; }

        public static async Task<Wire> Connect(byte[]? clientKey = null, string name = "PC-07", Func<byte[], byte[][]?>? change = null)
        {
            var key = Enumerable.Range(1, 32).Select(i => (byte)i).ToArray();
            var wire = new Wire();
            wire._toServer.Change = change;
            var accept = LabChannel.AcceptAsync(new Joined(wire._toServer, wire._toClient), (_, _) => key, default);
            var connect = LabChannel.ConnectAsync(new Joined(wire._toClient, wire._toServer), LabRole.Agent, name, clientKey ?? key, default);
            _ = connect.ContinueWith(t => { if (t.IsFaulted) { _ = t.Exception; wire._toServer.Close(); } }, TaskScheduler.Default);
            try
            {
                wire.Server = await accept;
                wire.Client = await connect;
                wire._toServer.Change = null;
                return wire;
            }
            catch
            {
                wire._toClient.Close();
                throw;
            }
        }

        public ValueTask Inject(bool toClient, byte[] message) => (toClient ? _toClient : _toServer).Put(message);

        public void Cut() => _toServer.Close();

        public void Dispose()
        {
            Server?.Dispose();
            Client?.Dispose();
        }

        private sealed class Half
        {
            private readonly System.IO.Pipelines.Pipe _pipe = new(new System.IO.Pipelines.PipeOptions(pauseWriterThreshold: 0));

            public List<byte[]> Said { get; } = [];

            public Func<byte[], byte[][]?>? Change { get; set; }

            public Stream Reader => _reader ??= _pipe.Reader.AsStream();

            private Stream? _reader;

            public async ValueTask Write(byte[] message)
            {
                Said.Add(message);
                var change = Change;
                if (change is null)
                {
                    await Put(message);
                }
                else if (change(message.ToArray()) is { } changed)
                {
                    foreach (var m in changed)
                    {
                        await Put(m);
                    }
                }
                else
                {
                    Close();
                }
            }

            public async ValueTask Put(byte[] message) => await _pipe.Writer.WriteAsync(message);

            public void Close() => _pipe.Writer.Complete();
        }

        private sealed class Joined(Half read, Half write) : Stream
        {
            public override bool CanRead => true;

            public override bool CanSeek => false;

            public override bool CanWrite => true;

            public override long Length => throw new NotSupportedException();

            public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

            public override void Flush()
            {
            }

            public override int Read(byte[] buffer, int offset, int count) => read.Reader.Read(buffer, offset, count);

            public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) => read.Reader.ReadAsync(buffer, cancellationToken);

            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

            public override void SetLength(long value) => throw new NotSupportedException();

            public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

            public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default) => write.Write(buffer.ToArray());
        }
    }
}
