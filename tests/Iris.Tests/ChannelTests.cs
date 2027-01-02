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
        await Assert.ThrowsAsync<LabRefusedException>(() => Enrol("STRANGER", new byte[20]), "a name nobody waits for");
        Assert.Equal("", await Alert("PC-01") + await Alert("STRANGER"), "no alert for names that wait for nobody");
        Assert.Equal(2L, (await console.SnapshotAsync(hub.Stop))["nodes"]!["strangers"]!.GetValue<long>(), "only counted");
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
    public static void ReportsKeepOnlyWhatTheHubKnows()
    {
        var mine = JsonNode.Parse(Inventory.Collect().ToJsonString())!.AsObject();
        static JsonNode? WithoutNulls(JsonNode? node) => node switch
        {
            JsonObject o => new JsonObject(o.Where(p => p.Value is not null).Select(p => KeyValuePair.Create(p.Key, WithoutNulls(p.Value)))),
            JsonArray a => new JsonArray([.. a.Where(i => i is not null).Select(WithoutNulls)]),
            _ => node?.DeepClone(),
        };
        Assert.True(JsonNode.DeepEquals(WithoutNulls(mine), LabReports.Inventory(mine)), $"a real inventory as it is:\n{WithoutNulls(mine)}\n{LabReports.Inventory(mine)}");

        mine = JsonNode.Parse(Diagnosis.Take(DateTime.Now).ToJsonString())!.AsObject();
        Assert.True(JsonNode.DeepEquals(WithoutNulls(mine), LabReports.Diagnosis(mine)), "a real diagnosis as it is");

        var said = JsonNode.Parse("""
            {"model":5,"maker":{"a":1},"serial":"A\u0000\u001bB","cpu":7,"memory_gb":"16","gpu":["x",3,{"y":1}],"network":{"mac":"x"},"os":{"name":["Windows"],"build":"1"},"more":[[[[1]]]]}
            """);
        Assert.Equal("""{"serial":"AB","gpu":["x"],"os":{"build":"1"}}""", LabReports.Inventory(said).ToJsonString(), "what is of its kind");
        Assert.Equal("{}", LabReports.Inventory(JsonNode.Parse("[1]")).ToJsonString(), "not an object at all");
        Assert.Equal(160, LabReports.TextOf(LabReports.Inventory(new JsonObject { ["model"] = new string('x', 5000) })["model"])!.Length, "a text of a limited length");
        var disks = new JsonArray([.. Enumerable.Range(0, 1000).Select(i => (JsonNode?)new JsonObject { ["size_gb"] = i })]);
        Assert.Equal(32, LabReports.Inventory(new JsonObject { ["disks"] = disks })["disks"]!.AsArray().Count, "a list of a limited number");

        var status = LabReports.Status(JsonNode.Parse("""
            {"state":"learning","version":[1],"threads":8,"duty":7,"mac":"00-11-22-33-44-55","machine":{"cpu":1e999,"memory":41.5,"temperature":-9000,"agent_mb":"1"},"last":{"lines":12.7,"loss":1e300},"strain":{"level":"2"}}
            """));
        Assert.Equal("""{"state":"learning","threads":8,"mac":"00-11-22-33-44-55","machine":{"memory":41.5},"strain":{},"last":{"lines":12}}""", status.ToJsonString(), "numbers within their bounds");
        Assert.Equal(8, status["threads"]!.GetValue<int>(), "a number as the kind it is asked for");
        Assert.Equal(8.0, status["threads"]!.GetValue<double>(), "or the other one");
        Assert.Equal("{}", LabReports.Status(new JsonObject { ["state"] = "x", ["mac"] = "FF-FF-FF-FF-FF-FF" }).ToJsonString(), "an unknown state, and an address of all cards");
    }

    [Test]
    public static void WhatThisComputerReallyTellsIsAllKept()
    {
        static string Without(JsonNode? node) => node switch
        {
            JsonObject o => "{" + string.Join(',', o.Where(p => p.Value is not null).OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => p.Key + ":" + Without(p.Value))) + "}",
            JsonArray a => "[" + string.Join(',', a.Where(v => v is not null).Select(Without)) + "]",
            _ => node?.ToJsonString() ?? "",
        };
        var real = JsonNode.Parse(Iris.Lab.Inventory.Collect().ToJsonString())!.AsObject();
        Assert.Equal(Without(real), Without(LabReports.Inventory(real)), "the inventory");
        real = JsonNode.Parse(Iris.Lab.Diagnosis.Take(DateTime.Now).ToJsonString())!.AsObject();
        Assert.Equal(Without(real), Without(LabReports.Diagnosis(real)), "the diagnosis");
    }

    [Test]
    public static async Task ARoundThatCannotBeWrittenLeavesItsComputersFree()
    {
        using var folder = new Folder("unwritten");
        Directory.CreateDirectory(Path.Combine(folder.Path, "rounds.jsonl")); // the line of the round cannot be written
        var log = new List<string>();
        await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, log, learning: true, small: true);
        using var tcp = new TcpClient();
        await tcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
        using var silent = await LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, "PC-01", Enrolled(folder.Path, "PC-01"), hub.Stop);
        using var patience = CancellationTokenSource.CreateLinkedTokenSource(hub.Stop);
        patience.CancelAfter(TimeSpan.FromSeconds(30));
        for (var models = 0; models < 2;)
        {
            // it never answers: the round ends by its time, and the next one is for this computer too
            models += (await silent.ReceiveAsync(patience.Token)).Kind == MessageKind.Model ? 1 : 0;
        }

        lock (log)
        {
            Assert.True(log.Any(l => l.Contains("a step of the rounds failed", StringComparison.Ordinal)), "the log says it");
        }
    }

    [Test]
    public static async Task TheNewestConnectionOfAComputerStays()
    {
        using var folder = new Folder("newest");
        using var goOn = new ManualResetEventSlim();
        using var held = new ManualResetEventSlim();
        // the first connection is held just before it counts, until the second one is there
        await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, [], logged: line =>
        {
            if (line.Contains("by using its new key", StringComparison.Ordinal))
            {
                held.Set();
                goOn.Wait(TimeSpan.FromSeconds(20));
            }
        });
        var first = LabNodes.MakeFirst(folder.Path, "PC-01", 24, DateTime.Now)!;
        byte[] key = [];
        await Assert.ThrowsAsync<IOException>(() => LabEnrolment.EnrolAsync("127.0.0.1", hub.Port, "PC-01", first.Key, k => { key = k; throw new IOException("the cable"); }, hub.Stop), "broken off");
        using var oldTcp = new TcpClient();
        await oldTcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
        using var old = await LabChannel.ConnectAsync(oldTcp.GetStream(), LabRole.Agent, "PC-01", key, hub.Stop);
        Assert.True(held.Wait(TimeSpan.FromSeconds(20)), "the first one is held");
        using var newTcp = new TcpClient();
        await newTcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
        using var now = await LabChannel.ConnectAsync(newTcp.GetStream(), LabRole.Agent, "PC-01", key, hub.Stop);
        await now.ReceiveAsync(hub.Stop);
        goOn.Set();
        await Ended(old, hub.Stop);
        using var console = await hub.Console();
        Assert.Equal("idle", (await console.SnapshotAsync(hub.Stop))["agents"]!.AsArray().Single()!["state"]!.GetValue<string>(), "the newer one is connected");
        await now.SendAsync(new LabMessage(MessageKind.Inventory, new JsonObject { ["model"] = "Example 1" }), hub.Stop);
        await now.ReceiveAsync(hub.Stop); // the settings again: the hub still listens to it
    }

    [Test]
    public static async Task WhateverAComputerSaysTheRoundsGoOn()
    {
        using var folder = new Folder("reports");
        string[] reports = ["""{"model":5}""", """{"model":{"a":1},"cpu":"x","network":7}""", """{"cpu":{"name":4}}""", "[]"];
        string[] states = ["""{"state":4,"machine":[1],"last":"x"}""", """{"version":{},"mac":5,"signals":{"others":3}}"""];

        // what a hub before may have kept: it starts, and keeps of it what it knows
        File.WriteAllText(Path.Combine(folder.Path, "computers.json"), """
            {"computers":[{"name":"PC-BAD","inventory":{"model":5,"cpu":"x"},"mac":7,"leaving":"yes"},{"name":3},5,{"name":"PC-OLD","inventory":{"model":"Example 1"}}],"woken":[1,"PC-OLD"]}
            """);
        for (var start = 0; start < 2; start++)
        {
            var log = new List<string>();
            var failures = 2; // the steps of the rounds fail twice
            await using var hub = await RunningHub.Start(folder.Path, () => failures > 0 && Environment.StackTrace.Contains("LabHub.Step(", StringComparison.Ordinal) && Interlocked.Decrement(ref failures) >= 0
                ? throw new InvalidOperationException("a clock that fails") : DateTime.Now, log, learning: true, small: true);
            async Task<LabChannel> Login(string name)
            {
                var tcp = new TcpClient();
                await tcp.ConnectAsync("127.0.0.1", hub.Port, hub.Stop);
                return await LabChannel.ConnectAsync(tcp.GetStream(), LabRole.Agent, name, Enrolled(folder.Path, name), hub.Stop);
            }

            using var bad = await Login("PC-BAD");
            foreach (var r in reports)
            {
                await bad.SendAsync(new LabMessage(MessageKind.Inventory, JsonNode.Parse(r) as JsonObject ?? []), hub.Stop);
            }

            foreach (var r in states)
            {
                await bad.SendAsync(new LabMessage(MessageKind.Status, JsonNode.Parse(r)!.AsObject()), hub.Stop);
            }

            await bad.SendAsync(new LabMessage(MessageKind.Diagnosis, JsonNode.Parse("""{"agent":[],"programs":{"a":1}}""")!.AsObject()), hub.Stop);
            using var good = await Login("PC-GOOD");
            for (var rounds = 0; rounds < 2;)
            {
                var message = await good.ReceiveAsync(hub.Stop);
                if (message.Kind == MessageKind.Model)
                {
                    rounds++;
                    var header = new JsonObject { ["round"] = message.Header["round"]!.DeepClone(), ["lines"] = 100, ["layout"] = message.Header["layout"]!.DeepClone() };
                    await good.SendAsync(new LabMessage(MessageKind.Delta, header, new byte[message.Data.Length]), hub.Stop);
                }
            }

            // the console: everything readable, and a request that fails does not end it
            using var console = await hub.Console();
            var snapshot = await console.SnapshotAsync(hub.Stop);
            Assert.True(snapshot["agents"]!.AsArray().Any(a => a!["name"]!.GetValue<string>() == "PC-BAD" && a["model"] is null), "nothing of the wrong kind is kept");
            Assert.True(snapshot["agents"]!.AsArray().Any(a => a!["name"]!.GetValue<string>() == "PC-OLD" && a["model"]?.GetValue<string>() == "Example 1"), "what was right stays");
            await console.DiagnosesAsync(null, hub.Stop);
            await console.HistoryAsync(DateTime.Now.AddHours(-1), DateTime.Now.AddMinutes(1), null, 5, hub.Stop);
            Assert.True((await console.ConfigureAsync(new JsonObject { ["forget"] = new JsonObject { ["computer"] = 5 } }, hub.Stop))["error"] is not null, "a request that fails is answered");
            Assert.True((await console.SnapshotAsync(hub.Stop))["agents"] is not null, "and the next one too");
            lock (log)
            {
                Assert.True(log.Any(l => l.Contains("a clock that fails", StringComparison.Ordinal)), "a step that failed is in the log");
            }
        }
    }

    [Test]
    public static async Task AChangedConsoleKeyCountsAtOnce()
    {
        using var folder = new Folder("console");
        await using var hub = await RunningHub.Start(folder.Path, () => DateTime.Now, []);
        using var before = await hub.Console();
        await before.SnapshotAsync(hub.Stop);
        var old = LabKeys.Read(Path.Combine(folder.Path, "console.key"));
        File.Delete(Path.Combine(folder.Path, "console.key"));
        await Assert.ThrowsAsync<LabRefusedException>(() => LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, old, hub.Stop), "a key that was taken away");
        LabKeys.ReadOrCreate(Path.Combine(folder.Path, "console.key"));
        await Assert.ThrowsAsync<LabRefusedException>(() => LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, old, hub.Stop), "the key before");
        await Assert.ThrowsAsync<IOException>(() => before.SnapshotAsync(hub.Stop), "a console that is connected with it");
        using var now = await hub.Console();
        await now.SnapshotAsync(hub.Stop);
    }

    [Test]
    public static void OneComputerCannotSpoilTheModel()
    {
        var weights = OcrWeights.Create(OcrTrainingTests.Tiny(), 1);
        var tensors = TensorPack.Tensors(weights).ToList();
        var learnable = weights.Learnable().Count();
        var scratch = tensors.Select(t => new float[t.Values.Length]).ToList();
        var random = new Random(3);
        var way = tensors.Select(t => t.Values.Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray()).ToList();

        // an honest change goes the common way with a little of its own
        List<float[]> Honest(int seed, double size = 0.01)
        {
            var own = new Random(seed);
            return [.. way.Select((t, i) => t.Select(v => (float)(i < learnable ? size * (v + (0.3 * own.NextDouble())) : 0.02 * own.NextDouble())).ToArray())];
        }

        void Add(RoundParts parts, string name, List<float[]> change, long lines)
        {
            if (parts.Measure(change) is { } norm)
            {
                parts.Add(name, TensorPack.Pack(tensors.Select((t, i) => (t.Name, change[i]))).Data, change, lines, norm);
            }
        }

        var rounds = 0;
        RoundResult Close(int honest, List<float[]>? bad, long badLines = 1000, double? earlier = null, bool begins = false)
        {
            // every other time the changes wait in files
            using var files = new Folder("parts");
            var parts = new RoundParts(weights, ++rounds % 2 == 0 ? files.Path : null);
            for (var i = 0; i < honest; i++)
            {
                Add(parts, $"PC-{i}", Honest(i), 900 + (10 * i));
            }

            if (bad is not null)
            {
                Add(parts, "BAD", bad, badLines);
            }

            var closed = parts.Apply(weights, scratch, earlier, begins);
            Assert.Equal(0, Directory.GetFiles(files.Path).Length, "nothing left of the round");
            return closed;
        }

        // how far the model went the common way, in the steps of the honest ones, and how far in all
        (double Along, double All) Moved(RoundResult result)
        {
            double along = 0, all = 0, one = 0;
            for (var i = 0; i < learnable; i++)
            {
                for (var k = 0; k < way[i].Length; k++)
                {
                    var d = result.Weights!.Learnable().ElementAt(i).Values[k] - tensors[i].Values[k];
                    along += d * way[i][k];
                    all += d * d;
                    one += way[i][k] * way[i][k];
                }
            }

            return (along / one / 0.01, Math.Sqrt(all / one) / 0.01);
        }

        var clean = Close(25, null);
        Assert.Equal(0, clean.Held.Count, "honest ones are taken as they are");
        var (good, goodAll) = Moved(clean);
        Assert.True(good is > 0.95 and < 1.05, $"the way of all ({good:0.00})");
        List<float[]> Like(Func<int, int, float> value) => [.. tensors.Select((t, i) => t.Values.Select((_, k) => value(i, k)).ToArray())];
        foreach (var (what, bad, lines) in new (string, List<float[]>, long)[]
        {
            ("a large change the other way", Like((i, k) => i < learnable ? -100 * way[i][k] : 0), 1000),
            ("with lines without end", Like((i, k) => i < learnable ? -100 * way[i][k] : 0), long.MaxValue / 4),
            ("a huge number", Like((i, k) => i == 0 && k == 0 ? 1e30f : 0), 1000),
            ("statistics without sense", Like((i, k) => i < learnable ? 0 : -1e6f), 1000),
            ("statistics without bounds", Like((i, k) => i < learnable ? 0 : 3e38f), 1000),
        })
        {
            var result = Close(25, bad, lines);
            Assert.True(result.Weights is not null, $"{what}: {result.Refused}");
            var (along, all) = Moved(result);
            Assert.True(along > 0.4 && all < 1.4 * goodAll, $"{what}: the way of the honest ones stays ({along:0.00} of it, {all:0.00} in all)");
            foreach (var (mine, theirs) in result.Weights!.Statistics().Zip(clean.Weights!.Statistics()))
            {
                Assert.True(mine.Values.Zip(theirs.Values).All(v => Math.Abs(v.First - v.Second) < 0.02), $"{what}: the statistics as without it");
            }
        }

        // honest computers that are faster than the others, and the first to come after a start: the round counts,
        // with three times the change of the others as it is
        foreach (var times in new[] { 3, 10 })
        {
            var parts = new RoundParts(weights);
            var plain = new RoundAverage(weights);
            for (var n = 0; n < 26; n++)
            {
                var change = Like((i, k) => (n < 4 ? times * 0.99f : 1) * (i < learnable ? 0.01f * way[i][k] : -0.01f));
                Add(parts, $"PC-{n}", change, n < 4 ? times * 1000 : 1000);
                plain.Add(change, n < 4 ? times * 1000 : 1000);
            }

            var result = parts.Apply(weights, scratch, null, false);
            var mean = weights.Copy();
            plain.ApplyTo(mean);
            var (along, all) = Moved(result);
            Assert.True(along > 1.3, $"the faster ones move it further ({along:0.00})");
            if (times == 3)
            {
                Assert.Equal(0, result.Held.Count, "nothing made smaller");
                Assert.True(result.Weights!.Learnable().Zip(mean.Learnable()).All(t => t.First.Values.AsSpan().SequenceEqual(t.Second.Values)), "the plain mean, to the bit");
            }
        }

        // round after round, the bad one first or last, also in the first round of a hub that just started
        foreach (var bad in new[] { Like((i, k) => i < learnable ? -2.9f * tensors[i].Values[k] : 0), Like((i, _) => i < learnable ? 0 : -1e4f), Like((i, _) => i < learnable ? 0 : 1e4f) })
        {
            foreach (var first in new[] { true, false })
            {
                var model = weights;
                for (var round = 0; round < 4; round++)
                {
                    var parts = new RoundParts(model);
                    for (var n = first ? 0 : 25; n is >= 0 and < 26; n += first ? 1 : -1)
                    {
                        Add(parts, $"PC-{n}", n == 0 ? bad : Honest(n), n == 0 ? 1_000_000_000 : 1000);
                    }

                    var next = parts.Apply(model, scratch, null, false);
                    Assert.True(next.Weights is not null, $"round {round}: the honest ones are never held up ({next.Refused})");
                    Assert.True(next.Weights!.Convs.All(c => c.Variance.All(v => v is > 0 and < 1e3f)), "the variances");
                    model = next.Weights;
                }

                var went = Math.Sqrt(model.Learnable().Zip(weights.Learnable()).Sum(t => t.First.Values.Zip(t.Second.Values).Sum(v => Math.Pow(v.First - v.Second, 2))));
                Assert.True(went < 4 * 1.4 * goodAll * 0.01 * Math.Sqrt(way.Take(learnable).Sum(t => t.Sum(v => (double)v * v))), "no further than the honest ones go");
            }
        }

        var none = Like((_, _) => 0);
        none[1][0] = float.NaN;
        Assert.True(new RoundParts(weights).Measure(none) is null, "a number that is none");

        // alone or two: against the rounds before, or a part of the model itself
        var size = RoundParts.Norm(weights);
        var far = Like((i, k) => i < learnable ? 50 * way[i][k] : -1e6f);
        double Went(RoundResult r) => Math.Sqrt(r.Weights!.Learnable().Zip(weights.Learnable()).Sum(t => t.First.Values.Zip(t.Second.Values).Sum(v => Math.Pow(v.First - v.Second, 2))));
        Assert.True(Went(Close(0, far, earlier: 0.01 * size)) < 0.031 * size, "one computer: three times the usual change at most");
        Assert.True(Went(Close(1, far)) < 0.51 * size, "two, and no round before: a part of the model");
        var alone = Close(0, far, earlier: 0.01 * size).Weights!;
        Assert.True(RoundParts.IsSound(alone) && alone.Convs.All(c => c.Variance.All(v => v >= 0.0999f)), "a variance goes down by steps and never to nothing");
        Assert.True(Close(0, Honest(1), earlier: 1).Held.Count == 0, "an honest one alone as it is");

        // a small round where one says it learned most: the rounds before hold it
        foreach (var honest in new[] { 2, 3 })
        {
            var turned = Close(honest, Like((i, k) => i < learnable ? -3.5f * tensors[i].Values[k] : 0), long.MaxValue / 4, earlier: 0.01 * size);
            Assert.True(turned.Weights is not null && Went(turned) < 0.031 * size, $"{honest} honest ones and one that turns the model around");
        }

        // a model that would be of another size at once is not taken
        var away = Like((i, k) => i < learnable ? 3 * tensors[i].Values[k] : 0);
        Assert.True(Close(0, away, begins: true) is { Weights: null, Refused: not null }, "another size at once");
        Assert.Equal(0, new RoundParts(weights).Apply(weights, scratch, null, false).Held.Count, "a round without changes");
    }

    [Test]
    public static async Task TheModelOfEveryDayStaysForAWeek()
    {
        using var folder = new Folder("days");
        var day = new DateTime(2027, 1, 4, 10, 0, 0);
        await using var hub = await RunningHub.Start(folder.Path, () => day, []);
        using var console = await hub.Console();
        async Task Save(double rate) => Assert.True((await console.NewPlanAsync(rate, 300, hub.Stop))["ok"] is not null, "saved");
        await Save(1e-4); // the first model of all
        byte[] yesterday = [];
        for (var i = 0; i < 9; i++)
        {
            day = day.AddDays(1);
            yesterday = File.ReadAllBytes(LabHub.ModelPath(folder.Path));
            await Save(1e-4 + (i * 1e-6));
            await Save(2e-4);
        }

        var days = Directory.GetFiles(folder.Path, "lab-model-day-*.iris").Order(StringComparer.Ordinal).ToList();
        Assert.Equal(7, days.Count, "a week of days");
        Assert.Equal(LabHub.DayPath(folder.Path, day), days[^1], "the last one is of today");
        Assert.Sequence(yesterday, File.ReadAllBytes(days[^1]), "the model as it was before today, however often it was saved since");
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

        private RunningHub(string folder, Func<DateTime> now, List<string> log, bool learning, bool small, Action<string>? logged)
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
                Log = line =>
                {
                    lock (log)
                    {
                        log.Add(line);
                    }

                    logged?.Invoke(line);
                },
            }, OcrWeights.Create(learning && !small ? OcrShape.Default : OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            _task = _hub.RunAsync(_stop.Token);
        }

        public int Port => _hub.Port;

        public CancellationToken Stop => _stop.Token;

        public static async Task<RunningHub> Start(string folder, Func<DateTime> now, List<string> log, bool learning = false, bool small = false, Action<string>? logged = null)
        {
            var hub = new RunningHub(folder, now, log, learning, small, logged);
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
