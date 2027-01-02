using System.Buffers;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>Who is on the other end: a computer that learns, or the console of the owner.</summary>
public enum LabRole : byte
{
    Agent = 1,
    Console = 2,

    /// <summary>A computer that asks for a key of its own with its first key (see <see cref="LabNodes"/>); nothing else.</summary>
    Enroll = 3,
}

/// <summary>The kinds of messages (the protocol has no other).</summary>
public enum MessageKind : byte
{
    /// <summary>Agent → hub: measurements and what the agent does (JSON).</summary>
    Status = 1,

    /// <summary>Hub → agent: the model of a round, the rate and the deadline (JSON + tensors).</summary>
    Model = 2,

    /// <summary>Agent → hub: what it learned in a round (JSON + tensors of the change).</summary>
    Delta = 3,

    /// <summary>Hub → agent: settings of learning (JSON).</summary>
    Settings = 4,

    /// <summary>Hub → agent: one of the fixed commands (pause, resume, shutdown, restart); console → hub: the same for an agent.</summary>
    Command = 5,

    /// <summary>Console → hub: what the hub knows now; hub → console: the answer (JSON).</summary>
    Snapshot = 6,

    /// <summary>Either way: an error or a note (JSON).</summary>
    Note = 7,

    /// <summary>Hub → agent: no model now (outside the time of learning or waiting for the round), with the seconds to wait.</summary>
    Wait = 8,

    /// <summary>Console → hub: the history of a span (from, to, computer, bucket minutes); hub → console: the series (JSON).</summary>
    History = 9,

    /// <summary>Console → hub: look through the network (and the computers of the classroom); hub → console: what it found.</summary>
    Scan = 10,

    /// <summary>
    /// Hub → agent: a new signed program (manifest and signature in the header, the file as data); console → hub: update
    /// the computers, the server or give the console its program; hub → console: the console's program or a note.
    /// </summary>
    Update = 11,

    /// <summary>Agent → hub: what the computer is (maker, model, processor, memory, disks – from the firmware's tables).</summary>
    Inventory = 12,

    /// <summary>Console → hub: names, groups and settings of the computers; hub → console: the configuration as it is now.</summary>
    Configure = 13,

    /// <summary>
    /// Console → hub: the server itself – its state, the end of a log, a restart, or the model of the classroom from
    /// the learning file of the newest signed release; hub → console: the answer (JSON). Hubs before 0.4.3 do not know it.
    /// </summary>
    Server = 14,

    /// <summary>
    /// Agent → hub: its diagnosis, asked for by the command "diagnose" (memory of the agent and of the computer, the
    /// programs that hold most memory). Hubs and agents before 0.5.3 do not know it.
    /// </summary>
    Diagnosis = 15,

    /// <summary>A computer being enrolled ↔ hub: the request, the key of the computer, "saved" and "done" (JSON).</summary>
    Enroll = 16,
}

/// <summary>A message: its kind, a small JSON header and binary data (tensors), possibly empty.</summary>
public sealed record LabMessage(MessageKind Kind, JsonObject Header, byte[] Data)
{
    public LabMessage(MessageKind kind, JsonObject header)
        : this(kind, header, [])
    {
    }
}

/// <summary>
/// A connection between the hub and an agent or the console, encrypted both ways. Both sides prove that they know the
/// key of the role and name without sending it (HMAC-SHA-256 over everything said so far, with two fresh random
/// numbers). The keys of the connection come from that key and from everything said at the start by HKDF-SHA-256, one
/// for each direction and new for every connection. Every message is sealed with AES-256-GCM under its number: a
/// changed, repeated, dropped, reordered or returned message ends the connection. An agent never listens on a port: it
/// connects to the hub, so a computer in the classroom has nothing open to the network, and only a holder of the key can
/// give it a command.
/// </summary>
public sealed class LabChannel : IDisposable
{
    public const int Version = 2;

    /// <summary>The largest message (a model of 2.5 million weights is 10 MB).</summary>
    public const int MaxMessage = 96 << 20;

    private const int MagicLength = 8;
    private const int HelloLength = MagicLength + 2 + 32;
    private const int TagLength = 16;
    private const int MaxName = 200;
    private const int Large = 1 << 20;

    private static readonly byte[] Magic = "IRISLAB2"u8.ToArray();
    private static readonly byte[] Salt = "IRIS siet v2"u8.ToArray();
    private readonly Stream _stream;
    private readonly AesGcm _sendCipher;
    private readonly AesGcm _receiveCipher;
    private readonly SemaphoreSlim _sending = new(1, 1);
    private readonly SemaphoreSlim _receiving = new(1, 1);
    private ulong _sent;
    private ulong _received;
    private volatile bool _broken;

    private LabChannel(Stream stream, byte[] toServer, byte[] toClient, bool server, LabRole role, string name)
    {
        (_stream, PeerRole, PeerName) = (stream, role, name);
        _sendCipher = new AesGcm(server ? toClient : toServer, TagLength);
        _receiveCipher = new AesGcm(server ? toServer : toClient, TagLength);
        CryptographicOperations.ZeroMemory(toServer);
        CryptographicOperations.ZeroMemory(toClient);
    }

    public LabRole PeerRole { get; }

    /// <summary>The name the agent gave (its computer), or "hub" on the agent's side.</summary>
    public string PeerName { get; }

    /// <summary>How many messages this side has sent.</summary>
    internal ulong Sent => Volatile.Read(ref _sent);

    /// <summary>The largest message this side takes now; the hub sets it low for everything but the changes of a round.</summary>
    public int ReceiveLimit { get; set; } = MaxMessage;

    /// <summary>The hub's side: checks that the other end knows the key of its role.</summary>
    public static Task<LabChannel> AcceptAsync(Stream stream, Func<LabRole, byte[]?> keyOf, CancellationToken cancel) =>
        AcceptAsync(stream, (role, _) => keyOf(role), cancel);

    /// <summary>
    /// The hub's side: checks that the other end knows the key of its role and name (a console with a key of its own
    /// says the key's name as its own).
    /// </summary>
    public static async Task<LabChannel> AcceptAsync(Stream stream, Func<LabRole, string, byte[]?> keyOf, CancellationToken cancel)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var token = timeout.Token;
        var hello = new byte[HelloLength];
        WriteStart(hello);
        RandomNumberGenerator.Fill(hello.AsSpan(MagicLength + 2));
        await stream.WriteAsync(hello, token);
        await stream.FlushAsync(token);

        byte[] head;
        try
        {
            head = await ReadExactly(stream, MagicLength + 2 + 1 + 2, token);
        }
        catch (IOException)
        {
            // a program of the first version looks at the hello above and goes away without a word
            throw new LabSilentException();
        }

        CheckStart(head, "the program on the other end");
        var role = (LabRole)head[MagicLength + 2];
        var nameLength = BinaryPrimitives.ReadUInt16LittleEndian(head.AsSpan(MagicLength + 3));
        if (nameLength > MaxName)
        {
            throw new LabProtocolException("the name is too long");
        }

        var rest = await ReadExactly(stream, nameLength + 32, token);
        var proof = await ReadExactly(stream, 32, token);
        var name = Encoding.UTF8.GetString(rest, 0, nameLength);
        // the name goes into files of keys and lines of the log: no control characters, whoever sends them
        if (name.Any(char.IsControl) || !Enum.IsDefined(role))
        {
            throw new LabProtocolException("an unknown role or a name that is none");
        }

        byte[] said = [.. hello, .. head, .. rest];
        var key = keyOf(role, name) ?? throw new LabUnknownKeyException(role, name, known: false);
        if (!CryptographicOperations.FixedTimeEquals(Mac(key, "client"u8, said), proof))
        {
            throw new LabUnknownKeyException(role, name, known: true);
        }

        said = [.. said, .. proof];
        await stream.WriteAsync(Mac(key, "server"u8, said), token);
        await stream.FlushAsync(token);
        var (toServer, toClient) = Keys(key, said);
        return new LabChannel(stream, toServer, toClient, server: true, role, name);
    }

    /// <summary>The agent's or console's side: connects with the key of its role and checks that the hub knows it too.</summary>
    public static async Task<LabChannel> ConnectAsync(Stream stream, LabRole role, string name, byte[] key, CancellationToken cancel)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var token = timeout.Token;
        var hello = await ReadExactly(stream, HelloLength, token);
        CheckStart(hello, "the server");

        var nameBytes = Encoding.UTF8.GetBytes(name);
        if (nameBytes.Length > MaxName)
        {
            throw new LabProtocolException("the name is too long");
        }

        var head = new byte[MagicLength + 2 + 1 + 2];
        WriteStart(head);
        head[MagicLength + 2] = (byte)role;
        BinaryPrimitives.WriteUInt16LittleEndian(head.AsSpan(MagicLength + 3), (ushort)nameBytes.Length);
        byte[] message = [.. head, .. nameBytes, .. RandomNumberGenerator.GetBytes(32)];
        byte[] said = [.. hello, .. message];
        var proof = Mac(key, "client"u8, said);
        await stream.WriteAsync((byte[])[.. message, .. proof], token);
        await stream.FlushAsync(token);

        byte[] answer;
        try
        {
            answer = await ReadExactly(stream, 32, token);
        }
        catch (IOException)
        {
            throw new LabRefusedException();
        }

        said = [.. said, .. proof];
        if (!CryptographicOperations.FixedTimeEquals(answer, Mac(key, "server"u8, said)))
        {
            throw new LabProtocolException("the server does not know the key");
        }

        var (toServer, toClient) = Keys(key, said);
        return new LabChannel(stream, toServer, toClient, server: false, role, "hub");
    }

    public async Task SendAsync(LabMessage message, CancellationToken cancel)
    {
        var header = Encoding.UTF8.GetBytes(message.Header.ToJsonString());
        var length = 1L + 4 + header.Length + message.Data.Length;
        if (length > MaxMessage)
        {
            throw new LabProtocolException("the message is too large");
        }

        await _sending.WaitAsync(cancel);
        try
        {
            if (_broken)
            {
                throw new IOException("the connection is over");
            }

            // length ‖ sealed (kind ‖ length of the header ‖ header ‖ data) ‖ tag
            var size = 4 + (int)length + TagLength;
            var frame = Take(size);
            BinaryPrimitives.WriteInt32LittleEndian(frame, (int)length);
            var body = frame.AsSpan(4, (int)length);
            body[0] = (byte)message.Kind;
            BinaryPrimitives.WriteInt32LittleEndian(body[1..], header.Length);
            header.CopyTo(body[5..]);
            message.Data.CopyTo(body[(5 + header.Length)..]);
            Span<byte> nonce = stackalloc byte[12];
            Nonce(nonce, _sent++);
            _sendCipher.Encrypt(nonce, body, body, frame.AsSpan(4 + (int)length, TagLength), frame.AsSpan(0, 4));
            _broken = true; // until all of it is out: half a message cannot be followed by another
            await _stream.WriteAsync(frame.AsMemory(0, size), cancel);
            await _stream.FlushAsync(cancel);
            _broken = false;
            Give(frame);
        }
        finally
        {
            _sending.Release();
        }
    }

    /// <summary>The next message; <paramref name="progress"/> is told of every part of it that came.</summary>
    public async Task<LabMessage> ReceiveAsync(CancellationToken cancel, Action? progress = null)
    {
        await _receiving.WaitAsync(cancel);
        try
        {
            var start = await ReadExactly(_stream, 4, cancel);
            var length = BinaryPrimitives.ReadInt32LittleEndian(start);
            if (length < 5 || length > Math.Min(ReceiveLimit, MaxMessage))
            {
                throw new LabProtocolException("a message of a wrong size");
            }

            var size = length + TagLength;
            var frame = Take(size);
            for (var have = 0; have < size;)
            {
                var part = await _stream.ReadAsync(frame.AsMemory(have, size - have), cancel);
                have += part > 0 ? part : throw new EndOfStreamException("the connection ended in the middle of a message");
                progress?.Invoke();
            }

            var message = Open(start, frame, length);
            Give(frame);
            return message;
        }
        finally
        {
            _receiving.Release();
        }
    }

    public void Dispose()
    {
        _stream.Dispose(); // the two semaphores hold nothing of the system, and somebody may still wait in them
        _sendCipher.Dispose();
        _receiveCipher.Dispose();
    }

    // large arrays (a model, a change) are used again – a hub has dozens of them in a round; the small ones, where keys
    // and settings go, are always new. An array whose write or read was broken off is not given back.
    private static byte[] Take(int size) => size > Large ? ArrayPool<byte>.Shared.Rent(size) : new byte[size];

    private static void Give(byte[] array)
    {
        if (array.Length > Large)
        {
            ArrayPool<byte>.Shared.Return(array);
        }
    }

    private LabMessage Open(byte[] start, byte[] frame, int length)
    {
        var body = frame.AsSpan(0, length);
        Span<byte> nonce = stackalloc byte[12];
        Nonce(nonce, _received++);
        try
        {
            _receiveCipher.Decrypt(nonce, body, frame.AsSpan(length, TagLength), body, start);
        }
        catch (AuthenticationTagMismatchException)
        {
            throw new LabProtocolException("a message that was changed, repeated or left out on the way");
        }

        var headerLength = BinaryPrimitives.ReadInt32LittleEndian(body[1..]);
        if (headerLength < 0 || headerLength > length - 5)
        {
            throw new LabProtocolException("a broken message");
        }

        if (!Enum.IsDefined((MessageKind)body[0]))
        {
            throw new LabProtocolException("an unknown kind of message");
        }

        try
        {
            var header = JsonNode.Parse(body.Slice(5, headerLength)) as JsonObject ?? [];
            return new LabMessage((MessageKind)body[0], header, body[(5 + headerLength)..].ToArray());
        }
        catch (JsonException)
        {
            throw new LabProtocolException("a broken message");
        }
    }

    private static void WriteStart(byte[] target)
    {
        Magic.CopyTo(target, 0);
        BinaryPrimitives.WriteUInt16LittleEndian(target.AsSpan(MagicLength), Version);
    }

    private static void CheckStart(byte[] said, string who)
    {
        if (said.AsSpan(0, MagicLength).SequenceEqual("IRISLAB1"u8))
        {
            throw new LabProtocolException($"{who} is of an older version of IRIS (before 0.7.0): install the new one");
        }

        if (!said.AsSpan(0, MagicLength).SequenceEqual(Magic) || BinaryPrimitives.ReadUInt16LittleEndian(said.AsSpan(MagicLength)) != Version)
        {
            throw new LabProtocolException($"{who} does not speak the protocol of IRIS of this version");
        }
    }

    // the number of a message is its nonce: each direction has a key of its own, so none is ever used twice
    private static void Nonce(Span<byte> nonce, ulong number)
    {
        nonce.Clear();
        BinaryPrimitives.WriteUInt64BigEndian(nonce[4..], number);
    }

    // both keys of the connection: from the key both know and everything said (with the random numbers of both)
    private static (byte[] ToServer, byte[] ToClient) Keys(byte[] key, byte[] said)
    {
        var known = HKDF.Extract(HashAlgorithmName.SHA256, key, Salt);
        var all = SHA256.HashData(said);
        byte[] Expand(ReadOnlySpan<byte> direction) => HKDF.Expand(HashAlgorithmName.SHA256, known, 32, [.. direction, .. all]);
        var keys = (Expand("to server"u8), Expand("to client"u8));
        CryptographicOperations.ZeroMemory(known);
        return keys;
    }

    // the label has a fixed length, so label and content cannot be confused
    private static byte[] Mac(byte[] key, ReadOnlySpan<byte> label, byte[] said)
    {
        using var hmac = IncrementalHash.CreateHMAC(HashAlgorithmName.SHA256, key);
        hmac.AppendData("IRIS siet v2 "u8);
        hmac.AppendData(label);
        hmac.AppendData(said);
        return hmac.GetHashAndReset();
    }

    private static async Task<byte[]> ReadExactly(Stream stream, int count, CancellationToken cancel)
    {
        var buffer = new byte[count];
        await stream.ReadExactlyAsync(buffer, cancel);
        return buffer;
    }
}

/// <summary>Something on the other end does not follow the protocol (or does not know the key): the connection ends.</summary>
public class LabProtocolException(string message) : Exception(message);

/// <summary>The server does not take the key of this computer or console.</summary>
public sealed class LabRefusedException() : LabProtocolException("the server refused the key");

/// <summary>The hub's side: somebody said a role and a name without the right key (or there is none for it).</summary>
public sealed class LabUnknownKeyException(LabRole role, string name, bool known) : LabProtocolException(
    (known ? "the key does not fit: " : "there is no key for it: ") + role switch { LabRole.Agent => "computer", LabRole.Console => "console", _ => "enrolment of" } + $" \"{name}\"")
{
    public LabRole Role { get; } = role;

    public string Name { get; } = name;

    public bool Known { get; } = known;
}

/// <summary>The other end went away before it said who it is: a program of an older version, or only a look at the port.</summary>
public sealed class LabSilentException() : LabProtocolException("it went away without saying who it is (a program older than 0.7.0?)");

/// <summary>The keys of the consoles: 32 random bytes each, in files only the hub may read (the computers: <see cref="LabNodes"/>).</summary>
public static class LabKeys
{
    /// <summary>The name a console with the main key says to the hub.</summary>
    public const string MainConsole = "console";

    /// <summary>Reads a key file (base64), or creates one with a new random key when it does not exist.</summary>
    public static byte[] ReadOrCreate(string path)
    {
        if (File.Exists(path))
        {
            return Read(path);
        }

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        var key = RandomNumberGenerator.GetBytes(32);
        WriteNew(path, Convert.ToBase64String(key) + "\n");
        return key;
    }

    public static byte[] Read(string path) => ReadNamed(path).Key;

    /// <summary>A new file that from its first moment only its owner may read; an existing one is never overwritten.</summary>
    public static void WriteNew(string path, string text)
    {
        var options = new FileStreamOptions { Mode = FileMode.CreateNew, Access = FileAccess.Write };
        if (!OperatingSystem.IsWindows())
        {
            options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        }

        using var file = new FileStream(path, options);
        file.Write(Encoding.UTF8.GetBytes(text));
        file.Flush(flushToDisk: true);
    }

    /// <summary>A folder only its owner may open.</summary>
    internal static void CreatePrivateFolder(string path)
    {
        if (OperatingSystem.IsWindows())
        {
            Directory.CreateDirectory(path);
            return;
        }

        const UnixFileMode Mine = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
        Directory.CreateDirectory(path, Mine);
        File.SetUnixFileMode(path, Mine);
    }

    /// <summary>
    /// A key file: the key in base64 on the first line, and for a console with a key of its own a line
    /// "console &lt;name&gt;".
    /// </summary>
    public static (byte[] Key, string? Name) ReadNamed(string path)
    {
        var lines = File.ReadAllLines(path).Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        if (lines.Count == 0)
        {
            throw new FormatException("the key file is empty");
        }

        var key = Convert.FromBase64String(lines[0]);
        if (key.Length < 32)
        {
            throw new FormatException("a lab key has 32 bytes");
        }

        var name = lines.Skip(1).Where(l => l.StartsWith("console ", StringComparison.Ordinal)).Select(l => l[8..].Trim()).FirstOrDefault();
        return (key, name is not null && IsConsoleName(name) ? name : null);
    }

    /// <summary>What a console says to the hub: "console" with the main key, "@name" with a key of its own.</summary>
    public static string HelloName(string? consoleName) => consoleName is null ? MainConsole : "@" + consoleName;

    /// <summary>A name of a console's own key: letters, digits, '.', '_' and '-', at most 40.</summary>
    public static bool IsConsoleName(string name) =>
        name.Length is > 0 and <= 40 && char.IsAsciiLetterOrDigit(name[0]) && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-');

    /// <summary>The folder of the consoles' own keys in the hub's folder.</summary>
    public static string ConsoleFolder(string hubFolder) => Path.Combine(hubFolder, "consoles");

    public static string ConsolePath(string hubFolder, string name) => Path.Combine(ConsoleFolder(hubFolder), name + ".key");

    /// <summary>A new key of its own for one console; an existing one is never overwritten.</summary>
    public static string CreateConsole(string hubFolder, string name)
    {
        if (!IsConsoleName(name))
        {
            throw new ArgumentException($"\"{name}\" is not a name of a console key (letters, digits, '.', '_', '-', at most 40)");
        }

        var path = ConsolePath(hubFolder, name);
        CreatePrivateFolder(ConsoleFolder(hubFolder));
        WriteNew(path, $"{Convert.ToBase64String(RandomNumberGenerator.GetBytes(32))}\nconsole {name}\n");
        return path;
    }

    /// <summary>The names of the consoles' own keys.</summary>
    public static IReadOnlyList<string> Consoles(string hubFolder) =>
        Directory.Exists(ConsoleFolder(hubFolder))
            ? [.. Directory.EnumerateFiles(ConsoleFolder(hubFolder), "*.key").Select(Path.GetFileNameWithoutExtension).OfType<string>().Where(IsConsoleName).Order(StringComparer.OrdinalIgnoreCase)]
            : [];

    /// <summary>The key the hub expects from a console that says this name, or null.</summary>
    public static byte[]? ConsoleKey(string hubFolder, string helloName)
    {
        var main = helloName == MainConsole;
        if (!main && (!helloName.StartsWith('@') || !IsConsoleName(helloName[1..])))
        {
            return null;
        }

        try
        {
            // read every time, the main one too: a key that was changed or taken away counts at once
            var path = main ? Path.Combine(hubFolder, "console.key") : ConsolePath(hubFolder, helloName[1..]);
            return File.Exists(path) ? Read(path) : null;
        }
        catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
