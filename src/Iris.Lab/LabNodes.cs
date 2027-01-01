using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>A computer with a key of its own: its name, when it was enrolled and from which address.</summary>
public sealed record LabNode(string Name, DateTime Enrolled, string Address);

/// <summary>
/// The first key of one computer, with which it gets its own: 160 random bits, for its name only, for one enrolment and
/// at most a day. It goes to the computer as a small file beside the installer, or as a code to paste.
/// </summary>
public sealed record FirstKey(string Name, byte[] Key, DateTime Until)
{
    public const string Extension = ".prvotny";
    public const int Length = 20;
    private const string Letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

    /// <summary>The name of its file: the computer's name and ".prvotny".</summary>
    public string FileName => Name.ToUpperInvariant() + Extension;

    /// <summary>The key as a code: 32 letters and digits (base32) in groups of four.</summary>
    public string Code
    {
        get
        {
            var text = new System.Text.StringBuilder();
            for (var i = 0; i < Key.Length * 8 / 5; i++)
            {
                var value = 0;
                for (var bit = i * 5; bit < (i * 5) + 5; bit++)
                {
                    value = (value << 1) | ((Key[bit / 8] >> (7 - (bit % 8))) & 1);
                }

                text.Append(i > 0 && i % 4 == 0 ? "-" : "").Append(Letters[value]);
            }

            return text.ToString();
        }
    }

    /// <summary>Reads a code as a person pastes or types it: case, spaces and hyphens do not matter.</summary>
    public static byte[] FromCode(string code)
    {
        var letters = code.Where(c => !char.IsWhiteSpace(c) && c is not ('-' or '–')).Select(char.ToUpperInvariant).ToList();
        if (letters.Count != Length * 8 / 5 || letters.Any(c => !Letters.Contains(c, StringComparison.Ordinal)))
        {
            throw new FormatException("a first key is a code of 32 letters and digits");
        }

        var key = new byte[Length];
        for (var bit = 0; bit < Length * 8; bit++)
        {
            if (((Letters.IndexOf(letters[bit / 5], StringComparison.Ordinal) >> (4 - (bit % 5))) & 1) != 0)
            {
                key[bit / 8] |= (byte)(0x80 >> (bit % 8));
            }
        }

        return key;
    }

    /// <summary>The text of its file.</summary>
    public string ToText() => $"IRIS prvotny kluc\npocitac {Name}\nplati do {LabNodes.Iso(Until)}\nkod {Code}\n";

    public static FirstKey Parse(string text)
    {
        var lines = text.Split('\n').Select(l => l.Trim()).ToList();
        string Of(string label) => lines.FirstOrDefault(l => l.StartsWith(label, StringComparison.Ordinal))?[label.Length..].Trim() ?? "";
        return lines[0] == "IRIS prvotny kluc" && LabNodes.IsName(Of("pocitac ")) && LabNodes.Time(Of("plati do ")) is { } until
            ? new FirstKey(Of("pocitac "), FromCode(Of("kod ")), until)
            : throw new FormatException("this is not a first key of a computer");
    }
}

/// <summary>
/// The keys of the computers on the hub: every computer has its own (32 random bytes, <c>nodes/&lt;NAME&gt;.key</c>, only
/// for the hub's user), so one computer can be let go without the others. A computer gets it by enrolment with its
/// <see cref="FirstKey"/> (<c>enroll/&lt;NAME&gt;.prvotny</c>), which then disappears. A name that has a key is not
/// enrolled again until its key is released.
/// </summary>
public static class LabNodes
{
    /// <summary>The longest time a first key may be valid.</summary>
    public const double MaxHours = 24;

    private const string Offer = "ponuka ";

    public static string Folder(string hubFolder) => Path.Combine(hubFolder, "nodes");

    public static string EnrollFolder(string hubFolder) => Path.Combine(hubFolder, "enroll");

    /// <summary>A name of a computer that may have a key: letters without accents, digits, '-', '_' and '.', at most 63.</summary>
    public static bool IsName(string name) =>
        name.Length is > 0 and <= 63 && char.IsAsciiLetterOrDigit(name[0]) && !name.EndsWith('.') && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.');

    // computers are named without regard to case, the files of Linux are not: one spelling for all
    private static string PathOf(string hubFolder, string name) => Path.Combine(Folder(hubFolder), name.ToUpperInvariant() + ".key");

    private static string FirstPath(string hubFolder, string name) => Path.Combine(EnrollFolder(hubFolder), name.ToUpperInvariant() + FirstKey.Extension);

    /// <summary>The key the hub expects from this computer, or null (not enrolled, released, or not a name).</summary>
    public static byte[]? Key(string hubFolder, string name)
    {
        if (!IsName(name))
        {
            return null;
        }

        try
        {
            var path = PathOf(hubFolder, name);
            return File.Exists(path) ? LabKeys.Read(path) : null;
        }
        catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Keeps the key of a newly enrolled computer; false when the name has one already (it is never replaced).</summary>
    public static bool Add(string hubFolder, string name, byte[] key, DateTime now, string address)
    {
        if (!IsName(name))
        {
            throw new ArgumentException($"\"{name}\" is not a name of a computer (letters without accents, digits, '-', '_', '.', at most 63)");
        }

        LabKeys.CreatePrivateFolder(Folder(hubFolder));
        try
        {
            LabKeys.WriteNew(PathOf(hubFolder, name), $"{Convert.ToBase64String(key)}\nnode {name}\nenrolled {Iso(now)}\naddress {address}\n");
            return true;
        }
        catch (IOException) when (File.Exists(PathOf(hubFolder, name)))
        {
            return false;
        }
    }

    /// <summary>Takes the key of a computer away: it is let go and its name may be enrolled again. False when it has none.</summary>
    public static bool Release(string hubFolder, string name)
    {
        if (!IsName(name) || !File.Exists(PathOf(hubFolder, name)))
        {
            return false;
        }

        File.Delete(PathOf(hubFolder, name));
        return true;
    }

    /// <summary>The computers that have a key, by name.</summary>
    public static IReadOnlyList<LabNode> List(string hubFolder)
    {
        var folder = Folder(hubFolder);
        if (!Directory.Exists(folder))
        {
            return [];
        }

        var list = new List<LabNode>();
        foreach (var path in Directory.EnumerateFiles(folder, "*.key"))
        {
            try
            {
                var lines = File.ReadAllLines(path);
                string Of(string label) => lines.FirstOrDefault(l => l.StartsWith(label, StringComparison.Ordinal))?[label.Length..].Trim() ?? "";
                var name = Of("node ");
                list.Add(new LabNode(IsName(name) ? name : Path.GetFileNameWithoutExtension(path), Time(Of("enrolled ")) ?? File.GetCreationTimeUtc(path), Of("address ")));
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // taken away just now
            }
        }

        return [.. list.OrderBy(n => n.Name, StringComparer.OrdinalIgnoreCase)];
    }

    /// <summary>
    /// A first key for a computer, valid for some hours; one that is still valid stays as it is. Null when the computer
    /// has its own key already.
    /// </summary>
    public static FirstKey? MakeFirst(string hubFolder, string name, double hours, DateTime now)
    {
        if (!IsName(name))
        {
            throw new ArgumentException($"\"{name}\" is not a name of a computer (letters without accents, digits, '-', '_', '.', at most 63)");
        }

        if (!(hours is > 0 and <= MaxHours))
        {
            throw new ArgumentException($"a first key may be valid for up to {MaxHours} hours");
        }

        if (File.Exists(PathOf(hubFolder, name)))
        {
            return null;
        }

        if (First(hubFolder, name, now) is { } there)
        {
            return there.First;
        }

        LabKeys.CreatePrivateFolder(EnrollFolder(hubFolder));
        var first = new FirstKey(name, RandomNumberGenerator.GetBytes(FirstKey.Length), now.ToUniversalTime().AddHours(hours));
        LabKeys.WriteNew(FirstPath(hubFolder, name), first.ToText());
        return first;
    }

    /// <summary>
    /// The first key of a computer while it is valid, with the key that was offered to the computer and not confirmed yet
    /// (or null). One whose time is over is deleted.
    /// </summary>
    public static (FirstKey First, byte[]? Offered)? First(string hubFolder, string name, DateTime now)
    {
        if (!IsName(name))
        {
            return null;
        }

        try
        {
            var path = FirstPath(hubFolder, name);
            if (!File.Exists(path))
            {
                return null;
            }

            var text = File.ReadAllText(path);
            var first = FirstKey.Parse(text);
            if (now.ToUniversalTime() < first.Until)
            {
                var offer = text.Split('\n').FirstOrDefault(l => l.StartsWith(Offer, StringComparison.Ordinal));
                return (first, offer is null ? null : Convert.FromBase64String(offer[Offer.Length..].Trim()));
            }

            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException)
        {
        }

        return null;
    }

    /// <summary>The first keys that are valid and not used yet, by the names of their computers.</summary>
    public static IReadOnlyList<FirstKey> FirstKeys(string hubFolder, DateTime now) =>
        Directory.Exists(EnrollFolder(hubFolder))
            ? [.. Directory.GetFiles(EnrollFolder(hubFolder), "*" + FirstKey.Extension).Select(f => First(hubFolder, Path.GetFileNameWithoutExtension(f), now)?.First)
                .OfType<FirstKey>().OrderBy(f => f.Name, StringComparer.OrdinalIgnoreCase)]
            : [];

    /// <summary>Takes back every first key that was not used; returns how many.</summary>
    public static int StopEnrolment(string hubFolder)
    {
        var files = Directory.Exists(EnrollFolder(hubFolder)) ? Directory.GetFiles(EnrollFolder(hubFolder)) : [];
        foreach (var file in files)
        {
            File.Delete(file);
        }

        return files.Length;
    }

    /// <summary>Keeps the key offered to a computer until it confirms it, or uses it for the first time.</summary>
    internal static void SetOffer(string hubFolder, FirstKey first, byte[] key)
    {
        var path = FirstPath(hubFolder, first.Name);
        File.Delete(path + ".new");
        LabKeys.WriteNew(path + ".new", first.ToText() + $"{Offer}{Convert.ToBase64String(key)}\n");
        File.Move(path + ".new", path, overwrite: true);
    }

    /// <summary>
    /// The offered key becomes the key of the computer and its first key is gone; false when this key is not the one
    /// offered last, or the first key is not valid any more.
    /// </summary>
    internal static bool Take(string hubFolder, string name, byte[] key, DateTime now, string address)
    {
        if (First(hubFolder, name, now) is not { Offered: { } offered } open || !CryptographicOperations.FixedTimeEquals(offered, key)
            || !Add(hubFolder, open.First.Name, key, now, address))
        {
            return false;
        }

        File.Delete(FirstPath(hubFolder, name));
        return true;
    }

    /// <summary>The names of the computers the hub has met, without the ones IRIS was uninstalled from.</summary>
    public static IReadOnlyList<string> Known(string hubFolder)
    {
        var path = Path.Combine(hubFolder, "computers.json");
        return File.Exists(path) && JsonNode.Parse(File.ReadAllText(path)) is JsonObject json
            ? [.. json["computers"]?.AsArray().Where(c => c?["uninstalled"]?.GetValue<bool>() != true).Select(c => c?["name"]?.GetValue<string>() ?? "").Where(n => n.Length > 0).Order(StringComparer.OrdinalIgnoreCase) ?? Enumerable.Empty<string>()]
            : [];
    }

    internal static string Iso(DateTime time) => time.ToUniversalTime().ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);

    internal static DateTime? Time(string text) =>
        DateTime.TryParseExact(text, "yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var t) ? t : null;
}

/// <summary>Why the hub did not finish an enrolment: "busy" (the same first key is being used elsewhere), "full", "late".</summary>
public sealed class LabEnrolmentException(string code, string message) : LabProtocolException(message)
{
    public string Code { get; } = code;
}

/// <summary>
/// The computer's side of the enrolment: in the encrypted channel it asks for its own key with its first key, keeps the
/// key it gets and says so; then the hub takes the key as valid and the first key is gone. When the connection ends
/// before that, the first key stays valid until the computer uses its own key for the first time.
/// </summary>
public static class LabEnrolment
{
    /// <summary>
    /// Enrols this computer. <paramref name="keep"/> stores the key before the hub makes it valid. When the connection
    /// ends after that, <see cref="WorksAsync"/> uses the kept key for the first time, which makes it valid too.
    /// </summary>
    public static async Task<byte[]> EnrolAsync(string hub, int port, string name, byte[] firstKey, Action<byte[]> keep, CancellationToken cancel)
    {
        using var client = new TcpClient { NoDelay = true };
        await client.ConnectAsync(hub, port, cancel);
        using var channel = await LabChannel.ConnectAsync(client.GetStream(), LabRole.Enroll, name, firstKey, cancel);
        channel.ReceiveLimit = 4096;
        await channel.SendAsync(Step("ask"), cancel);
        var answer = await Next(channel, "key", cancel);
        byte[] key;
        try
        {
            key = Convert.FromBase64String(answer["key"]?.GetValue<string>() ?? "");
        }
        catch (FormatException)
        {
            key = [];
        }

        if (key.Length != 32)
        {
            throw new LabProtocolException("the server sent no key");
        }

        keep(key);
        await channel.SendAsync(Step("saved"), cancel);
        await Next(channel, "done", cancel);
        return key;
    }

    /// <summary>Whether the hub takes this key for this computer (a login that ends at once).</summary>
    public static Task<bool> WorksAsync(string hub, int port, string name, byte[] key, CancellationToken cancel) =>
        LoginAsync(hub, port, LabRole.Agent, name, key, cancel);

    /// <summary>Whether the hub would enrol this computer with this first key; it stays unused.</summary>
    public static Task<bool> TakesAsync(string hub, int port, string name, byte[] firstKey, CancellationToken cancel) =>
        LoginAsync(hub, port, LabRole.Enroll, name, firstKey, cancel);

    private static async Task<bool> LoginAsync(string hub, int port, LabRole role, string name, byte[] key, CancellationToken cancel)
    {
        using var client = new TcpClient { NoDelay = true };
        await client.ConnectAsync(hub, port, cancel);
        try
        {
            using var channel = await LabChannel.ConnectAsync(client.GetStream(), role, name, key, cancel);
            return true;
        }
        catch (LabRefusedException)
        {
            return false;
        }
    }

    internal static LabMessage Step(string step) => new(MessageKind.Enroll, new JsonObject { ["step"] = step });

    private static async Task<JsonObject> Next(LabChannel channel, string step, CancellationToken cancel)
    {
        var message = await channel.ReceiveAsync(cancel);
        var said = message.Header["step"]?.GetValue<string>();
        if (message.Kind == MessageKind.Enroll && said == "refused")
        {
            throw new LabEnrolmentException(message.Header["code"]?.GetValue<string>() ?? "", message.Header["error"]?.GetValue<string>() ?? "the server refused the enrolment");
        }

        return message.Kind == MessageKind.Enroll && said == step ? message.Header : throw new LabProtocolException("an unexpected answer of the server");
    }
}

/// <summary>So many at once, and then so many a second (by the clock of the machine, not of the day).</summary>
internal sealed class Allowance(double burst, double perSecond)
{
    private readonly Lock _gate = new();
    private double _used;
    private long _last = Stopwatch.GetTimestamp();

    public bool Take(double amount = 1)
    {
        lock (_gate)
        {
            var now = Stopwatch.GetTimestamp();
            _used = Math.Max(0, _used - (Stopwatch.GetElapsedTime(_last, now).TotalSeconds * perSecond));
            _last = now;
            if (_used + amount > burst)
            {
                return false;
            }

            _used += amount;
            return true;
        }
    }
}

/// <summary>
/// The connections that have not said yet who they are: a limited number from one address and altogether, each only for
/// the few seconds of the start; and the refused ones in the log once an hour for the same reason, not at every try.
/// </summary>
internal sealed class LabDoor(int fromOne = 16, int together = 128)
{
    private readonly Lock _gate = new();
    private readonly Dictionary<string, int> _open = new(StringComparer.Ordinal);
    private readonly Dictionary<(string, string), DateTime> _said = [];
    private int _count;

    public bool Enter(string address)
    {
        lock (_gate)
        {
            var here = _open.GetValueOrDefault(address);
            if (_count >= together || here >= fromOne)
            {
                return false;
            }

            _open[address] = here + 1;
            _count++;
            return true;
        }
    }

    public void Leave(string address)
    {
        lock (_gate)
        {
            _count--;
            if (--_open[address] == 0)
            {
                _open.Remove(address);
            }
        }
    }

    /// <summary>Whether to write this refusal now.</summary>
    public bool Tell(string address, string reason)
    {
        lock (_gate)
        {
            var now = DateTime.UtcNow;
            if (_said.TryGetValue((address, reason), out var last) && now - last < TimeSpan.FromHours(1))
            {
                return false;
            }

            if (_said.Count >= 1000)
            {
                _said.Clear();
            }

            _said[(address, reason)] = now;
            return true;
        }
    }
}

/// <summary>
/// What the hub sends to one connected computer, in order and without anybody waiting for it: a computer that does not
/// take what it gets is let go after a while and never holds up the others. Large messages go to a few computers at once.
/// </summary>
internal sealed class LabOutbox
{
    private const int Waiting = 64;
    private const double SlowestBytesPerSecond = 50_000;
    private readonly System.Threading.Channels.Channel<LabMessage> _messages = System.Threading.Channels.Channel.CreateBounded<LabMessage>(Waiting);
    private readonly LabChannel _channel;
    private readonly int _smallMessage;
    private int _owed; // models it got and did not answer with a change yet

    public LabOutbox(LabChannel channel, int smallMessage, SemaphoreSlim large, CancellationToken cancel)
    {
        (_channel, _smallMessage) = (channel, smallMessage);
        _ = Task.Run(() => Run(large, cancel), CancellationToken.None);
    }

    public void Add(LabMessage message)
    {
        if (!_messages.Writer.TryWrite(message))
        {
            _channel.Dispose(); // over, or it has taken nothing for a long time
        }
    }

    /// <summary>A change came; when none is owed any more, only small messages are taken again.</summary>
    public void Answered()
    {
        lock (_messages)
        {
            if (_owed > 0 && --_owed == 0)
            {
                _channel.ReceiveLimit = _smallMessage;
            }
        }
    }

    public void Close() => _messages.Writer.TryComplete();

    private async Task Run(SemaphoreSlim large, CancellationToken cancel)
    {
        try
        {
            await foreach (var message in _messages.Reader.ReadAllAsync(cancel))
            {
                var isLarge = message.Data.Length > _smallMessage;
                if (isLarge)
                {
                    await large.WaitAsync(cancel);
                }

                try
                {
                    if (message.Kind == MessageKind.Model)
                    {
                        lock (_messages)
                        {
                            _owed++;
                            _channel.ReceiveLimit = message.Data.Length + _smallMessage; // the change is as large as the model
                        }
                    }

                    using var patience = CancellationTokenSource.CreateLinkedTokenSource(cancel);
                    patience.CancelAfter(TimeSpan.FromSeconds(30 + (message.Data.Length / SlowestBytesPerSecond)));
                    await _channel.SendAsync(message, patience.Token);
                }
                finally
                {
                    if (isLarge)
                    {
                        large.Release();
                    }
                }
            }
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException or SocketException or OperationCanceledException or LabProtocolException)
        {
            _channel.Dispose();
        }

        _messages.Writer.TryComplete();
    }
}

/// <summary>
/// What a round takes from one computer: the lines it says it learned count at most as many as a computer can learn in
/// that time, and at most four times the middle one of the others; a change larger than three times the middle one of
/// the others is made that small, in the weights and in the statistics each for itself, and one larger than the model
/// itself is left out. One computer cannot pull the model its way, whatever it sends. And what the model may become in
/// one round: see <see cref="Settle"/>.
/// </summary>
internal sealed class RoundLimits
{
    private const double LinesPerSecond = 1000;
    private const double TimesOthers = 4;
    private const double TimesOthersMoved = 3;
    private const double LargestChange = 3;
    private const float LargestStatistic = 1e4f;
    private const float SmallestVariance = 1e-6f;
    private const float VarianceStep = 10; // in one round a variance goes to a tenth at the least, or to ten times
    private const int Enough = 3; // so many others tell what is usual
    private const int Remembered = 3; // rounds
    private readonly Dictionary<string, (int Round, long Lines)> _lines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, (int Round, double Weights, double Statistics)> _moved = new(StringComparer.OrdinalIgnoreCase);

    public long Lines(string name, long said, double seconds, int round = 0)
    {
        var lines = Math.Clamp(said, 0, (long)Math.Max(1, seconds * LinesPerSecond));
        if (Middle(_lines.Where(l => Other(l.Key, name) && round - l.Value.Round < Remembered).Select(l => (double)l.Value.Lines)) is { } usual)
        {
            lines = Math.Min(lines, (long)(TimesOthers * usual));
        }

        _lines[name] = (round, lines);
        return lines;
    }

    /// <summary>
    /// Whether the change of a computer makes sense; one that is much larger than those of the others is made smaller here,
    /// in place. The usual size comes from the others in this round and the two before.
    /// </summary>
    public bool Take(string name, int round, IReadOnlyList<float[]> change, Iris.Vision.Training.OcrWeights weights)
    {
        if (Sizes(change, weights) is not var (moved, statistics) || moved > LargestChange * Size(weights.Learnable().Select(t => t.Values)))
        {
            return false;
        }

        var others = _moved.Where(m => Other(m.Key, name) && round - m.Value.Round < Remembered).Select(m => m.Value).ToList();
        _moved[name] = (round, moved, statistics);
        var learnable = weights.Learnable().Count();
        Shrink(change.Take(learnable), moved, Middle(others.Select(o => o.Weights)));
        Shrink(change.Skip(learnable), statistics, Middle(others.Select(o => o.Statistics)));
        return true;
    }

    /// <summary>
    /// The model after a round, or null when it must stay as it was: a number that is none, or weights that moved further
    /// than three times what the middle computer of the round changed. The variances stay above zero and change only so
    /// much in one round.
    /// </summary>
    public Iris.Vision.Training.OcrWeights? Settle(int round, Iris.Vision.Training.OcrWeights before, RoundAverage average)
    {
        var after = before.Copy();
        if (!average.ApplyTo(after))
        {
            return null;
        }

        foreach (var (now, was) in after.Statistics().Zip(before.Statistics()))
        {
            if (!now.Name.EndsWith(".var", StringComparison.Ordinal))
            {
                continue;
            }

            for (var i = 0; i < now.Values.Length; i++)
            {
                var old = Math.Max(was.Values[i], SmallestVariance);
                now.Values[i] = float.IsNaN(now.Values[i]) ? old : Math.Clamp(now.Values[i], Math.Max(old / VarianceStep, SmallestVariance), old * VarianceStep);
            }
        }

        var change = TensorPack.Difference(after, before).Select(d => d.Values).ToList();
        if (Sizes(change, before) is not var (moved, statistics))
        {
            return null;
        }

        var here = _moved.Values.Where(m => m.Round == round).ToList();
        return moved > TimesOthersMoved * (Middle(here.Select(m => m.Weights)) ?? double.MaxValue)
            || statistics > TimesOthersMoved * (Middle(here.Select(m => m.Statistics)) ?? double.MaxValue)
                ? null
                : after;
    }

    private static bool Other(string a, string b) => !string.Equals(a, b, StringComparison.OrdinalIgnoreCase);

    // the middle one of those that did something, when there are enough of them
    private static double? Middle(IEnumerable<double> values)
    {
        var some = values.Where(v => v > 0).Order().ToList();
        return some.Count >= Enough ? some[some.Count / 2] : null;
    }

    private static void Shrink(IEnumerable<float[]> change, double size, double? usual)
    {
        if (usual is not { } u || size <= TimesOthersMoved * u)
        {
            return;
        }

        var part = (float)(TimesOthersMoved * u / size);
        foreach (var values in change)
        {
            for (var i = 0; i < values.Length; i++)
            {
                values[i] *= part;
            }
        }
    }

    private static double Size(IEnumerable<float[]> tensors) => Math.Sqrt(tensors.Sum(t => t.Sum(v => (double)v * v)));

    // how far a change goes, in the weights and in the statistics; null when a number in it is none or beyond all sense
    private static (double Weights, double Statistics)? Sizes(IReadOnlyList<float[]> change, Iris.Vision.Training.OcrWeights weights)
    {
        var learnable = weights.Learnable().Count();
        for (var i = 0; i < change.Count; i++)
        {
            foreach (var v in change[i])
            {
                if (!float.IsFinite(v) || (i >= learnable && Math.Abs(v) > LargestStatistic))
                {
                    return null;
                }
            }
        }

        return (Size(change.Take(learnable)), Size(change.Skip(learnable)));
    }
}
