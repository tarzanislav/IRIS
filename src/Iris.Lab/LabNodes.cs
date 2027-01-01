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
/// The keys of the computers on the hub: every computer has its own (32 random bytes, <c>nodes/&lt;NAME&gt;.key</c>, only
/// for the hub's user), so one computer can be let go without the others. A computer gets its key by enrolment: for a
/// few hours the hub takes an enrolment key (<c>enroll.key</c>), which is the same in the package for all computers; a
/// computer logs in with it once, the hub makes a key for its name and the computer uses only that one from then on.
/// A name that has a key is not enrolled again until its key is released.
/// </summary>
public static class LabNodes
{
    public const string EnrollFile = "enroll.key";

    /// <summary>The longest time an enrolment may be open.</summary>
    public const double MaxHours = 24;

    private const string Until = "enroll until ";

    public static string Folder(string hubFolder) => Path.Combine(hubFolder, "nodes");

    public static string EnrollPath(string hubFolder) => Path.Combine(hubFolder, EnrollFile);

    /// <summary>A name of a computer that may have a key: letters without accents, digits, '-', '_' and '.', at most 63.</summary>
    public static bool IsName(string name) =>
        name.Length is > 0 and <= 63 && char.IsAsciiLetterOrDigit(name[0]) && !name.EndsWith('.') && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.');

    // computers are named without regard to case, the files of Linux are not: one spelling for all
    private static string PathOf(string hubFolder, string name) => Path.Combine(Folder(hubFolder), name.ToUpperInvariant() + ".key");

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

    /// <summary>Opens the enrolment: a new enrolment key for some hours; the one before stops working.</summary>
    public static (byte[] Key, DateTime Until) StartEnrolment(string hubFolder, double hours, DateTime now)
    {
        if (!(hours is > 0 and <= MaxHours))
        {
            throw new ArgumentException($"an enrolment may be open for up to {MaxHours} hours");
        }

        var key = RandomNumberGenerator.GetBytes(32);
        var until = now.ToUniversalTime().AddHours(hours);
        StopEnrolment(hubFolder);
        LabKeys.WriteNew(EnrollPath(hubFolder), EnrollText(key, until));
        return (key, until);
    }

    /// <summary>The text of an enrolment key file (the same on the hub and in the package for the computers).</summary>
    public static string EnrollText(byte[] key, DateTime until) => $"{Convert.ToBase64String(key)}\n{Until}{Iso(until)}\n";

    /// <summary>Closes the enrolment and deletes its key; false when none was open.</summary>
    public static bool StopEnrolment(string hubFolder)
    {
        var path = EnrollPath(hubFolder);
        if (!File.Exists(path))
        {
            return false;
        }

        File.Delete(path);
        return true;
    }

    /// <summary>The enrolment key while the enrolment is open, or null; one whose time is over is deleted.</summary>
    public static (byte[] Key, DateTime Until)? Enrolment(string hubFolder, DateTime now)
    {
        try
        {
            if (!File.Exists(EnrollPath(hubFolder)))
            {
                return null;
            }

            var open = ReadEnrolment(EnrollPath(hubFolder));
            if (now.ToUniversalTime() < open.Until)
            {
                return open;
            }

            StopEnrolment(hubFolder);
        }
        catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException)
        {
        }

        return null;
    }

    /// <summary>Reads an enrolment key file; any other key file is refused.</summary>
    public static (byte[] Key, DateTime Until) ReadEnrolment(string path)
    {
        var line = File.ReadAllLines(path).Select(l => l.Trim()).FirstOrDefault(l => l.StartsWith(Until, StringComparison.Ordinal));
        return line is not null && Time(line[Until.Length..]) is { } until
            ? (LabKeys.Read(path), until)
            : throw new FormatException("this is not an enrolment key");
    }

    private static string Iso(DateTime time) => time.ToUniversalTime().ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);

    private static DateTime? Time(string text) =>
        DateTime.TryParseExact(text, "yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var t) ? t : null;
}

/// <summary>Why the hub did not enrol a computer: "known" (the name has a key), "name" (not a name it takes), "full".</summary>
public sealed class LabEnrolmentException(string code, string message) : LabProtocolException(message)
{
    public string Code { get; } = code;
}

/// <summary>
/// The computer's side of the enrolment: in the encrypted channel it asks for a key with the enrolment key, keeps the
/// key it gets, says so, and only then does the hub take the key as valid – so neither side is left with a key the
/// other does not have.
/// </summary>
public static class LabEnrolment
{
    /// <summary>
    /// Enrols this computer. <paramref name="keep"/> stores the key before the hub makes it valid. When the connection
    /// ends between the two, <see cref="WorksAsync"/> tells whether the kept key is the valid one.
    /// </summary>
    public static async Task<byte[]> EnrolAsync(string hub, int port, string name, byte[] enrollKey, Action<byte[]> keep, CancellationToken cancel)
    {
        using var client = new TcpClient { NoDelay = true };
        await client.ConnectAsync(hub, port, cancel);
        using var channel = await LabChannel.ConnectAsync(client.GetStream(), LabRole.Enroll, name, enrollKey, cancel);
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
    public static async Task<bool> WorksAsync(string hub, int port, string name, byte[] key, CancellationToken cancel)
    {
        using var client = new TcpClient { NoDelay = true };
        await client.ConnectAsync(hub, port, cancel);
        try
        {
            using var channel = await LabChannel.ConnectAsync(client.GetStream(), LabRole.Agent, name, key, cancel);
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
/// What a round takes from one computer: the lines it says it learned count at most as many as a computer can learn in
/// that time, and at most four times the middle one of the others; a change larger than the model itself is left out.
/// One computer cannot pull the model its way, whatever it sends.
/// </summary>
internal sealed class RoundLimits
{
    private const double LinesPerSecond = 1000;
    private const double TimesOthers = 4;
    private const double LargestChange = 3;
    private const float LargestStatistic = 1e4f;
    private readonly ConcurrentDictionary<string, long> _last = new(StringComparer.OrdinalIgnoreCase);

    public long Lines(string name, long said, double seconds)
    {
        var lines = Math.Clamp(said, 0, (long)Math.Max(1, seconds * LinesPerSecond));
        var others = _last.Where(l => !string.Equals(l.Key, name, StringComparison.OrdinalIgnoreCase) && l.Value > 0).Select(l => l.Value).Order().ToList();
        if (others.Count >= 3)
        {
            lines = Math.Min(lines, (long)(TimesOthers * others[others.Count / 2]));
        }

        _last[name] = lines;
        return lines;
    }

    public static bool Fits(IReadOnlyList<float[]> change, Iris.Vision.Training.OcrWeights weights)
    {
        var learnable = weights.Learnable().ToList();
        double moved = 0, size = 0;
        for (var i = 0; i < change.Count; i++)
        {
            foreach (var v in change[i])
            {
                if (!float.IsFinite(v) || (i >= learnable.Count && Math.Abs(v) > LargestStatistic))
                {
                    return false;
                }

                if (i < learnable.Count)
                {
                    moved += (double)v * v;
                }
            }

            if (i < learnable.Count)
            {
                foreach (var v in learnable[i].Values)
                {
                    size += (double)v * v;
                }
            }
        }

        return moved <= LargestChange * LargestChange * size;
    }
}
