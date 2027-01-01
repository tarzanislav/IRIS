using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>One file of a release: its name, size and SHA-256 (hexadecimal).</summary>
public sealed record UpdateFile(string Name, long Size, string Sha256);

/// <summary>
/// The manifest of one release of IRIS (iris-network-manifest.json): the version, the commit it was built from, the
/// time and every file of the release with its size and SHA-256 – so one signature covers the whole release. The
/// manifest is believed only with the two signatures of the releases (<see cref="DualSignature"/>), and a file only
/// when it matches the manifest. Here are also the names of the programs of the network.
/// </summary>
public sealed record UpdateManifest(string Version, string Commit, DateTimeOffset Created, IReadOnlyList<UpdateFile> Files)
{
    public const int Format = 2;
    public const string Product = "iris-network";
    public const string ManifestName = "iris-network-manifest.json";
    public const string SignatureName = "iris-network-manifest.sig";
    public const string Agent = "iris-agent-win-x64.exe";
    public const string Console = "iris-console-win-x64.exe";

    /// <summary>The learning file of the OCR model of the release: the network can start from it (asked by the console).</summary>
    public const string Training = "iris-ocr-train.iris";

    /// <summary>The largest manifest that is read at all.</summary>
    public const int MaxSize = 1 << 20;

    /// <summary>The largest file that is taken into memory to be checked.</summary>
    public const long MaxFile = 1L << 30;

    /// <summary>The hub for the processor it runs on (iris-hub-linux-x64 or iris-hub-linux-arm64).</summary>
    public static string Hub => "iris-hub-linux-" + (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "arm64" : "x64");

    public UpdateFile? File(string name) => Files.FirstOrDefault(f => f.Name == name);

    /// <summary>Reads a manifest whose signature is right already; anything unusual in it is a fault.</summary>
    public static UpdateManifest Parse(byte[] json)
    {
        var root = JsonNode.Parse(json) as JsonObject ?? throw new FormatException("the manifest is not an object");
        if (root["format"]?.GetValue<int>() != Format || root["product"]?.GetValue<string>() != Product)
        {
            throw new FormatException("the manifest is of another format or product");
        }

        var version = root["version"]?.GetValue<string>() ?? throw new FormatException("the manifest has no version");
        if (LabUpdates.ParseVersion(version) is null)
        {
            throw new FormatException($"the manifest has a strange version '{version}'");
        }

        var commit = root["commit"]?.GetValue<string>() ?? "";
        if (DualSignature.Hex(commit, 20) is null)
        {
            throw new FormatException("the manifest has no commit");
        }

        if (!DateTimeOffset.TryParseExact(root["created"]?.GetValue<string>(), "yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var created))
        {
            throw new FormatException("the manifest has no time");
        }

        var files = new List<UpdateFile>();
        foreach (var item in root["files"] as JsonArray ?? throw new FormatException("the manifest has no files"))
        {
            if (item is not JsonObject f || f["name"]?.GetValue<string>() is not { } name || f["size"]?.GetValue<long>() is not { } size ||
                f["sha256"]?.GetValue<string>() is not { } hash || size < 0 || DualSignature.Hex(hash, 32) is null)
            {
                throw new FormatException("a file of the manifest is incomplete");
            }

            // only a plain name: it becomes the name of a file in a folder
            if (name.Length is 0 or > 120 || !char.IsAsciiLetterOrDigit(name[0]) || !name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or '_'))
            {
                throw new FormatException("a file of the manifest has a strange name");
            }

            files.Add(new UpdateFile(name, size, hash));
        }

        if (files.Count == 0 || files.DistinctBy(f => f.Name, StringComparer.OrdinalIgnoreCase).Count() != files.Count)
        {
            throw new FormatException("the manifest has no file, or one twice");
        }

        return new UpdateManifest(version, commit, created, files);
    }
}

/// <summary>
/// Updates of the programs of the network, signed twice (<see cref="DualSignature"/>) by the owner of the keys, not on
/// GitHub: the release workflow only prepares the manifest. The programs carry the public keys (release-keys.txt,
/// built in). The server looks at GitHub once a day for the newest release; everything is installed only when the
/// console asks for it, and the computers get their program only from the server, never from the internet. A program
/// never takes a version that is not newer than its own.
/// </summary>
public static class LabUpdates
{
    /// <summary>The repository whose releases bring the programs.</summary>
    public const string Repository = "tarzanislav/IRIS";

    private static readonly ReleaseKeys? s_keys = LoadKeys();

    /// <summary>The version of the running programs (X.Y.Z).</summary>
    public static string Version { get; } = (typeof(LabUpdates).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "0.0.0").Split('+')[0];

    /// <summary>Whether this build knows the keys of the releases (without them nothing is ever installed).</summary>
    public static bool CanVerify => (KeysOverride ?? s_keys) is not null;

    internal static ReleaseKeys? BuiltInKeys => s_keys;

    /// <summary>Other public keys instead of the built-in ones (only the tests sign their own programs).</summary>
    internal static ReleaseKeys? KeysOverride { get; set; }

    /// <summary>The manifest, when both its signatures are those of the releases; otherwise null.</summary>
    public static UpdateManifest? Open(byte[] manifest, byte[] signature) => Open(manifest, signature, KeysOverride ?? s_keys);

    internal static UpdateManifest? Open(byte[] manifest, byte[] signature, ReleaseKeys? keys)
    {
        // first the signature, only then a look inside
        if (keys is null || manifest.Length > UpdateManifest.MaxSize || !DualSignature.Verify(DualSignature.ReleaseContext, manifest, signature, keys))
        {
            return null;
        }

        try
        {
            return UpdateManifest.Parse(manifest);
        }
        catch (Exception e) when (e is FormatException or InvalidOperationException or System.Text.Json.JsonException or ArgumentException)
        {
            return null;
        }
    }

    /// <summary>Whether data is exactly the file the manifest describes.</summary>
    public static bool Matches(UpdateFile file, ReadOnlySpan<byte> data) =>
        data.Length == file.Size && Convert.ToHexStringLower(SHA256.HashData(data)) == file.Sha256;

    /// <summary>X.Y.Z as three numbers, or null.</summary>
    public static (int Major, int Minor, int Patch)? ParseVersion(string version)
    {
        var parts = version.Split('.');
        return parts.Length == 3 && int.TryParse(parts[0], out var a) && int.TryParse(parts[1], out var b) && int.TryParse(parts[2], out var c) && a >= 0 && b >= 0 && c >= 0
            ? (a, b, c)
            : null;
    }

    /// <summary>Whether candidate is a later version than current.</summary>
    public static bool IsNewer(string candidate, string current) =>
        ParseVersion(candidate) is { } a && ParseVersion(current) is { } b && a.CompareTo(b) > 0;

    /// <summary>
    /// Puts a new program in the place of a running one: the new file beside it, the running one renamed to .old
    /// (Windows lets a running program be renamed, not overwritten), the new one into its place. The program starts
    /// as the new one next time; <see cref="RemoveOld"/> clears the .old then.
    /// </summary>
    public static void ReplaceProgram(string path, byte[] data)
    {
        var fresh = path + ".new";
        var old = path + ".old";
        File.WriteAllBytes(fresh, data);
        if (OperatingSystem.IsWindows())
        {
            File.Delete(old);
            File.Move(path, old);
            File.Move(fresh, path);
        }
        else
        {
            File.SetUnixFileMode(fresh, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                UnixFileMode.GroupRead | UnixFileMode.GroupExecute | UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
            File.Move(fresh, path, overwrite: true); // a running program keeps its old file until it ends
        }
    }

    /// <summary>Removes what an earlier update left (the program before it).</summary>
    public static void RemoveOld(string? path)
    {
        if (path is null)
        {
            return;
        }

        try
        {
            File.Delete(path + ".old");
            File.Delete(path + ".new");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    /// <summary>
    /// The newest release on GitHub: its manifest and signature as they are, whether they are right, and where every
    /// file lies; null when there is no release, or none with a manifest. One request for the release, two small
    /// downloads.
    /// </summary>
    public static async Task<LatestRelease?> LatestAsync(HttpClient http, CancellationToken cancel)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, new Uri($"https://api.github.com/repos/{Repository}/releases/latest"));
        request.Headers.Accept.ParseAdd("application/vnd.github+json");
        using var response = await http.SendAsync(request, cancel);
        if (response.StatusCode == System.Net.HttpStatusCode.NotFound)
        {
            return null; // no release yet
        }

        response.EnsureSuccessStatusCode();
        var release = JsonNode.Parse(await response.Content.ReadAsStringAsync(cancel))?.AsObject();
        var files = new Dictionary<string, Uri>(StringComparer.Ordinal);
        foreach (var asset in release?["assets"]?.AsArray().OfType<JsonObject>() ?? [])
        {
            if (asset["name"]?.GetValue<string>() is { } name && asset["browser_download_url"]?.GetValue<string>() is { } url &&
                Uri.TryCreate(url, UriKind.Absolute, out var uri) && uri.Scheme == Uri.UriSchemeHttps)
            {
                files[name] = uri;
            }
        }

        if (!files.TryGetValue(UpdateManifest.ManifestName, out var manifestUri))
        {
            return null;
        }

        var json = await DownloadAsync(http, manifestUri, UpdateManifest.MaxSize, cancel);
        var signature = files.TryGetValue(UpdateManifest.SignatureName, out var signatureUri)
            ? await DownloadAsync(http, signatureUri, DualSignature.FileSize, cancel)
            : [];
        return new LatestRelease(Open(json, signature), json, signature, files);
    }

    /// <summary>A file of a release, checked against the signed manifest; a wrong one is never returned.</summary>
    public static async Task<byte[]> DownloadAsync(HttpClient http, UpdateFile file, Uri uri, CancellationToken cancel)
    {
        if (file.Size > UpdateManifest.MaxFile)
        {
            throw new IOException($"{file.Name} is too large");
        }

        var data = await DownloadAsync(http, uri, file.Size, cancel);
        return Matches(file, data) ? data : throw new IOException($"{file.Name} does not match its signed manifest – nothing is installed");
    }

    // at most so many bytes, whatever the other side says or sends
    private static async Task<byte[]> DownloadAsync(HttpClient http, Uri uri, long most, CancellationToken cancel)
    {
        using var response = await http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancel);
        response.EnsureSuccessStatusCode();
        if (response.Content.Headers.ContentLength > most)
        {
            throw new IOException($"{Path.GetFileName(uri.AbsolutePath)} is larger than it may be");
        }

        await using var stream = await response.Content.ReadAsStreamAsync(cancel);
        using var memory = new MemoryStream();
        var buffer = new byte[1 << 16];
        int read;
        while ((read = await stream.ReadAsync(buffer, cancel)) > 0)
        {
            if (memory.Length + read > most)
            {
                throw new IOException($"{Path.GetFileName(uri.AbsolutePath)} is larger than it may be");
            }

            memory.Write(buffer, 0, read);
        }

        return memory.ToArray();
    }

    /// <summary>An HTTP client for GitHub (it asks every client to name itself; nothing about the computer is sent).</summary>
    public static HttpClient Http()
    {
        var http = new HttpClient { Timeout = TimeSpan.FromMinutes(15) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd($"IRIS-lab/{Version}");
        return http;
    }

    // the public keys of the releases, built in from tools/lab/release-keys.txt (null: none yet, or not in order)
    private static ReleaseKeys? LoadKeys()
    {
        using var stream = typeof(LabUpdates).Assembly.GetManifestResourceStream("release-keys.txt");
        if (stream is null)
        {
            return null;
        }

        using var memory = new MemoryStream();
        stream.CopyTo(memory);
        return ReleaseKeys.Parse(Encoding.ASCII.GetString(memory.ToArray()));
    }
}

/// <summary>
/// The newest release as the server found it: Manifest is null when a signature is missing or wrong.
/// </summary>
public sealed record LatestRelease(UpdateManifest? Manifest, byte[] Json, byte[] Signature, IReadOnlyDictionary<string, Uri> Files);
