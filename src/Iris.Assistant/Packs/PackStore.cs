using System.Security.Cryptography;

namespace Iris.Assistant.Packs;

/// <summary>How far an installation is: bytes received of all.</summary>
public readonly record struct InstallProgress(long Done, long Total);

/// <summary>
/// The installed language packs: one file per pair in the models folder (models/en-sk.iris). A pack is installed only
/// after its size and SHA-256 match the catalog – a download goes to a temporary file first, so an interrupted or
/// damaged download never replaces a working model. Downloading is the only time IRIS goes to the internet, and only
/// when the user asks for a pack.
/// </summary>
public sealed class PackStore(string folder)
{
    public string Folder { get; } = folder;

    /// <summary>
    /// The languages a translation may go through when there is no direct pack, the preferred first: Czech (closest to
    /// Slovak – Russian → Slovak goes through Czech, not through English), then English (every OPUS-MT language has it).
    /// </summary>
    public static readonly IReadOnlyList<string> Pivots = ["cs", LanguagePair.Pivot];

    /// <summary>
    /// The model file of a pair: the installed one – named after the pair (models/en-sk.iris) or as in a release, ending
    /// in the pair (opus-mt-en-sk-int8.iris, opus-mt-tc-big-zle-zlw-ru-cs-int8.iris) – or, when none is there, where it
    /// is installed.
    /// </summary>
    public string PathOf(LanguagePair pair)
    {
        var own = Path.Combine(Folder, $"{pair}.iris");
        return File.Exists(own) ? own : Files().Where(f => f.Pair == pair).Select(f => f.Path).Order(StringComparer.Ordinal).FirstOrDefault() ?? own;
    }

    public bool IsInstalled(LanguagePair pair) => File.Exists(PathOf(pair));

    /// <summary>The installed pairs, in a stable order.</summary>
    public IReadOnlyList<LanguagePair> Installed() =>
        [.. Files().Select(f => f.Pair).Distinct().OrderBy(p => p.ToString(), StringComparer.Ordinal)];

    // the model files of the folder and their pairs (from the name: "en-sk.iris", or "…-en-sk.iris", "…-en-sk-int8.iris")
    private IEnumerable<(string Path, LanguagePair Pair)> Files()
    {
        if (!Directory.Exists(Folder))
        {
            yield break;
        }

        foreach (var file in Directory.EnumerateFiles(Folder, "*.iris"))
        {
            var name = Path.GetFileNameWithoutExtension(file);
            if (name.EndsWith("-int8", StringComparison.Ordinal))
            {
                name = name[..^5];
            }

            var parts = name.Split('-');
            if (parts.Length >= 2 && LanguagePair.TryParse($"{parts[^2]}-{parts[^1]}", out var pair))
            {
                yield return (file, pair);
            }
        }
    }

    /// <summary>
    /// The packs that translate from one language to another: the direct pack, else the shortest chain through other
    /// languages (at most three packs), the preferred languages of <see cref="Pivots"/> first – e.g. ru-cs and cs-sk for
    /// ru → sk, de-en and en-sk for de → sk; null when the installed packs cannot do it.
    /// </summary>
    public IReadOnlyList<LanguagePair>? Route(string source, string target)
    {
        var direct = new LanguagePair(source, target);
        if (IsInstalled(direct))
        {
            return [direct];
        }

        var installed = Installed().ToHashSet();
        var middles = Pivots.Where(p => p != source && p != target).ToList();
        foreach (var middle in middles)
        {
            if (installed.Contains(new LanguagePair(source, middle)) && installed.Contains(new LanguagePair(middle, target)))
            {
                return [new LanguagePair(source, middle), new LanguagePair(middle, target)];
            }
        }

        foreach (var first in middles)
        {
            foreach (var second in middles.Where(m => m != first))
            {
                LanguagePair[] chain = [new(source, first), new(first, second), new(second, target)];
                if (chain.All(installed.Contains))
                {
                    return chain;
                }
            }
        }

        return null;
    }

    /// <summary>Downloads a pack from the release folder and installs it when its size and SHA-256 are right.</summary>
    public async Task InstallAsync(PackInfo pack, HttpClient http, Uri releaseFolder, IProgress<InstallProgress>? progress = null,
        CancellationToken cancellation = default)
    {
        var url = new Uri(releaseFolder, Uri.EscapeDataString(pack.File));
        using var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellation).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        await using var stream = await response.Content.ReadAsStreamAsync(cancellation).ConfigureAwait(false);
        await InstallAsync(pack, stream, progress, cancellation).ConfigureAwait(false);
    }

    /// <summary>Installs a pack from a stream (a download or a file the user has); checked like a download.</summary>
    public Task InstallAsync(PackInfo pack, Stream source, IProgress<InstallProgress>? progress = null,
        CancellationToken cancellation = default) =>
        SaveCheckedAsync(source, pack.File, pack.Size, pack.Sha256, PathOf(pack.Pair), progress, cancellation);

    /// <summary>Downloads the OCR model of the release (models/iris-ocr.iris), checked like a pack.</summary>
    public async Task InstallOcrAsync(OcrModelInfo model, HttpClient http, Uri releaseFolder, IProgress<InstallProgress>? progress = null,
        CancellationToken cancellation = default)
    {
        var url = new Uri(releaseFolder, Uri.EscapeDataString(model.File));
        using var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellation).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        await using var stream = await response.Content.ReadAsStreamAsync(cancellation).ConfigureAwait(false);
        await SaveCheckedAsync(stream, model.File, model.Size, model.Sha256, Path.Combine(Folder, "iris-ocr.iris"), progress, cancellation)
            .ConfigureAwait(false);
    }

    // copies a stream to a temporary file, checks size and SHA-256, and only then puts it in place
    private async Task SaveCheckedAsync(Stream source, string name, long size, string sha256, string target,
        IProgress<InstallProgress>? progress, CancellationToken cancellation)
    {
        Directory.CreateDirectory(Folder);
        var pack = (File: name, Size: size, Sha256: sha256);
        var temporary = target + ".part";
        try
        {
            using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
            {
                await using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16, useAsync: true))
                {
                    var buffer = new byte[1 << 16];
                    long done = 0;
                    int read;
                    while ((read = await source.ReadAsync(buffer, cancellation).ConfigureAwait(false)) > 0)
                    {
                        done += read;
                        if (done > pack.Size)
                        {
                            throw new InvalidDataException($"{pack.File} is larger than the catalog says");
                        }

                        hash.AppendData(buffer, 0, read);
                        await file.WriteAsync(buffer.AsMemory(0, read), cancellation).ConfigureAwait(false);
                        progress?.Report(new InstallProgress(done, pack.Size));
                    }

                    if (done != pack.Size)
                    {
                        throw new InvalidDataException($"{pack.File} has {done} bytes, the catalog says {pack.Size}");
                    }
                }

                var sha = Convert.ToHexStringLower(hash.GetHashAndReset());
                if (sha != pack.Sha256)
                {
                    throw new InvalidDataException($"{pack.File}: SHA-256 {sha} does not match the catalog");
                }
            }

            File.Move(temporary, target, overwrite: true);
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    /// <summary>Removes an installed pack; false when it was not installed.</summary>
    public bool Remove(LanguagePair pair)
    {
        var path = PathOf(pair);
        if (!File.Exists(path))
        {
            return false;
        }

        File.Delete(path);
        return true;
    }
}
