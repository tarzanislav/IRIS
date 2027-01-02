using Iris.Vision.Training;

namespace Iris.Lab;

/// <summary>What became of a round: the new weights, or why the model stays as it was; the usual size of its changes.</summary>
internal sealed record RoundResult(OcrWeights? Weights, string? Refused, double Norm, long Lines, IReadOnlyList<string> Held);

/// <summary>
/// The changes of one round until it closes, and the new model made of them so that no single computer decides it:
/// the lines of a computer count at most four times the middle one of the others; a change larger than three times the usual
/// one of the round is made that size; the running statistics are the middle ones of the computers and move only within
/// bounds, a variance never to nothing; and a model that comes out with a number that is none, or suddenly of another
/// size, is not taken. With a folder the changes wait in files there, not in memory: a small server has room for the
/// changes of all its computers.
/// </summary>
internal sealed class RoundParts(OcrWeights shape, string? folder = null)
{
    private const double TimesOthersLines = 4;
    private const double TimesUsualNorm = 3;
    private const double TimesEarlierNorm = 3;          // against the rounds before
    private const double LargestChange = 0.5;           // of the model, when nothing else is known of a learned model
    private const double LargestFirstChange = 3;        // of a model that only begins
    private const double LargestGrowth = 2;
    private const double VarianceTimes = 10;
    private const double SmallestVariance = 1e-8;
    private const double MeanDeviations = 3;
    private readonly List<Part> _parts = [];
    private readonly int _learnable = shape.Learnable().Count();

    public int Count => _parts.Count;

    /// <summary>The size of a change (of what is learned), or null when a number in it is none.</summary>
    public double? Measure(IReadOnlyList<float[]> change)
    {
        double sum = 0;
        for (var i = 0; i < change.Count; i++)
        {
            foreach (var v in change[i])
            {
                if (!float.IsFinite(v))
                {
                    return null;
                }

                sum += i < _learnable ? (double)v * v : 0;
            }
        }

        return Math.Sqrt(sum);
    }

    /// <summary>Keeps a change that was measured; its bytes stay with the round until it closes.</summary>
    public void Add(string name, byte[] data, IReadOnlyList<float[]> change, long lines, double norm)
    {
        if (lines > 0)
        {
            var (kept, file) = Keep(data);
            _parts.Add(new Part(name, kept, file, [.. change.Skip(_learnable).Select(s => s.ToArray())], lines, norm));
        }
    }

    private static byte[]? Read(Part part)
    {
        try
        {
            return part.Data ?? File.ReadAllBytes(part.File!);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Takes away the files of rounds that never closed (the server was stopped in the middle).</summary>
    public static void Clean(string folder)
    {
        try
        {
            if (Directory.Exists(folder))
            {
                foreach (var file in Directory.GetFiles(folder, "*.part"))
                {
                    File.Delete(file);
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // a file that stays is written over by the next round: what was learned counts more
        }
    }

    // into a file, or in memory where there is no folder or no room
    private (byte[]? Data, string? File) Keep(byte[] data)
    {
        if (folder is null)
        {
            return (data, null);
        }

        var file = Path.Combine(folder, $"{_parts.Count}.part");
        try
        {
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(file, data);
            return (null, file);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return (data, null);
        }
    }

    /// <summary>
    /// The new model. <paramref name="earlier"/> is the usual size of a change in the rounds before (null: not known),
    /// <paramref name="begins"/> whether the model only begins to learn; scratch is one set of arrays to work with.
    /// </summary>
    public RoundResult Apply(OcrWeights weights, IReadOnlyList<float[]> scratch, double? earlier, bool begins)
    {
        if (_parts.Count == 0)
        {
            return new RoundResult(null, null, 0, 0, []);
        }

        var lines = _parts.Select((p, i) => _parts.Count == 1 ? p.Lines
            : Math.Max(1, Math.Min(p.Lines, (long)(TimesOthersLines * Middle(_parts.Where((_, k) => k != i).Select(o => ((double)o.Lines, 1.0))))))).ToList();
        var size = Norm(weights);
        var usual = Middle(_parts.Select((p, i) => (p.Norm, (double)lines[i])));
        var absolute = (begins ? LargestFirstChange : LargestChange) * size;
        // in a small round the usual size may be that of one computer only: the rounds before have their say at any number
        var bound = earlier is { } e ? Math.Min(TimesEarlierNorm * e, absolute) : absolute;
        var largest = _parts.Count >= 3 ? Math.Min(TimesUsualNorm * usual, bound) : bound;

        var held = new List<string>();
        var average = new RoundAverage(shape);
        for (var i = 0; i < _parts.Count; i++)
        {
            var part = _parts[i];
            if (Read(part) is not { } data || data.Length != scratch.Sum(s => (long)s.Length * sizeof(float)))
            {
                held.Add(part.Name); // its file is gone or not whole: the round goes on without it
                continue;
            }

            TensorPack.Unpack(data, scratch);
            var scale = part.Norm > largest ? (float)(largest / part.Norm) : 1f;
            if (part.Norm > largest || lines[i] < part.Lines)
            {
                held.Add(part.Name);
            }

            for (var t = 0; t < scratch.Count; t++)
            {
                var values = scratch[t].AsSpan();
                if (t >= _learnable)
                {
                    values.Clear(); // the statistics have their own rule
                }
                else if (scale != 1f)
                {
                    foreach (ref var v in values)
                    {
                        v *= scale;
                    }
                }
            }

            average.Add(scratch, lines[i]);
        }

        if (folder is not null)
        {
            Clean(folder);
        }

        var result = weights.Copy();
        average.ApplyTo(result);
        Statistics(weights, result, lines);
        var refused = !IsSound(result) ? "a number in it makes no sense" : Norm(result) is var now && (now > LargestGrowth * size || now * LargestGrowth < size) ? $"its size went from {size:0.##} to {now:0.##} at once" : null;
        return new RoundResult(refused is null ? result : null, refused, Math.Min(usual, largest), average.Lines, held);
    }

    /// <summary>Whether a model may be kept: every number is one, and every variance is above nothing.</summary>
    public static bool IsSound(OcrWeights weights) =>
        TensorPack.Tensors(weights).All(t => Array.TrueForAll(t.Values, float.IsFinite)) && weights.Convs.All(c => Array.TrueForAll(c.Variance, v => v >= 0));

    public static double Norm(OcrWeights weights)
    {
        double sum = 0;
        foreach (var t in weights.Learnable())
        {
            foreach (var v in t.Values)
            {
                sum += (double)v * v;
            }
        }

        return Math.Sqrt(sum);
    }

    // means and variances alternate (OcrWeights.Statistics): the middle change of three computers or more, else the
    // mean by lines; then within bounds of what they were
    private void Statistics(OcrWeights before, OcrWeights result, List<long> lines)
    {
        var old = before.Statistics().Select(s => s.Values).ToList();
        var now = result.Statistics().Select(s => s.Values).ToList();
        double Change(int tensor, int k) => _parts.Count >= 3
            ? Middle(_parts.Select(p => ((double)p.Statistics[tensor][k], 1.0)))
            : _parts.Select((p, i) => lines[i] * (double)p.Statistics[tensor][k]).Sum() / lines.Sum();
        for (var t = 0; t + 1 < old.Count; t += 2)
        {
            for (var k = 0; k < old[t].Length; k++)
            {
                double variance = Math.Max(old[t + 1][k], SmallestVariance);
                var newVariance = Math.Clamp(old[t + 1][k] + Change(t + 1, k), Math.Max(variance / VarianceTimes, SmallestVariance), Math.Max(variance, 1e-3) * VarianceTimes);
                var step = MeanDeviations * Math.Sqrt(Math.Max(Math.Max(variance, newVariance), 1e-3));
                now[t + 1][k] = (float)newVariance;
                now[t][k] = (float)(old[t][k] + Math.Clamp(Change(t, k), -step, step));
            }
        }
    }

    // the value in the middle of the weight (with equal weights the median; of two in the middle the lower one)
    private static double Middle(IEnumerable<(double Value, double Weight)> items)
    {
        var sorted = items.OrderBy(i => i.Value).ToList();
        var half = sorted.Sum(i => i.Weight) / 2;
        double sum = 0;
        foreach (var (value, weight) in sorted)
        {
            sum += weight;
            if (sum >= half)
            {
                return value;
            }
        }

        return 0;
    }

    private sealed record Part(string Name, byte[]? Data, string? File, float[][] Statistics, long Lines, double Norm);
}
