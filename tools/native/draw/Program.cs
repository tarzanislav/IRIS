// The lines the C# learning draws: how fast, or a short record of each to compare with Rust, in the same form as
// native/learn/examples/draw.rs: draw-cs <time|dump|fonts> [--fonts folder;folder] [--lines n] [--seed n] [--threads n]
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Iris.Vision.Training;

string? Option(string name) => Array.IndexOf(args, name) is >= 0 and var i && i + 1 < args.Length ? args[i + 1] : null;
int Number(string name, int other) => int.TryParse(Option(name), CultureInfo.InvariantCulture, out var v) ? v : other;

Console.OutputEncoding = new UTF8Encoding(false);
var shape = OcrShape.Default;
var fonts = LineArtist.FindFonts((Option("--fonts") ?? "/usr/share/fonts").Split(';'), shape.Charset, ["Math", "Display", "Unifont", "Symbol"]);
var artist = new LineArtist(fonts);
var (count, seed, threads) = (Number("--lines", 1000), Number("--seed", 1), Number("--threads", 1));
LineTexts Texts(int worker) => new(shape, new Dictionary<string, string[]>(), (seed + worker) * 131);
Random Numbers(int worker) => new((seed + worker) * 7919);
switch (args.FirstOrDefault())
{
    case "fonts":
        fonts.ForEach(f => Console.Write($"{f.Name}\t{f.File}\n"));
        break;
    case "dump":
        {
            var (texts, random) = (Texts(0), Numbers(0));
            var record = new StringBuilder();
            for (var i = 0; i < count; i++)
            {
                var text = texts.Next();
                if (artist.Line(text, shape, random) is { } line)
                {
                    var sum = line.Ink.Aggregate(0xCBF29CE484222325UL, (sum, v) => (sum ^ BitConverter.SingleToUInt32Bits(v)) * 0x100000001B3);
                    record.Append(CultureInfo.InvariantCulture, $"{i}\t{line.Width}\t{sum:x16}\t{text}\n");
                }
                else
                {
                    record.Append(CultureInfo.InvariantCulture, $"{i}\t-\t-\t{text}\n");
                }
            }

            Console.Write(record);
            break;
        }

    default:
        {
            var best = TimeSpan.MaxValue;
            var lines = 0;
            for (var round = 0; round < Number("--rounds", 5); round++)
            {
                var watch = Stopwatch.StartNew();
                lines = 0;
                // each thread draws lines of its own, as the learning does
                Parallel.For(0, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, worker =>
                {
                    var (texts, random) = (Texts(worker), Numbers(worker));
                    var share = count / threads + (worker < count % threads ? 1 : 0);
                    var fit = Enumerable.Range(0, share).Count(_ => artist.Line(texts.Next(), shape, random) is not null);
                    Interlocked.Add(ref lines, fit);
                });
                best = watch.Elapsed < best ? watch.Elapsed : best;
            }

            var registers = System.Runtime.Intrinsics.X86.Avx2.IsSupported ? "AVX2" : "SSE2";
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{best.TotalMilliseconds / count:F4} ms\t{lines} of {count} lines\t{threads} threads\t{fonts.Count} fonts\t{registers}"));
            break;
        }
}
