// The step of the line reader in C#, to check the Rust one and to compare their speed. Lines are drawn by LineArtist with
// the fonts of the computer and invented texts (LineTexts without sentences) – nothing of anyone.
//
//   lines   <out.iris> <count> <seed> [fonts folder]                 lines of the default reader (height 32)
//   prepare <folder> [fonts folder]                                    start.iris (new weights) + davka.iris (32 lines) for the speed test
//   small   <folder> [fonts folder]                                    the small golden set of native/learn/testdata
//   check   <train.iris> <lines.iris> <folder>                         loss, gradients, weights after 1 and 20 steps
//   cer     <train.iris> <learn.iris> <test.iris> <steps> <rate> <threads>
//   bench   <train.iris> <lines.iris> <threads> <seconds>              steps and lines per second on one batch
using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using Iris.Model;
using Iris.Vision.Training;

static class Program
{
    const string LinesKind = "iris-ocr-lines";

    static int Main(string[] a)
    {
        Console.OutputEncoding = new System.Text.UTF8Encoding(false);
        CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
        Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
        switch (a.FirstOrDefault())
        {
            case "lines":
                SaveLines(a[1], Draw(OcrShape.Default, int.Parse(a[2]), int.Parse(a[3]), Fonts(a.ElementAtOrDefault(4)), 70, 1600));
                return 0;
            case "prepare":
                Prepare(a[1], a.ElementAtOrDefault(2));
                return 0;
            case "small":
                Small(a[1], a.ElementAtOrDefault(2));
                return 0;
            case "check":
                Check(a[1], a[2], a[3]);
                return 0;
            case "cer":
                Cer(a[1], a[2], a[3], int.Parse(a[4]), double.Parse(a[5]), int.Parse(a[6]));
                return 0;
            case "bench":
                Bench(a[1], a[2], int.Parse(a[3]), double.Parse(a[4]));
                return 0;
            default:
                Console.Error.WriteLine("lines | prepare | small | check | cer | bench (see the top of Program.cs)");
                return 2;
        }
    }

    static string[] Fonts(string? folder) => folder is { Length: > 0 } && folder != "-" ? [folder] : OperatingSystem.IsWindows()
        ? [Environment.GetFolderPath(Environment.SpecialFolder.Fonts)]
        : ["/usr/share/fonts"];

    /// <summary>Lines drawn with invented texts; where no font has every character, noise with random labels.</summary>
    static List<TrainingLine> Draw(OcrShape shape, int count, int seed, string[] folders, int maxChars, int maxWidth)
    {
        var fonts = LineArtist.FindFonts(folders, shape.Charset, ["Math", "Display", "Unifont", "Symbol"]);
        var lines = new List<TrainingLine>(count);
        var random = new Random(seed);
        if (fonts.Count == 0)
        {
            Console.Error.WriteLine("no font with all the characters – noise lines instead");
            while (lines.Count < count)
            {
                var width = random.Next(200, 900);
                var ink = new float[shape.Height * width];
                for (var i = 0; i < ink.Length; i++)
                {
                    ink[i] = random.NextSingle() < 0.2f ? random.NextSingle() : 0;
                }

                var text = new string([.. Enumerable.Range(0, width / 24).Select(_ => shape.Charset[random.Next(26)])]);
                lines.Add(new TrainingLine(ink, width, text, shape.Encode(text)));
            }

            return lines;
        }

        var artist = new LineArtist(fonts);
        var texts = new LineTexts(shape, new Dictionary<string, string[]>(), seed);
        while (lines.Count < count)
        {
            var text = texts.Next(maxChars);
            if (text.Length > 0 && artist.Line(text, shape, random, maxWidth) is { } line)
            {
                lines.Add(line);
            }
        }

        return lines;
    }

    static void SaveLines(string path, IReadOnlyList<TrainingLine> lines)
    {
        var config = new JsonObject
        {
            ["height"] = lines[0].Ink.Length / lines[0].Width,
            ["widths"] = new JsonArray([.. lines.Select(l => (JsonNode)l.Width)]),
            ["texts"] = new JsonArray([.. lines.Select(l => (JsonNode)l.Text)]),
        };
        var ink = lines.SelectMany(l => l.Ink).ToArray();
        ModelFile.Write(path, LinesKind, config, [], [("ink", [ink.Length], ink)], []);
    }

    static List<TrainingLine> LoadLines(string path, OcrShape shape)
    {
        using var file = ModelFile.Load(path);
        var widths = file.Config["widths"]!.AsArray().Select(w => w!.GetValue<int>()).ToArray();
        var texts = file.Config["texts"]!.AsArray().Select(t => t!.GetValue<string>()).ToArray();
        var ink = file.Floats("ink");
        var lines = new List<TrainingLine>();
        var at = 0;
        for (var i = 0; i < widths.Length; i++)
        {
            var pixels = ink.AsSpan(at, shape.Height * widths[i]).ToArray();
            at += pixels.Length;
            lines.Add(new TrainingLine(pixels, widths[i], texts[i], shape.Encode(texts[i])));
        }

        return lines;
    }

    static void Prepare(string folder, string? fonts)
    {
        Directory.CreateDirectory(folder);
        var shape = OcrShape.Default;
        OcrFiles.SaveTraining(Path.Combine(folder, "start.iris"), OcrWeights.Create(shape, 1), new AdamW(), new OcrLearningState());
        SaveLines(Path.Combine(folder, "davka.iris"), Draw(shape, 32, 11, Fonts(fonts), 70, 1600));
    }

    /// <summary>The gradients of every learned tensor (in the order of the files), the moved statistics and the logits.</summary>
    static List<(string, int[], float[])> Results(OcrWeights g, OcrWeights w, float[][] logits)
    {
        // copies: the arrays go on changing before they are written
        var tensors = g.Learnable().Select(t => ($"g.{t.Name}", t.Shape, t.ForFile().ToArray())).ToList();
        tensors.AddRange(w.Statistics().Select(t => ($"moved.{t.Name}", t.Shape, t.Values.ToArray())));
        var all = logits.SelectMany(l => l).ToArray();
        tensors.Add(("logits", [all.Length], all));
        return tensors;
    }

    static void Small(string folder, string? fonts)
    {
        Directory.CreateDirectory(folder);
        var shape = new OcrShape(16, [new OcrBlock(4, 2, 2), new OcrBlock(8, 2, 2), new OcrBlock(8, 2, 1)], 12, 8, 2,
            "abcdefghijklmnopqrstuvwxyz .,-");
        var w = OcrWeights.Create(shape, 3);
        var adam = new AdamW();
        OcrFiles.SaveTraining(Path.Combine(folder, "step-start.iris"), w, adam, new OcrLearningState());
        var lines = Draw(shape, 6, 5, Fonts(fonts), 10, 120);
        SaveLines(Path.Combine(folder, "step-lines.iris"), lines);
        var batch = new LineBatch(lines);
        using var network = new OcrNetwork(w) { Threads = 1 };
        var logits = network.Read(batch);
        var g = new OcrWeights(shape);
        var loss = network.Learn(batch, g);
        var tensors = Results(g, w, logits);
        var losses = new JsonArray();
        for (var step = 0; step < 3; step++)
        {
            if (step > 0)
            {
                g.Clear();
                losses.Add(network.Learn(batch, g).ToString("R"));
            }

            AdamW.Clip(g, 5, 1);
            adam.Step(w, g, 1e-3f, 1);
        }

        tensors.AddRange(w.Learnable().Select(t => ($"after.{t.Name}", t.Shape, t.ForFile())));
        var config = new JsonObject { ["loss"] = loss.ToString("R"), ["losses"] = losses, ["steps"] = 3, ["rate"] = 1e-3 };
        ModelFile.Write(Path.Combine(folder, "step-results.iris"), "iris-ocr-check", config, [], tensors, []);
        Console.WriteLine($"small: loss {loss:R}, {lines.Count} lines, widths {string.Join(' ', batch.Lines.Select(l => l.Width))}");
    }

    static void Check(string trainPath, string linesPath, string folder)
    {
        Directory.CreateDirectory(folder);
        var (w, adam, state) = OcrFiles.LoadTraining(trainPath);
        var batch = new LineBatch(LoadLines(linesPath, w.Shape).Take(32));
        var threads = Environment.ProcessorCount;
        using var network = new OcrNetwork(w) { Threads = threads };
        var logits = network.Read(batch);
        var g = new OcrWeights(w.Shape);
        var loss = network.Learn(batch, g);
        var tensors = Results(g, w, logits);
        var config = new JsonObject { ["loss"] = loss.ToString("R"), ["rate"] = 3e-4 };
        ModelFile.Write(Path.Combine(folder, "results.iris"), "iris-ocr-check", config, [], tensors, []);
        var losses = new List<double> { loss };
        for (var step = 1; step <= 20; step++)
        {
            if (step > 1)
            {
                g.Clear();
                losses.Add(network.Learn(batch, g));
            }

            AdamW.Clip(g, 5, threads);
            adam.Step(w, g, 3e-4f, threads);
            if (step is 1 or 20)
            {
                OcrFiles.SaveTraining(Path.Combine(folder, $"step{step}.iris"), w, adam, state);
            }
        }

        Console.WriteLine($"check: losses {string.Join(' ', losses.Select(l => l.ToString("R")))}");
    }

    static void Cer(string trainPath, string learnPath, string testPath, int steps, double rate, int threads)
    {
        var (w, adam, _) = OcrFiles.LoadTraining(trainPath);
        var learn = LoadLines(learnPath, w.Shape);
        var test = LoadLines(testPath, w.Shape);
        using var network = new OcrNetwork(w) { Threads = threads };
        Console.WriteLine($"C# CER before {OcrTrainer.Cer(network, test):0.###}");
        var g = new OcrWeights(w.Shape);
        var batches = learn.Count / 32;
        double losses = 0;
        var watch = Stopwatch.StartNew();
        for (var step = 0; step < steps; step++)
        {
            var batch = new LineBatch(learn.Skip(step % batches * 32).Take(32));
            g.Clear();
            losses += network.Learn(batch, g);
            AdamW.Clip(g, 5, threads);
            adam.Step(w, g, (float)rate, threads);
            if ((step + 1) % 20 == 0)
            {
                Console.WriteLine($"  step {step + 1}: loss {losses / 20:0.0000}");
                losses = 0;
            }
        }

        Console.WriteLine($"C# CER after {steps} steps {OcrTrainer.Cer(network, test):0.###} ({watch.Elapsed.TotalSeconds:0} s)");
    }

    static void Bench(string trainPath, string linesPath, int threads, double seconds)
    {
        var (w, adam, _) = OcrFiles.LoadTraining(trainPath);
        var batch = new LineBatch(LoadLines(linesPath, w.Shape).Take(32));
        using var network = new OcrNetwork(w) { Threads = threads };
        var g = new OcrWeights(w.Shape);
        void Step()
        {
            g.Clear();
            network.Learn(batch, g);
            AdamW.Clip(g, 5, threads);
            adam.Step(w, g, 1e-6f, threads);
        }

        for (var i = 0; i < 2; i++)
        {
            Step();
        }

        var best = double.MaxValue;
        var count = 0;
        var watch = Stopwatch.StartNew();
        while (watch.Elapsed.TotalSeconds < seconds || count < 3)
        {
            var start = Stopwatch.GetTimestamp();
            Step();
            best = Math.Min(best, Stopwatch.GetElapsedTime(start).TotalSeconds);
            count++;
        }

        var mean = watch.Elapsed.TotalSeconds / count;
        var avx2 = System.Runtime.Intrinsics.X86.Avx2.IsSupported;
        Console.WriteLine($"C# {(avx2 ? "AVX2" : "bez AVX2")} vlákna {threads}: najlepší krok {best * 1000:0} ms, priemer {mean * 1000:0} ms, " +
            $"{1 / best:0.00} krokov/s, {batch.Count / best:0.0} riadkov/s (krokov {count})");
    }
}
