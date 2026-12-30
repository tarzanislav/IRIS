using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Iris.Translation;

/// <summary>One step of a route for the core in Rust: the pair (e.g. "ru-cs"), its model file and the files of the user that exist.</summary>
public sealed record RustStep(string Pair, string Model, string? Adapter = null, string? Glossary = null, string? Terms = null);

/// <summary>
/// The translation core in Rust (native/, docs/jadro-rust.md): the same translations as <see cref="Translator"/> in less
/// time and memory. It reads its files itself – models, adapters, memory, glossaries, terms, words to avoid. The library
/// iris_core is a part of the native iris file; the build for the .NET runtime takes it from its folder when it is there.
/// One route may be used from several threads at once.
/// </summary>
public sealed unsafe partial class RustCore : IDisposable
{
    private const string Library = "iris_core";
    private const int Ok = 0;
    private const int Cancelled = 2;


    private readonly RouteHandle _route;

    private RustCore(RouteHandle route) => _route = route;

    /// <summary>The version of the core, or null when this build has none.</summary>
    public static string? Version
    {
        get
        {
            try
            {
                return Marshal.PtrToStringUTF8(CoreVersion());
            }
            catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
            {
                return null;
            }
        }
    }

    /// <summary>The number of the behaviour of this core (see <see cref="Provenance.Behaviour"/>).</summary>
    internal static int Behaviour => (int)CoreBehaviour();

    /// <summary>Loads the models of a route; memory is the file of the whole direction, avoid the list of words to avoid.</summary>
    public static RustCore Open(IEnumerable<RustStep> route, string? memory = null, string? avoid = null)
    {
        if (Version is null)
        {
            throw new InvalidOperationException("this build of IRIS does not have the core in Rust");
        }

        var bytes = Bytes(Request(route, memory, avoid));
        RouteHandle handle;
        int code;
        Answer answer;
        fixed (byte* p = bytes)
        {
            code = CoreOpen(p, (nuint)bytes.Length, out handle, out answer);
        }

        _ = Read(code, answer);
        return new RustCore(handle);
    }

    /// <summary>The provenance as this core tells it to programs without .NET; the same as <see cref="Provenance.Of"/>.</summary>
    internal static JsonObject ProvenanceOf(IEnumerable<RustStep> route, int? beams = null, string? memory = null, string? avoid = null)
    {
        var request = Request(route, memory, avoid);
        request["beams"] = beams;
        var bytes = Bytes(request);
        int code;
        Answer answer;
        fixed (byte* p = bytes)
        {
            code = CoreProvenance(p, (nuint)bytes.Length, out answer);
        }

        return Read(code, answer)!.AsObject();
    }

    private static JsonObject Request(IEnumerable<RustStep> route, string? memory, string? avoid) =>
        new()
        {
            ["route"] = new JsonArray([.. route.Select(s => (JsonNode)new JsonObject
            {
                ["pair"] = s.Pair,
                ["model"] = s.Model,
                ["adapter"] = s.Adapter,
                ["glossary"] = s.Glossary,
                ["terms"] = s.Terms,
            })]),
            ["memory"] = memory,
            ["avoid"] = avoid,
        };

    /// <summary>
    /// Translates texts with the layout they have; beams = 1 is greedy, null = the beams of each model; threads null = as the
    /// core likes. Progress is how much of the work is done, counted in texts, and comes from any thread, one call at a time.
    /// </summary>
    public IReadOnlyList<RustTranslation> Translate(IReadOnlyList<string> texts, int? beams = null, int? threads = null,
        Action<int, int>? progress = null, CancellationToken cancellation = default)
    {
        cancellation.ThrowIfCancellationRequested();
        var watcher = new Watcher(progress, cancellation);
        var context = GCHandle.Alloc(watcher);
        try
        {
            var bytes = Bytes(new JsonObject { ["texts"] = List(texts), ["beams"] = beams, ["threads"] = threads });
            int code;
            Answer answer;
            fixed (byte* p = bytes)
            {
                code = CoreTranslate(_route, p, (nuint)bytes.Length, &OnProgress, GCHandle.ToIntPtr(context), out answer);
            }

            if (code == Cancelled)
            {
                CoreFree(answer);
                watcher.Error?.Throw();
                throw new OperationCanceledException(cancellation);
            }

            return [.. Read(code, answer)!["texts"]!.AsArray().Select(t => new RustTranslation(
                t!["text"]!.GetValue<string>(),
                [.. t["sentences"]!.AsArray().Select(s => new SentenceTranslation(
                    s!["source"]!.GetValue<string>(), s["target"]!.GetValue<string>(), Origin(s["origin"]!.GetValue<string>()), s["note"]?.GetValue<string>()))]))];
        }
        finally
        {
            context.Free();
        }
    }

    /// <summary>The bare first model of the route, one sentence per text: to compare the cores to the bit.</summary>
    public IReadOnlyList<TranslationResult> RunModel(IReadOnlyList<string> sentences, int? beams = null)
    {
        var bytes = Bytes(new JsonObject { ["texts"] = List(sentences), ["beams"] = beams });
        int code;
        Answer answer;
        fixed (byte* p = bytes)
        {
            code = CoreRun(_route, p, (nuint)bytes.Length, out answer);
        }

        int[] Ids(JsonNode? list) => [.. list!.AsArray().Select(n => n!.GetValue<int>())];
        return [.. Read(code, answer)!["results"]!.AsArray().Select(r => new TranslationResult(
            r!["text"]!.GetValue<string>(), Ids(r["source"]), Ids(r["output"]), BitConverter.UInt32BitsToSingle(r["score_bits"]!.GetValue<uint>())))];
    }

    public void Dispose() => _route.Dispose();

    private static JsonArray List(IEnumerable<string> texts) => new([.. texts.Select(t => (JsonNode)JsonValue.Create(WellFormed(t)))]);

    // JSON has no half of a surrogate pair; the C# core turns it into the replacement character, too
    private static string WellFormed(string text) => Encoding.UTF8.GetString(Encoding.UTF8.GetBytes(text));

    private static byte[] Bytes(JsonObject request)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
        {
            request.WriteTo(writer);
        }

        return stream.ToArray();
    }

    // the answer as JSON, given back to the core; an error of the core is an exception
    private static JsonNode? Read(int code, Answer answer)
    {
        JsonNode? json;
        try
        {
            json = answer.Data == null ? null : JsonNode.Parse(new ReadOnlySpan<byte>(answer.Data, checked((int)answer.Length)));
        }
        finally
        {
            CoreFree(answer);
        }

        return code == Ok ? json : throw new InvalidOperationException(json?["error"]?.GetValue<string>() ?? $"the core in Rust failed ({code})");
    }

    private static TranslationOrigin Origin(string name) => name switch
    {
        "memory" => TranslationOrigin.Memory,
        "glossary" => TranslationOrigin.Glossary,
        _ => TranslationOrigin.Model,
    };

    private sealed class Watcher(Action<int, int>? progress, CancellationToken cancellation)
    {
        private int _reported;

        public System.Runtime.ExceptionServices.ExceptionDispatchInfo? Error { get; private set; }

        /// <summary>The core asks some times a second, so also when no more texts are finished.</summary>
        public bool GoOn(int done, int total)
        {
            try
            {
                if (done != _reported)
                {
                    _reported = done;
                    progress?.Invoke(done, total);
                }
                return !cancellation.IsCancellationRequested;
            }
            catch (Exception e)
            {
                // an exception must not pass through the core; it is thrown again when the core has returned
                Error = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e);
                return false;
            }
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static int OnProgress(nuint done, nuint total, nint context) =>
        ((Watcher)GCHandle.FromIntPtr(context).Target!).GoOn((int)done, (int)total) ? 1 : 0;

    [StructLayout(LayoutKind.Sequential)]
    private struct Answer
    {
        public byte* Data;
        public nuint Length;
    }

    /// <summary>An open route; closed when nobody uses it any more, never in the middle of a call.</summary>
    private sealed class RouteHandle() : SafeHandle(0, ownsHandle: true)
    {
        public override bool IsInvalid => handle == 0;

        protected override bool ReleaseHandle()
        {
            CoreClose(handle);
            return true;
        }
    }

    [LibraryImport(Library, EntryPoint = "iris_core_provenance")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int CoreProvenance(byte* request, nuint length, out Answer answer);

    [LibraryImport(Library, EntryPoint = "iris_core_behaviour")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial uint CoreBehaviour();

    [LibraryImport(Library, EntryPoint = "iris_core_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nint CoreVersion();

    [LibraryImport(Library, EntryPoint = "iris_core_open")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int CoreOpen(byte* request, nuint length, out RouteHandle route, out Answer answer);

    [LibraryImport(Library, EntryPoint = "iris_core_translate")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int CoreTranslate(RouteHandle route, byte* request, nuint length,
        delegate* unmanaged[Cdecl]<nuint, nuint, nint, int> progress, nint context, out Answer answer);

    [LibraryImport(Library, EntryPoint = "iris_core_run")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int CoreRun(RouteHandle route, byte* request, nuint length, out Answer answer);

    [LibraryImport(Library, EntryPoint = "iris_core_close")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void CoreClose(nint route);

    [LibraryImport(Library, EntryPoint = "iris_core_free")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void CoreFree(Answer answer);
}

/// <summary>A text translated by the core in Rust and its sentences.</summary>
public sealed record RustTranslation(string Text, IReadOnlyList<SentenceTranslation> Sentences);
