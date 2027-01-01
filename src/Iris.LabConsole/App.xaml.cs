using System.Globalization;
using System.IO;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace Iris.LabConsole;

/// <summary>The console of the classroom learning.</summary>
public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        if (e.Args is ["--selftest", var folder])
        {
            Shutdown(SelfTest(folder));
            return;
        }

        if (e.Args is ["--install", .. var install])
        {
            ShutdownMode = ShutdownMode.OnExplicitShutdown; // its windows are only questions
            Shutdown(ConsoleInstall.Run(install));
            return;
        }

        Iris.Lab.LabUpdates.RemoveOld(Environment.ProcessPath); // what an update of the console left behind
        new MainWindow(ConsoleSettings.Load()).Show();
    }

    /// <summary>
    /// Builds every page with invented data (a classroom of 18 computers, a day of history, rounds, tests) and saves
    /// a picture of each into the folder – CI checks that all of it builds and keeps the pictures to look at.
    /// </summary>
    private static int SelfTest(string folder)
    {
        try
        {
            Directory.CreateDirectory(folder);
            var window = new MainWindow(new ConsoleSettings(), offline: true) { Width = 1320, Height = 860, WindowState = WindowState.Normal };
            Fill(window.Data);
            window.Efficiency.Fake(FakeEfficiency());
            window.Server.Fake(new JsonObject
            {
                ["hub_version"] = Iris.Lab.LabUpdates.Version,
                ["system"] = "Debian GNU/Linux 13",
                ["started"] = DateTime.Now.AddHours(-26).ToString("o", CultureInfo.InvariantCulture),
                ["now"] = DateTimeOffset.Now.AddMinutes(129).ToString("o", CultureInfo.InvariantCulture),
                ["uptime_minutes"] = 26 * 60 + 14,
                ["model"] = new JsonObject
                {
                    ["version"] = 83142,
                    ["minutes"] = 26300,
                    ["rate"] = 1e-4,
                    ["plan_rounds"] = 600,
                    ["plan_done"] = 62,
                    ["source"] = "IRIS lab: learned on the computers of a classroom",
                    ["file_mb"] = 29.7,
                    ["best"] = new JsonObject { ["version"] = 83136, ["kind"] = "average", ["cer"] = 1.12, ["cer_unseen"] = 0.71, ["time"] = DateTime.Now.AddHours(-3).ToString("o", CultureInfo.InvariantCulture) },
                },
                ["disk"] = new JsonObject { ["free_mb"] = 81234, ["total_mb"] = 117000 },
                ["memory_mb"] = 412,
                ["processors"] = 4,
                ["fonts"] = 0,
                ["update_waiting"] = false,
                ["last_check"] = new JsonObject
                {
                    ["time"] = DateTimeOffset.Now.AddHours(-2).ToString("o", CultureInfo.InvariantCulture),
                    ["last_ok"] = DateTimeOffset.Now.AddHours(-2).ToString("o", CultureInfo.InvariantCulture),
                    ["ok"] = true,
                    ["newest"] = "99.0.0",
                    ["newer"] = true,
                    ["message"] = "version 99.0.0 is ready (the console installs it)",
                },
                ["last_update"] = new JsonObject
                {
                    ["time"] = DateTimeOffset.Now.AddHours(-3).ToString("o", CultureInfo.InvariantCulture),
                    ["from"] = "0.4.2",
                    ["newest"] = "0.4.3",
                    ["installed"] = "0.4.3",
                    ["model_asked"] = true,
                    ["model"] = "0.4.3",
                    ["ok"] = true,
                    ["message"] = "the hub started again",
                },
            }, Enumerable.Range(0, 60).Select(i => $"{DateTime.Now.AddMinutes(i - 60):yyyy-MM-dd HH:mm:ss}  " + (i % 10 == 0
                ? $"round {i / 10 + 40} closed: 8 computers, 190000 lines, loss 0.2{i % 7}31, model version {83100 + i / 10}"
                : i % 10 == 1 ? $"round {i / 10 + 41} opened (model version {83100 + i / 10}, rate 9.8e-5)" : $"PC-{i % 18 + 1:00} connected from 10.0.0.{100 + i % 18}")));
            window.Network.Found = new JsonObject
            {
                ["time"] = DateTime.Now.ToString("o", CultureInfo.InvariantCulture),
                ["devices"] = new JsonArray([.. Enumerable.Range(1, 22).Select(i => (JsonNode?)new JsonObject
                {
                    ["address"] = $"10.0.0.{(i <= 18 ? 100 + i : 200 + i)}",
                    ["mac"] = $"00-11-22-33-44-{i:X2}",
                    ["dns"] = i <= 18 ? $"pc-{i:00}.ucebna.local" : null,
                    ["netbios"] = i <= 18 ? $"PC-{i:00}" : null,
                    ["workgroup"] = i <= 18 ? "UCEBNA" : null,
                    ["ping"] = i % 5 == 0 ? null : 0.4 + i * 0.03,
                    ["local_mac"] = false,
                    ["computer"] = i <= 18 ? $"PC-{i:00}" : null,
                })]),
            };
            window.Service.Fake([.. Enumerable.Range(1, 8).Select(FakeDiagnosis)]);
            window.Show();
            foreach (var page in window.PageNames.ToList())
            {
                window.Navigate(page);
                Picture(window, folder, page);
            }

            // the periods and the normal schedule further down the page of schedules
            window.Navigate("schedules");
            window.UpdateLayout();
            window.Schedules.Reveal("periods");
            Picture(window, folder, "schedules-periods");

            // a computer opened beside the list, and the dark look
            window.Open("PC-03");
            Picture(window, folder, "computers-detail");
            window.SetTheme("dark");
            window.Navigate("overview");
            Picture(window, folder, "overview-dark");
            window.Open("PC-03");
            Picture(window, folder, "computers-dark");
            window.Navigate("server");
            Picture(window, folder, "server-dark");
            window.Navigate("test");
            Picture(window, folder, "test-dark");
            window.Navigate("efficiency");
            Picture(window, folder, "efficiency-dark");
            window.Navigate("schedules");
            window.Schedules.Edit("s3");
            window.UpdateLayout();
            window.Schedules.Reveal("end");
            Picture(window, folder, "schedules-dark");

            // a server older than the schedules: the page says so
            window.SetTheme("light");
            var snapshot = window.Data.Snapshot!;
            snapshot.Remove("schedules");
            snapshot["hub_version"] = "0.6.0";
            window.Navigate("schedules");
            Picture(window, folder, "schedules-old");
            window.Close();
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex.ToString());
            return 1;
        }
    }

    // a picture of the window's content at the size of a usual screen (the runner's screen is smaller than the window)
    private static void Picture(Window window, string folder, string name)
    {
        const int Width = 1360, Height = 880;
        window.UpdateLayout();
        window.Dispatcher.Invoke(() => { }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
        var root = (FrameworkElement)window.Content;
        for (var pass = 0; pass < 2; pass++)
        {
            root.Measure(new Size(Width, Height));
            root.Arrange(new Rect(0, 0, Width, Height));
            Ui.SizeBars(root);
        }

        var bitmap = new RenderTargetBitmap(Width, Height, 96, 96, PixelFormats.Pbgra32);
        var background = new DrawingVisual();
        using (var dc = background.RenderOpen())
        {
            dc.DrawRectangle(window.Background, null, new Rect(0, 0, Width, Height));
        }

        bitmap.Render(background);
        bitmap.Render(root);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        using var file = File.Create(Path.Combine(folder, $"console-{name}.png"));
        encoder.Save(file);
    }

    // a made-up classroom: names PC-01 … PC-18, two invented models, nothing real
    // an invented week of efficiency: new computers with many threads, old ones with two
    private static JsonObject FakeEfficiency()
    {
        JsonObject Item(string key, string? name, string model, string cpu, int logical, double share, double lines, double hours, double threads, int struggled, int busy, int stopped, double others) => new()
        {
            ["key"] = key,
            ["name"] = name,
            ["model"] = model,
            ["cpu"] = cpu,
            ["logical"] = logical,
            ["computers"] = 1,
            ["share"] = share,
            ["lines"] = lines,
            ["hours"] = hours,
            ["rounds"] = 90,
            ["used"] = 90 - stopped,
            ["stopped"] = stopped,
            ["per_thread"] = lines / (hours * 3600 * threads * 0.5),
            ["per_second"] = lines / (hours * 3600),
            ["threads"] = threads,
            ["duty"] = 0.5,
            ["cpu_own"] = 48,
            ["cpu_others"] = others,
            ["struggled"] = struggled,
            ["busy"] = busy,
            ["reasons"] = struggled + busy > 0 ? new JsonArray(new JsonObject { ["code"] = "others", ["rounds"] = busy }) : new JsonArray(),
        };
        return new JsonObject
        {
            ["lines"] = 9_400_000,
            ["rounds"] = 540,
            ["from"] = DateTime.Now.AddDays(-7).ToString("s", CultureInfo.InvariantCulture),
            ["until"] = DateTime.Now.ToString("s", CultureInfo.InvariantCulture),
            ["computers"] = new JsonArray(
                Item("PC-01", "Pri okne", "OptiPlex Micro 7020", "Intel Core i5-14500T", 20, 11.8, 1_110_000, 15, 10, 0, 2, 1, 3),
                Item("PC-02", null, "OptiPlex Micro 7020", "Intel Core i5-14500T", 20, 11.5, 1_080_000, 15, 10, 0, 4, 2, 4),
                Item("PC-16", null, "OptiPlex 7010", "Intel Pentium G2020", 2, 0.6, 56_000, 15, 1, 1, 12, 6, 9),
                Item("PC-17", null, "OptiPlex 7010", "Intel Pentium G2020", 2, 0.4, 38_000, 15, 1, 3, 20, 14, 21)),
            ["groups"] = new JsonArray(
                new JsonObject { ["key"] = "OptiPlex Micro 7020", ["name"] = "OptiPlex Micro 7020", ["computers"] = 10, ["share"] = 96.1, ["lines"] = 9_030_000, ["hours"] = 150, ["rounds"] = 900, ["per_second"] = 16.7, ["per_thread"] = 3.3, ["struggled"] = 2, ["stopped"] = 12 },
                new JsonObject { ["key"] = "OptiPlex 7010", ["name"] = "OptiPlex 7010", ["computers"] = 5, ["share"] = 2.6, ["lines"] = 244_000, ["hours"] = 75, ["rounds"] = 450, ["per_second"] = 0.9, ["per_thread"] = 1.8, ["struggled"] = 9, ["stopped"] = 41 }),
        };
    }

    private static void Fill(ConsoleData data)
    {
        var random = new Random(3);
        var now = DateTime.Now;
        var agents = new JsonArray();
        var series = new JsonObject();
        for (var i = 1; i <= 18; i++)
        {
            var name = $"PC-{i:00}";
            var state = i switch { 4 => "paused", 9 => "gone", 10 => "uninstalled", 13 => "waiting", 15 => "leaving", _ => "learning" };
            var cpu = 38 + random.NextDouble() * 20;
            var model = i <= 12 ? "Example Desk 3000" : "Example Desk 5000";
            agents.Add((JsonNode)new JsonObject
            {
                ["name"] = name,
                ["alias"] = i == 3 ? "Miesto pri okne" : null,
                ["group"] = model,
                ["model"] = model,
                ["version"] = i == 7 ? "0.3.9" : "0.4.0",
                ["settings"] = new JsonObject
                {
                    ["duty"] = 0.5,
                    ["cores"] = i <= 12 ? 0.5 : 0.25,
                    ["eco"] = true,
                    ["hot"] = 90.0,
                    ["learn"] = true,
                    ["wake"] = true,
                    ["moving"] = i <= 6,
                    ["duty_max"] = i <= 6 ? 0.75 : 1.0,
                    ["cores_max"] = i <= 6 ? 0.7 : 1.0,
                },
                ["plan"] = i is 2 or 5 ? FakePlans(now).LearnNow : FakePlans(now).Holidays,
                ["inventory"] = Inventory(i, model),
                ["address"] = $"10.0.0.{100 + i}",
                ["mac"] = $"00-11-22-33-44-{i:X2}",
                ["woken"] = i % 3 == 0,
                ["test"] = i <= 6,
                ["on"] = i == 9 ? true : null,
                ["connected"] = state is not "gone" and not "uninstalled",
                ["state"] = state,
                ["leaving"] = state == "leaving",
                ["seen"] = now.AddSeconds(-random.Next(2, 30)).ToString("o", CultureInfo.InvariantCulture),
                ["rounds"] = 40 + i,
                ["lines"] = 120_000 + i * 3_100,
                ["status"] = new JsonObject
                {
                    ["state"] = state,
                    ["eco"] = true,
                    ["threads"] = i <= 6 ? 14 : i <= 12 ? 10 : 6,
                    ["duty"] = i <= 6 ? 0.74 : 0.5,
                    ["moving"] = i <= 6 ? new JsonObject { ["level"] = 0.95, ["holding"] = i == 2 ? "slower" : null, ["speed"] = 86.4 } : null,
                    ["too_hot"] = i == 16,
                    ["machine"] = new JsonObject { ["cpu"] = Math.Round(cpu), ["cpu_own"] = Math.Round(cpu - 4), ["memory"] = 41, ["temperature"] = i == 16 ? 91 : 46 + i % 7 * 3, ["cores"] = 20 },
                    ["last"] = new JsonObject { ["lines_per_second"] = Math.Round(11 + random.NextDouble() * 4, 1) },
                    ["strain"] = new JsonObject
                    {
                        ["level"] = i is 5 or 16 ? 2 : i is 2 or 11 ? 1 : 0,
                        ["reasons"] = i switch
                        {
                            5 => new JsonArray((JsonNode)new JsonObject { ["code"] = "slow", ["value"] = 64 }, new JsonObject { ["code"] = "learning", ["value"] = 58 }),
                            16 => new JsonArray((JsonNode)new JsonObject { ["code"] = "limit", ["value"] = 71 }),
                            2 => new JsonArray((JsonNode)new JsonObject { ["code"] = "others", ["value"] = 42 }),
                            11 => new JsonArray((JsonNode)new JsonObject { ["code"] = "queue", ["value"] = 26 }),
                            _ => new JsonArray(),
                        },
                    },
                    ["signals"] = new JsonObject { ["performance"] = i == 5 ? 68 : 104, ["usual_performance"] = 106, ["limit"] = i == 16 ? 71 : 100, ["queue"] = i == 11 ? 26 : 1, ["free_mb"] = 9200, ["disk"] = 3, ["temperature_fixed"] = i <= 4 },
                },
            });
            var points = new JsonArray();
            for (var m = 12 * 60; m >= 0; m -= 5)
            {
                var t = now.AddMinutes(-m);
                var night = t.Hour >= 15 || t.Hour < 6;
                points.Add((JsonNode)new JsonObject
                {
                    ["t"] = t.ToString("yyyy-MM-ddTHH:mm", CultureInfo.InvariantCulture),
                    ["cpu"] = night ? 40 + random.NextDouble() * 15 : 8 + random.NextDouble() * 10,
                    ["own"] = night ? 36 + random.NextDouble() * 12 : 0,
                    ["temperature"] = night ? 52 + i % 7 * 2 + random.NextDouble() * 4 : 38 + random.NextDouble() * 3,
                    ["lps"] = night ? 11 + random.NextDouble() * 4 : 0,
                    ["strain"] = night && i == 5 && t.Hour is >= 1 and < 4 ? 2 : night && i % 4 == 0 ? random.NextDouble() : 0,
                    ["performance"] = night ? (i == 5 && t.Hour is >= 1 and < 4 ? 66 : 100 + random.NextDouble() * 6) : 99,
                });
            }

            series[name] = points;
        }

        var rounds = new JsonArray();
        var tests = new JsonArray();
        for (var r = 1; r <= 60; r++)
        {
            rounds.Add((JsonNode)new JsonObject
            {
                ["round"] = r,
                ["version"] = 1000 + r,
                ["computers"] = 16 + r % 3,
                ["lines"] = 160_000 + r * 900,
                ["loss"] = Math.Round(0.12 * Math.Exp(-r / 40.0) + 0.06 + random.NextDouble() * 0.01, 4),
                ["rate"] = 3e-4 * (0.5 + 0.5 * Math.Cos(Math.PI * r / 120)),
                ["closed"] = now.AddMinutes(-(60 - r) * 11).ToString("o", CultureInfo.InvariantCulture),
            });
            if (r % 6 == 0)
            {
                tests.Add((JsonNode)new JsonObject
                {
                    ["version"] = 1000 + r,
                    ["cer"] = Math.Round(1.4 - r * 0.006, 2),
                    ["cer_unseen"] = Math.Round(1.1 - r * 0.004, 2),
                    ["average_cer"] = Math.Round(1.36 - r * 0.006, 2),
                    ["average_cer_unseen"] = Math.Round(1.06 - r * 0.004, 2),
                });
            }
        }

        data.Snapshot = new JsonObject
        {
            ["version"] = 1060,
            ["open"] = true,
            ["test"] = new JsonObject
            {
                ["started"] = now.AddMinutes(-4).ToString("o", CultureInfo.InvariantCulture),
                ["until"] = now.AddMinutes(16).ToString("o", CultureInfo.InvariantCulture),
                ["computers"] = new JsonArray([.. Enumerable.Range(1, 6).Select(i => (JsonNode?)$"PC-{i:00}")]),
                ["duty"] = 1.0,
                ["cores"] = 1.0,
                ["eco"] = false,
                ["console"] = "notebook-skola",
            },
            ["auto_wake"] = true,
            ["schedule"] = new JsonObject { ["from"] = "15:00", ["until"] = "06:00", ["weekends"] = true },
            ["schedules"] = FakeSchedules(now),
            ["round"] = new JsonObject { ["number"] = 61, ["deadline"] = now.AddMinutes(7).ToString("o", CultureInfo.InvariantCulture), ["taking_part"] = 16, ["done"] = 3 },
            ["agents"] = agents,
            ["rounds"] = rounds,
            ["tests"] = tests,
            ["minutes"] = 6600,
            ["plan"] = new JsonObject
            {
                ["rounds"] = 600,
                ["done"] = 582,
                ["left"] = 18,
                ["rate"] = 1e-4,
                ["now"] = 2.9e-6,
                ["ended"] = false,
                ["auto"] = true,
                ["last_decision"] = new JsonObject
                {
                    ["time"] = now.AddDays(-4).ToString("o", CultureInfo.InvariantCulture),
                    ["version"] = 82560,
                    ["rate"] = 1e-4,
                    ["rounds"] = 600,
                    ["from_average"] = true,
                    ["kind"] = "lower",
                    ["reason"] = "zlepšenie 1,8 % – jemnejšie kroky",
                },
            },
            ["hub_version"] = Iris.Lab.LabUpdates.Version,
            ["consoles"] = new JsonArray("notebook-skola", "notebook-praca"),
            ["nodes"] = new JsonObject
            {
                ["missing"] = new JsonArray(
                    new JsonObject { ["name"] = "PC-17", ["until"] = DateTime.UtcNow.AddHours(20).ToString("o", CultureInfo.InvariantCulture) },
                    new JsonObject { ["name"] = "PC-18", ["until"] = null }),
                ["alerts"] = new JsonArray(new JsonObject { ["name"] = "PC-04", ["address"] = "10.0.0.66", ["reason"] = "used", ["time"] = DateTime.UtcNow.AddMinutes(-9).ToString("o", CultureInfo.InvariantCulture), ["count"] = 2 }),
                ["list"] = new JsonArray([.. Enumerable.Range(1, 16).Select(i => (JsonNode?)new JsonObject
                {
                    ["name"] = $"PC-{i:00}",
                    ["enrolled"] = DateTime.UtcNow.AddMinutes(-i * 4).ToString("o", CultureInfo.InvariantCulture),
                    ["address"] = $"10.0.0.{100 + i}",
                })]),
            },
            ["update"] = new JsonObject { ["version"] = "0.4.1", ["agent"] = true, ["console"] = true },
            ["config"] = new JsonObject
            {
                ["aliases"] = new JsonObject { ["PC-03"] = "Miesto pri okne" },
                ["groups"] = new JsonObject(),
                ["settings"] = new JsonObject
                {
                    ["all"] = new JsonObject { ["duty"] = 0.5 },
                    ["groups"] = new JsonObject
                    {
                        ["Example Desk 3000"] = new JsonObject { ["moving"] = true, ["duty_max"] = 0.75, ["cores_max"] = 0.7 },
                        ["Example Desk 5000"] = new JsonObject { ["cores"] = 0.25 },
                    },
                    ["computers"] = new JsonObject
                    {
                        ["PC-03"] = new JsonObject { ["hot"] = 85.0 },
                        ["PC-07"] = new JsonObject { ["moving"] = false },
                    },
                },
                ["defaults"] = new JsonObject { ["duty"] = 0.5, ["cores"] = 0.5, ["eco"] = true, ["hot"] = 90.0, ["learn"] = true, ["wake"] = true },
            },
        };
        data.History = new JsonObject { ["series"] = series, ["bucket"] = 5 };
    }

    // invented schedules (the shape the hub sends): the holidays run for all, two computers learn now, a period is
    // planned for one group and one is over
    private static JsonObject FakeSchedules(DateTime now)
    {
        static string Iso(DateTime t) => t.ToString("yyyy-MM-ddTHH:mm:ss", CultureInfo.InvariantCulture);
        static JsonObject W(string from, string until) => new() { ["from"] = from, ["until"] = until };
        static JsonArray Days(params JsonObject[][] days) => new([.. days.Select(d => (JsonNode?)new JsonArray([.. d.Select(w => (JsonNode?)w)]))]);
        JsonObject[] none = [];
        var holidaysEnd = now.Date.AddDays(18).AddHours(6);
        JsonObject Period(string id, string name, string schedule, string scheduleName, DateTime from, DateTime until, string scope, string? group, string[]? computers, string state) => new()
        {
            ["id"] = id,
            ["name"] = name,
            ["schedule"] = schedule,
            ["schedule_name"] = scheduleName,
            ["from"] = Iso(from),
            ["until"] = Iso(until),
            ["scope"] = scope,
            ["group"] = group,
            ["computers"] = computers is null ? null : new JsonArray([.. computers.Select(c => (JsonNode?)c)]),
            ["console"] = "notebook-skola",
            ["state"] = state,
        };
        var (holidays, _) = FakePlans(now);
        return new JsonObject
        {
            ["now"] = Iso(now),
            ["list"] = new JsonArray(
                new JsonObject
                {
                    ["id"] = "school",
                    ["name"] = "Školský týždeň",
                    ["builtin"] = true,
                    ["days"] = Days([W("00:00", "06:00"), W("15:00", "06:00")], [W("15:00", "06:00")], [W("15:00", "06:00")], [W("15:00", "06:00")], [W("15:00", "06:00")], [W("00:00", "24:00")], [W("00:00", "24:00")]),
                },
                new JsonObject { ["id"] = "nonstop", ["name"] = "Nonstop", ["builtin"] = true, ["days"] = Days([.. Enumerable.Range(0, 7).Select(_ => new[] { W("00:00", "24:00") })]) },
                new JsonObject
                {
                    ["id"] = "s3",
                    ["name"] = "Krúžky do večera",
                    ["builtin"] = false,
                    ["days"] = Days([W("18:00", "06:00")], [W("18:00", "06:00")], [W("18:00", "06:00")], [W("18:00", "06:00")], [W("18:00", "24:00")], [W("00:00", "24:00")], [W("00:00", "24:00")]),
                },
                new JsonObject { ["id"] = "s4", ["name"] = "Údržba", ["builtin"] = false, ["days"] = Days(none, none, none, none, [W("12:00", "16:00")], none, none) }),
            ["normal"] = new JsonObject
            {
                ["all"] = "school",
                ["groups"] = new JsonObject { ["Example Desk 5000"] = "s3" },
                ["computers"] = new JsonObject { ["PC-07"] = "s4" },
            },
            ["periods"] = new JsonArray(
                Period("p5", "Skúška siete", "school", "Školský týždeň", now.AddDays(-5), now.AddDays(-4), "group", "Example Desk 3000", null, "past"),
                Period("p6", "Vianoce", "nonstop", "Nonstop", now.AddDays(-2), holidaysEnd, "all", null, null, "now"),
                Period("p8", "Učiť hneď", "nonstop", "Nonstop", now.AddMinutes(-30), now.AddHours(2), "computers", null, ["PC-02", "PC-05"], "now"),
                Period("p7", "Údržba po sviatkoch", "s4", "Údržba", holidaysEnd.Date.AddDays(1).AddHours(12), holidaysEnd.Date.AddDays(1).AddHours(16), "group", "Example Desk 5000", null, "future")),
            ["limits"] = new JsonObject { ["schedules"] = 20, ["periods"] = 50, ["name"] = 40, ["windows"] = 6, ["period_days"] = 120, ["ahead_days"] = 366, ["keep_days"] = 7 },
            ["all"] = holidays.DeepClone(),
            ["groups"] = new JsonObject { ["Example Desk 3000"] = holidays.DeepClone(), ["Example Desk 5000"] = holidays.DeepClone() },
        };
    }

    // the plans of the invented computers: the holidays (Nonstop) for all, learning now for two
    private static (JsonObject Holidays, JsonObject LearnNow) FakePlans(DateTime now)
    {
        static string Iso(DateTime t) => t.ToString("yyyy-MM-ddTHH:mm:ss", CultureInfo.InvariantCulture);
        var holidaysEnd = now.Date.AddDays(18).AddHours(6);
        JsonObject Holidays() => new()
        {
            ["schedule"] = "nonstop",
            ["name"] = "Nonstop",
            ["period"] = "p6",
            ["period_name"] = "Vianoce",
            ["period_until"] = Iso(holidaysEnd),
            ["open"] = true,
            ["next"] = Iso(holidaysEnd),
            ["after"] = new JsonObject { ["schedule"] = "school", ["name"] = "Školský týždeň", ["open"] = false, ["next"] = Iso(holidaysEnd.Date.AddHours(15)) },
        };
        var learnNow = new JsonObject
        {
            ["schedule"] = "nonstop",
            ["name"] = "Nonstop",
            ["period"] = "p8",
            ["period_name"] = "Učiť hneď",
            ["period_until"] = Iso(now.AddHours(2)),
            ["open"] = true,
            ["next"] = Iso(holidaysEnd),
            ["after"] = Holidays(),
        };
        ((JsonObject)learnNow["after"]!).Remove("after");
        return (Holidays(), learnNow);
    }

    // an invented diagnosis (the shape the agents send): the fourth one with an agent that grew, the sixth short of memory
    private static JsonObject FakeDiagnosis(int i) => new()
    {
        ["computer"] = $"PC-{i:00}",
        ["received"] = DateTime.Now.AddMinutes(-i).ToString("o", CultureInfo.InvariantCulture),
        ["report"] = new JsonObject
        {
            ["version"] = Iris.Lab.LabUpdates.Version,
            ["agent"] = new JsonObject
            {
                ["private_mb"] = i == 4 ? 7400 : 1150 + i * 20,
                ["working_set_mb"] = i == 4 ? 6900 : 980 + i * 15,
                ["peak_working_set_mb"] = 1400,
                ["heap_mb"] = 240,
                ["heap_committed_mb"] = 380,
                ["native_mb"] = 610,
                ["threads"] = 31,
                ["pool_threads"] = 14,
                ["handles"] = 612,
                ["collections"] = new JsonArray(4100, 2200, 900),
                ["up_hours"] = i == 4 ? 190 : 20 + i,
            },
            ["system"] = new JsonObject { ["total_mb"] = 16084, ["available_mb"] = i == 6 ? 900 : 9100, ["used_percent"] = i == 6 ? 94 : 43, ["committed_mb"] = 11800, ["commit_limit_mb"] = 18400 },
            ["system_up_hours"] = 210,
            ["programs"] = new JsonArray(
                new JsonObject { ["name"] = "iris-agent", ["count"] = 1, ["private_mb"] = i == 4 ? 7400 : 1150, ["working_set_mb"] = 980 },
                new JsonObject { ["name"] = "MsMpEng", ["count"] = 1, ["private_mb"] = 310, ["working_set_mb"] = 190 },
                new JsonObject { ["name"] = "svchost", ["count"] = 74, ["private_mb"] = 640, ["working_set_mb"] = 820 }),
            ["lines_total"] = 1_200_000 + i * 1000,
            ["status"] = new JsonObject { ["state"] = "learning", ["threads"] = 14, ["duty"] = 0.74 },
        },
    };

    // what an invented computer is (the shape the agents send)
    private static JsonObject Inventory(int i, string model) => new()
    {
        ["maker"] = "Example Corp",
        ["model"] = model,
        ["serial"] = $"EXAMPLE{i:00}",
        ["chassis"] = new JsonObject { ["type"] = "mini tower" },
        ["bios"] = new JsonObject { ["version"] = "1.20.0", ["date"] = "05/06/2026" },
        ["cpu"] = new JsonObject
        {
            ["name"] = i <= 12 ? "Example Core 5 500 (14 cores)" : "Example Core 3 300",
            ["cores"] = i <= 12 ? 14 : 6,
            ["performance_cores"] = i <= 12 ? 6 : null,
            ["efficient_cores"] = i <= 12 ? 8 : null,
            ["logical"] = i <= 12 ? 20 : 12,
            ["avx2"] = true,
        },
        ["memory_gb"] = 16,
        ["memory_modules"] = new JsonArray(
            new JsonObject { ["size_gb"] = 8, ["type"] = "DDR5", ["speed"] = 4800 },
            new JsonObject { ["size_gb"] = 8, ["type"] = "DDR5", ["speed"] = 4800 }),
        ["disks"] = new JsonArray(new JsonObject { ["model"] = "Example NVMe 512", ["bus"] = "NVMe", ["size_gb"] = 512 }),
        ["gpu"] = new JsonArray("Example Graphics 770"),
        ["os"] = new JsonObject { ["name"] = "Windows 11 Education", ["version"] = "24H2", ["build"] = "26100.2314" },
        ["network"] = new JsonArray(new JsonObject { ["name"] = "Example Ethernet Connection", ["mbps"] = 1000, ["mac"] = $"00-11-22-33-44-{i:X2}" }),
    };
}
