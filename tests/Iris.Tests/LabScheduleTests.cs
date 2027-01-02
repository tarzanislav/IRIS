using System.Net.Sockets;
using System.Text.Json.Nodes;
using Iris.Lab;
using Iris.Vision.Training;

namespace Iris.Tests;

// The schedules of learning: weekly windows (across midnight, several a day, weekends, Nonstop, summer time), periods
// of the calendar and which wins, the checks of what a console sends, the file, and the hub that wakes, lets learn,
// lets wait and shuts down every computer by its own schedule. Part of LabTests (they also run as on the server,
// without the data of cultures). All names are invented.
public static partial class LabTests
{
    private static readonly DateTime Monday = new(2026, 11, 2); // a Monday

    private static TimeOnly T(int hour, int minute = 0) => new(hour, minute);

    [Test]
    public static void SchedulesSchoolWeekIsExactlyTheOldSchedule()
    {
        // every setting of the hub the old way and as the built-in schedule: the same at every 10 minutes of two weeks
        foreach (var old in new[]
                 {
                     LabSchedule.Default, new LabSchedule(T(15), T(6), false), new LabSchedule(T(8), T(16), true),
                     new LabSchedule(T(10), T(10), false), new LabSchedule(T(15), T(0), true), new LabSchedule(T(0), T(0), true),
                 })
        {
            var school = WeeklySchedule.SchoolWeek(old);
            for (var t = Monday; t < Monday.AddDays(15); t = t.AddMinutes(10))
            {
                Assert.True(school.IsOpen(t) == old.IsOpen(t), $"{old}: the same at {t:ddd HH:mm}");
                if (t.Minute == 0 && t.Hour % 3 == 0 && school.NextChange(t) is { } next)
                {
                    Assert.Equal(old.UntilChange(t), next - t, $"{old}: the next change from {t:ddd HH:mm}");
                }
            }
        }

        Assert.Equal(WeeklySchedule.School, WeeklySchedule.SchoolWeek(LabSchedule.Default).Id, "its id");
        Assert.Equal("Pracovný týždeň", WeeklySchedule.SchoolWeek(LabSchedule.Default).Name, "its name");
    }

    [Test]
    public static void SchedulesWindowsCrossMidnightAndSeveralMakeADay()
    {
        // Wednesday 8–10 and 22–02, Thursday 1–3 (overlaps the night before), Sunday all day
        var s = new WeeklySchedule("s1", "Krúžky", false,
        [
            new ScheduleWindow(2, T(8), T(10)), new ScheduleWindow(2, T(22), T(2)), new ScheduleWindow(3, T(1), T(3)),
            new ScheduleWindow(6, T(0), T(0)),
        ]);
        var wednesday = Monday.AddDays(2);
        Assert.True(!s.IsOpen(wednesday.AddHours(7.5)) && s.IsOpen(wednesday.AddHours(8)) && s.IsOpen(wednesday.AddHours(9.99)), "the morning window");
        Assert.True(!s.IsOpen(wednesday.AddHours(10)) && !s.IsOpen(wednesday.AddHours(21.9)), "closed between");
        Assert.True(s.IsOpen(wednesday.AddHours(23)) && s.IsOpen(wednesday.AddHours(25.5)) && s.IsOpen(wednesday.AddHours(26.5)), "across midnight into the next window");
        Assert.True(!s.IsOpen(wednesday.AddHours(27)), "Thursday 3:00 closed");
        Assert.True(s.IsOpen(Monday.AddDays(6)) && s.IsOpen(Monday.AddDays(6).AddHours(23.99)) && !s.IsOpen(Monday.AddDays(7)), "Sunday all day, not Monday");

        var changes = new List<DateTime>();
        var t = wednesday.AddHours(7);
        for (var i = 0; i < 6 && s.NextChange(t) is { } next; i++)
        {
            changes.Add(next);
            t = next;
        }

        Assert.Sequence(
            [wednesday.AddHours(8), wednesday.AddHours(10), wednesday.AddHours(22), wednesday.AddHours(27), Monday.AddDays(6), Monday.AddDays(7)],
            changes, "the changes one after another (2:00 and 1:00 are no change)");
    }

    [Test]
    public static void SchedulesNonstopAndAnEmptyOneNeverChange()
    {
        var nonstop = WeeklySchedule.NonstopWeek();
        var empty = new WeeklySchedule("s2", "Nikdy", false, []);
        for (var t = Monday; t < Monday.AddDays(8); t = t.AddMinutes(37))
        {
            Assert.True(nonstop.IsOpen(t) && !empty.IsOpen(t), $"always and never at {t}");
        }

        Assert.True(nonstop.NextChange(Monday.AddHours(3)) is null && empty.NextChange(Monday) is null, "no change ever");
    }

    [Test]
    public static void SchedulesSummerTimeKeepsTheWallTimes()
    {
        // the last Sunday of March 2027: the clock jumps from 2:00 to 3:00; a window from 2:30 opens at 3:00
        var spring = new DateTime(2027, 3, 28);
        var s = new WeeklySchedule("s3", "Noc", false, [new ScheduleWindow(6, T(2, 30), T(4)), new ScheduleWindow(6, T(5), T(2, 45))]);
        Assert.Equal(spring.AddHours(2.5), s.NextChange(spring.AddHours(1).AddMinutes(59)), "the change is due at 2:30 (not on the clock)");
        Assert.True(s.IsOpen(spring.AddHours(3)), "so the first time after the jump is open");
        Assert.True(s.IsOpen(spring.AddHours(26.5)) && !s.IsOpen(spring.AddHours(26.75)), "a window across midnight ends at 2:45 of Monday");
    }

    [Test]
    public static async Task SchedulesRepeatedHourOfAutumnDoesNotWakeTwice()
    {
        // the last Sunday of October 2026: 2:00–3:00 comes twice; the window ends at 2:30 – once
        var folder = Folder("dst");
        try
        {
            File.WriteAllText(Path.Combine(folder, "computers.json"), """{"computers":[{"name":"PC-A","mac":"00-11-22-33-44-0A"}],"woken":[]}""");
            File.WriteAllText(Path.Combine(folder, "schedules.json"), """
                {"next":5,"schedules":[{"id":"s1","name":"Noc","days":[[],[],[],[],[],[],[{"from":"00:00","until":"02:30"}]]}],
                 "normal":{"all":"s1","groups":{},"computers":{}},"periods":[]}
                """);
            var clock = new DateTime(2026, 10, 24, 23, 59, 0);
            var woken = new List<string>();
            var hub = Hub(folder, () => clock, woken);
            await hub.Step(default);
            clock = clock.AddMinutes(2); // 0:01
            await hub.Step(default);
            Assert.Equal(1, woken.Count, "woken at the start of its window");
            clock = new DateTime(2026, 10, 25, 2, 31, 0);
            await hub.Step(default);
            Assert.True(!Agent(hub.Snapshot(), "PC-A")["woken"]!.GetValue<bool>(), "the window ended");
            clock = new DateTime(2026, 10, 25, 2, 5, 0); // the clock went back an hour
            await hub.Step(default);
            Assert.Equal(1, woken.Count, "the repeated hour does not open the window again");
            Assert.True(!Agent(hub.Snapshot(), "PC-A")["plan"]!["open"]!.GetValue<bool>(), "it stays closed");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static void SchedulesPeriodsWinByTargetThenByAgeAndEndByThemselves()
    {
        var s = new LabSchedules(LabSchedule.Default);
        var now = new DateTime(2026, 12, 18, 9, 0, 0);
        var known = new HashSet<string>(["PC-A", "PC-B", "PC-C"], StringComparer.OrdinalIgnoreCase);
        JsonObject Do(JsonObject request)
        {
            var change = s.Apply(request, "notebook-test", now, known.Contains);
            Assert.True(change.Ok, $"taken: {request.ToJsonString()} – {change.Log}");
            return change.Answer;
        }

        var closed = Do(ScheduleRequests.SaveSchedule(null, "Zatvorené", []))["id"]!.GetValue<string>();
        var christmas = new DateTime(2026, 12, 21, 15, 0, 0);
        var back = new DateTime(2027, 1, 7, 6, 0, 0);
        Do(ScheduleRequests.AddPeriod("Vianoce", WeeklySchedule.Nonstop, christmas, back));
        Do(ScheduleRequests.AddPeriod("Sviatky skupiny", closed, new DateTime(2026, 12, 23), new DateTime(2026, 12, 27), group: "Skupina 1"));
        Do(ScheduleRequests.AddPeriod("Oprava PC-A", WeeklySchedule.Nonstop, new DateTime(2026, 12, 24), new DateTime(2026, 12, 25), computers: ["PC-A"]));

        var eve = new DateTime(2026, 12, 24, 12, 0, 0);
        Assert.Equal("Oprava PC-A", s.Effective("PC-A", "Skupina 1", eve).Period?.Name, "a computer's period wins over its group's");
        Assert.Equal("Sviatky skupiny", s.Effective("PC-B", "Skupina 1", eve).Period?.Name, "a group's period wins over all's");
        Assert.Equal("Vianoce", s.Effective("PC-C", null, eve).Period?.Name, "all's period for the rest");
        Assert.True(!s.IsOpen("PC-B", "Skupina 1", eve) && s.IsOpen("PC-A", "Skupina 1", eve) && s.IsOpen("PC-C", null, eve), "and their states");

        // of two periods for the same target the later one wins
        Do(ScheduleRequests.AddPeriod("Zatvorené na Štefana", closed, new DateTime(2026, 12, 26), new DateTime(2026, 12, 27)));
        Assert.Equal("Zatvorené na Štefana", s.Effective("PC-C", null, new DateTime(2026, 12, 26, 10, 0, 0)).Period?.Name, "the later one");
        Assert.Equal("Vianoce", s.Effective("PC-C", null, new DateTime(2026, 12, 27, 10, 0, 0)).Period?.Name, "then the earlier again");

        // before, during and after
        var plan = s.Plan("PC-C", null, new DateTime(2026, 12, 21, 10, 0, 0));
        Assert.True(plan.Period is null && !plan.Open && plan.Next == christmas, "Monday 10:00: lessons, learning from 15:00");
        plan = s.Plan("PC-C", null, new DateTime(2027, 1, 5, 10, 0, 0));
        Assert.True(plan.Period?.Name == "Vianoce" && plan.Open && plan.Next == back, "in the holidays open until the end");
        Assert.True(plan.After is { Period: null, Open: false } after && after.Schedule.Id == WeeklySchedule.School && after.Next == back.Date.AddHours(15),
            "then Pracovný týždeň – next from 15:00");
        plan = s.Plan("PC-C", null, back.AddMinutes(1));
        Assert.True(plan.Period is null && plan.Schedule.Id == WeeklySchedule.School && !plan.Open, "back by itself after the end");

        // the console's view: the state of every period
        var json = s.ToJson(eve);
        Assert.Equal("now", json["periods"]!.AsArray().OfType<JsonObject>().First(p => p["name"]!.GetValue<string>() == "Vianoce")["state"]!.GetValue<string>(), "running");
        Assert.Equal(3, s.ToJson(new DateTime(2026, 12, 25, 12, 0, 0))["periods"]!.AsArray().Count(p => p!["state"]!.GetValue<string>() != "past"), "one is over");

        // learn now: a period of Nonstop from now; ending it early keeps it as past, a week later it goes
        var id = Do(ScheduleRequests.LearnNow(now.AddHours(3), computers: ["PC-B"]))["id"]!.GetValue<string>();
        Assert.True(s.Plan("PC-B", "Skupina 1", now) is { Open: true, Period.Name: "Učiť hneď" }, "learning now");
        now = now.AddHours(1);
        Do(ScheduleRequests.EndPeriod(id));
        Assert.True(!s.IsOpen("PC-B", "Skupina 1", now) && s.Periods.Any(p => p.Id == id), "ended now, kept");
        Assert.True(s.DropPast(now.AddDays(LabSchedules.KeepPastDays + 1)) && s.Periods.All(p => p.Id != id), "dropped after a week");
    }

    [Test]
    public static void SchedulesOutOfBoundsAreRefusedAndChangeNothing()
    {
        var s = new LabSchedules(LabSchedule.Default);
        var now = new DateTime(2026, 12, 18, 9, 0, 0);
        bool Known(string n) => n is "PC-A" or "PC-B";
        var week = Enumerable.Range(0, 5).Select(d => new ScheduleWindow(d, T(16), T(20))).ToList();
        var mine = s.Apply(ScheduleRequests.SaveSchedule(null, "Popoludnia", week), "c", now, Known).Answer["id"]!.GetValue<string>();
        s.Apply(ScheduleRequests.Normal("group", "Skupina 1", mine), "c", now, Known);
        s.Apply(ScheduleRequests.AddPeriod("Vianoce", mine, now.AddDays(3), now.AddDays(20)), "c", now, Known);
        var version = s.Version;
        var before = s.ToJson(now).ToJsonString();

        JsonArray Days(string[][] windows) => new([.. Enumerable.Range(0, 7).Select(d => (JsonNode?)new JsonArray([.. (d < windows.Length ? windows[d] : [])
            .Select(w => (JsonNode?)new JsonObject { ["from"] = w.Split('-')[0], ["until"] = w.Split('-')[1] })]))]);
        JsonObject Save(string? name, JsonNode? days, string? id = null) => new() { ["action"] = "schedule-save", ["id"] = id, ["name"] = name, ["days"] = days };
        var cases = new (JsonObject Request, string Code)[]
        {
            (Save(new string('x', 41), Days([])), "name"),
            (Save("  ", Days([])), "name"),
            (Save("Zlé\nmeno", Days([])), "name"),
            (Save("NONSTOP", Days([])), "name_taken"),
            (Save("popoludnia", Days([])), "name_taken"),
            (Save("Šesť dní", new JsonArray([.. Days([]).Take(6).Select(d => d!.DeepClone())])), "times"),
            (Save("Zlý čas", Days([["25:00-06:00"]])), "times"),
            (Save("Rovnaké časy", Days([["10:00-10:00"]])), "times"),
            (Save("Veľa okien", Days([["1:00-1:30", "2:00-2:30", "3:00-3:30", "4:00-4:30", "5:00-5:30", "6:00-6:30", "7:00-7:30"]])), "times"),
            (Save("Vlastný", Days([]), WeeklySchedule.School), "builtin"),
            (Save("Neznámy", Days([]), "s99"), "unknown_schedule"),
            (ScheduleRequests.DeleteSchedule(WeeklySchedule.Nonstop), "builtin"),
            (ScheduleRequests.DeleteSchedule(mine), "in_use"),
            (ScheduleRequests.Normal("computer", "PC-Z", WeeklySchedule.Nonstop), "target"),
            (ScheduleRequests.Normal("everyone", null, WeeklySchedule.Nonstop), "target"),
            (ScheduleRequests.Normal("all", null, "s99"), "unknown_schedule"),
            (ScheduleRequests.AddPeriod("Dlhé", WeeklySchedule.Nonstop, now.AddDays(1), now.AddDays(1 + LabSchedules.MaxPeriodDays + 1)), "period_long"),
            (ScheduleRequests.AddPeriod("Minulé", WeeklySchedule.Nonstop, now.AddDays(-3), now.AddDays(-1)), "period_times"),
            (ScheduleRequests.AddPeriod("Naopak", WeeklySchedule.Nonstop, now.AddDays(3), now.AddDays(2)), "period_times"),
            (ScheduleRequests.AddPeriod("Ďaleko", WeeklySchedule.Nonstop, now.AddDays(400), now.AddDays(401)), "period_far"),
            (ScheduleRequests.AddPeriod("Nikto", WeeklySchedule.Nonstop, now, now.AddDays(1), computers: ["PC-Z"]), "target"),
            (new JsonObject { ["action"] = "period-add", ["name"] = "Bez konca", ["schedule"] = WeeklySchedule.Nonstop, ["from"] = "2026-12-20T10:00" }, "period_times"),
            (new JsonObject { ["action"] = "period-add", ["name"] = 5, ["schedule"] = WeeklySchedule.Nonstop }, "name"),
            (ScheduleRequests.EndPeriod("p999"), "unknown_period"),
            (new JsonObject { ["action"] = "run", ["command"] = "rm -rf /" }, "action"),
            (new JsonObject(), "action"),
        };
        foreach (var (request, code) in cases)
        {
            var change = s.Apply(request, "c", now, Known);
            Assert.True(!change.Ok, $"refused: {request.ToJsonString()}");
            Assert.Equal(code, change.Answer["code"]?.GetValue<string>(), $"the reason of {request.ToJsonString()}");
        }

        var used = s.Apply(ScheduleRequests.DeleteSchedule(mine), "c", now, Known).Answer["used"]!.AsArray().Select(u => u!.GetValue<string>()).ToList();
        Assert.Sequence(["group:Skupina 1", "period:Vianoce"], used, "where it is used");
        Assert.True(s.Version == version && s.ToJson(now).ToJsonString() == before, "nothing changed");

        // the limits of counts
        for (var i = 0; s.Schedules.Count() < LabSchedules.MaxSchedules; i++)
        {
            Assert.True(s.Apply(ScheduleRequests.SaveSchedule(null, $"Rozvrh {i}", week), "c", now, Known).Ok, "under the limit");
        }

        Assert.Equal("too_many", s.Apply(ScheduleRequests.SaveSchedule(null, "Jeden navyše", week), "c", now, Known).Answer["code"]?.GetValue<string>(), "at most 20 schedules");
        while (s.Periods.Count < LabSchedules.MaxPeriods)
        {
            Assert.True(s.Apply(ScheduleRequests.AddPeriod($"Obdobie {s.Periods.Count}", WeeklySchedule.Nonstop, now.AddDays(1), now.AddDays(2)), "c", now, Known).Ok, "under the limit");
        }

        Assert.Equal("too_many_periods", s.Apply(ScheduleRequests.AddPeriod("Navyše", WeeklySchedule.Nonstop, now.AddDays(1), now.AddDays(2)), "c", now, Known).Answer["code"]?.GetValue<string>(), "at most 50 periods");
    }

    [Test]
    public static void SchedulesSurviveARestart()
    {
        var folder = Folder("file");
        try
        {
            var path = Path.Combine(folder, "schedules.json");
            var now = new DateTime(2026, 12, 18, 9, 0, 0);
            var s = new LabSchedules(LabSchedule.Default);
            bool Known(string n) => n == "PC-A";
            var id = s.Apply(ScheduleRequests.SaveSchedule(null, "Krúžky", [new ScheduleWindow(0, T(14), T(16)), new ScheduleWindow(4, T(20), T(0))]), "c", now, Known).Answer["id"]!.GetValue<string>();
            s.Apply(ScheduleRequests.Normal("all", null, WeeklySchedule.Nonstop), "c", now, Known);
            s.Apply(ScheduleRequests.Normal("group", "Skupina 1", id), "c", now, Known);
            s.Apply(ScheduleRequests.Normal("computer", "PC-A", WeeklySchedule.School), "c", now, Known);
            s.Apply(ScheduleRequests.AddPeriod("Vianoce", WeeklySchedule.Nonstop, now.AddDays(3), now.AddDays(20), group: "Skupina 1"), "c", now, Known);
            s.Apply(ScheduleRequests.LearnNow(now.AddHours(2), computers: ["PC-A"]), "c", now, Known);
            s.Save(path);
            var loaded = LabSchedules.Load(path, LabSchedule.Default);
            Assert.Equal(s.ToJson(now).ToJsonString(), loaded.ToJson(now).ToJsonString(), "the same after loading");
            var next = loaded.Apply(ScheduleRequests.SaveSchedule(null, "Ďalší", []), "c", now, Known).Answer["id"]!.GetValue<string>();
            Assert.True(next != id && loaded.Periods.All(p => p.Id != next), "new ids go on after the saved ones");
            Assert.True(!File.Exists(path + ".new"), "written through a temporary file");

            // what is wrong in a file is left out; a broken file gives the defaults
            File.WriteAllText(path, """
                {"next":3,"schedules":[{"id":"s1","name":"Dobrý","days":[[{"from":"10:00","until":"12:00"}],[],[],[],[],[],[]]},
                  {"id":"s2","name":"Zlý","days":[[{"from":"10:00","until":"33:00"}],[],[],[],[],[],[]]},
                  {"id":"school","name":"Podvrh","days":[[],[],[],[],[],[],[]]}],
                 "normal":{"all":"s2","groups":{"Skupina 1":"s1","Skupina 2":"s9"},"computers":{}},
                 "periods":[{"id":"p1","seq":1,"name":"Bez konca","schedule":"nonstop","from":"2026-12-20T10:00:00","scope":"all"},
                   {"id":"p2","seq":2,"name":"Príliš dlhé","schedule":"nonstop","from":"2026-01-01T00:00:00","until":"2026-12-01T00:00:00","scope":"all"}]}
                """);
            loaded = LabSchedules.Load(path, LabSchedule.Default);
            Assert.Sequence(["school", "nonstop", "s1"], loaded.Schedules.Select(x => x.Id), "only the good schedule");
            Assert.True(loaded.NormalAll == WeeklySchedule.School && loaded.NormalGroups.Count == 1 && loaded.Periods.Count == 0, "references to nothing and bad periods are dropped");
            File.WriteAllText(path, "{ broken");
            Assert.Equal(2, LabSchedules.Load(path, LabSchedule.Default).Schedules.Count(), "a broken file: the defaults");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task SchedulesWakeAndShutdownFollowEachComputer()
    {
        var folder = Folder("wake");
        try
        {
            // PC-A is in Skupina 1, which learns 7:00–9:00 on working days; PC-B learns by Pracovný týždeň
            File.WriteAllText(Path.Combine(folder, "computers.json"), """{"computers":[{"name":"PC-A","mac":"00-11-22-33-44-0A"},{"name":"PC-B","mac":"00-11-22-33-44-0B"}],"woken":[]}""");
            File.WriteAllText(Path.Combine(folder, "lab-config.json"), """{"groups":{"PC-A":"Skupina 1"}}""");
            File.WriteAllText(Path.Combine(folder, "schedules.json"), """
                {"next":2,"schedules":[{"id":"s1","name":"Ráno","days":[[{"from":"07:00","until":"09:00"}],[{"from":"07:00","until":"09:00"}],[{"from":"07:00","until":"09:00"}],[{"from":"07:00","until":"09:00"}],[{"from":"07:00","until":"09:00"}],[],[]]}],
                 "normal":{"all":"school","groups":{"Skupina 1":"s1"},"computers":{}},"periods":[]}
                """);
            var clock = Monday.AddHours(6.8);
            var woken = new List<string>();
            var log = new List<string>();
            var hub = Hub(folder, () => clock, woken, log);
            bool Woken(string name) => Agent(hub.Snapshot(), name)["woken"]!.GetValue<bool>();
            async Task At(DateTime time)
            {
                clock = time;
                await hub.Step(default);
            }

            await At(Monday.AddHours(6.8));
            Assert.Equal(0, woken.Count, "nobody's time yet");
            await At(Monday.AddHours(7).AddMinutes(1));
            Assert.Sequence(["00-11-22-33-44-0A"], woken, "PC-A at the start of its group's window");
            await At(Monday.AddHours(9).AddMinutes(1));
            Assert.True(!Woken("PC-A"), "its window ended: the hub forgets it (it never came, nothing to shut down)");
            await At(Monday.AddHours(15).AddMinutes(1));
            Assert.Sequence(["00-11-22-33-44-0A", "00-11-22-33-44-0B"], woken, "PC-B at the start of Pracovný týždeň");
            var snapshot = hub.Snapshot();
            Assert.Equal("Ráno", Agent(snapshot, "PC-A")["plan"]!["name"]!.GetValue<string>(), "the console sees each computer's schedule");
            Assert.Equal("Ráno", snapshot["schedules"]!["groups"]!["Skupina 1"]!["name"]!.GetValue<string>(), "and each group's");

            // learn now until 11:00 for PC-A: woken at once
            var tuesday = Monday.AddDays(1);
            await At(tuesday.AddHours(10));
            Assert.True(!Woken("PC-B"), "PC-B's night is over");
            var answer = hub.SchedulesRequest(ScheduleRequests.LearnNow(tuesday.AddHours(11), computers: ["PC-A"]), "notebook-test");
            Assert.True(answer["ok"]?.GetValue<bool>() == true, "learn now is taken");
            await At(tuesday.AddHours(10).AddMinutes(1));
            Assert.Equal(3, woken.Count, "PC-A is woken for learning now");
            Assert.Equal("Učiť hneď", Agent(hub.Snapshot(), "PC-A")["plan"]!["period_name"]!.GetValue<string>(), "it learns by the period");
            await At(tuesday.AddHours(11).AddMinutes(1));
            Assert.True(!Woken("PC-A"), "and the period ended by itself");

            // the holidays in Nonstop: woken computers stay on through days and nights, until the end
            Assert.True(hub.SchedulesRequest(ScheduleRequests.AddPeriod("Vianoce", WeeklySchedule.Nonstop, tuesday.AddHours(12), Monday.AddDays(3).AddHours(6)), "notebook-test")["ok"] is not null, "a period");
            await At(tuesday.AddHours(12).AddMinutes(1));
            Assert.Equal(5, woken.Count, "both woken at its start");
            await At(Monday.AddDays(2).AddHours(9.5));
            Assert.True(Woken("PC-A") && Woken("PC-B"), "Nonstop: they stay on (no end of a window)");
            await At(Monday.AddDays(3).AddHours(6).AddMinutes(1));
            Assert.True(!Woken("PC-A") && !Woken("PC-B"), "at the end of the period both are let go");
            lock (log)
            {
                Assert.True(log.Any(l => l.Contains("console notebook-test: learn now", StringComparison.Ordinal)) &&
                            log.Any(l => l.Contains("console notebook-test: period \"Vianoce\" (Nonstop)", StringComparison.Ordinal)), "every change is in the log with the console");
                Assert.True(log.Any(l => l.Contains("begins for PC-A, PC-B (period \"Vianoce\", Nonstop)", StringComparison.Ordinal)), "the log says what begins");
            }

            Assert.True(File.Exists(Path.Combine(folder, "schedules.json")) && File.ReadAllText(Path.Combine(folder, "schedules.json")).Contains("Vianoce", StringComparison.Ordinal), "kept in the file");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public static async Task SchedulesComputerOutsideWaitsWhileAnotherLearnsAndOnlyTheWokenGoOff()
    {
        var folder = Folder("net");
        try
        {
            File.WriteAllText(Path.Combine(folder, "computers.json"), """{"computers":[{"name":"PC-A","mac":"00-11-22-33-44-0A"}],"woken":[]}""");
            var clock = Monday.AddHours(14).AddMinutes(50); // Monday 14:50: lessons
            var woken = new List<string>();
            var log = new List<string>();
            var hub = new LabHub(new LabHubOptions
            {
                Folder = folder,
                Port = 0,
                Now = () => clock,
                AgentSilence = TimeSpan.FromMinutes(5),
                Wake = (mac, _) =>
                {
                    lock (woken)
                    {
                        woken.Add(mac);
                    }

                    return Task.CompletedTask;
                },
                Log = line => { lock (log) { log.Add(line); } },
            }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());
            using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(90));
            var hubTask = hub.RunAsync(stop.Token);
            while (hub.Port == 0)
            {
                await Task.Delay(50);
            }

            using var c = await FakeAgent.Connect(hub.Port, ChannelTests.Enrolled(folder, "PC-C"), "PC-C", stop.Token);
            using var d = await FakeAgent.Connect(hub.Port, ChannelTests.Enrolled(folder, "PC-D"), "PC-D", stop.Token);
            using var console = await LabConsoleClient.ConnectAsync("127.0.0.1", hub.Port, LabKeys.Read(Path.Combine(folder, "console.key")), stop.Token);

            // the console reads the schedules; a newer hub still gives the old fields
            var read = await console.SchedulesAsync(null, stop.Token);
            Assert.Sequence([WeeklySchedule.School, WeeklySchedule.Nonstop], read["schedules"]!["list"]!.AsArray().Select(s => s!["id"]!.GetValue<string>()), "the built-in schedules");
            var settings = await d.Next(m => m.Kind == MessageKind.Settings && m.Header["schedule"] is not null, stop.Token);
            Assert.Equal("15:00", settings.Header["schedule"]!["from"]!.GetValue<string>(), "an agent still gets the old schedule");
            await d.Next(m => m.Kind == MessageKind.Wait, stop.Token);

            // learn now for PC-C: it learns, PC-D waits until its own next change (15:00)
            var answer = await console.LearnNowAsync(clock.AddMinutes(8), null, ["PC-C"], stop.Token);
            Assert.True(answer["ok"]?.GetValue<bool>() == true && answer["schedules"]!["periods"]!.AsArray().Count == 1, "learn now is taken");
            await c.Next(m => m.Kind == MessageKind.Model, stop.Token);
            var wait = d.Received.Last(m => m.Kind == MessageKind.Wait);
            Assert.Equal(600.0, wait.Header["seconds"]!.GetValue<double>(), "PC-D waits 10 minutes, until 15:00");
            var snapshot = await console.SnapshotAsync(stop.Token);
            Assert.True(Agent(snapshot, "PC-C")["state"]!.GetValue<string>() == "learning" && Agent(snapshot, "PC-D")["state"]!.GetValue<string>() == "waiting", "one learns, the other waits");
            Assert.True(snapshot["open"] is JsonValue && snapshot["schedule"]!["from"]!.GetValue<string>() == "15:00" && snapshot["schedule"]!["until"]!.GetValue<string>() == "06:00",
                "the old fields of the snapshot are there");
            Assert.True(Agent(snapshot, "PC-C")["plan"]!["open"]!.GetValue<bool>() && !Agent(snapshot, "PC-D")["plan"]!["open"]!.GetValue<bool>(), "and the new ones");

            // refused, with a code the console can say in its words
            var refused = await console.SchedulesAsync(ScheduleRequests.SaveSchedule(null, new string('x', 50), []), stop.Token);
            Assert.True(refused["ok"] is null && refused["code"]?.GetValue<string>() == "name", "a too long name is refused");

            // 15:01: the time of learning of all begins – only PC-A is off, so only it is woken
            clock = Monday.AddHours(15).AddMinutes(1);
            await Until(() => { lock (woken) { return woken.Count > 0; } }, stop.Token);
            using var a = await FakeAgent.Connect(hub.Port, ChannelTests.Enrolled(folder, "PC-A"), "PC-A", stop.Token);
            await a.Next(m => m.Kind == MessageKind.Settings, stop.Token);
            await Task.Delay(2500, stop.Token);

            // Tuesday 6:01: it ends – only the woken one gets shut down
            clock = Monday.AddDays(1).AddHours(6).AddMinutes(1);
            var shutdown = await a.Next(m => m.Kind == MessageKind.Command && m.Header["command"]?.GetValue<string>() == LabCommands.Shutdown, stop.Token);
            Assert.True(shutdown is not null, "the woken computer is shut down");
            await Task.Delay(2500, stop.Token);
            Assert.True(!c.Received.Concat(d.Received).Any(m => m.Kind == MessageKind.Command), "the computers that were on stay on");
            lock (woken)
            {
                Assert.Sequence(["00-11-22-33-44-0A"], woken.Distinct(), "only the computer that was off was woken");
            }

            lock (log)
            {
                Assert.True(log.Any(l => l.Contains("console (main key): learn now", StringComparison.Ordinal)), "the change is in the log");
            }

            await stop.CancelAsync();
            await hubTask;
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // ------------------------------------------------------------------ helpers

    private static string Folder(string name)
    {
        var folder = Path.Combine(Path.GetTempPath(), $"iris-schedules-{name}-{Environment.ProcessId}");
        if (Directory.Exists(folder))
        {
            Directory.Delete(folder, recursive: true);
        }

        Directory.CreateDirectory(folder);
        return folder;
    }

    private static LabHub Hub(string folder, Func<DateTime> now, List<string> woken, List<string>? log = null) => new(new LabHubOptions
    {
        Folder = folder,
        Now = now,
        Wake = (mac, _) =>
        {
            woken.Add(mac);
            return Task.CompletedTask;
        },
        Log = log is null ? null : line => { lock (log) { log.Add(line); } },
    }, OcrWeights.Create(OcrTrainingTests.Tiny(), 1), new OcrLearningState());

    private static JsonObject Agent(JsonObject snapshot, string name) =>
        snapshot["agents"]!.AsArray().OfType<JsonObject>().First(a => a["name"]!.GetValue<string>() == name);

    private static async Task Until(Func<bool> condition, CancellationToken cancel)
    {
        while (!condition())
        {
            await Task.Delay(100, cancel);
        }
    }

    // an agent that only listens: what the hub sends it, kept in order
    private sealed class FakeAgent : IDisposable
    {
        private readonly TcpClient _client;
        private readonly LabChannel _channel;
        private readonly List<LabMessage> _received = [];

        private FakeAgent(TcpClient client, LabChannel channel)
        {
            (_client, _channel) = (client, channel);
            _ = Task.Run(async () =>
            {
                try
                {
                    while (true)
                    {
                        var message = await _channel.ReceiveAsync(default);
                        lock (_received)
                        {
                            _received.Add(message);
                        }
                    }
                }
                catch (Exception e) when (e is IOException or LabProtocolException or ObjectDisposedException or OperationCanceledException or SocketException)
                {
                }
            });
        }

        public List<LabMessage> Received
        {
            get
            {
                lock (_received)
                {
                    return [.. _received];
                }
            }
        }

        public static async Task<FakeAgent> Connect(int port, byte[] key, string name, CancellationToken cancel)
        {
            var client = new TcpClient { NoDelay = true };
            await client.ConnectAsync("127.0.0.1", port, cancel);
            return new FakeAgent(client, await LabChannel.ConnectAsync(client.GetStream(), LabRole.Agent, name, key, cancel));
        }

        public async Task<LabMessage> Next(Func<LabMessage, bool> match, CancellationToken cancel)
        {
            while (true)
            {
                if (Received.FirstOrDefault(match) is { } message)
                {
                    return message;
                }

                await Task.Delay(100, cancel);
            }
        }

        public void Dispose()
        {
            _channel.Dispose();
            _client.Dispose();
        }
    }
}
