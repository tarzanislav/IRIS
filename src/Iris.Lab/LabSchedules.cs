using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Iris.Lab;

/// <summary>
/// One window of learning in a week: on a day (0 = Monday … 6 = Sunday) from a time until a time – on the next day
/// when the end is not later than the start (15:00–06:00), the whole day for 00:00–24:00. Times are the local wall time
/// of the hub.
/// </summary>
public readonly record struct ScheduleWindow(int Day, TimeOnly From, TimeOnly Until)
{
    /// <summary>Whether it ends on the next day (also the whole day, 00:00–24:00).</summary>
    public bool CrossesMidnight => Until <= From;

    public DateTime Start(DateTime date) => date.Date + From.ToTimeSpan();

    public DateTime End(DateTime date) => (CrossesMidnight ? date.Date.AddDays(1) : date.Date) + Until.ToTimeSpan();

    public JsonObject ToJson() => new() { ["from"] = LabSchedules.Time(From), ["until"] = Until == TimeOnly.MinValue ? "24:00" : LabSchedules.Time(Until) };
}

/// <summary>
/// A named schedule of a week: its windows of learning. Two are built in and cannot be changed: "Pracovný týždeň" (the
/// hub's own times – working days in the afternoon and at night, weekends all day) and "Nonstop".
/// </summary>
public sealed class WeeklySchedule(string id, string name, bool builtIn, IReadOnlyList<ScheduleWindow> windows)
{
    public const string School = "school";
    public const string Nonstop = "nonstop";

    public string Id { get; } = id;

    public string Name { get; } = name;

    public bool BuiltIn { get; } = builtIn;

    public IReadOnlyList<ScheduleWindow> Windows { get; } = windows;

    /// <summary>The day of a time as the windows count it: 0 = Monday … 6 = Sunday.</summary>
    public static int DayOf(DateTime time) => ((int)time.DayOfWeek + 6) % 7;

    /// <summary>
    /// "Pracovný týždeň" from the hub's times: exactly what <see cref="LabSchedule.IsOpen"/> says (on working days from
    /// – until, crossing midnight; with weekends Saturday and Sunday all day and the early Monday morning too).
    /// </summary>
    public static WeeklySchedule SchoolWeek(LabSchedule times)
    {
        var windows = new List<ScheduleWindow>();
        if (times.From == times.Until)
        {
            windows.AddRange(Enumerable.Range(0, 7).Select(d => new ScheduleWindow(d, TimeOnly.MinValue, TimeOnly.MinValue)));
        }
        else
        {
            windows.AddRange(Enumerable.Range(0, times.Weekends ? 5 : 7).Select(d => new ScheduleWindow(d, times.From, times.Until)));
            if (times.Weekends)
            {
                windows.Add(new ScheduleWindow(5, TimeOnly.MinValue, TimeOnly.MinValue));
                windows.Add(new ScheduleWindow(6, TimeOnly.MinValue, TimeOnly.MinValue));
                if (times.From > times.Until && times.Until != TimeOnly.MinValue)
                {
                    windows.Add(new ScheduleWindow(0, TimeOnly.MinValue, times.Until)); // the night after Sunday
                }
            }
        }

        return new WeeklySchedule(School, "Pracovný týždeň", true, windows);
    }

    public static WeeklySchedule NonstopWeek() =>
        new(Nonstop, "Nonstop", true, [.. Enumerable.Range(0, 7).Select(d => new ScheduleWindow(d, TimeOnly.MinValue, TimeOnly.MinValue))]);

    /// <summary>Whether learning may run at this local time (a window of the day, or one of the day before that crosses midnight).</summary>
    public bool IsOpen(DateTime time)
    {
        var day = DayOf(time);
        var before = (day + 6) % 7;
        foreach (var w in Windows)
        {
            if ((w.Day == day && w.Start(time) <= time && time < w.End(time)) ||
                (w.Day == before && w.CrossesMidnight && time < w.End(time.Date.AddDays(-1))))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The first moment after <paramref name="time"/> (and before <paramref name="limit"/>) when the state changes – from
    /// the starts and ends of the windows only, no scanning by minutes; null when it does not change (a week repeats).
    /// </summary>
    public DateTime? NextChange(DateTime time, DateTime? limit = null)
    {
        var open = IsOpen(time);
        var end = limit is { } l && l < time.AddDays(8) ? l : time.AddDays(8);
        var points = new List<DateTime>();
        for (var date = time.Date.AddDays(-1); date <= end.Date; date = date.AddDays(1))
        {
            var day = DayOf(date);
            foreach (var w in Windows)
            {
                if (w.Day == day)
                {
                    Add(w.Start(date));
                    Add(w.End(date));
                }
            }
        }

        points.Sort();
        foreach (var point in points)
        {
            if (IsOpen(point) != open)
            {
                return point;
            }
        }

        return null;

        void Add(DateTime point)
        {
            if (point > time && point < end)
            {
                points.Add(point);
            }
        }
    }

    public JsonArray DaysJson() => Days(Windows);

    /// <summary>Windows as seven days of {from, until} (0 = Monday), as the console sends them and the file keeps them.</summary>
    public static JsonArray Days(IEnumerable<ScheduleWindow> windows)
    {
        var list = windows.ToList();
        return new([.. Enumerable.Range(0, 7).Select(d => (JsonNode?)new JsonArray([.. list.Where(w => w.Day == d).OrderBy(w => w.From).Select(w => (JsonNode?)w.ToJson())]))]);
    }

    public JsonObject ToJson() => new() { ["id"] = Id, ["name"] = Name, ["builtin"] = BuiltIn, ["days"] = DaysJson() };
}

/// <summary>
/// A period of the calendar: from a time until a time (it always ends) a schedule applies instead of the normal one –
/// for all computers, a group, or chosen computers. The narrowest target wins, then the one made later.
/// </summary>
public sealed record SchedulePeriod(string Id, long Seq, string Name, string Schedule, DateTime From, DateTime Until, string Scope, string? Group,
    IReadOnlySet<string>? Computers, string Console, DateTime Created)
{
    public int Specificity => Scope switch { "computers" => 2, "group" => 1, _ => 0 };

    public bool Targets(string? computer, string? group) => Scope switch
    {
        "all" => true,
        "group" => group is { Length: > 0 } && string.Equals(Group, group, StringComparison.OrdinalIgnoreCase),
        "computers" => computer is not null && Computers is not null && Computers.Contains(computer),
        _ => false,
    };
}

/// <summary>What applies to a computer (or a group, or all) at a moment, and when that changes.</summary>
public sealed record SchedulePlan(WeeklySchedule Schedule, SchedulePeriod? Period, bool Open, DateTime? Next, DateTime? Boundary, SchedulePlan? After)
{
    /// <summary>Until when this plan holds as it is (its state, its schedule and its period); null = for good.</summary>
    public DateTime? ValidUntil => Next is { } n && Boundary is { } b ? (n < b ? n : b) : Next ?? Boundary;
}

/// <summary>The changes a console may ask for (see <see cref="LabSchedules.Apply"/>), built the one way the hub reads them.</summary>
public static class ScheduleRequests
{
    public static JsonObject SaveSchedule(string? id, string name, IEnumerable<ScheduleWindow> windows) =>
        new() { ["action"] = "schedule-save", ["id"] = id, ["name"] = name, ["days"] = WeeklySchedule.Days(windows) };

    public static JsonObject DeleteSchedule(string id) => new() { ["action"] = "schedule-delete", ["id"] = id };

    /// <summary>The normal schedule of all ("all"), a group ("group") or a computer ("computer"); null = from above.</summary>
    public static JsonObject Normal(string scope, string? name, string? schedule) =>
        new() { ["action"] = "normal", ["scope"] = scope, ["name"] = name, ["schedule"] = schedule };

    /// <summary>A period of the calendar for all (no group, no computers), a group, or chosen computers.</summary>
    public static JsonObject AddPeriod(string name, string schedule, DateTime from, DateTime until, string? group = null, IEnumerable<string>? computers = null) =>
        Target(new JsonObject { ["action"] = "period-add", ["name"] = name, ["schedule"] = schedule, ["from"] = Time(from), ["until"] = Time(until) }, group, computers);

    /// <summary>"Učiť hneď do…": learning from now until a time (a period of Nonstop).</summary>
    public static JsonObject LearnNow(DateTime until, string? group = null, IEnumerable<string>? computers = null, string name = "Učiť hneď") =>
        Target(new JsonObject { ["action"] = "learn-now", ["name"] = name, ["until"] = Time(until) }, group, computers);

    /// <summary>A running period ends now (it stays a week, greyed); a planned one is called off.</summary>
    public static JsonObject EndPeriod(string id) => new() { ["action"] = "period-end", ["id"] = id };

    public static JsonObject DeletePeriod(string id) => new() { ["action"] = "period-delete", ["id"] = id };

    private static string Time(DateTime time) => time.ToString("yyyy-MM-ddTHH:mm:ss", CultureInfo.InvariantCulture);

    private static JsonObject Target(JsonObject request, string? group, IEnumerable<string>? computers)
    {
        request["scope"] = computers is not null ? "computers" : group is not null ? "group" : "all";
        request["group"] = group;
        request["computers"] = computers is null ? null : new JsonArray([.. computers.Select(c => (JsonNode?)c)]);
        return request;
    }
}

/// <summary>What a change from the console did: the answer for the console and the line for the hub's log.</summary>
public sealed record ScheduleChange(bool Ok, JsonObject Answer, string Log);

/// <summary>
/// The schedules of learning of a classroom: named weekly schedules (two built in), which one applies normally (for
/// all, overridden for a group or a computer – the narrower wins) and the periods of the calendar that apply instead
/// for a while (holidays, "learn now until …"). Everything the console sends is checked here; kept in
/// schedules.json in the hub's folder (written atomically). Times are the local wall time of the hub. Not thread-safe:
/// the hub holds a lock around it.
/// </summary>
public sealed class LabSchedules
{
    public const int MaxSchedules = 20;
    public const int MaxPeriods = 50;
    public const int MaxName = 40;
    public const int MaxWindowsPerDay = 6;
    public const int MaxPeriodDays = 120;
    public const int MaxAheadDays = 366;
    public const int KeepPastDays = 7;
    public const int MaxComputers = 200;

    private const string TimeFormat = "yyyy-MM-ddTHH:mm:ss";
    private readonly WeeklySchedule _school;
    private readonly WeeklySchedule _nonstop = WeeklySchedule.NonstopWeek();
    private readonly List<WeeklySchedule> _custom = [];
    private readonly List<SchedulePeriod> _periods = [];
    private long _next = 1;

    public LabSchedules(LabSchedule school) => _school = WeeklySchedule.SchoolWeek(school);

    /// <summary>Grows with every change (the hub's cached plans hold only for one version).</summary>
    public int Version { get; private set; }

    public IEnumerable<WeeklySchedule> Schedules => [_school, _nonstop, .. _custom];

    public IReadOnlyList<SchedulePeriod> Periods => _periods;

    /// <summary>The normal schedule of all computers, of groups and of computers (ids).</summary>
    public string NormalAll { get; private set; } = WeeklySchedule.School;

    public Dictionary<string, string> NormalGroups { get; } = new(StringComparer.OrdinalIgnoreCase);

    public Dictionary<string, string> NormalComputers { get; } = new(StringComparer.OrdinalIgnoreCase);

    public WeeklySchedule? Find(string? id) => id is null ? null : Schedules.FirstOrDefault(s => s.Id == id);

    /// <summary>The schedule that applies normally (without periods): the computer's own, its group's, all's.</summary>
    public WeeklySchedule Normal(string? computer, string? group) =>
        Find(computer is not null && NormalComputers.TryGetValue(computer, out var c) ? c
            : group is { Length: > 0 } && NormalGroups.TryGetValue(group, out var g) ? g : NormalAll) ?? _school;

    /// <summary>The schedule that applies at a moment, and the period it comes from (null: the normal one).</summary>
    public (WeeklySchedule Schedule, SchedulePeriod? Period) Effective(string? computer, string? group, DateTime time)
    {
        SchedulePeriod? best = null;
        foreach (var p in _periods)
        {
            if (p.From <= time && time < p.Until && p.Targets(computer, group) &&
                (best is null || p.Specificity > best.Specificity || (p.Specificity == best.Specificity && p.Seq > best.Seq)))
            {
                best = p;
            }
        }

        return best is not null && Find(best.Schedule) is { } schedule ? (schedule, best) : (Normal(computer, group), null);
    }

    public bool IsOpen(string? computer, string? group, DateTime time) => Effective(computer, group, time).Schedule.IsOpen(time);

    // the next start or end of a period for this target after a moment
    private DateTime? NextBoundary(string? computer, string? group, DateTime time)
    {
        DateTime? next = null;
        foreach (var p in _periods)
        {
            if (!p.Targets(computer, group))
            {
                continue;
            }

            foreach (var t in new[] { p.From, p.Until })
            {
                if (t > time && (next is null || t < next))
                {
                    next = t;
                }
            }
        }

        return next;
    }

    /// <summary>
    /// When learning starts or stops next for this target: piece by piece between the boundaries of the periods, in
    /// each piece from the windows of the schedule that applies there; null when it never changes.
    /// </summary>
    public DateTime? NextChange(string? computer, string? group, DateTime time)
    {
        var open = IsOpen(computer, group, time);
        var cursor = time;
        for (var piece = 0; piece < 4 * MaxPeriods + 4 && cursor < time.AddDays(MaxAheadDays + MaxPeriodDays); piece++)
        {
            var schedule = Effective(computer, group, cursor).Schedule;
            var boundary = NextBoundary(computer, group, cursor);
            if (schedule.NextChange(cursor, boundary) is { } change)
            {
                return change;
            }

            if (boundary is not { } b)
            {
                return null;
            }

            cursor = b;
            if (IsOpen(computer, group, cursor) != open)
            {
                return cursor;
            }
        }

        return null;
    }

    /// <summary>What applies now, when it changes, and – in a period – what comes after its end.</summary>
    public SchedulePlan Plan(string? computer, string? group, DateTime time, bool withAfter = true)
    {
        var (schedule, period) = Effective(computer, group, time);
        var after = withAfter && period is not null ? Plan(computer, group, period.Until, withAfter: false) : null;
        return new SchedulePlan(schedule, period, schedule.IsOpen(time), NextChange(computer, group, time), NextBoundary(computer, group, time), after);
    }

    /// <summary>The periods that ended more than a week ago leave; true when some did.</summary>
    public bool DropPast(DateTime now)
    {
        var dropped = _periods.RemoveAll(p => p.Until < now.AddDays(-KeepPastDays));
        if (dropped > 0)
        {
            Version++;
        }

        return dropped > 0;
    }

    /// <summary>A computer that left the classroom: its own normal schedule goes, and it leaves the periods (empty ones go).</summary>
    public bool Forget(string computer)
    {
        var changed = NormalComputers.Remove(computer);
        for (var i = _periods.Count - 1; i >= 0; i--)
        {
            var p = _periods[i];
            if (p.Scope == "computers" && p.Computers is not null && p.Computers.Contains(computer))
            {
                var rest = new HashSet<string>(p.Computers.Where(c => !string.Equals(c, computer, StringComparison.OrdinalIgnoreCase)), StringComparer.OrdinalIgnoreCase);
                if (rest.Count == 0)
                {
                    _periods.RemoveAt(i);
                }
                else
                {
                    _periods[i] = p with { Computers = rest };
                }

                changed = true;
            }
        }

        if (changed)
        {
            Version++;
        }

        return changed;
    }

    // ------------------------------------------------------------------ changes from the console

    /// <summary>
    /// A change from the console – one of the fixed actions: schedule-save {id?, name, days}, schedule-delete {id},
    /// normal {scope: all | group | computer, name, schedule (null: from above)}, period-add {name, schedule, from, until,
    /// scope: all | group | computers, group, computers}, learn-now {until, scope, group, computers, name?} (a period of
    /// "Nonstop" from now), period-end {id} (a running one ends now, a planned one goes), period-delete {id}. Anything
    /// else, or anything out of its bounds, is refused with a code (and nothing changes).
    /// </summary>
    public ScheduleChange Apply(JsonObject request, string console, DateTime now, Func<string, bool> known)
    {
        try
        {
            return (Text(request["action"]) ?? "") switch
            {
                "schedule-save" => SaveSchedule(request),
                "schedule-delete" => DeleteSchedule(request, now),
                "normal" => SetNormal(request, known),
                "period-add" => AddPeriod(request, console, now, known, learnNow: false),
                "learn-now" => AddPeriod(request, console, now, known, learnNow: true),
                "period-end" => EndPeriod(request, now, delete: false),
                "period-delete" => EndPeriod(request, now, delete: true),
                _ => Refuse("action", "unknown action"),
            };
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException or JsonException or ArgumentException)
        {
            return Refuse("bad", "a value of a wrong kind");
        }
    }

    private ScheduleChange SaveSchedule(JsonObject request)
    {
        var id = Text(request["id"]);
        var existing = id is null ? null : Find(id);
        if (id is not null && existing is null)
        {
            return Refuse("unknown_schedule", "no such schedule");
        }

        if (existing is { BuiltIn: true })
        {
            return Refuse("builtin", "a built-in schedule cannot be changed");
        }

        if (CleanName(Text(request["name"])) is not { } name)
        {
            return Refuse("name", $"a name needs 1–{MaxName} characters");
        }

        if (Schedules.Any(s => s != existing && string.Equals(s.Name, name, StringComparison.OrdinalIgnoreCase)))
        {
            return Refuse("name_taken", "another schedule has this name");
        }

        if (existing is null && _custom.Count + 2 >= MaxSchedules)
        {
            return Refuse("too_many", $"at most {MaxSchedules} schedules");
        }

        if (ParseDays(request["days"]) is not { } windows)
        {
            return Refuse("times", $"seven days of at most {MaxWindowsPerDay} windows from HH:mm until HH:mm (00:00–24:00 = all day)");
        }

        var schedule = new WeeklySchedule(existing?.Id ?? $"s{_next++}", name, false, windows);
        if (existing is null)
        {
            _custom.Add(schedule);
        }
        else
        {
            _custom[_custom.IndexOf(existing)] = schedule;
        }

        Version++;
        var renamed = existing is not null && existing.Name != name ? $" (was \"{existing.Name}\")" : "";
        return Done($"schedule \"{name}\"{renamed} {(existing is null ? "created" : "saved")}: {Describe(schedule)}", schedule.Id);
    }

    private ScheduleChange DeleteSchedule(JsonObject request, DateTime now)
    {
        var schedule = Find(Text(request["id"]));
        if (schedule is null)
        {
            return Refuse("unknown_schedule", "no such schedule");
        }

        if (schedule.BuiltIn)
        {
            return Refuse("builtin", "a built-in schedule cannot be deleted");
        }

        var used = UsedBy(schedule.Id, now);
        if (used.Count > 0)
        {
            var answer = Refuse("in_use", $"the schedule is used: {string.Join(", ", used)}");
            answer.Answer["used"] = new JsonArray([.. used.Select(u => (JsonNode?)u)]);
            return answer;
        }

        _custom.Remove(schedule);
        _periods.RemoveAll(p => p.Schedule == schedule.Id); // only past ones are left
        Version++;
        return Done($"schedule \"{schedule.Name}\" deleted", schedule.Id);
    }

    /// <summary>Where a schedule is used: "all", "group:…", "computer:…", "period:…" (periods that have not ended).</summary>
    public List<string> UsedBy(string id, DateTime now)
    {
        var used = new List<string>();
        if (NormalAll == id)
        {
            used.Add("all");
        }

        used.AddRange(NormalGroups.Where(p => p.Value == id).Select(p => "group:" + p.Key).Order(StringComparer.OrdinalIgnoreCase));
        used.AddRange(NormalComputers.Where(p => p.Value == id).Select(p => "computer:" + p.Key).Order(StringComparer.OrdinalIgnoreCase));
        used.AddRange(_periods.Where(p => p.Schedule == id && p.Until > now).Select(p => "period:" + p.Name));
        return used;
    }

    private ScheduleChange SetNormal(JsonObject request, Func<string, bool> known)
    {
        var scheduleId = Text(request["schedule"]);
        var schedule = scheduleId is null ? null : Find(scheduleId);
        if (scheduleId is not null && schedule is null)
        {
            return Refuse("unknown_schedule", "no such schedule");
        }

        var name = Text(request["name"])?.Trim() ?? "";
        switch (Text(request["scope"]))
        {
            case "all":
                NormalAll = schedule?.Id ?? WeeklySchedule.School;
                Version++;
                return Done($"normal schedule of all computers: {Find(NormalAll)!.Name}", NormalAll);
            case "group" when name.Length is > 0 and <= 60:
                Set(NormalGroups, name, schedule?.Id);
                Version++;
                return Done($"normal schedule of group {name}: {schedule?.Name ?? "as all computers"}", schedule?.Id);
            case "computer" when name.Length is > 0 and <= 64 && known(name):
                Set(NormalComputers, name, schedule?.Id);
                Version++;
                return Done($"normal schedule of {name}: {schedule?.Name ?? "as its group"}", schedule?.Id);
            default:
                return Refuse("target", "all, a group or a known computer");
        }
    }

    private ScheduleChange AddPeriod(JsonObject request, string console, DateTime now, Func<string, bool> known, bool learnNow)
    {
        DropPast(now);
        var name = CleanName(Text(request["name"]) ?? (learnNow ? "Učiť hneď" : null));
        if (name is null)
        {
            return Refuse("name", $"a name needs 1–{MaxName} characters");
        }

        var schedule = learnNow ? _nonstop : Find(Text(request["schedule"]));
        if (schedule is null)
        {
            return Refuse("unknown_schedule", "no such schedule");
        }

        var start = learnNow ? now : ParseTime(request["from"]);
        var end = ParseTime(request["until"]);
        if (start is not { } from || end is not { } until || until <= from || until <= now)
        {
            return Refuse("period_times", "a period needs a start and a later end that is not past");
        }

        from = from < now ? now : from; // started already: from now on
        from = from.AddTicks(-(from.Ticks % TimeSpan.TicksPerSecond));
        if (until - from > TimeSpan.FromDays(MaxPeriodDays))
        {
            return Refuse("period_long", $"a period lasts at most {MaxPeriodDays} days");
        }

        if (from > now.AddDays(MaxAheadDays))
        {
            return Refuse("period_far", $"a period starts at most {MaxAheadDays} days ahead");
        }

        if (_periods.Count >= MaxPeriods)
        {
            return Refuse("too_many_periods", $"at most {MaxPeriods} periods");
        }

        var scope = Text(request["scope"]) ?? "all";
        string? group = null;
        HashSet<string>? computers = null;
        switch (scope)
        {
            case "all":
                break;
            case "group" when Text(request["group"])?.Trim() is { Length: > 0 and <= 60 } g:
                group = g;
                break;
            case "computers" when request["computers"] is JsonArray list && list.Count is > 0 and <= MaxComputers:
                computers = new HashSet<string>(list.Select(Text).OfType<string>().Where(n => n.Length <= 64 && known(n)), StringComparer.OrdinalIgnoreCase);
                if (computers.Count == 0)
                {
                    return Refuse("target", "no known computer was chosen");
                }

                break;
            default:
                return Refuse("target", "all, a group or known computers");
        }

        var period = new SchedulePeriod($"p{_next}", _next, name, schedule.Id, from, until, scope, group, computers, Clip(console, 64), now);
        _next++;
        _periods.Add(period);
        Version++;
        return Done($"{(learnNow ? "learn now" : $"period \"{name}\" ({schedule.Name})")} {Show(from)} – {Show(until)} for {Target(period)}", period.Id);
    }

    private ScheduleChange EndPeriod(JsonObject request, DateTime now, bool delete)
    {
        var index = _periods.FindIndex(p => p.Id == Text(request["id"]));
        if (index < 0)
        {
            return Refuse("unknown_period", "no such period");
        }

        var period = _periods[index];
        if (delete || period.From >= now)
        {
            _periods.RemoveAt(index);
            Version++;
            return Done($"period \"{period.Name}\" ({Target(period)}) {(period.Until <= now ? "removed" : "called off")}", period.Id);
        }

        if (period.Until <= now)
        {
            return Refuse("period_past", "the period is over already");
        }

        _periods[index] = period with { Until = now };
        Version++;
        return Done($"period \"{period.Name}\" ({Target(period)}) ended now", period.Id);
    }

    // ------------------------------------------------------------------ the file and the console's view

    /// <summary>The schedules, normal choices and periods as the console sees them (with the state of each period).</summary>
    public JsonObject ToJson(DateTime now) => new()
    {
        ["now"] = Show(now, TimeFormat),
        ["list"] = new JsonArray([.. Schedules.Select(s => (JsonNode?)s.ToJson())]),
        ["normal"] = NormalJson(),
        ["periods"] = new JsonArray([.. _periods.OrderBy(p => p.From).Select(p => (JsonNode?)PeriodJson(p, now))]),
        ["limits"] = new JsonObject
        {
            ["schedules"] = MaxSchedules,
            ["periods"] = MaxPeriods,
            ["name"] = MaxName,
            ["windows"] = MaxWindowsPerDay,
            ["period_days"] = MaxPeriodDays,
            ["ahead_days"] = MaxAheadDays,
            ["keep_days"] = KeepPastDays,
        },
    };

    private JsonObject NormalJson() => new()
    {
        ["all"] = NormalAll,
        ["groups"] = Map(NormalGroups),
        ["computers"] = Map(NormalComputers),
    };

    private JsonObject PeriodJson(SchedulePeriod p, DateTime? now) => new()
    {
        ["id"] = p.Id,
        ["seq"] = p.Seq,
        ["name"] = p.Name,
        ["schedule"] = p.Schedule,
        ["schedule_name"] = Find(p.Schedule)?.Name,
        ["from"] = Show(p.From, TimeFormat),
        ["until"] = Show(p.Until, TimeFormat),
        ["scope"] = p.Scope,
        ["group"] = p.Group,
        ["computers"] = p.Computers is null ? null : new JsonArray([.. p.Computers.Order(StringComparer.OrdinalIgnoreCase).Select(c => (JsonNode?)c)]),
        ["console"] = p.Console,
        ["created"] = Show(p.Created, TimeFormat),
        ["state"] = now is not { } n ? null : p.Until <= n ? "past" : p.From <= n ? "now" : "future",
    };

    /// <summary>A plan as the console reads it (names with the ids, local times).</summary>
    public static JsonObject PlanJson(SchedulePlan plan) => new()
    {
        ["schedule"] = plan.Schedule.Id,
        ["name"] = plan.Schedule.Name,
        ["period"] = plan.Period?.Id,
        ["period_name"] = plan.Period?.Name,
        ["period_until"] = plan.Period is { } p ? Show(p.Until, TimeFormat) : null,
        ["open"] = plan.Open,
        ["next"] = plan.Next is { } n ? Show(n, TimeFormat) : null,
        ["after"] = plan.After is { } a ? PlanJson(a) : null,
    };

    public void Save(string path)
    {
        var json = new JsonObject
        {
            ["next"] = _next,
            ["schedules"] = new JsonArray([.. _custom.Select(s => (JsonNode?)s.ToJson())]),
            ["normal"] = NormalJson(),
            ["periods"] = new JsonArray([.. _periods.Select(p => (JsonNode?)PeriodJson(p, null))]),
        };
        var temporary = path + ".new";
        File.WriteAllText(temporary, json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        File.Move(temporary, path, overwrite: true);
    }

    /// <summary>The file as it was saved, every part checked again (what is wrong is left out); a missing or broken file: the defaults.</summary>
    public static LabSchedules Load(string path, LabSchedule school)
    {
        var schedules = new LabSchedules(school);
        try
        {
            if (!File.Exists(path) || JsonNode.Parse(File.ReadAllText(path)) is not JsonObject json)
            {
                return schedules;
            }

            schedules._next = Math.Max(1, (json["next"] as JsonValue)?.TryGetValue(out long next) == true ? next : 1);
            foreach (var item in (json["schedules"] as JsonArray ?? []).OfType<JsonObject>())
            {
                if (Text(item["id"]) is { Length: > 1 and <= 16 } id && id[0] == 's' && id[1..].All(char.IsAsciiDigit) && CleanName(Text(item["name"])) is { } name && ParseDays(item["days"]) is { } windows &&
                    schedules._custom.Count + 2 < MaxSchedules && schedules.Find(id) is null &&
                    !schedules.Schedules.Any(s => string.Equals(s.Name, name, StringComparison.OrdinalIgnoreCase)))
                {
                    schedules._custom.Add(new WeeklySchedule(id, name, false, windows));
                }
            }

            var normal = json["normal"] as JsonObject;
            schedules.NormalAll = schedules.Find(Text(normal?["all"]))?.Id ?? WeeklySchedule.School;
            foreach (var (map, key) in new[] { (schedules.NormalGroups, "groups"), (schedules.NormalComputers, "computers") })
            {
                foreach (var (name, value) in normal?[key] as JsonObject ?? [])
                {
                    if (name.Length is > 0 and <= 64 && schedules.Find(Text(value)) is { } s)
                    {
                        map[name] = s.Id;
                    }
                }
            }

            foreach (var item in (json["periods"] as JsonArray ?? []).OfType<JsonObject>())
            {
                var from = ParseTime(item["from"]);
                var until = ParseTime(item["until"]);
                var scope = Text(item["scope"]);
                var computers = item["computers"] is JsonArray list
                    ? new HashSet<string>(list.Select(Text).OfType<string>().Where(n => n.Length is > 0 and <= 64), StringComparer.OrdinalIgnoreCase)
                    : null;
                if (Text(item["id"]) is { Length: > 1 and <= 16 } id && (item["seq"] as JsonValue)?.TryGetValue(out long seq) == true && CleanName(Text(item["name"])) is { } name &&
                    schedules.Find(Text(item["schedule"])) is { } schedule && from is not null && until > from && until - from <= TimeSpan.FromDays(MaxPeriodDays) &&
                    (scope == "all" || (scope == "group" && Text(item["group"]) is { Length: > 0 and <= 60 }) || (scope == "computers" && computers is { Count: > 0 })) &&
                    schedules._periods.Count < MaxPeriods && schedules._periods.All(p => p.Id != id))
                {
                    schedules._periods.Add(new SchedulePeriod(id, seq, name, schedule.Id, from.Value, until.Value, scope!, scope == "group" ? Text(item["group"]) : null,
                        scope == "computers" ? computers : null, Clip(Text(item["console"]) ?? "", 64), ParseTime(item["created"]) ?? from.Value));
                    schedules._next = Math.Max(schedules._next, seq + 1);
                }
            }
        }
        catch (Exception e) when (e is IOException or JsonException or InvalidOperationException or UnauthorizedAccessException or FormatException)
        {
            // a broken file: what was read so far, and the next change writes a good one
        }

        return schedules;
    }

    // ------------------------------------------------------------------ small helpers

    /// <summary>The seven days of windows ([[{from, until}, …] × 7]); null when anything is out of its bounds.</summary>
    public static List<ScheduleWindow>? ParseDays(JsonNode? node)
    {
        if (node is not JsonArray days || days.Count != 7)
        {
            return null;
        }

        var windows = new List<ScheduleWindow>();
        for (var d = 0; d < 7; d++)
        {
            if (days[d] is not JsonArray list || list.Count > MaxWindowsPerDay)
            {
                return null;
            }

            foreach (var item in list)
            {
                if (item is not JsonObject w || ParseClock(Text(w["from"]), allow24: false) is not { } from || ParseClock(Text(w["until"]), allow24: true) is not { } until ||
                    (from == until && from != TimeOnly.MinValue))
                {
                    return null;
                }

                windows.Add(new ScheduleWindow(d, from, until));
            }
        }

        return windows;
    }

    /// <summary>A time of day "HH:mm" (also "H:mm"); "24:00" as the end of the day when allowed (kept as 00:00).</summary>
    public static TimeOnly? ParseClock(string? text, bool allow24)
    {
        if (text is null)
        {
            return null;
        }

        if (allow24 && text.Trim() == "24:00")
        {
            return TimeOnly.MinValue;
        }

        return TimeOnly.TryParseExact(text.Trim(), ["HH:mm", "H:mm"], CultureInfo.InvariantCulture, DateTimeStyles.None, out var time) ? time : null;
    }

    public static string Time(TimeOnly time) => time.ToString("HH:mm", CultureInfo.InvariantCulture);

    private static DateTime? ParseTime(JsonNode? node) =>
        Text(node) is { } text && DateTime.TryParseExact(text, ["yyyy-MM-ddTHH:mm:ss", "yyyy-MM-ddTHH:mm"], CultureInfo.InvariantCulture, DateTimeStyles.None, out var time) ? time : null;

    private static string Show(DateTime time, string format = "yyyy-MM-dd HH:mm") => time.ToString(format, CultureInfo.InvariantCulture);

    private static string? Text(JsonNode? node) => node is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    private static string? CleanName(string? name)
    {
        var clean = name?.Trim();
        return clean is { Length: > 0 and <= MaxName } && !clean.Any(char.IsControl) ? clean : null;
    }

    private static string Clip(string text, int length) => text.Length <= length ? text : text[..length];

    private static void Set(Dictionary<string, string> map, string key, string? value)
    {
        if (value is null)
        {
            map.Remove(key);
        }
        else
        {
            map[key] = value;
        }
    }

    private static JsonObject Map(Dictionary<string, string> map) =>
        new(map.OrderBy(p => p.Key, StringComparer.OrdinalIgnoreCase).Select(p => KeyValuePair.Create(p.Key, (JsonNode?)p.Value)));

    private static string Target(SchedulePeriod p) => p.Scope switch
    {
        "group" => $"group {p.Group}",
        "computers" => string.Join(", ", p.Computers!.Order(StringComparer.OrdinalIgnoreCase)),
        _ => "all computers",
    };

    private static string Describe(WeeklySchedule s)
    {
        string[] days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
        var parts = Enumerable.Range(0, 7).Select(d => (Day: days[d], Windows: s.Windows.Where(w => w.Day == d).OrderBy(w => w.From)
            .Select(w => $"{Time(w.From)}–{(w.Until == TimeOnly.MinValue ? "24:00" : Time(w.Until))}").ToList()))
            .Where(p => p.Windows.Count > 0).Select(p => $"{p.Day} {string.Join(", ", p.Windows)}").ToList();
        return parts.Count == 0 ? "no windows" : string.Join("; ", parts);
    }

    private static ScheduleChange Refuse(string code, string error) => new(false, new JsonObject { ["error"] = error, ["code"] = code }, error);

    private static ScheduleChange Done(string log, string? id) => new(true, new JsonObject { ["ok"] = true, ["id"] = id }, log);
}
