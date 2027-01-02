using System.Globalization;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using Iris.Lab;

namespace Iris.LabConsole;

/// <summary>The schedules in the console's words: the times of the server, what applies now and next, the week of a schedule.</summary>
internal static class ScheduleText
{
    public static readonly string[] Short = ["po", "ut", "st", "št", "pi", "so", "ne"];

    public static readonly string[] Long = ["Pondelok", "Utorok", "Streda", "Štvrtok", "Piatok", "Sobota", "Nedeľa"];

    public static DateTime? Time(JsonNode? node) =>
        Ui.String(node) is { } text && DateTime.TryParseExact(text, ["yyyy-MM-ddTHH:mm:ss", "yyyy-MM-ddTHH:mm"], CultureInfo.InvariantCulture, DateTimeStyles.None, out var time) ? time : null;

    /// <summary>The time of the server at the last news (the schedules count in it), or the console's own.</summary>
    public static DateTime HubNow(ConsoleData data) => Time(data.Snapshot?["schedules"]?["now"]) ?? DateTime.Now;

    public static string Clock(DateTime time) => time.ToString("H:mm", CultureInfo.InvariantCulture);

    /// <summary>"21. 12." – with the year only when it is far (more than half a year away).</summary>
    public static string Date(DateTime time, DateTime now) =>
        Math.Abs((time - now).TotalDays) <= 180 ? $"{time.Day}. {time.Month}." : $"{time.Day}. {time.Month}. {time.Year}";

    /// <summary>
    /// "15:00" today, "zajtra 6:00", "21. 12. 15:00" later (relative to <paramref name="now"/>) – it reads well after
    /// "od", "do", "začne" and "končí" alike.
    /// </summary>
    public static string When(DateTime time, DateTime now, bool relative = true) => (time.Date - now.Date).Days switch
    {
        0 => Clock(time),
        1 when relative => $"zajtra {Clock(time)}",
        _ => $"{Date(time, now)} {Clock(time)}",
    };

    /// <summary>"Vianoce (Nonstop) do 7. 1. 6:00, potom Pracovný týždeň – najbližšie od 15:00", or "Pracovný týždeň – učí sa do 6:00".</summary>
    public static string Plan(JsonObject? plan, DateTime now)
    {
        if (plan is null)
        {
            return "–";
        }

        var name = Ui.String(plan["name"]) ?? "?";
        if (Ui.String(plan["period_name"]) is { } period && Time(plan["period_until"]) is { } until)
        {
            var text = $"{period} ({name}) do {When(until, now)}";
            if (Ui.String(plan["schedule"]) != WeeklySchedule.Nonstop)
            {
                text += $" – {State(plan, now)}";
            }

            if (plan["after"] is JsonObject after)
            {
                var next = Time(after["next"]);
                text += $", potom {Name(after)} – " + (Ui.Bool(after["open"]) == true
                    ? next is { } n ? $"učí sa do {When(n, until, relative: false)}" : "učí sa stále"
                    : next is { } m ? $"najbližšie od {When(m, until, relative: false)}" : "neučí sa");
            }

            return text;
        }

        return $"{name} – {State(plan, now)}";
    }

    /// <summary>"učí sa do 6:00", "neučí sa, učenie od 15:00", "učí sa stále", "neučí sa".</summary>
    public static string State(JsonObject? plan, DateTime now)
    {
        var next = Time(plan?["next"]);
        return Ui.Bool(plan?["open"]) == true
            ? next is { } n ? $"učí sa do {When(n, now)}" : "učí sa stále"
            : next is { } m ? $"neučí sa, učenie od {When(m, now)}" : "neučí sa";
    }

    /// <summary>The next change in a few words: "končí 6:00", "začne pi 15:00", "–".</summary>
    public static string Next(JsonObject? plan, DateTime now) =>
        Time(plan?["next"]) is { } next ? (Ui.Bool(plan?["open"]) == true ? "končí " : "začne ") + When(next, now) : "–";

    /// <summary>The name of a plan, with its period: "Vianoce (Nonstop)" or "Pracovný týždeň".</summary>
    public static string Name(JsonObject? plan) =>
        Ui.String(plan?["period_name"]) is { } period ? $"{period} ({Ui.String(plan?["name"])})" : Ui.String(plan?["name"]) ?? "–";

    // a time of a window as people write it: "6:00", "24:00"
    private static string Short24(string? text) => text == "24:00" ? "24:00" : LabSchedules.ParseClock(text, allow24: false) is { } t ? t.ToString("H:mm", CultureInfo.InvariantCulture) : text ?? "?";

    /// <summary>The windows of one day: "15:00–6:00, 18:00–20:00", "celý deň", "" (none).</summary>
    public static string Day(JsonNode? windows)
    {
        var list = (windows as JsonArray ?? []).OfType<JsonObject>().ToList();
        return list.Count == 1 && Ui.String(list[0]["from"]) == "00:00" && Ui.String(list[0]["until"]) == "24:00"
            ? "celý deň"
            : string.Join(", ", list.Select(w => $"{Short24(Ui.String(w["from"]))}–{Short24(Ui.String(w["until"]))}"));
    }

    /// <summary>A week in short: days in a row with the same windows together – "po–pi 15:00–6:00 · so–ne celý deň".</summary>
    public static string Week(JsonNode? days)
    {
        var texts = Enumerable.Range(0, 7).Select(d => Day((days as JsonArray)?.ElementAtOrDefault(d))).ToList();
        if (texts.All(t => t == "celý deň"))
        {
            return "stále, každý deň celý deň";
        }

        if (texts.All(t => t.Length == 0))
        {
            return "nikdy (žiadne časy)";
        }

        var parts = new List<string>();
        for (var d = 0; d < 7;)
        {
            var end = d;
            while (end + 1 < 7 && texts[end + 1] == texts[d])
            {
                end++;
            }

            if (texts[d].Length > 0)
            {
                parts.Add($"{(end == d ? Short[d] : end == d + 1 ? $"{Short[d]}, {Short[end]}" : $"{Short[d]}–{Short[end]}")} {texts[d]}");
            }

            d = end + 1;
        }

        return string.Join(" · ", parts);
    }

    /// <summary>The windows of a day as typed in the editor; null and a reason when it cannot be read.</summary>
    public static List<(TimeOnly From, TimeOnly Until)>? ParseDay(string text, out string? problem)
    {
        problem = null;
        var clean = text.Trim();
        if (clean.Length == 0 || clean is "-" or "–")
        {
            return [];
        }

        if (clean.Equals("celý deň", StringComparison.OrdinalIgnoreCase) || clean.Equals("cely den", StringComparison.OrdinalIgnoreCase))
        {
            return [(TimeOnly.MinValue, TimeOnly.MinValue)];
        }

        var windows = new List<(TimeOnly From, TimeOnly Until)>();
        foreach (var part in clean.Split(new[] { ',', ';' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var ends = part.Replace('–', '-').Replace('—', '-').Split('-', StringSplitOptions.TrimEntries);
            if (ends.Length != 2 || LabSchedules.ParseClock(ends[0], allow24: false) is not { } from || LabSchedules.ParseClock(ends[1], allow24: true) is not { } until)
            {
                problem = $"„{part}“ nie je čas od–do (napr. 15:00–6:00)";
                return null;
            }

            if (from == until && from != TimeOnly.MinValue)
            {
                problem = $"„{part}“ začína aj končí v rovnakom čase";
                return null;
            }

            windows.Add((from, until));
        }

        if (windows.Count > LabSchedules.MaxWindowsPerDay)
        {
            problem = $"najviac {LabSchedules.MaxWindowsPerDay} úsekov za deň";
            return null;
        }

        return windows;
    }

    /// <summary>A date as typed ("21. 12. 2026", "21.12.", "21. 12."): without a year the next such day.</summary>
    public static DateTime? ParseDate(string text, DateTime now)
    {
        var clean = text.Replace(" ", "", StringComparison.Ordinal).TrimEnd('.');
        if (DateTime.TryParseExact(clean, ["d.M.yyyy"], CultureInfo.InvariantCulture, DateTimeStyles.None, out var full))
        {
            return full.Date;
        }

        if (DateTime.TryParseExact($"{clean}.{now.Year}", ["d.M.yyyy"], CultureInfo.InvariantCulture, DateTimeStyles.None, out var day))
        {
            return day.Date < now.Date ? day.Date.AddYears(1) : day.Date;
        }

        return null;
    }

    /// <summary>A date and a time of day typed apart ("24:00" = the end of the day).</summary>
    public static DateTime? ParseMoment(string date, string time, DateTime now) =>
        ParseDate(date, now) is { } day && LabSchedules.ParseClock(time, allow24: true) is { } clock
            ? time.Trim() == "24:00" ? day.AddDays(1) : day + clock.ToTimeSpan()
            : null;

    public static string Computers(int count) => count == 1 ? "počítač" : count is >= 2 and <= 4 ? "počítače" : "počítačov";
}

/// <summary>
/// Rozvrhy učenia: what applies now and next (for all, every group and the computers with their own), "Učiť hneď do…",
/// the periods of the calendar (holidays …), the normal schedule of all, of a group or of a computer, and the weekly
/// schedules themselves. Everything is kept and checked on the server (from 0.6.1); an older server is told to update.
/// </summary>
public sealed class SchedulesPage : ConsolePage
{
    /// <summary>The first hub with the schedules.</summary>
    public const string FirstVersion = "0.6.1";

    private readonly StackPanel _root = new() { Margin = new Thickness(4) };
    private readonly Border _learnHost = new();
    private readonly Border _periodsHost = new();
    private readonly Border _normalHost = new();
    private readonly Border _listHost = new();

    // learn now
    private string _learnWho = "all";
    private string _learnUntil = "morning";
    private readonly ComboBox _learnGroup = Combo();
    private readonly HashSet<string> _learnPicked = new(StringComparer.OrdinalIgnoreCase);
    private readonly TextBox _learnDate = Box(130);
    private readonly TextBox _learnTime = Box(90);

    // a new period
    private readonly TextBox _periodName = new() { MinWidth = 280, MaxLength = LabSchedules.MaxName };
    private readonly ComboBox _periodSchedule = Combo();
    private readonly TextBox _fromDate = Box(130);
    private readonly TextBox _fromTime = Box(90);
    private readonly TextBox _untilDate = Box(130);
    private readonly TextBox _untilTime = Box(90);
    private string _periodWho = "all";
    private readonly ComboBox _periodGroup = Combo();
    private readonly HashSet<string> _periodPicked = new(StringComparer.OrdinalIgnoreCase);

    // the normal schedule of one computer
    private readonly ComboBox _ownComputer = Combo();
    private readonly ComboBox _ownSchedule = Combo();

    // the editor of a schedule: null closed, "" a new one, else the id
    private string? _editing;
    private readonly TextBox _editName = new() { MinWidth = 280, MaxLength = LabSchedules.MaxName };
    private readonly TextBox[] _editDays = [.. Enumerable.Range(0, 7).Select(_ => new TextBox { MinWidth = 380 })];

    private ConsoleData? _last;
    private bool _force;
    private bool _prefilled;
    private string? _note;
    private string? _noteAt;
    private bool _noteBad;

    public SchedulesPage() => Content = Scroll(_root);

    public override string Heading => "Rozvrhy učenia";

    public override void Show(ConsoleData data)
    {
        _last = data;
        _root.Children.Clear();
        if (ErrorNote(data) is { } error)
        {
            _root.Children.Add(error);
        }

        if (data.Snapshot is null)
        {
            return;
        }

        if (data.Snapshot["schedules"] is not JsonObject schedules)
        {
            _root.Children.Add(Ui.Card(Old(data)));
            return;
        }

        var now = ScheduleText.HubNow(data);
        Prefill(now);
        _root.Children.Add(Ui.Card(Now(data, schedules, now)));
        Host(_learnHost, () => LearnNow(data, now));
        Host(_periodsHost, () => Periods(data, schedules, now));
        Host(_normalHost, () => Normal(data, schedules, now));
        Host(_listHost, () => List(data, schedules, now));
        _force = false;
    }

    /// <summary>The self-test: the editor of a schedule open (for its picture).</summary>
    public void Edit(string id)
    {
        if (_last?.Snapshot?["schedules"]?["list"] is JsonArray list && list.OfType<JsonObject>().FirstOrDefault(s => Ui.String(s["id"]) == id) is { } schedule)
        {
            Open(schedule);
            Redraw();
        }
    }

    /// <summary>The self-test: the page scrolled to the periods ("periods") or to its end ("end"), for a picture.</summary>
    public void Reveal(string part)
    {
        if (part == "periods")
        {
            _periodsHost.BringIntoView();
        }
        else if (Content is ScrollViewer scroll)
        {
            scroll.ScrollToEnd();
        }
    }

    // a part with fields is built anew only while the mouse and the keyboard are elsewhere (or after a click in it)
    private void Host(Border host, Func<UIElement> build)
    {
        if (host.Child is null || _force || !(host.IsMouseOver || host.IsKeyboardFocusWithin))
        {
            host.Child = Ui.Card(build());
        }

        Detach(host);
        _root.Children.Add(host);
    }

    private void Redraw()
    {
        _force = true;
        if (_last is not null)
        {
            Show(_last);
        }
    }

    private void Prefill(DateTime now)
    {
        if (_prefilled)
        {
            return;
        }

        _prefilled = true;
        var tomorrow = now.Date.AddDays(1);
        _learnDate.Text = ScheduleText.Date(tomorrow, now);
        _learnTime.Text = "6:00";
        _fromDate.Text = ScheduleText.Date(now.Date, now);
        _fromTime.Text = "15:00";
        _untilDate.Text = ScheduleText.Date(now.Date.AddDays(7), now);
        _untilTime.Text = "6:00";
    }

    // an older server: no schedules yet
    private StackPanel Old(ConsoleData data)
    {
        var hub = Ui.String(data.Snapshot?["hub_version"]) ?? "?";
        var schedule = data.Snapshot?["schedule"];
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading($"Server je starší (verzia {hub}) – aktualizujte ho", $"rozvrhy učenia, obdobia a „Učiť hneď do…“ vie server od verzie {FirstVersion}"));
        panel.Children.Add(Ui.Text($"Kým sa server neaktualizuje, počítače sa učia podľa jeho časov: od {schedule?["from"]} do {schedule?["until"]}" +
                                   (Ui.Bool(schedule?["weekends"]) == true ? ", cez víkend celý deň." : "."), 13, brush: "TextMuted"));
        var buttons = new WrapPanel { Margin = new Thickness(0, 10, 0, 0) };
        buttons.Children.Add(Ui.Button("Aktualizovať server…", () => _ = Actions?.UpdateServer(), primary: true));
        panel.Children.Add(buttons);
        return panel;
    }

    // what applies now: for all, for every group, and the computers that go their own way
    private static StackPanel Now(ConsoleData data, JsonObject schedules, DateTime now)
    {
        var all = schedules["all"] as JsonObject;
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading("Teraz: " + ScheduleText.Plan(all, now),
            $"časy servera ({ScheduleText.When(now, now)}) · každý počítač sa učí podľa svojho rozvrhu – obdobia, vlastného, skupiny alebo všetkých"));
        var grid = Table(["Skupina", "Rozvrh", "Teraz", "Ďalšia zmena"]);
        var row = 1;
        foreach (var (group, computers) in data.Groups)
        {
            var plan = group.Length == 0 ? all : schedules["groups"]?[group] as JsonObject ?? all;
            AddRow(grid, row++,
                Ui.Text(group.Length == 0 ? $"bez skupiny ({computers.Count})" : $"{group} ({computers.Count})", 13.5, bold: true),
                Ui.Text(ScheduleText.Name(plan), 13.5),
                OpenBadge(plan),
                Ui.Text(ScheduleText.Next(plan, now), 13.5, brush: "TextMuted"));
        }

        if (row > 1)
        {
            panel.Children.Add(grid);
        }

        // the computers whose plan is not their group's (their own schedule, or a period only for them)
        var own = new List<(JsonObject Agent, JsonObject Plan)>();
        foreach (var agent in data.Agents)
        {
            var group = Ui.String(agent["group"]) ?? "";
            var groupPlan = group.Length == 0 ? all : schedules["groups"]?[group] as JsonObject ?? all;
            if (agent["plan"] is JsonObject plan && (Ui.String(plan["schedule"]) != Ui.String(groupPlan?["schedule"]) || Ui.String(plan["period"]) != Ui.String(groupPlan?["period"])))
            {
                own.Add((agent, plan));
            }
        }

        if (own.Count > 0)
        {
            var caption = Ui.Caption("Počítače s vlastným rozvrhom alebo obdobím");
            caption.Margin = new Thickness(0, 12, 0, 4);
            panel.Children.Add(caption);
            var list = Table(["Počítač", "Rozvrh", "Teraz", "Ďalšia zmena"]);
            var r = 1;
            foreach (var (agent, plan) in own.OrderBy(o => Ui.Name(o.Agent), StringComparer.OrdinalIgnoreCase))
            {
                AddRow(list, r++, Ui.Text(Ui.Name(agent), 13.5, bold: true), Ui.Text(ScheduleText.Name(plan), 13.5), OpenBadge(plan), Ui.Text(ScheduleText.Next(plan, now), 13.5, brush: "TextMuted"));
            }

            panel.Children.Add(list);
        }

        return panel;
    }

    // ------------------------------------------------------------------ learn now

    private StackPanel LearnNow(ConsoleData data, DateTime now)
    {
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading("Učiť hneď do…", "počítače sa začnú učiť hneď, aj mimo rozvrhu, a do zvoleného času sa učia nonstop; vypnuté server zobudí a na konci ich zasa vypne"));
        panel.Children.Add(Ui.Caption("Do kedy"));
        var until = Ui.Segments("learn-until", [("1", "1 hodinu"), ("3", "3 hodiny"), ("morning", "do rána 6:00"), ("custom", "do iného času")], _learnUntil, key =>
        {
            _learnUntil = key;
            Redraw();
        });
        until.Margin = new Thickness(0, 4, 0, 8);
        panel.Children.Add(until);
        if (_learnUntil == "custom")
        {
            panel.Children.Add(Fields(("dátum", _learnDate), ("čas", _learnTime)));
        }

        panel.Children.Add(Ui.Caption("Počítače"));
        panel.Children.Add(Who(data, "learn-who", _learnWho, key => _learnWho = key, _learnGroup, _learnPicked));
        var buttons = new WrapPanel { Margin = new Thickness(0, 8, 0, 0) };
        buttons.Children.Add(Ui.Button("Učiť hneď", () => _ = StartLearning(data), primary: true));
        var end = LearnUntil(now, out _);
        var hint = Ui.Text(end is { } e ? $"učiť sa budú do {ScheduleText.When(e, now)}" : "zadajte dátum a čas (napr. 23. 12. a 6:00)", 12.5, brush: "TextMuted");
        hint.VerticalAlignment = VerticalAlignment.Center;
        hint.Margin = new Thickness(6, 0, 0, 8);
        buttons.Children.Add(hint);
        panel.Children.Add(buttons);
        AddNote(panel, "learn");
        panel.Children.Add(Ui.Text("Krátky test so zvolenou záťažou ostáva na stránke Testovací režim. „Učiť hneď“, ktoré beží, sa dá ukončiť v zozname období.", 12, brush: "TextMuted"));
        return panel;
    }

    private DateTime? LearnUntil(DateTime now, out string? problem)
    {
        problem = null;
        switch (_learnUntil)
        {
            case "1":
                return now.AddHours(1);
            case "3":
                return now.AddHours(3);
            case "morning":
                return now.Hour < 6 ? now.Date.AddHours(6) : now.Date.AddDays(1).AddHours(6);
            default:
                var end = ScheduleText.ParseMoment(_learnDate.Text, _learnTime.Text, now);
                problem = end is null ? "Dátum alebo čas sa nedá prečítať (napr. 23. 12. a 6:00)." : end <= now ? "Ten čas už bol." : null;
                return problem is null ? end : null;
        }
    }

    private async Task StartLearning(ConsoleData data)
    {
        var now = ScheduleText.HubNow(data);
        if (LearnUntil(now, out var problem) is not { } until)
        {
            Say("learn", problem ?? "Zvoľte, do kedy.", bad: true);
            return;
        }

        if (Target(data, _learnWho, _learnGroup, _learnPicked) is not { } target)
        {
            Say("learn", "Vyberte skupinu alebo aspoň jeden počítač.", bad: true);
            return;
        }

        if (MessageBox.Show($"{target.Text} sa začne učiť hneď a bude sa učiť do {ScheduleText.When(until, now)} – aj keď pri počítačoch sedia žiaci. Vypnuté počítače server zobudí.\n\nUčiť hneď?",
                "IRIS – výpočtová sieť", MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
        {
            return;
        }

        await Send(ScheduleRequests.LearnNow(until, target.Group, target.Computers), "learn", $"Učenie beží do {ScheduleText.When(until, now)} – prvé kolo sa začne do pár sekúnd.");
    }

    // ------------------------------------------------------------------ periods

    private StackPanel Periods(ConsoleData data, JsonObject schedules, DateTime now)
    {
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading("Obdobia", "od – do platí iný rozvrh namiesto bežného (napr. prázdniny); po konci sa počítače vrátia k bežnému rozvrhu samy"));
        var periods = (schedules["periods"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        if (periods.Count == 0)
        {
            panel.Children.Add(Ui.Text("Žiadne obdobie nie je naplánované.", 13, brush: "TextMuted"));
        }

        foreach (var period in periods)
        {
            var state = Ui.String(period["state"]);
            var id = Ui.String(period["id"]) ?? "";
            var name = Ui.String(period["name"]) ?? "?";
            var line = new DockPanel { Margin = new Thickness(0, 4, 0, 4), Opacity = state == "past" ? 0.55 : 1 };
            var badge = state switch
            {
                "now" => Ui.Badge("beží", "Mint", "MintDeep"),
                "future" => Ui.Badge("plánované", "Sky", "SkyDeep"),
                _ => Ui.Badge("skončilo", "SurfaceAlt", "TextMuted"),
            };
            var place = new Border { Width = 104, Child = badge, VerticalAlignment = VerticalAlignment.Center };
            DockPanel.SetDock(place, Dock.Left);
            line.Children.Add(place);
            var button = state switch
            {
                "now" => Ui.Small("Ukončiť teraz", () => _ = Ask(ScheduleRequests.EndPeriod(id), "periods", $"Ukončiť obdobie „{name}“ teraz? Počítače sa vrátia k bežnému rozvrhu.", $"Obdobie „{name}“ skončilo."), danger: true),
                "future" => Ui.Small("Zrušiť", () => _ = Ask(ScheduleRequests.EndPeriod(id), "periods", $"Zrušiť plánované obdobie „{name}“?", $"Obdobie „{name}“ je zrušené.")),
                _ => Ui.Small("Odstrániť", () => _ = Send(ScheduleRequests.DeletePeriod(id), "periods", $"Obdobie „{name}“ je odstránené.")),
            };
            button.VerticalAlignment = VerticalAlignment.Center;
            DockPanel.SetDock(button, Dock.Right);
            line.Children.Add(button);
            var text = new StackPanel();
            text.Children.Add(Ui.Text($"{name} · {Ui.String(period["schedule_name"]) ?? "?"}", 14, bold: true));
            var from = ScheduleText.Time(period["from"]);
            var until = ScheduleText.Time(period["until"]);
            var range = from is { } f && until is { } u ? $"{ScheduleText.Date(f, now)} {ScheduleText.Clock(f)} – {ScheduleText.Date(u, now)} {ScheduleText.Clock(u)}" : "?";
            text.Children.Add(Ui.Text($"{range} · {TargetText(data, period)}" + (Ui.String(period["console"]) is { Length: > 0 } console ? $" · zadala konzola {console}" : ""), 12.5, brush: "TextMuted"));
            line.Children.Add(text);
            panel.Children.Add(line);
        }

        var caption = Ui.Caption("Nové obdobie");
        caption.Margin = new Thickness(0, 14, 0, 4);
        panel.Children.Add(caption);
        Fill(_periodSchedule, Schedules(schedules), Chosen(_periodSchedule) ?? WeeklySchedule.Nonstop);
        panel.Children.Add(Fields(("názov", _periodName), ("rozvrh", _periodSchedule)));
        panel.Children.Add(Fields(("od – dátum", _fromDate), ("čas", _fromTime), ("do – dátum", _untilDate), ("čas", _untilTime)));
        panel.Children.Add(Ui.Caption("Pre"));
        panel.Children.Add(Who(data, "period-who", _periodWho, key => _periodWho = key, _periodGroup, _periodPicked));
        var buttons = new WrapPanel { Margin = new Thickness(0, 8, 0, 0) };
        buttons.Children.Add(Ui.Button("Pridať obdobie", () => _ = AddPeriod(data), primary: true));
        panel.Children.Add(buttons);
        AddNote(panel, "periods");
        panel.Children.Add(Ui.Text($"Napríklad Vianoce: od 21. 12. 15:00 do 7. 1. 6:00 s rozvrhom Nonstop. Každé obdobie musí mať koniec (najviac {LabSchedules.MaxPeriodDays} dní); " +
                                   "skončené ostanú týždeň v zozname. Ak sa obdobia prekrývajú, platí to s užším cieľom (počítač, potom skupina, potom všetky), pri rovnakom cieli novšie.", 12, brush: "TextMuted"));
        return panel;
    }

    private async Task AddPeriod(ConsoleData data)
    {
        var now = ScheduleText.HubNow(data);
        var name = _periodName.Text.Trim();
        var from = ScheduleText.ParseMoment(_fromDate.Text, _fromTime.Text, now);
        var until = ScheduleText.ParseMoment(_untilDate.Text, _untilTime.Text, now);
        var problem = name.Length == 0 ? "Zadajte názov obdobia (napr. Vianoce)."
            : Chosen(_periodSchedule) is null ? "Zvoľte rozvrh."
            : from is null || until is null ? "Začiatok alebo koniec sa nedá prečítať (dátum napr. 21. 12. 2026, čas napr. 15:00)."
            : until <= from ? "Koniec musí byť po začiatku."
            : until <= now ? "Koniec už bol."
            : until - from > TimeSpan.FromDays(LabSchedules.MaxPeriodDays) ? $"Obdobie môže trvať najviac {LabSchedules.MaxPeriodDays} dní."
            : null;
        if (problem is not null)
        {
            Say("periods", problem, bad: true);
            return;
        }

        if (Target(data, _periodWho, _periodGroup, _periodPicked) is not { } target)
        {
            Say("periods", "Vyberte skupinu alebo aspoň jeden počítač.", bad: true);
            return;
        }

        await Send(ScheduleRequests.AddPeriod(name, Chosen(_periodSchedule)!, from!.Value, until!.Value, target.Group, target.Computers), "periods",
            $"Obdobie „{name}“ je pridané ({ScheduleText.When(from.Value, now)} – {ScheduleText.When(until.Value, now)}).", () => _periodName.Text = "");
    }

    // ------------------------------------------------------------------ the normal schedule

    private StackPanel Normal(ConsoleData data, JsonObject schedules, DateTime now)
    {
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading("Bežný rozvrh", "platí, keď nebeží žiadne obdobie: pre všetky počítače, inak pre skupinu alebo pre jeden počítač – užší vyhráva"));
        var list = Schedules(schedules);
        var normal = schedules["normal"] as JsonObject;
        var allId = Ui.String(normal?["all"]) ?? WeeklySchedule.School;
        var allName = list.Where(s => s.Id == allId).Select(s => s.Text).FirstOrDefault() ?? "?";
        panel.Children.Add(Choice("Všetky počítače", "kde skupina ani počítač nemá vlastný", list.Select(s => ((string?)s.Id, s.Text)), allId, id => _ = SetNormal("all", null, id ?? WeeklySchedule.School, "všetky počítače")));

        var groups = data.Groups.Select(g => g.Group).Where(g => g.Length > 0)
            .Concat((normal?["groups"] as JsonObject ?? []).Select(p => p.Key)).Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase);
        foreach (var group in groups)
        {
            var count = data.Groups.Where(g => string.Equals(g.Group, group, StringComparison.OrdinalIgnoreCase)).Sum(g => g.Computers.Count);
            panel.Children.Add(Choice($"Skupina {group}", $"{count} {ScheduleText.Computers(count)}", [(null, $"ako všetky ({allName})"), .. list.Select(s => ((string?)s.Id, s.Text))],
                Ui.String(normal?["groups"]?[group]), id => _ = SetNormal("group", group, id, $"skupina {group}")));
        }

        // the computers with their own normal schedule, and a way to give one its own
        foreach (var (computer, value) in normal?["computers"] as JsonObject ?? [])
        {
            var agent = data.Agent(computer);
            var label = agent is null ? computer : Ui.Name(agent);
            panel.Children.Add(Choice($"Počítač {label}", agent is null ? "nie je v zozname" : $"skupina {(Ui.String(agent["group"]) is { Length: > 0 } g ? g : "žiadna")}",
                [(null, "ako jeho skupina"), .. list.Select(s => ((string?)s.Id, s.Text))], Ui.String(value), id => _ = SetNormal("computer", computer, id, $"počítač {label}")));
        }

        var caption = Ui.Caption("Vlastný bežný rozvrh pre jeden počítač");
        caption.Margin = new Thickness(0, 12, 0, 4);
        panel.Children.Add(caption);
        var free = data.Agents.Where(a => normal?["computers"]?[Ui.String(a["name"]) ?? ""] is null)
            .Select(a => (Ui.String(a["name"]) ?? "?", Ui.Name(a))).OrderBy(a => a.Item2, StringComparer.OrdinalIgnoreCase).ToList();
        Fill(_ownComputer, free, Chosen(_ownComputer));
        Fill(_ownSchedule, list, Chosen(_ownSchedule) ?? WeeklySchedule.School);
        var own = new WrapPanel();
        Detach(_ownComputer);
        Detach(_ownSchedule);
        own.Children.Add(_ownComputer);
        own.Children.Add(_ownSchedule);
        var set = Ui.Small("Nastaviť", () =>
        {
            if (Chosen(_ownComputer) is { } computer && Chosen(_ownSchedule) is { } id)
            {
                _ = SetNormal("computer", computer, id, $"počítač {(data.Agent(computer) is { } a ? Ui.Name(a) : computer)}");
            }
        }, primary: true);
        set.VerticalAlignment = VerticalAlignment.Center;
        set.IsEnabled = free.Count > 0;
        own.Children.Add(set);
        panel.Children.Add(own);
        AddNote(panel, "normal");
        return panel;
    }

    private async Task SetNormal(string scope, string? name, string? id, string who)
    {
        if (id == WeeklySchedule.Nonstop && MessageBox.Show(
                "Nonstop ako bežný rozvrh znamená, že sa počítače budú učiť stále – aj cez vyučovanie, keď pri nich sedia žiaci.\n\n" +
                "Ak sa majú učiť nonstop len určitý čas (napr. cez prázdniny), pridajte radšej obdobie: po jeho konci sa vrátia k bežnému rozvrhu samy.\n\n" +
                "Napriek tomu nastaviť Nonstop ako bežný rozvrh?", "IRIS – výpočtová sieť", MessageBoxButton.YesNo, MessageBoxImage.Warning) != MessageBoxResult.Yes)
        {
            Redraw(); // the choice goes back
            return;
        }

        await Send(ScheduleRequests.Normal(scope, name, id), "normal", id is null ? $"{Capital(who)}: bežný rozvrh sa berie zhora." : $"{Capital(who)}: bežný rozvrh uložený.");
    }

    // ------------------------------------------------------------------ the schedules

    private StackPanel List(ConsoleData data, JsonObject schedules, DateTime now)
    {
        var panel = new StackPanel();
        panel.Children.Add(Ui.Heading("Rozvrhy", "týždne s časmi učenia (časy servera; cez polnoc pokračuje úsek do ďalšieho dňa); Pracovný týždeň a Nonstop sú vstavané"));
        var list = (schedules["list"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        foreach (var schedule in list)
        {
            var id = Ui.String(schedule["id"]) ?? "";
            var name = Ui.String(schedule["name"]) ?? "?";
            var builtIn = Ui.Bool(schedule["builtin"]) == true;
            var line = new DockPanel { Margin = new Thickness(0, 4, 0, 6) };
            var buttons = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            if (!builtIn)
            {
                buttons.Children.Add(Ui.Small("Upraviť", () =>
                {
                    Open(schedule);
                    Redraw();
                }));
                buttons.Children.Add(Ui.Small("Odstrániť", () => _ = Delete(data, schedules, id, name), danger: true));
            }

            DockPanel.SetDock(buttons, Dock.Right);
            line.Children.Add(buttons);
            var text = new StackPanel();
            var title = new WrapPanel();
            title.Children.Add(Ui.Text(name, 14, bold: true));
            if (builtIn)
            {
                var badge = Ui.Badge("vstavaný", "SurfaceAlt", "TextMuted");
                badge.Margin = new Thickness(8, 0, 0, 0);
                title.Children.Add(badge);
            }

            text.Children.Add(title);
            text.Children.Add(Ui.Text(ScheduleText.Week(schedule["days"]), 12.5, brush: "TextMuted"));
            if (Used(data, schedules, id, now) is { Count: > 0 } used)
            {
                text.Children.Add(Ui.Text("používa sa: " + string.Join(", ", used), 12, brush: "TextMuted"));
            }

            line.Children.Add(text);
            panel.Children.Add(line);
        }

        if (_editing is not null)
        {
            panel.Children.Add(Editor());
        }
        else
        {
            var add = Ui.Button("Nový rozvrh", () =>
            {
                // a new one starts as a copy of Pracovný týždeň
                Open(list.FirstOrDefault(s => Ui.String(s["id"]) == WeeklySchedule.School), asNew: true);
                Redraw();
            });
            add.IsEnabled = list.Count < LabSchedules.MaxSchedules;
            add.Margin = new Thickness(0, 10, 8, 8);
            panel.Children.Add(add);
        }

        AddNote(panel, "list");
        return panel;
    }

    private void Open(JsonObject? schedule, bool asNew = false)
    {
        _editing = asNew ? "" : Ui.String(schedule?["id"]) ?? "";
        _editName.Text = asNew ? "" : Ui.String(schedule?["name"]) ?? "";
        for (var d = 0; d < 7; d++)
        {
            _editDays[d].Text = ScheduleText.Day((schedule?["days"] as JsonArray)?.ElementAtOrDefault(d));
        }
    }

    private Border Editor()
    {
        var box = new Border { CornerRadius = new CornerRadius(12), Padding = new Thickness(14, 10, 14, 10), Margin = new Thickness(0, 10, 0, 6) };
        box.SetResourceReference(Border.BackgroundProperty, "SurfaceAlt");
        var panel = new StackPanel();
        panel.Children.Add(Ui.Text(_editing == "" ? "Nový rozvrh" : "Upraviť rozvrh", 15, bold: true));
        panel.Children.Add(Fields(("názov", _editName)));
        for (var d = 0; d < 7; d++)
        {
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            var day = Ui.Text(ScheduleText.Long[d], 13.5, bold: true);
            day.Width = 100;
            day.VerticalAlignment = VerticalAlignment.Center;
            DockPanel.SetDock(day, Dock.Left);
            row.Children.Add(day);
            Detach(_editDays[d]);
            row.Children.Add(_editDays[d]);
            panel.Children.Add(row);
        }

        var hint = Ui.Text("Úseky od–do oddeľte čiarkou, napr. „15:00–6:00, 18:00–20:00“ (úsek cez polnoc pokračuje do rána ďalšieho dňa); „celý deň“ = 0:00–24:00; prázdne = v ten deň sa neučí.", 12, brush: "TextMuted");
        hint.Margin = new Thickness(0, 6, 0, 8);
        panel.Children.Add(hint);
        var buttons = new WrapPanel();
        buttons.Children.Add(Ui.Button("Uložiť rozvrh", () => _ = SaveSchedule(), primary: true));
        buttons.Children.Add(Ui.Button("Zrušiť", () =>
        {
            _editing = null;
            _note = null;
            Redraw();
        }));
        panel.Children.Add(buttons);
        box.Child = panel;
        return box;
    }

    private async Task SaveSchedule()
    {
        var name = _editName.Text.Trim();
        if (name.Length == 0)
        {
            Say("list", "Zadajte názov rozvrhu.", bad: true);
            return;
        }

        var windows = new List<ScheduleWindow>();
        for (var d = 0; d < 7; d++)
        {
            if (ScheduleText.ParseDay(_editDays[d].Text, out var problem) is not { } day)
            {
                Say("list", $"{ScheduleText.Long[d]}: {problem}.", bad: true);
                return;
            }

            windows.AddRange(day.Select(w => new ScheduleWindow(d, w.From, w.Until)));
        }

        await Send(ScheduleRequests.SaveSchedule(_editing is { Length: > 0 } id ? id : null, name, windows), "list", $"Rozvrh „{name}“ je uložený.", () => _editing = null);
    }

    private async Task Delete(ConsoleData data, JsonObject schedules, string id, string name)
    {
        if (Used(data, schedules, id, ScheduleText.HubNow(data)) is { Count: > 0 } used)
        {
            Say("list", $"Rozvrh „{name}“ sa používa ({string.Join(", ", used)}) – najprv tam zvoľte iný.", bad: true);
            return;
        }

        await Ask(ScheduleRequests.DeleteSchedule(id), "list", $"Odstrániť rozvrh „{name}“?", $"Rozvrh „{name}“ je odstránený.");
    }

    // where a schedule is used, in words (the server checks it again)
    private static List<string> Used(ConsoleData data, JsonObject schedules, string id, DateTime now)
    {
        var used = new List<string>();
        var normal = schedules["normal"] as JsonObject;
        if (Ui.String(normal?["all"]) == id)
        {
            used.Add("všetky počítače");
        }

        used.AddRange((normal?["groups"] as JsonObject ?? []).Where(p => Ui.String(p.Value) == id).Select(p => $"skupina {p.Key}"));
        used.AddRange((normal?["computers"] as JsonObject ?? []).Where(p => Ui.String(p.Value) == id).Select(p => $"počítač {(data.Agent(p.Key) is { } a ? Ui.Name(a) : p.Key)}"));
        used.AddRange((schedules["periods"] as JsonArray ?? []).OfType<JsonObject>().Where(p => Ui.String(p["schedule"]) == id && Ui.String(p["state"]) != "past")
            .Select(p => $"obdobie {Ui.String(p["name"])}"));
        return used;
    }

    // ------------------------------------------------------------------ talking to the server

    private async Task Ask(JsonObject change, string where, string question, string done)
    {
        if (MessageBox.Show(question, "IRIS – výpočtová sieť", MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes)
        {
            await Send(change, where, done);
        }
    }

    private async Task Send(JsonObject change, string where, string done, Action? after = null)
    {
        if (Actions is null)
        {
            return;
        }

        var answer = await Actions.Schedules(change);
        if (answer is null)
        {
            Say(where, "Server nie je pripojený – zmena sa neuložila.", bad: true);
        }
        else if (Ui.Bool(answer["ok"]) == true)
        {
            after?.Invoke();
            Say(where, Ui.String(answer["warning"]) is null ? done : done + " (Server ju však nevedel zapísať na disk – pozrite jeho záznam.)", bad: false);
        }
        else
        {
            Say(where, Refusal(answer), bad: true);
        }
    }

    // why the server did not take a change, in the console's words
    private static string Refusal(JsonObject answer) => Ui.String(answer["code"]) switch
    {
        "name" => $"Názov musí mať 1 až {LabSchedules.MaxName} znakov.",
        "name_taken" => "Rozvrh s týmto názvom už existuje.",
        "too_many" => $"Rozvrhov môže byť najviac {LabSchedules.MaxSchedules}.",
        "times" => $"Časy nie sú v poriadku: v každom dni najviac {LabSchedules.MaxWindowsPerDay} úsekov od–do, 0:00–24:00 = celý deň.",
        "builtin" => "Vstavaný rozvrh sa nedá meniť ani odstrániť.",
        "unknown_schedule" => "Taký rozvrh server nepozná (možno ho medzitým niekto odstránil).",
        "in_use" => "Rozvrh sa používa (" + string.Join(", ", (answer["used"] as JsonArray ?? []).Select(u => Ui.String(u) ?? "").Select(u => u switch
        {
            "all" => "všetky počítače",
            _ when u.StartsWith("group:", StringComparison.Ordinal) => "skupina " + u[6..],
            _ when u.StartsWith("computer:", StringComparison.Ordinal) => "počítač " + u[9..],
            _ when u.StartsWith("period:", StringComparison.Ordinal) => "obdobie " + u[7..],
            _ => u,
        })) + ") – najprv tam zvoľte iný.",
        "target" => "Vyberte všetky počítače, skupinu alebo aspoň jeden známy počítač.",
        "period_times" => "Obdobie potrebuje začiatok a neskorší koniec, ktorý ešte nebol.",
        "period_long" => $"Obdobie môže trvať najviac {LabSchedules.MaxPeriodDays} dní.",
        "period_far" => "Obdobie môže začať najneskôr o rok.",
        "too_many_periods" => $"Období môže byť najviac {LabSchedules.MaxPeriods} (skončené sa po týždni zmažú samy).",
        "unknown_period" => "Také obdobie už na serveri nie je.",
        "period_past" => "Obdobie už skončilo.",
        _ => $"Server zmenu neprijal: {Ui.String(answer["error"]) ?? "?"}",
    };

    private void Say(string where, string text, bool bad)
    {
        (_note, _noteAt, _noteBad) = (text, where, bad);
        Redraw();
    }

    private void AddNote(Panel panel, string where)
    {
        if (_note is not null && _noteAt == where)
        {
            var note = Ui.Text(_note, 13, bold: true, brush: _noteBad ? "Danger" : "Accent");
            note.Margin = new Thickness(0, 2, 0, 8);
            panel.Children.Add(note);
        }
    }

    // ------------------------------------------------------------------ small pieces

    // which computers: all, a group, or chosen by hand (also the ones that are off – they are woken)
    private StackPanel Who(ConsoleData data, string group, string chosen, Action<string> choose, ComboBox groups, HashSet<string> picked)
    {
        var panel = new StackPanel();
        var segments = Ui.Segments(group, [("all", "Všetky"), ("group", "Skupina"), ("picked", "Vybrané")], chosen, key =>
        {
            choose(key);
            Redraw();
        });
        segments.Margin = new Thickness(0, 4, 0, 8);
        panel.Children.Add(segments);
        if (chosen == "group")
        {
            Fill(groups, data.Groups.Where(g => g.Group.Length > 0).Select(g => (g.Group, $"{g.Group} ({g.Computers.Count})")), Chosen(groups));
            Detach(groups);
            groups.HorizontalAlignment = HorizontalAlignment.Left;
            groups.Margin = new Thickness(0, 0, 0, 8);
            panel.Children.Add(groups);
        }
        else if (chosen == "picked")
        {
            var list = new WrapPanel { Margin = new Thickness(0, 0, 0, 8) };
            foreach (var agent in data.Agents.OrderBy(a => Ui.Name(a), StringComparer.OrdinalIgnoreCase))
            {
                var name = Ui.String(agent["name"]) ?? "?";
                var box = new CheckBox { Content = Ui.Name(agent), IsChecked = picked.Contains(name), Margin = new Thickness(0, 4, 18, 4), Foreground = Ui.Brush("Text") };
                box.Checked += (_, _) => picked.Add(name);
                box.Unchecked += (_, _) => picked.Remove(name);
                list.Children.Add(box);
            }

            panel.Children.Add(list);
        }

        return panel;
    }

    private static (string? Group, List<string>? Computers, string Text)? Target(ConsoleData data, string who, ComboBox groups, HashSet<string> picked)
    {
        switch (who)
        {
            case "group" when Chosen(groups) is { } group:
                var count = data.Groups.Where(g => g.Group == group).Sum(g => g.Computers.Count);
                return (group, null, $"Skupina {group} ({count} {ScheduleText.Computers(count)})");
            case "picked":
                var names = picked.Where(n => data.Agent(n) is not null).ToList();
                return names.Count == 0 ? null : (null, names, $"{names.Count} {ScheduleText.Computers(names.Count)}");
            case "all":
                var all = data.Agents.Count();
                return (null, null, $"Všetky počítače ({all})");
            default:
                return null;
        }
    }

    private static string TargetText(ConsoleData data, JsonObject period) => Ui.String(period["scope"]) switch
    {
        "group" => $"skupina {Ui.String(period["group"])}",
        "computers" => Names(data, (period["computers"] as JsonArray ?? []).Select(c => Ui.String(c) ?? "?").ToList()),
        _ => "všetky počítače",
    };

    private static string Names(ConsoleData data, List<string> names)
    {
        var shown = names.Take(4).Select(n => data.Agent(n) is { } a ? Ui.Name(a) : n);
        return string.Join(", ", shown) + (names.Count > 4 ? $" a ďalšie ({names.Count - 4})" : "");
    }

    private static List<(string Id, string Text)> Schedules(JsonObject schedules) =>
        [.. (schedules["list"] as JsonArray ?? []).OfType<JsonObject>().Select(s => (Ui.String(s["id"]) ?? "", Ui.String(s["name"]) ?? "?"))];

    // a line of the normal schedule: a label with a note, and a choice that is sent at once
    private static Grid Choice(string label, string note, IEnumerable<(string? Id, string Text)> items, string? selected, Action<string?> changed)
    {
        var grid = new Grid { Margin = new Thickness(0, 4, 0, 4) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(300) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 12, 0) };
        text.Children.Add(Ui.Text(label, 13.5, bold: true));
        text.Children.Add(Ui.Text(note, 11.5, brush: "TextMuted"));
        grid.Children.Add(text);
        var combo = Combo(260);
        foreach (var (id, name) in items)
        {
            combo.Items.Add(new ComboBoxItem { Content = name, Tag = id });
        }

        combo.SelectedItem = combo.Items.OfType<ComboBoxItem>().FirstOrDefault(i => i.Tag as string == selected) ?? (combo.Items.Count > 0 ? combo.Items[0] : null);
        combo.SelectionChanged += (_, _) => changed(Chosen(combo));
        Grid.SetColumn(combo, 1);
        grid.Children.Add(combo);
        return grid;
    }

    // labeled fields side by side
    private static WrapPanel Fields(params (string Label, Control Field)[] fields)
    {
        var panel = new WrapPanel { Margin = new Thickness(0, 2, 0, 6) };
        foreach (var (label, field) in fields)
        {
            var cell = new StackPanel { Margin = new Thickness(0, 0, 14, 4) };
            cell.Children.Add(Ui.Caption(label));
            Detach(field);
            field.HorizontalAlignment = HorizontalAlignment.Left;
            cell.Children.Add(field);
            panel.Children.Add(cell);
        }

        return panel;
    }

    private static Grid Table(string[] headers)
    {
        var grid = new Grid { Margin = new Thickness(0, 4, 0, 0) };
        foreach (var _ in headers)
        {
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        }

        grid.RowDefinitions.Add(new RowDefinition());
        for (var c = 0; c < headers.Length; c++)
        {
            Place(grid, Ui.Caption(headers[c]), 0, c);
        }

        return grid;
    }

    private static void AddRow(Grid grid, int row, params FrameworkElement[] cells)
    {
        grid.RowDefinitions.Add(new RowDefinition());
        for (var c = 0; c < cells.Length; c++)
        {
            Place(grid, cells[c], row, c);
        }
    }

    private static void Place(Grid grid, FrameworkElement element, int row, int column)
    {
        element.Margin = new Thickness(0, 4, 28, 4);
        element.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetRow(element, row);
        Grid.SetColumn(element, column);
        grid.Children.Add(element);
    }

    private static Border OpenBadge(JsonObject? plan) => Ui.Bool(plan?["open"]) == true ? Ui.Badge("učí sa", "Mint", "MintDeep") : Ui.Badge("neučí sa", "SurfaceAlt", "TextMuted");

    private static ComboBox Combo(double width = 240) => new() { MinWidth = width, Margin = new Thickness(0, 0, 8, 0) };

    private static TextBox Box(double width) => new() { MinWidth = width, Width = width };

    private static void Fill(ComboBox combo, IEnumerable<(string Id, string Text)> items, string? selected)
    {
        combo.Items.Clear();
        foreach (var (id, text) in items)
        {
            combo.Items.Add(new ComboBoxItem { Content = text, Tag = id });
        }

        combo.SelectedItem = combo.Items.OfType<ComboBoxItem>().FirstOrDefault(i => i.Tag as string == selected) ?? (combo.Items.Count > 0 ? combo.Items[0] : null);
    }

    private static string? Chosen(ComboBox combo) => (combo.SelectedItem as ComboBoxItem)?.Tag as string;

    private static string Capital(string text) => text.Length == 0 ? text : char.ToUpperInvariant(text[0]) + text[1..];

    // the controls kept across refreshes leave their old place first
    private static void Detach(FrameworkElement element)
    {
        switch (element.Parent)
        {
            case Panel panel:
                panel.Children.Remove(element);
                break;
            case Decorator decorator:
                decorator.Child = null;
                break;
        }
    }
}
