"""The set of spoken sentences (spoken/ru-cs-sk.tsv) – Python standard library only.

Russian sentences as people say them and as subtitles made by speech recognition look (instructions, slips of the
tongue, no punctuation, numbers, ambiguous words), with a Czech and a Slovak translation. All of them are invented for
IRIS (CC0): nothing comes from a film, a subtitle file or another translator. Only measured with, never learned from.

chrF hardly sees a wrong sense (one wrong word of ten), so every sentence also has words its translation has to
contain: groups separated by spaces, each a list of beginnings of words separated by | (_ stands for a space, * at the
start finds the text inside a word, too; a group starting with ! must not be there). A sentence keeps its sense when
every group is right. That is a rough automatic check – it misses errors outside those words and can refuse a good,
unexpected translation; such a translation is added to the check, for every search alike.

  check                           the set is sound and its own translations pass their checks
  source                          the Russian sentences as the JSON input of iris lines
  score cs|sk OUTPUT.json [--show]   the output of iris lines: sense kept by groups of sentences; --show lists failures
  compare cs|sk A.json B.json     sentences whose sense only one of two outputs keeps
  text cs|sk [OUTPUT.json]        plain lines (the reference, or the output) for iris chrf
"""
import json
import re
import sys
from pathlib import Path

SET = Path(__file__).resolve().parent / "spoken" / "ru-cs-sk.tsv"
COLUMNS = ["group", "ru", "cs", "sk", "check_cs", "check_sk"]


def rows() -> list:
    lines = SET.read_text(encoding="utf-8").splitlines()
    if lines[0].split("\t") != COLUMNS:
        raise SystemExit(f"{SET.name}: the first line is not {COLUMNS}")
    result = []
    for number, line in enumerate(lines[1:], 2):
        cells = line.split("\t")
        if len(cells) != len(COLUMNS) or not all(c.strip() for c in cells):
            raise SystemExit(f"{SET.name}:{number}: {len(cells)} cells, {len(COLUMNS)} non-empty ones expected")
        result.append(dict(zip(COLUMNS, cells)))
    return result


def missing(text: str, check: str) -> list:
    """The groups of the check that the text does not meet."""
    text = " ".join(text.lower().split())
    result = []
    for group in check.split():
        found = False
        for word in group.lstrip("!").split("|"):
            start = "" if word.startswith("*") else r"(?<!\w)"
            found = found or re.search(start + re.escape(word.lstrip("*").replace("_", " ").lower()), text) is not None
        if found == group.startswith("!"):
            result.append(group)
    return result


def output(path: str, count: int) -> list:
    lines = json.loads(Path(path).read_text(encoding="utf-8"))["lines"]
    if len(lines) != count:
        raise SystemExit(f"{path}: {len(lines)} lines, {count} expected")
    return lines


def kept(data: list, language: str, lines: list) -> list:
    return [not missing(line, row["check_" + language]) for row, line in zip(data, lines)]


def check(data: list) -> int:
    problems = []
    if len({row["ru"] for row in data}) != len(data):
        problems.append("a Russian sentence is there twice")
    for number, row in enumerate(data, 2):
        for language in ("cs", "sk"):
            for group in missing(row[language], row["check_" + language]):
                problems.append(f"line {number}: the {language} translation does not meet {group}")
    for problem in problems:
        print(f"::error title={SET.name}::{problem}")
    print(f"{len(data)} spoken sentences, {len(problems)} problems")
    return 1 if problems else 0


def score(data: list, language: str, lines: list, show: bool) -> None:
    good = kept(data, language, lines)
    groups = {}
    for row, ok in zip(data, good):
        groups.setdefault(row["group"], []).append(ok)
    print(f"sense kept in {sum(good)} of {len(good)} ({100 * sum(good) / len(good):.1f} %): " +
          ", ".join(f"{name} {sum(oks)}/{len(oks)}" for name, oks in groups.items()))
    if show:
        for row, line, ok in zip(data, lines, good):
            if not ok:
                print(f"  {row['group']}: {row['ru']} → {line}   [not met: {' '.join(missing(line, row['check_' + language]))}]")


def compare(data: list, language: str, a: list, b: list) -> None:
    pairs = list(zip(data, a, b, kept(data, language, a), kept(data, language, b)))
    print(f"sense kept only by the first: {sum(x and not y for *_, x, y in pairs)}, only by the second: {sum(y and not x for *_, x, y in pairs)}")
    for row, first, second, x, y in pairs:
        if x != y:
            print(f"  {row['ru']}\n    {'+' if x else '-'} {first}\n    {'+' if y else '-'} {second}")


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--show"]
    data = rows()
    if args == ["check"]:
        return check(data)
    if args == ["source"]:
        print(json.dumps({"lines": [row["ru"] for row in data]}, ensure_ascii=False))
        return 0
    if len(args) >= 2 and args[1] in ("cs", "sk"):
        command, language, files = args[0], args[1], [output(path, len(data)) for path in args[2:]]
        if command == "score" and len(files) == 1:
            score(data, language, files[0], "--show" in sys.argv)
            return 0
        if command == "compare" and len(files) == 2:
            compare(data, language, *files)
            return 0
        if command == "text" and len(files) <= 1:
            print("\n".join(" ".join(line.split()) for line in (files[0] if files else [row[language] for row in data])))
            return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
