"""Contrastive sets of error types (errors/errors-<pair>.tsv) – Python standard library only.

Each line is one invented sentence with its right translation and one or more wrong ones that differ in one kind of
error (case after a verb, aspect, gender, ty/vy, word order, a term, a pronoun, a changed word, a false friend, a
number, negation or name). A model scores them with forced decoding (iris contrast) and passes an item when the right
translation is the most probable one. Only measured with, never learned from. See errors/README.md.

  check     the sets are sound: columns, ids, known types, the right translation is not among the wrong ones
  counts    items per pair and type (a Markdown table)
"""
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "errors"
COLUMNS = ["id", "type", "source", "correct", "wrong", "note"]
TYPES = ["valencia", "vid", "rod", "oslovenie", "slovosled", "glosar", "deixa", "konzistencia", "falosni-priatelia",
         "cisla-zapor-mena"]
PAIRS = ["ru-cs", "ru-sk", "cs-sk", "en-sk", "en-cs", "ru-en"]


def read(path: Path) -> tuple:
    """The items of one set and the problems found in it."""
    problems = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].split("\t") != COLUMNS:
        return [], [f"the first line is not {COLUMNS}"]
    pair = path.stem.removeprefix("errors-")
    if pair not in PAIRS:
        problems.append(f"unknown pair {pair}")
    items, ids, sources = [], set(), set()
    for number, line in enumerate(lines[1:], 2):
        cells = line.split("\t")
        if len(cells) != len(COLUMNS) or not all(c.strip() for c in cells):
            problems.append(f"line {number}: {len(cells)} cells, {len(COLUMNS)} non-empty ones expected")
            continue
        item = dict(zip(COLUMNS, cells))
        wrong = [w.strip() for w in item["wrong"].split("|")]
        if not item["id"].startswith(pair + "-") or item["id"] in ids:
            problems.append(f"line {number}: the id {item['id']} is not unique or not of {pair}")
        if item["type"] not in TYPES:
            problems.append(f"line {number}: unknown type {item['type']}")
        if item["source"] in sources:
            problems.append(f"line {number}: the source is there twice")
        if not all(wrong) or len(set(wrong)) != len(wrong) or item["correct"].strip() in wrong:
            problems.append(f"line {number}: the wrong translations are empty, repeated or the right one")
        if any(c != c.strip() for c in cells):
            problems.append(f"line {number}: spaces at the edge of a cell")
        ids.add(item["id"])
        sources.add(item["source"])
        items.append(item)
    return items, problems


def sets() -> list:
    return sorted(FOLDER.glob("errors-*.tsv"))


def check() -> int:
    total, count = 0, 0
    for path in sets():
        items, problems = read(path)
        count += len(items)
        total += len(problems)
        for problem in problems:
            print(f"::error title={path.name}::{problem}")
    print(f"{count} items in {len(sets())} sets, {total} problems")
    return 1 if total or not count else 0


def counts() -> None:
    table = {}
    for path in sets():
        for item in read(path)[0]:
            key = (path.stem.removeprefix("errors-"), item["type"])
            table[key] = table.get(key, 0) + 1
    pairs = [p for p in PAIRS if any(k[0] == p for k in table)]
    print("| type | " + " | ".join(pairs) + " | all |")
    print("|---|" + "---|" * (len(pairs) + 1))
    for kind in TYPES:
        row = [table.get((p, kind), 0) for p in pairs]
        print(f"| {kind} | " + " | ".join(str(n) if n else "–" for n in row) + f" | {sum(row)} |")
    print("| all | " + " | ".join(str(sum(v for k, v in table.items() if k[0] == p)) for p in pairs) +
          f" | {sum(table.values())} |")


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check":
        return check()
    if command == "counts":
        counts()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
