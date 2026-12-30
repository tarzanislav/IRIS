#!/usr/bin/env python3
"""The Rust core against the C# core on real packs: the same invented Russian sentences (tools/reference/spoken) through
`iris lines` and through the example `lines` of native/ – every line must be the same; time and peak memory are reported.

  compare.py --iris "<command>" --native <path of lines> --models <folder> [--to cs sk] [--search beam one greedy wishes]
             [--same 100] [--max-time 1.0] [--max-memory 0.6] [--max-overhead 150]

The search "one" is a beam search with one line after another, as an application translates: all the threads work on one
sentence (the C# core always works so). The search "wishes" is a beam search with the terms of tools/reference/spoken, a glossary, a memory with one sentence, a
few words to avoid and an adapter of small random numbers for the pack of ru→cs, so that every part of a translation is
compared.
--same is the least share of equal lines in percent; --max-time and --max-memory are the greatest ratios Rust / C#;
--max-overhead is the most memory in MB the Rust core may take above the size of the packs of the route.
Standard library only. Memory is measured on Linux and macOS.
"""
import argparse, array, hashlib, json, os, random, shlex, shutil, struct, subprocess, sys, tempfile, time
from pathlib import Path

SPOKEN = Path(__file__).resolve().parent.parent / "reference" / "spoken" / "ru-cs-sk.tsv"


def sentences():
    rows = [l.split("\t") for l in SPOKEN.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    column = rows[0].index("ru")
    return [r[column] for r in rows[1:]]


# words that the packs use in the translations of these sentences, so that they have to look for others
AVOID = "# words to avoid, only for the comparison\nmotor*\ndobře\ndobre\nještě\nešte\nteď\nteraz\nvod*\n"
# forms that stand in the sentences, as if they were names
GLOSSARY = "# only for the comparison\nкрышку\tKRYT\nминутку\tMINUTU\nТы\tTY\nон\tON\nсейчас\n"
MEMORY = '{"source":"Погоди,  дай мне минутку, я сеи\u0306час вернусь.","target":"Corrected by hand."}\n'


def write_adapter(model, path):
    """An adapter of rank 4 for the queries and values of a pack: random numbers, only to compare the arithmetic."""
    with open(model, "rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(8)
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    numbers, rank, tensors, data = random.Random(1), 4, [], bytearray()
    layers = [t for t in header["tensors"] if t["name"].endswith((".q.w", ".v.w"))]
    for t in layers:
        outputs, inputs = t["shape"]
        for part, shape in (("lora_a", [rank, inputs]), ("lora_b", [outputs, rank])):
            data += bytes(-len(data) % 64)
            values = array.array("f", (numbers.uniform(-0.03, 0.03) for _ in range(shape[0] * shape[1])))
            tensors.append({"name": f"{t['name'][:-2]}.{part}", "dtype": "f32", "shape": shape, "offset": len(data), "length": 4 * len(values)})
            data += values.tobytes()
    config = {"rank": rank, "alpha": 8.0, "base_sha256": sha256, "layers": [t["name"][:-2] for t in layers]}
    text = json.dumps({"format": 1, "kind": "iris-adapter", "config": config, "provenance": {}, "tensors": tensors, "blobs": []}).encode()
    start = b"IRISMDL1" + struct.pack("<Q", len(text)) + text
    Path(path).write_bytes(start + bytes(-len(start) % 64) + data)


def run(command, data, env):
    """Output, seconds and peak memory in MB (None on Windows)."""
    with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        given.write(data)
        given.seek(0)
        start = time.perf_counter()
        process = subprocess.Popen(command, stdin=given, stdout=out, stderr=err, env=env)
        memory = None
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            memory = usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
        else:
            process.wait()
        seconds = time.perf_counter() - start
        out.seek(0)
        err.seek(0)
        if process.returncode:
            sys.exit(f"{command[0]} failed: {out.read()[-500:]!r} {err.read()[-500:]!r}")
        return json.loads(out.read()), seconds, memory


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iris", required=True)
    p.add_argument("--native", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--to", nargs="+", default=["cs", "sk"])
    p.add_argument("--search", nargs="+", default=["beam", "greedy"], choices=["beam", "one", "greedy", "wishes"])
    p.add_argument("--same", type=float, default=100)
    p.add_argument("--max-time", type=float)
    p.add_argument("--max-memory", type=float)
    p.add_argument("--max-overhead", type=float)
    o = p.parse_args()
    # a command is a path, or a line for the shell ("dotnet …/iris.dll")
    iris = [o.iris] if Path(o.iris).is_file() else shlex.split(o.iris)
    lines = sentences()
    data = json.dumps({"lines": lines}, ensure_ascii=False).encode()
    problems, table = [], ["| direction | search | same lines | time C# → Rust | memory C# → Rust |", "|---|---|---|---|---|"]
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "IRIS_HOME": home}
        adapter, avoid = Path(home, "test-adapter.iris"), Path(home, "avoid.txt")
        if "wishes" in o.search:
            avoid.write_text(AVOID, encoding="utf-8")
            for terms in SPOKEN.parent.glob("terms-*.tsv"):
                shutil.copy(terms, home)
            Path(home, "glossary-ru-cs.tsv").write_text(GLOSSARY, encoding="utf-8")
            for to in o.to:
                Path(home, f"memory-ru-{to}.jsonl").write_text(MEMORY, encoding="utf-8")
            write_adapter(next(Path(o.models).glob("*ru-cs*.iris")), adapter)
        wishes = ["--avoid", str(avoid), "--adapter", str(adapter)]
        for to in o.to:
            for search in o.search:
                options = ["--models", o.models, "--from", "ru", "--to", to] + (["--greedy"] if search == "greedy" else [])
                alone = ["--one-by-one"] if search == "one" else []
                plain = search != "wishes"
                old, t0, m0 = run(iris + ["lines"] + options + (["--no-memory", "--no-glossary"] if plain else wishes), data, env)
                new, t1, m1 = run([o.native] + options + alone + ([] if plain else ["--home", home] + wishes), data, env)
                where = f"ru→{to} {search}"
                if old["route"] != new["route"] or not len(old["lines"]) == len(new["lines"]) == len(lines):
                    sys.exit(f"{where}: another route or number of lines")
                other = [(s, a, b) for s, a, b in zip(lines, old["lines"], new["lines"]) if a != b]
                for s, a, b in other[:10]:
                    print(f"  {s}\n    C#:   {a}\n    Rust: {b}")
                same = 100 * (1 - len(other) / len(lines))
                memory = f"{m0:.0f} → {m1:.0f} MB ({m1 / m0:.2f}×)" if m0 else "–"
                row = [where, f"{len(lines) - len(other)}/{len(lines)}", f"{t0:.1f} → {t1:.1f} s ({t1 / t0:.2f}×)", memory]
                print(" · ".join(row))
                print(f"::notice title=C# and Rust core::{' · '.join(row)}")
                table.append(f"| ru→{to} | {search} | {row[1]} | {row[2]} | {memory} |")
                if same < o.same:
                    problems.append(f"{where}: {same:.1f} % of the lines are the same, at least {o.same:g} % are needed")
                if o.max_time and t1 > o.max_time * t0:
                    problems.append(f"{where}: {t1 / t0:.2f} × the time of C#, at most {o.max_time:g}")
                packs = sum(f.stat().st_size for pair in new["route"] for f in Path(o.models).glob(f"*{pair}*.iris")) / 2**20
                if o.max_overhead and m1 and m1 > packs + o.max_overhead:
                    problems.append(f"{where}: {m1:.0f} MB, the packs have {packs:.0f} MB and {o.max_overhead:g} may come on top")
                if o.max_memory and m0 and m1 > o.max_memory * m0:
                    problems.append(f"{where}: {m1 / m0:.2f} × the memory of C#, at most {o.max_memory:g}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### The Rust core against the C# core\n\n" + "\n".join(table) + "\n\n")
    for problem in problems:
        print(f"::error title=C# and Rust core::{problem}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
