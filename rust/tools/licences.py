#!/usr/bin/env python3
"""The licences of the crates in the shipped programs, and the notice shipped with them.

    python3 tools/licences.py            what there is, and what needs a look
    python3 tools/licences.py --write    also writes packaging/THIRD-PARTY.txt
                                         (packaging/notices.txt, then the crates and their texts)

Reads `cargo metadata` and `cargo tree` for Windows, offline, without what only the
build uses; a crate that was never fetched stops it. Run it again after every change
of Cargo.lock."""
import collections, json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = "x86_64-pc-windows-msvc"
PROGRAMS = ["vs-app", "vs-package"]
# licences that ask for no more than the notice this script writes
EASY = {"MIT", "MIT-0", "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "BSL-1.0",
        "Unicode-3.0", "CC0-1.0", "Unlicense"}
# looked at by a person: what they ask for is in packaging/notices.txt
KNOWN = {"MPL-2.0", "GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0 OR LicenseRef-Slint-Software-3.0"}


def cargo(*a):
    r = subprocess.run(["cargo", *a, "--offline", "--locked"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr.strip())
    return r.stdout


def easy(expr):
    """One way through the expression asks for a notice only (SPDX: AND binds before OR)."""
    t = re.findall(r"[()]|[^\s()]+", expr.replace("/", " OR "))

    def either():
        v = both()
        while t and t[0] == "OR":
            t.pop(0)
            v = both() or v
        return v

    def both():
        v = one()
        while t and t[0] == "AND":
            t.pop(0)
            v = one() and v
        return v

    def one():
        x = t.pop(0)
        if x == "(":
            v = either()
            t.pop(0)
            return v
        if t[:1] == ["WITH"]:
            del t[:2]
        return x in EASY
    return either()


def texts(folder, expr):
    """The crate's own licence files; of a choice with MIT in it, MIT's."""
    found = [f for f in sorted(folder.iterdir()) if f.is_file()
             and re.match(r"(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE)", f.name, re.I)]
    if (folder / "LICENSES").is_dir():
        found += sorted(f for f in (folder / "LICENSES").iterdir() if f.is_file())
    mit = [f for f in found if re.search(r"MIT", f.name, re.I)]
    if mit and "AND" not in expr and re.search(r"\bMIT\b", expr):
        found = mit
    return [f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip() for f in found]


meta = {(p["name"], p["version"]): p for p in
        json.loads(cargo("metadata", "--format-version", "1", "--filter-platform", TARGET))["packages"]}
tree = cargo("tree", "--target", TARGET, "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}",
             *[x for p in PROGRAMS for x in ("-p", p)])
used = sorted({tuple(l.split()[:2]) for l in tree.splitlines() if l.strip()})
crates = [p for n, v in used if (p := meta[n, v.lstrip("v")])["source"]]

kinds, look, bare, by_text = collections.Counter(), [], [], collections.defaultdict(list)
for p in crates:
    name, expr = f"{p['name']} {p['version']}", p["license"] or "NOT STATED"
    kinds[expr] += 1
    if not easy(expr):
        look.append((name, expr, expr in KNOWN))
    own = texts(Path(p["manifest_path"]).parent, expr)
    if not own:
        bare.append(name)
    for t in own:
        by_text[re.sub(r"\s+", " ", t)].append((name, t))

print(f"{len(crates)} crates from crates.io in the Windows programs")
for k, n in kinds.most_common():
    print(f"{n:5}  {k}")
print("\nNeed more than a notice:")
for name, expr, known in look:
    print(f"  {'  ' if known else '! '}{name}: {expr}{'' if known else '   NOT LOOKED AT YET'}")
print(f"\n{len(bare)} crates bring no licence file:\n  " + ", ".join(bare))

if "--write" in sys.argv[1:]:
    line = "=" * 78
    out = [(ROOT / "packaging/notices.txt").read_text(encoding="utf-8").strip(), "", line,
           f"Rust crates ({len(crates)}), made with tools/licences.py", line, ""]
    out += [f"{p['name']} {p['version']}  -  {p['license'] or 'NOT STATED'}\n    {p['repository'] or 'https://crates.io/crates/' + p['name']}" for p in crates]
    out += ["", "These bring no licence text of their own; the licence named above applies, with the\n"
            "copyright of the authors named in their repository:\n  " + "\n  ".join(bare)]
    for _, users in sorted(by_text.items(), key=lambda x: x[1][0][0]):
        out += ["", line, "Licence text of: " + ", ".join(sorted({n for n, _ in users})), line, "", users[0][1]]
    to = ROOT / "packaging/THIRD-PARTY.txt"
    to.write_text("\r\n".join("\n".join(out).split("\n")) + "\r\n", encoding="utf-8", newline="")
    print(f"\nWrote {to.relative_to(ROOT)}: {to.stat().st_size // 1024} KB, {len(by_text)} different texts")
sys.exit(any(not k for *_, k in look))
