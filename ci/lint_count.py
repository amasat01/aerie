"""Counts the lint findings of a `cargo clippy --message-format=json` run, per package and lint.

The counts are held to a ratchet.

Usage: python3 ci/lint_count.py ci/lint_ratchet.txt < cargo-output.json

The ratchet file lists `<package> <lint> <count>` lines: the findings a package may still have.
A finding beyond its line (or beyond zero when it has none) is red, and so is a count below it:
the file may only shrink, and a fixed finding takes its line down with it.
The exit status is 1 on any difference, 2 when the run held no compiler message at all
(the run did not check anything).
"""

import json
import sys
from collections import Counter


def package_of(package_id):
    """The package name of a cargo package id.

    The id is spelled `path+file:///dir/name#name@0.1` or `path+file:///dir/name#0.1`.
    """
    path, _, tail = package_id.partition("#")
    name = tail.partition("@")[0]
    return path.rstrip("/").rsplit("/", 1)[-1] if not name or name[0].isdigit() else name


def findings(lines):
    """The distinct findings of the run as a Counter over (package, lint).

    The same site seen by two targets counts once.
    """
    seen, found, messages = set(), Counter(), 0
    for line in lines:
        try:
            note = json.loads(line)
        except ValueError:
            continue
        if note.get("reason") != "compiler-message":
            continue
        messages += 1
        diag = note["message"]
        primary = [span for span in diag["spans"] if span["is_primary"]]
        if diag["level"] not in ("warning", "error") or not diag.get("code") or not primary:
            continue
        where = primary[0]
        lint = diag["code"]["code"]
        site = (where["file_name"], where["line_start"], where["column_start"], lint)
        if site not in seen:
            seen.add(site)
            found[(package_of(note["package_id"]), lint)] += 1
    return found, messages


def ratchet(path):
    """The allowed findings of the ratchet file, `#` lines and empty lines ignored."""
    allowed = Counter()
    with open(path, encoding="utf-8") as text:
        for line in text:
            if line.strip() and not line.startswith("#"):
                package, lint, count = line.split()
                allowed[(package, lint)] = int(count)
    return allowed


def main():
    """Prints the verdict of the run against the ratchet; returns the exit status."""
    found, messages = findings(sys.stdin)
    allowed = ratchet(sys.argv[1])
    if messages == 0:
        print("no compiler message in the run: nothing was checked")
        return 2
    keys = sorted(set(found) | set(allowed))
    differ = [(key, found[key], allowed[key]) for key in keys if found[key] != allowed[key]]
    for (package, lint), got, may in differ:
        verdict = "above" if got > may else "below (lower the line in ci/lint_ratchet.txt)"
        print(f"{package} {lint}: {got} found, {may} allowed: {verdict}")
    packages = len({package for package, _ in found})
    print(
        f"examined: {sum(found.values())} findings in {packages} packages, "
        f"{sum(allowed.values())} allowed by the ratchet"
    )
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
