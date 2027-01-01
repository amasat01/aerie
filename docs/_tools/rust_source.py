# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Reads the two shapes of Rust source the page generators take their tables from.

A `const NAME: [&str; N] = [...]` list of words, and a `pub struct` whose fields carry `///`
comments.
"""

import pathlib
import re


class SourceError(Exception):
    """A source lacks the shape a generator reads; the message names the file and the item."""


def words(path: pathlib.Path, name: str) -> list[str]:
    """The strings of `const <name>: [&str; N] = [...]` in the file, in order."""
    found = re.search(rf"const {name}: \[&str; \d+\] = \[(.*?)\];", path.read_text(), re.S)
    if not found:
        raise SourceError(f"{path}: no list of words named {name}")
    return re.findall(r'"([^"]*)"', found.group(1))


def fields(path: pathlib.Path, struct: str) -> dict[str, str]:
    """The public fields of `pub struct <struct>` as {name: its `///` comment as one line}."""
    found = re.search(rf"pub struct {struct} \{{(.*?)\n\}}", path.read_text(), re.S)
    if not found:
        raise SourceError(f"{path}: no public struct named {struct}")
    out, doc = {}, []
    for raw in found.group(1).splitlines():
        line = raw.strip()
        if line.startswith("///"):
            doc.append(line[3:].strip())
            continue
        member = re.match(r"pub (\w+):", line)
        if member:
            if not doc:
                raise SourceError(f"{path}: the field {struct}.{member.group(1)} has no comment")
            out[member.group(1)] = prose(" ".join(doc))
        doc = []
    return out


def prose(comment: str) -> str:
    """A doc comment as page text: intra-doc links written as plain code spans."""
    return re.sub(r"\[(`[^`]*`)\]", r"\1", comment)
