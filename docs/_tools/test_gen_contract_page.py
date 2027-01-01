# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests of the contract page generator: the page is current and the index covers the header.

Run: python -m unittest discover -s docs/_tools -p "test_gen_contract_page.py"
"""

import contextlib
import io
import json
import pathlib
import re
import tempfile
import unittest

import gen_contract_page as gen

KEYS = ["name", "kind", "sig", "summary", "text", "file", "line"]
PLANTED = """/* A planted door. */
#ifndef AERIE_H
#define AERIE_H

/** A planted handle. */
typedef struct ob_planted ob_planted;

/** A planted table. */
typedef struct {
    /** The number. */
    uint32_t abi;
    /** One entry. */
    int32_t (*entry)(const char*, size_t);
} ob_planted_table;
%s
#endif
"""


def run_index(root, header_text):
    """Runs the index mode on a header planted under `root`; returns (exit code, printed, out)."""
    (root / "contract").mkdir()
    (root / gen.HEADER).write_text(header_text)
    out = root / "index.jsonl"
    saved = gen.ROOT
    gen.ROOT = root
    try:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = gen.main(["gen", "--index", str(out)])
    finally:
        gen.ROOT = saved
    return code, printed.getvalue(), out


def tree_records():
    """The records of the header in the tree."""
    lines, missing = gen.index_lines()
    return [json.loads(line) for line in lines], missing


class PageTest(unittest.TestCase):
    """The page in the tree is the one the header gives."""

    def test_the_page_in_the_tree_is_current(self):
        """The page in the tree is what the generator writes from the header in the tree."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(gen.main(["gen", "--check"]), 0, printed.getvalue())

    def test_every_declaration_has_a_heading_of_its_own(self):
        """Every declaration of the header has its own heading on the page."""
        page = gen.page()
        for record in tree_records()[0]:
            if record["kind"] != "field":
                self.assertIn(f"### `{record['name']}`\n", page)


class IndexTest(unittest.TestCase):
    """The reference index of the header."""

    def test_every_record_has_the_keys_in_the_stated_order(self):
        """Every record has the seven keys of the index, in their order."""
        records, _ = tree_records()
        self.assertTrue(records)
        for record in records:
            self.assertEqual(list(record), KEYS)

    def test_records_are_sorted_by_name_file_and_line(self):
        """The records are sorted by name, file and line."""
        records, _ = tree_records()
        keys = [(r["name"], r["file"], r["line"]) for r in records]
        self.assertEqual(keys, sorted(keys))

    def test_every_entry_of_the_header_has_a_text(self):
        """No entry of the header in the tree lacks a text."""
        _, missing = tree_records()
        self.assertEqual(missing, [])

    def test_every_function_of_the_header_is_one_record(self):
        """Each function the header declares is one function record."""
        # independent reference: the names a declaration line of the header starts, read by a
        # pattern of their own
        header = (gen.ROOT / gen.HEADER).read_text()
        start = r"^[a-z][a-z0-9_ ]*\**\s*\**((?:ob|aerie)_[a-z0-9_]+)\("
        declared = set(re.findall(start, header, re.M))
        records, _ = tree_records()
        functions = [r["name"] for r in records if r["kind"] == "function"]
        self.assertEqual(sorted(functions), sorted(declared))

    def test_every_member_of_the_table_is_a_field_record_on_its_line(self):
        """The 25 members of the entry table are field records, each on its own line."""
        header = (gen.ROOT / gen.HEADER).read_text().splitlines()
        records, _ = tree_records()
        fields = [r for r in records if r["name"].startswith("ob_table.")]
        self.assertEqual(len(fields), 25)
        for record in fields:
            member = record["name"].split(".", 1)[1]
            self.assertRegex(header[record["line"] - 1], rf"\b{member}\b")

    def test_a_declaration_without_a_comment_exits_1_naming_its_file_and_line(self):
        """A declaration without a comment exits 1, names file:line and writes nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            planted = PLANTED % "int32_t ob_no_text(const char* name);"
            code, printed, out = run_index(pathlib.Path(tmp), planted)
            self.assertEqual(code, 1)
            self.assertIn("contract/aerie.h:15: no text for ob_no_text", printed)
            self.assertFalse(out.exists())

    def test_a_pointer_member_is_named_by_its_pointer(self):
        """A function-pointer member is named by its pointer, not by a parameter type."""
        with tempfile.TemporaryDirectory() as tmp:
            code, _, out = run_index(pathlib.Path(tmp), PLANTED % "")
            self.assertEqual(code, 0)
            records = [json.loads(line) for line in out.read_text().splitlines()]
        names = [r["name"] for r in records]
        self.assertEqual(
            names,
            ["ob_planted", "ob_planted_table", "ob_planted_table.abi", "ob_planted_table.entry"],
        )

    def test_no_file_is_an_absolute_path(self):
        """Every file of the index is relative to the repository root."""
        records, _ = tree_records()
        self.assertTrue(all(not r["file"].startswith("/") for r in records))


if __name__ == "__main__":
    unittest.main()
