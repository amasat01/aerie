# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests of the manifest-and-facts page generator: the page is current and follows its sources.

Run: python -m unittest discover -s docs/_tools -p "test_gen_manifest_page.py"
"""

import contextlib
import io
import pathlib
import shutil
import tempfile
import unittest

import gen_manifest_page as gen


def check_on(root):
    """Runs `--check` with the sources read from `root`; returns (exit code, printed)."""
    saved = gen.ROOT
    gen.ROOT = root
    try:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = gen.main(["gen", "--check"])
    finally:
        gen.ROOT = saved
    return code, printed.getvalue()


def copy_sources(root):
    """Copies the sources the generator reads into `root`: a temporary tree, never the real one."""
    for relative in [gen.READER, gen.EXAMPLE]:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(gen.REPO / relative, target)
    for folder in (gen.REPO / "backends").iterdir():
        if (folder / "facts").is_dir():
            shutil.copytree(folder / "facts", root / "backends" / folder.name / "facts")
    for _, readers in gen.DOCUMENTS.values():
        for reader in readers:
            target = root / reader
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(gen.REPO / reader, target)


class PageTest(unittest.TestCase):
    """The page in the tree is the one its sources give."""

    def test_the_page_in_the_tree_is_current(self):
        """The page in the tree is what the generator writes from the sources in the tree."""
        code, printed = check_on(gen.REPO)
        self.assertEqual(code, 0, printed)

    def test_every_member_the_reader_states_is_a_row_of_its_table(self):
        """Each member of the manifest and of a target row has its row on the page."""
        page = gen.page()
        path = gen.REPO / gen.READER
        for name in ["MEMBERS", "ROW_MEMBERS", "OPTIONAL_ROW_MEMBERS"]:
            for word in gen.rust_source.words(path, name):
                self.assertIn(f"| `{word}` |", page)

    def test_every_facts_file_of_every_backend_is_on_the_page(self):
        """Each file of each facts folder is named on the page."""
        page = gen.page()
        files = {f.name for f in (gen.REPO / "backends").glob("*/facts/*.json")}
        self.assertTrue(files)
        for name in files:
            self.assertIn(f"| `{name}` |", page)


class RedTest(unittest.TestCase):
    """A change of a source turns `--check` red, naming what changed."""

    def test_a_copy_of_the_sources_is_current(self):
        """A temporary copy of the sources gives a current page (the control of the red tests)."""
        with tempfile.TemporaryDirectory() as tmp:
            copy_sources(pathlib.Path(tmp))
            self.assertEqual(check_on(pathlib.Path(tmp))[0], 0)

    def test_a_member_added_to_the_reader_is_red_and_named(self):
        """A row member added in a copy of the reader exits 1 and names the member."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            copy_sources(root)
            reader = root / gen.READER
            reader.write_text(
                reader.read_text().replace(
                    'const OPTIONAL_ROW_MEMBERS: [&str; 2] = ["retired", "class"];',
                    'const OPTIONAL_ROW_MEMBERS: [&str; 3] = ["retired", "class", "planted"];',
                )
            )
            code, printed = check_on(root)
        self.assertEqual(code, 1)
        self.assertIn("planted", printed)

    def test_a_facts_document_added_to_a_backend_is_red_and_named(self):
        """A document added to a copy of a facts folder exits 1 and names it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            copy_sources(root)
            (root / "backends" / "cpu" / "facts" / "planted.json").write_text("{}\n")
            code, printed = check_on(root)
        self.assertEqual(code, 1)
        self.assertIn("cpu/facts/planted.json", printed)

    def test_a_facts_document_removed_from_a_backend_is_red_and_named(self):
        """A document removed from a copy of a facts folder exits 1 and names it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            copy_sources(root)
            (root / "backends" / "cpu" / "facts" / "x86.json").unlink()
            code, printed = check_on(root)
        self.assertEqual(code, 1)
        self.assertIn("cpu/x86.json", printed)

    def test_a_changed_example_manifest_is_stale(self):
        """A copy of the example manifest that differs makes the page stale."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            copy_sources(root)
            example = root / gen.EXAMPLE
            example.write_text(example.read_text().replace('"gpu"', '"planted"'))
            code, printed = check_on(root)
        self.assertEqual(code, 1)
        self.assertIn("stale", printed)


if __name__ == "__main__":
    unittest.main()
