# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests of the published-build-record page generator: the page is current and follows its sources.

Run: python -m unittest discover -s docs/_tools -p "test_gen_record_page.py"
"""

import contextlib
import io
import pathlib
import shutil
import tempfile
import unittest

import gen_record_page as gen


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
    for relative in [gen.STORE, gen.DESCRIPTION]:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(gen.REPO / relative, target)


def edit(root, relative, old, new):
    """Replaces `old` by `new` in a copied source; fails when `old` is not there."""
    path = root / relative
    text = path.read_text()
    assert old in text, f"{relative} has no {old!r}"
    path.write_text(text.replace(old, new, 1))


class PageTest(unittest.TestCase):
    """The page in the tree is the one its sources give."""

    def test_the_page_in_the_tree_is_current(self):
        """The page in the tree is what the generator writes from the sources in the tree."""
        code, printed = check_on(gen.REPO)
        self.assertEqual(code, 0, printed)

    def test_every_member_the_writers_emit_is_a_row_of_the_page(self):
        """Each member of the target record, as listed by the source, has its row."""
        page = gen.page()
        for word in gen.rust_source.words(gen.REPO / gen.DESCRIPTION, "TARGET_MEMBERS"):
            self.assertIn(f"| `{word}` |", page)
        for word in gen.rust_source.words(gen.REPO / gen.DESCRIPTION, "BUILT_MEMBERS"):
            self.assertIn(f"| `{word}` |", page)

    def test_the_marker_and_the_folders_are_the_constants_of_the_store(self):
        """The marker text and the folders a reset removes are the store's own constants."""
        page = gen.page()
        self.assertIn(gen.constant(gen.STORE, "MARKER_TEXT"), page)
        for folder in gen.rust_source.words(gen.REPO / gen.STORE, "LAYOUT"):
            self.assertIn(f"`{folder}/`", page)


class RedTest(unittest.TestCase):
    """A change of a source turns `--check` red."""

    def run_edited(self, relative, old, new):
        """`--check` on a temporary copy of the sources with one edit; (exit code, printed)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            copy_sources(root)
            edit(root, relative, old, new)
            return check_on(root)

    def test_a_copy_of_the_sources_is_current(self):
        """A temporary copy of the sources gives a current page (the control of the red tests)."""
        with tempfile.TemporaryDirectory() as tmp:
            copy_sources(pathlib.Path(tmp))
            self.assertEqual(check_on(pathlib.Path(tmp))[0], 0)

    def test_a_member_added_to_the_record_is_red(self):
        """A field added to the record struct in a copy exits 1 and the page is stale."""
        code, printed = self.run_edited(
            gen.STORE,
            "    /// The build's key.\n    pub key: String,",
            "    /// The build's key.\n    pub key: String,\n"
            "    /// A planted member.\n    pub planted: String,",
        )
        self.assertEqual(code, 1)
        self.assertIn("stale", printed)

    def test_a_member_added_to_a_target_list_without_a_field_is_red_and_named(self):
        """A word added to the list of target members without a field exits 1 and names it."""
        code, printed = self.run_edited(
            gen.DESCRIPTION,
            'const TARGET_MEMBERS: [&str; 7] = [\n    "entry",',
            'const TARGET_MEMBERS: [&str; 8] = [\n    "planted",\n    "entry",',
        )
        self.assertEqual(code, 1)
        self.assertIn("planted", printed)

    def test_a_field_without_a_comment_is_red_and_named(self):
        """A field with no comment exits 1 and names the struct and the field."""
        code, printed = self.run_edited(
            gen.STORE,
            "    /// The build's key.\n    pub key: String,",
            "    pub key: String,",
        )
        self.assertEqual(code, 1)
        self.assertIn("BuildRecord.key", printed)

    def test_a_changed_marker_is_stale(self):
        """A marker text changed in a copy of the store makes the page stale."""
        code, printed = self.run_edited(gen.STORE, "aerie-store", "planted-store")
        self.assertEqual(code, 1)
        self.assertIn("stale", printed)


if __name__ == "__main__":
    unittest.main()
