# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for building the aerie documentation.

The family skin (title, logo, addresses, sitemap, accent, family bar) comes from
``raptor_docs.sphinx`` once the site names itself; this file keeps the project name, the version
and the extensions.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import docs_version  # noqa: E402

project = "aerie"
copyright = "2026, Alessandro Masat"
author = "Alessandro Masat"

# The version shown is the release this build is for, never a development string
# (tools/docs_version.py).
release = version = docs_version.release_version(pathlib.Path(__file__).resolve().parents[1])

raptor_docs_site = "aerie"

extensions = [
    "myst_nb",
    "sphinx_design",
    "sphinx_copybutton",
    "raptor_docs.sphinx",
]

myst_enable_extensions = ["colon_fence", "deflist"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "README.md"]

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]

html_theme_options = {
    "repository_url": "https://github.com/amasat01/aerie",
}


def setup(app):
    """Hook the sitemap step: each page's lastmod, from git, goes into sitemap.xml."""
    app.connect("build-finished", docs_version.sitemap_lastmod)
