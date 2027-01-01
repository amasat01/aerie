"""Writes the wheels of the AERIE libraries and checks that they install and are found.

``python ci/wheels.py build``: after ``ci/dist.sh`` and ``binding/build.sh``, writes into
``dist/wheels/`` ``raptor-backend`` (the binding module ``_aerie`` with the base AERIE inside,
tagged for the stable ABI, or for the interpreter when it is free-threaded: that build has no
stable ABI) and one ``raptor-backend-<name>`` per backend folder of ``dist/``, where
``<name>`` is the manifest's ``name`` with ``_`` written ``-``. A backend wheel holds its folder as
package data and an entry point of the group ``hawk.backends``, named by the manifest's ``name``,
whose value is that folder; it holds no importable module. A backend library may carry a runtime
beside its entry (the cpu library carries the host runtime): its manifest then states it as
``runtime`` (``"eagle-door/1"``), the library exports that door's functions, and the binding's
``Door`` is made from the opened backend; a library whose manifest states none carries none.
``python ci/wheels.py extension``: prints the file name of the module built for the running
interpreter.
``python ci/wheels.py names``: prints the distribution names ``build`` writes, one per line.
``python ci/wheels.py check <version> <project>...``: run by the interpreter of an environment
holding only these wheels, from outside the tree; asserts that each project is installed once, at
``<version>``, and brings no module but ``_aerie``; imports ``_aerie`` and opens every folder the
entry points name through the binding, each folder stating the name the entry point gives and the
version.
``python ci/wheels.py set <version>``: prints the file name of every wheel a release publishes, one
per line: the whole table of projects, platforms and Python tags is in this file.
``python ci/wheels.py verify <version> <folder>``: stops, naming the difference, unless ``<folder>``
holds exactly the wheels ``set`` prints.

Platform: on macOS the tag follows ``MACOSX_DEPLOYMENT_TARGET`` when it is set (the release sets it,
and the libraries are compiled for it); else the interpreter's own platform. On Linux the tag is
``linux_<machine>``, which the release's auditwheel step turns into the manylinux one.

Version: ``ci/version.sh`` is the one owner of the version. ``ci/dist.sh`` puts it in the manifests
and this file reads it from them, so every wheel and every manifest state the same string.

Only the standard library is used: a wheel is a zip file with a RECORD of hashes.
"""

import base64
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHEELS = ROOT / "dist" / "wheels"
GROUP = "hawk.backends"
BINDING = "raptor-backend"
# a fixed stamp keeps two builds of the same files byte-identical
STAMP = (1980, 1, 1, 0, 0, 0)

# What a release publishes: every project on each platform, the binding once per Python tag.
# The abi3 wheel serves Python 3.12 and later; a free-threaded interpreter has no stable ABI and
# gets a wheel of its own tag.
PLATFORMS = ("manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "macosx_15_0_arm64")
FREE_THREADED = ("314", "315")
# the backend built with a CUDA toolkit (ci/cuda_redist.sh): Linux only, one wheel
CUDA = "cuda"


def platform_tag() -> str:
    """Return the platform tag of this machine in wheel spelling."""
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    if sys.platform == "darwin" and target:
        return f"macosx_{target.replace('.', '_')}_{platform.machine()}"
    return re.sub(r"[-.]", "_", sysconfig.get_platform())


def free_threaded() -> bool:
    """Return whether the running interpreter is a free-threaded build."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def extension_name() -> str:
    """Return the file name of the module ``binding/build.sh`` builds for this interpreter.

    The stable-ABI build of a regular interpreter is ``_aerie.abi3.so``; a free-threaded
    interpreter has no stable ABI and gets the file name it imports, ``_aerie.cpython-314t-*``.
    """
    return "_aerie" + (sysconfig.get_config_var("EXT_SUFFIX") if free_threaded() else ".abi3.so")


def binding_tag() -> str:
    """Return the wheel tag of the binding: ``cp312-abi3`` or, free-threaded, ``cp314-cp314t``."""
    if not free_threaded():
        return f"cp312-abi3-{platform_tag()}"
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    return f"cp{version}-cp{version}t-{platform_tag()}"


def backend_folders() -> list:
    """Return the built backend folders of ``dist/`` (those holding a manifest), sorted by name."""
    folders = sorted(path.parent for path in (ROOT / "dist").glob("*/aerie.json"))
    if not folders:
        raise SystemExit("dist/ holds no backend folder; run ci/dist.sh first")
    return folders


def manifest_of(folder: Path) -> dict:
    """Return the manifest the build put into ``folder``."""
    return json.loads((folder / "aerie.json").read_text())


def distribution_of(manifest: dict) -> str:
    """Return the wheel name of the backend a manifest describes."""
    return "raptor-backend-" + manifest["name"].replace("_", "-")


def manifest_version() -> str:
    """Return the family version the manifests state; they must state one."""
    versions = {manifest_of(folder)["version"] for folder in backend_folders()}
    if len(versions) != 1:
        raise SystemExit(
            f"the manifests state different versions: {sorted(versions)}; run ci/dist.sh"
        )
    return versions.pop()


def write_wheel(
    out_dir: Path,
    distribution: str,
    version: str,
    tag: str,
    files: dict,
    summary: str,
    entry_points: str = "",
) -> Path:
    """Write ``<out_dir>/<distribution>-<version>-<tag>.whl`` of ``files``; return its path.

    ``files`` maps the path inside the wheel to the file on disk; ``summary`` is the one-line
    description of the project; ``entry_points`` is the text of ``entry_points.txt`` when the
    distribution declares any.
    """
    stem = f"{distribution.replace('-', '_')}-{version}"
    info = f"{stem}.dist-info"
    members = {
        name: (source.read_bytes(), source.stat().st_mode & 0o777) for name, source in files.items()
    }
    members[f"{info}/METADATA"] = (
        (
            f"Metadata-Version: 2.4\nName: {distribution}\nVersion: {version}\nSummary: {summary}\n"
            "License-Expression: Apache-2.0\nLicense-File: LICENSE\n"
            "Project-URL: Source, https://github.com/amasat01/aerie\n"
            "Requires-Python: >=3.12\n"
            "Description-Content-Type: text/markdown\n\n"
            f"{summary}. Install it through hawk; the source is https://github.com/amasat01/aerie.\n"
        ).encode(),
        0o644,
    )
    members[f"{info}/licenses/LICENSE"] = ((ROOT / "LICENSE").read_bytes(), 0o644)
    members[f"{info}/WHEEL"] = (
        (
            "Wheel-Version: 1.0\nGenerator: aerie ci/wheels.py\nRoot-Is-Purelib: false\n"
            f"Tag: {tag}\n"
        ).encode(),
        0o644,
    )
    if entry_points:
        members[f"{info}/entry_points.txt"] = (entry_points.encode(), 0o644)
    record = []
    for name, (data, _) in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={digest},{len(data)}")
    record.append(f"{info}/RECORD,,")
    members[f"{info}/RECORD"] = ("\n".join(record) + "\n").encode(), 0o644
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}-{tag}.whl"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, (data, mode) in members.items():
            row = zipfile.ZipInfo(name, STAMP)
            row.external_attr = mode << 16
            row.compress_type = zipfile.ZIP_DEFLATED
            wheel.writestr(row, data)
    return out


def folder_files(folder: Path) -> dict:
    """Return ``{path inside the wheel: file on disk}`` for every file of a backend ``folder``."""
    return {
        f"{folder.name}/{path.relative_to(folder).as_posix()}": path
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def build(out_dir: Path) -> None:
    """Write the binding wheel and one wheel per backend into ``out_dir``."""
    version = manifest_version()
    binding = ROOT / "binding" / "build" / extension_name()
    if not binding.is_file():
        raise SystemExit(f"{binding} does not exist; run binding/build.sh first")
    platform = platform_tag()
    built = [
        write_wheel(
            out_dir,
            BINDING,
            version,
            binding_tag(),
            {extension_name(): binding},
            "The Python binding of the RAPTOR backend libraries",
        )
    ]
    for folder in backend_folders():
        manifest = manifest_of(folder)
        entry = f"[{GROUP}]\n{manifest['name']} = {folder.name}\n"
        built.append(
            write_wheel(
                out_dir,
                distribution_of(manifest),
                version,
                f"py3-none-{platform}",
                folder_files(folder),
                f"The {manifest['name']} backend library of RAPTOR",
                entry,
            )
        )
    for wheel in built:
        print(f"{wheel.name}  {wheel.stat().st_size} bytes")


def check_installed(version: str, projects: list) -> None:
    """Refuse unless each project is installed once, at ``version``, with no module but ``_aerie``.

    A wheel's files are its RECORD: the binding is one extension file, a backend is a folder of
    data, and nothing ends in ``.py`` or ``.pyc``.
    """
    for name in projects:
        installed = [d for d in importlib.metadata.distributions() if d.metadata["Name"] == name]
        if [d.version for d in installed] != [version]:
            found = [d.version for d in installed]
            raise SystemExit(f"{name}: installed {found}, expected exactly [{version!r}]")
        folders = {point.value for point in installed[0].entry_points if point.group == GROUP}
        allowed = {extension_name()} if name == BINDING else folders
        files = [f for f in installed[0].files if ".dist-info/" not in f.as_posix()]
        tops = {f.parts[0] for f in files}
        if not tops <= allowed or any(f.suffix in (".py", ".pyc") for f in files):
            raise SystemExit(f"{name}: brings {sorted(tops - allowed)} or Python files")


def check(version: str, projects: list) -> None:
    """Check the installed projects, import ``_aerie`` and open every backend through it."""
    import _aerie

    check_installed(version, projects)

    suffix = "dylib" if sys.platform == "darwin" else "so"
    if _aerie.RELEASE != version:
        raise SystemExit(f"the binding states the release {_aerie.RELEASE}, its wheel is {version}")
    context = _aerie.Ctx()
    opened = []
    for point in importlib.metadata.entry_points(group=GROUP):
        if point.dist.metadata["Name"] not in projects:
            continue
        folder = Path(point.dist.locate_file(point.value))
        library = folder / f"lib{point.value}.{suffix}"
        if not library.is_file():
            raise SystemExit(f"{folder} holds no {library.name}")
        manifest = manifest_of(folder)
        if (manifest["name"], manifest["version"]) != (point.name, version):
            raise SystemExit(
                f"{folder}: the manifest states {manifest['name']} {manifest['version']}"
            )
        handle = context.backend_open(str(folder))
        reported = context.backend_name(handle)
        context.backend_close(handle)
        if reported != point.name:
            raise SystemExit(f"the {point.name} library names itself {reported!r}")
        opened.append(point.name)
    backends = [name for name in projects if name != BINDING]
    if len(opened) != len(backends):
        raise SystemExit(
            f"{len(backends)} backend projects installed, the entry points of {GROUP} open {opened}"
        )
    print(
        f"checks: _aerie imported from {Path(_aerie.__file__).parent}; opened {sorted(opened)}; "
        f"version {version}"
    )


def wheel_set(version: str) -> list:
    """Return the file name of every wheel a release publishes, sorted."""

    def stem(project: str) -> str:
        return f"{project.replace('-', '_')}-{version}"

    # the manifest sources under backends/ are templates (@VERSION@), not JSON: read the name line
    names_of = [
        re.search(r'^  "name": "(.*)",$', source.read_text(), re.M).group(1)
        for source in (ROOT / "backends").glob("*/aerie.json")
    ]
    backends = sorted(distribution_of({"name": name}) for name in names_of if name != CUDA)
    python_tags = ["cp312-abi3", *(f"cp{v}-cp{v}t" for v in FREE_THREADED)]
    names = []
    for plat in PLATFORMS:
        names += [f"{stem(BINDING)}-{tag}-{plat}.whl" for tag in python_tags]
        names += [f"{stem(project)}-py3-none-{plat}.whl" for project in backends]
        if plat.startswith("manylinux"):
            names.append(f"{stem(distribution_of({'name': CUDA}))}-py3-none-{plat}.whl")
    return sorted(names)


def verify(version: str, folder: Path) -> None:
    """Stop, naming the difference, unless ``folder`` holds exactly the wheels of ``wheel_set``."""
    want = set(wheel_set(version))
    have = {path.name for path in folder.glob("*.whl")}
    if have != want:
        raise SystemExit(
            f"{folder} holds {len(have)} wheels, the release set is {len(want)}; "
            f"missing: {sorted(want - have)}; unexpected: {sorted(have - want)}"
        )
    print(f"the release set: {len(want)} wheels")


if __name__ == "__main__":
    if len(sys.argv) in (2, 3) and sys.argv[1] == "build":
        build(Path(sys.argv[2]) if len(sys.argv) == 3 else WHEELS)
    elif sys.argv[1:] == ["extension"]:
        print(extension_name())
    elif sys.argv[1:] == ["names"]:
        print("\n".join([BINDING, *(distribution_of(manifest_of(f)) for f in backend_folders())]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) == 3 and sys.argv[1] == "set":
        print("\n".join(wheel_set(sys.argv[2])))
    elif len(sys.argv) == 4 and sys.argv[1] == "verify":
        verify(sys.argv[2], Path(sys.argv[3]))
    else:
        usage = (
            "python ci/wheels.py build [out_dir] | extension | names | "
            "check <version> <project>... | set <version> | verify <version> <folder>"
        )
        raise SystemExit(f"usage: {usage}")
