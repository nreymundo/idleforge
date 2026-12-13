#!/usr/bin/env python3
"""Back up local AI workspace state while all services are stopped."""

import argparse
import errno
import filecmp
import gzip
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE = ("data", "inputs", "outputs", "datasets", "projects", "workflows", "local")
TREES = (*STATE, "models", "services")
MODEL_TREES = (("models",), ("data", "ollama", "models"))
EXCLUDED_TREES = (
    ("data", "heiss", "logs"),
    ("data", "heiss", ".thumbnails"),
    ("models", "lost+found"),
    ("outputs", "images", "benchmark"),
)


def private_config(name):
    return (
        name == ".env" or (name.startswith(".env.") and name != ".env.example")
        or name.endswith((".key", ".pem"))
    )


def excluded(parts, include_models):
    roots = EXCLUDED_TREES if include_models else EXCLUDED_TREES + MODEL_TREES
    return (
        any(part in {".git", "__pycache__", ".pytest_cache"} for part in parts)
        or any(parts[:len(prefix)] == prefix for prefix in roots)
    )


def included(parts, include_models=True):
    name = parts[-1]
    if excluded(parts, include_models) or name.endswith((".log", ".pyc")):
        return False
    if len(parts) == 1:
        return private_config(name)
    if parts[0] == "services":
        return private_config(name)
    if parts[0] == "outputs" and len(parts) == 2:
        if name == "visual-benchmark.txt" or name.startswith("gpu-idle-"):
            return False
    return parts[0] in STATE or parts[0] == "models"


def tree_files(parent, parts, include_models):
    if excluded(parts, include_models):
        return
    try:
        mode = parent.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISDIR(mode):
        for child in sorted(parent.iterdir()):
            yield from tree_files(child, (*parts, child.name), include_models)
    elif len(parts) == 1 or included(parts, include_models) or (
        stat.S_ISLNK(mode) and parts[0] == "services"
    ):
        if len(parts) == 1 or not stat.S_ISREG(mode):
            raise ValueError(f"unexpected file type: {parent}")
        yield parent, "/".join(parts)


def local_files(root, include_models):
    for child in sorted(root.iterdir()):
        if private_config(child.name):
            if not stat.S_ISREG(child.lstat().st_mode):
                raise ValueError(f"not a regular file: {child}")
            yield child, child.name
    for tree in TREES:
        yield from tree_files(root / tree, (tree,), include_models)


def check_archive_path(root, archive):
    if archive.is_relative_to(root):
        parts = archive.relative_to(root).parts
        if not parts or parts[0] in TREES or len(parts) == 1 and private_config(parts[0]):
            raise ValueError("place the archive outside the managed state directories and private config paths")


def backup(root, archive, include_models):
    check_archive_path(root, archive)
    if os.path.lexists(archive):
        raise FileExistsError(f"archive already exists: {archive}")
    with tempfile.NamedTemporaryFile(dir=archive.parent, prefix=".state-") as temporary:
        with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=1) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|") as bundle:
                for source, name in local_files(root, include_models):
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                    with os.fdopen(os.open(source, flags), "rb") as handle:
                        metadata = os.fstat(handle.fileno())
                        if not stat.S_ISREG(metadata.st_mode):
                            raise ValueError(f"not a regular file: {source}")
                        item = tarfile.TarInfo(name)
                        item.size = metadata.st_size
                        item.mtime = int(metadata.st_mtime)
                        item.mode = 0o600
                        bundle.addfile(item, handle)
        temporary.flush()
        os.link(temporary.name, archive)


def validate_member(item):
    parts = tuple(item.name.split("/"))
    if (any(part in {"", ".", ".."} or "\\" in part or "\0" in part for part in parts)
            or not included(parts)
            or item.type not in {tarfile.REGTYPE, tarfile.AREGTYPE}
            or item.size < 0 or item.sparse is not None):
        raise ValueError(f"unsafe archive member: {item.name!r}")
    return parts


def open_private(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def stage_archive(archive, staging):
    files = []
    with gzip.open(archive, "rb") as zipped:
        with tarfile.open(fileobj=zipped, mode="r|") as bundle:
            for item in bundle:
                parts = validate_member(item)
                staged = staging.joinpath(*parts)
                staged.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with bundle.extractfile(item) as source, open_private(staged) as target:
                    shutil.copyfileobj(source, target)
                files.append(parts)
        # Read through the gzip trailer, even if tar stopped at its end marker.
        while zipped.read(128 * 1024):
            pass
    return files


def check_fresh(root):
    for source, name in local_files(root, include_models=True):
        # The checkout may already contain the public workflow copies.
        if not name.startswith("workflows/") or private_config(source.name):
            raise ValueError(f"restore requires a fresh checkout; local state exists: {name}")


def pending_files(root, staging, files):
    for parts in files:
        parents = root
        for part in parts[:-1]:
            parents /= part
            if os.path.lexists(parents) and not stat.S_ISDIR(parents.lstat().st_mode):
                raise ValueError(f"restore parent is not a real directory: {parents}")
        target = root.joinpath(*parts)
        staged = staging.joinpath(*parts)
        if os.path.lexists(target):
            if (parts[0] == "workflows" and stat.S_ISREG(target.lstat().st_mode)
                    and filecmp.cmp(staged, target, shallow=False)):
                continue
            raise FileExistsError(f"restore would overwrite: {target}")
        yield staged, target


def install_files(root, pending):
    created = []
    try:
        for staged, target in pending:
            parent = root
            for part in target.relative_to(root).parts[:-1]:
                parent /= part
                try:
                    parent.mkdir(mode=0o700)
                except FileExistsError:
                    if not stat.S_ISDIR(parent.lstat().st_mode):
                        raise
                else:
                    created.append((parent, True))
            try:
                os.link(staged, target)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                with staged.open("rb") as source, open_private(target) as output:
                    created.append((target, False))
                    shutil.copyfileobj(source, output)
            else:
                created.append((target, False))
    except BaseException:
        for path, is_directory in reversed(created):
            if is_directory:
                path.rmdir()
            else:
                path.unlink()
        raise


def restore(root, archive):
    check_archive_path(root, archive)
    check_fresh(root)
    with tempfile.TemporaryDirectory(dir=root, prefix=".restore-") as temporary:
        staging = Path(temporary)
        files = stage_archive(archive, staging)
        install_files(root, list(pending_files(root, staging, files)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Archives contain unencrypted private data. Keep them on encrypted storage.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("backup", help="create a private gzip tar archive")
    save.add_argument("archive", type=Path)
    save.add_argument("--include-models", action="store_true", help="also copy shared and Ollama models")
    load = commands.add_parser("restore", help="restore into a fresh checkout without overwriting files")
    load.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.absolute()
    try:
        archive = archive.parent.resolve() / archive.name
        if args.command == "backup":
            backup(ROOT, archive, args.include_models)
        else:
            restore(ROOT, archive)
    except (OSError, ValueError, tarfile.TarError, EOFError) as error:
        print(f"state: {error}", file=sys.stderr)
        return 1
    print(f"{args.command.capitalize()} complete: {archive}")
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
