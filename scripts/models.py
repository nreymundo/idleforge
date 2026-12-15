#!/usr/bin/env python3
"""Inspect and restore shared model files from a checked-in inventory."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CHUNK = 1024 * 1024


def https_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment):
        raise ValueError("expected a credential-free HTTPS URL")
    return url


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def load_inventory():
    manifest = json.loads((ROOT / "manifests/models.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError("unsupported model inventory version")
    entries = manifest["files"]
    paths = set()
    ids = set()
    for entry in entries:
        name = entry["path"]
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != name
                or len(path.parts) < 2 or name in paths):
            raise ValueError(f"invalid or duplicate model path: {name}")
        paths.add(name)
        if path.parts[0] == 'visual':
            asset_id = entry['id']
            if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', asset_id) or asset_id in ids:
                raise ValueError(f'invalid or duplicate asset ID: {asset_id}')
            ids.add(asset_id)
            if not entry['type'] or not entry['architecture'] or not isinstance(entry['compatible_models'], list):
                raise ValueError(f'invalid asset metadata: {name}')
        if type(entry["bytes"]) is not int or entry["bytes"] <= 0:
            raise ValueError(f"invalid model size: {name}")
        if entry.get("sha256") and not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]):
            raise ValueError(f"invalid SHA-256: {name}")
        if entry.get("url"):
            https_url(entry["url"])
        if not (entry.get("url") and entry.get("sha256")) and not entry.get("backup"):
            raise ValueError(f"missing recovery or backup metadata: {name}")
    return entries


def downloadable(entry):
    return bool(entry.get('url') and entry.get('sha256') and not entry.get('backup'))


def local_file(relative):
    target = MODELS / relative
    # Refuse symlinks in model paths, including the destination itself.
    if target.resolve() != target:
        raise ValueError("symlinks are not allowed in model paths")
    try:
        info = target.lstat()
    except FileNotFoundError:
        return target, None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular file")
    return target, info.st_size


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(entry, target):
    if os.environ.get("REQUIRE_MODEL_MOUNT") == "1" and not MODELS.is_mount():
        raise ValueError(f"mount {MODELS} before downloading")
    target.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HTTPSRedirects())
    digest = hashlib.sha256()
    size = 0
    with tempfile.TemporaryDirectory(prefix=".model-download-", dir=target.parent) as temp:
        staged = Path(temp) / "model"
        with opener.open(entry["url"], timeout=30) as response, staged.open("xb") as output:
            while block := response.read(CHUNK):
                size += len(block)
                if size > entry["bytes"]:
                    raise ValueError("download exceeds expected size")
                digest.update(block)
                output.write(block)
            if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise ValueError("download does not match expected size and SHA-256")
            output.flush()
            os.fsync(output.fileno())
        staged.chmod(0o644)
        # Publish atomically without replacing an existing file, even if a concurrent run won.
        try:
            os.link(staged, target, follow_symlinks=False)
        except FileExistsError:
            existing, existing_size = local_file(entry["path"])
            if existing_size != size or sha256(existing) != entry["sha256"]:
                raise ValueError("destination appeared during download and failed verification")


def inspect(entry, command):
    name = entry["path"]
    if command == "list":
        recovery = (f"BACKUP REQUIRED: {entry['backup']}" if entry.get("backup")
                    else "download with SHA-256 verification")
        asset = f"\tasset: {entry['id']} ({entry['type']}, {entry['architecture']})" if 'id' in entry else ''
        print(f"{name}{asset}\t{entry['bytes']} bytes\t{recovery}"
              f"\tlicense: {entry.get('license') or 'unknown'}"
              f"\tsource: {entry.get('url') or entry.get('source') or 'unknown'}"
              f"\tsha256: {entry.get('sha256') or 'unknown'}")
        return
    target, size = local_file(name)
    if size is None:
        if command == "download" and downloadable(entry):
            download(entry, target)
            print(f"DOWNLOADED {name}")
            return
        raise ValueError(f"missing; restore from backup ({entry['backup']})" if entry.get("backup") else "missing")
    if size != entry["bytes"]:
        raise ValueError(f"expected {entry['bytes']} bytes, found {size}; existing file left untouched")
    if command == "download":
        suffix = "; back up this file" if entry.get("backup") else ""
        print(f"PRESENT {name}{suffix}")
    elif entry.get("sha256"):
        if sha256(target) != entry["sha256"]:
            raise ValueError("SHA-256 mismatch")
        print(f"VERIFIED {name}")
    else:
        print(f"SIZE ONLY {name}; SHA-256 unavailable, back up this file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "verify", "download"):
        command = commands.add_parser(name)
        scope = command.add_mutually_exclusive_group()
        scope.add_argument("--category", action="append", metavar="NAME",
                           help="filter by model category; repeat to select multiple categories")
        scope.add_argument("--asset", action="append", metavar="ID",
                           help="select one visual file by asset ID; repeat for multiple files")
        if name == "download":
            command.add_argument("--missing", action="store_true", required=True,
                                 help="download missing files only; never overwrite existing files")
    args = parser.parse_args()
    try:
        entries = load_inventory()
        if args.asset:
            assets = {e['id']: e for e in entries if e['path'].startswith('visual/')}
            if unknown := set(args.asset) - assets.keys():
                parser.error(f"unknown assets: {', '.join(sorted(unknown))}")
            entries = [assets[key] for key in dict.fromkeys(args.asset)]
        categories = {entry["path"].split("/", 1)[0] for entry in entries}
        if unknown := set(args.category or ()) - categories:
            parser.error(f"unknown categories: {', '.join(sorted(unknown))}; choose from {', '.join(sorted(categories))}")
        failed = False
        for entry in entries:
            if args.category and entry["path"].split("/", 1)[0] not in args.category:
                continue
            try:
                inspect(entry, args.command)
            except (OSError, ValueError, RuntimeError, HTTPException) as error:
                print(f"ERROR {entry['path']}: {error}", file=sys.stderr)
                failed = True
        return int(failed)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"models: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
