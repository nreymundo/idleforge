#!/usr/bin/env python3
"""Offline audit of publication candidates. Exit 1 for blockers, 2 for scan failures.

Review findings require human sign-off; use --strict-review to make them fail CI.
Pass file paths relative to the repository to scan an exact publishing selection.
"""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ('.editorconfig', '.gitattributes', '.gitleaksignore', '.pre-commit-config.yaml', 'Makefile',
              '.gitignore', '.env.example', 'AGENTS.md', 'LICENSE', 'NOTICE',
              'README.md', 'compose.yaml', 'renovate.json', 'idleforge', 'SECURITY.md', 'THIRD_PARTY.md')
TREES = ('services', 'scripts', 'manifests', 'tests', 'docs', '.github')
PRIVATE_DIRS = {'.git', '__pycache__', 'cache', 'data', 'inputs', 'local', 'models',
                'node_modules', 'outputs', 'private', 'state', 'tmp', 'datasets', 'projects',
                'workflows', '.venv', '.ssh', '.aws'}
BLOCKED_SUFFIXES = {'.gguf', '.safetensors', '.ckpt', '.bin', '.pt', '.pth', '.onnx',
                    '.pem', '.key', '.p12', '.pfx', '.log', '.sqlite', '.sqlite3', '.pyc',
                    '.db', '.sql', '.gz', '.7z', '.kdbx', '.env', '.bak', '.orig', '.part',
                    '.basalt', '.zip'}
MAX_BYTES = 2 * 1024 * 1024

SECRET_VALUE = re.compile(
    r'(?:^|[\s\[{,])(?:export\s+)?[\'\"]?([\w.-]+)[\'\"]?\s*[:=]\s*(.*)')
SECRET_FIELD = re.compile(
    r'(?:^|[_.-])(?:api[_.-]?key|access[_.-]?key(?:[_.-]?id)?|token|password|passwd|'
    r'secret|credentials?|authorization|private[_.-]?key)$', re.I)
PLACEHOLDER = re.compile(
    r'(?:\$\{[A-Za-z_][\w]*(?::?[-?][^}]*)?\}|\$[A-Za-z_][\w]*|'
    r'<[a-z][\w -]*>|(?:YOUR|EXAMPLE|PLACEHOLDER|REPLACE(?:_WITH)?|CHANGE)_?[\w-]*|'
    r'change-?me|redacted|null|none)', re.I)
SECRET_PATTERNS = {
    'private-key': r'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----',
    'provider-token': (r'\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|'
                       r'github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}|'
                       r'xox[baprs]-[A-Za-z0-9-]{15,}|sk-(?:[A-Za-z0-9_-]{20,})|'
                       r'AIza[A-Za-z0-9_-]{35})\b'),
    'bearer-token': r'(?i)\bbearer\s+[a-z0-9_=.~-]{16,}',
    'url-credentials': r'\b[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]+@',
    'url-secret-query': (r'(?i)[?&](?:access_token|api[_-]?key|password|secret|token|'
                         r'x-amz-signature|x-goog-signature)=[A-Za-z0-9%_\-]{8,}'),
}
PRIVACY_PATTERNS = {
    'local-filesystem-path': r'(?i)(?:/(?:home|users|mnt|media|run/media)/[^\s/]+|\b[A-Z]:\\[^\s]+|file://)',
    'private-hostname': r'(?i)\b(?:[a-z0-9-]+\.)+(?:local|lan|internal|home\.arpa)\b',
    'email-address': r'(?i)(?<![\w.%+-])[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b',
}
SECRET_PATTERNS = {key: re.compile(value) for key, value in SECRET_PATTERNS.items()}
PRIVACY_PATTERNS = {key: re.compile(value) for key, value in PRIVACY_PATTERNS.items()}
IPV4 = re.compile(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])')
LAN_RANGES = tuple(map(ipaddress.ip_network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
INPUT_NODE = re.compile(r'(?i)(?:^|_)load(?:image|audio|video|mask)|^urlinput')
TEXT_NODES = {'CLIPTextEncode', 'PrimitiveStringMultiline', 'MarkdownNote', 'Note',
              'TextEncodeQwenImageEdit', 'TextEncodeQwenImageEditPlus'}


def private_dir(path):
    return path.name.lower() in PRIVATE_DIRS and path.parts != ('.github', 'workflows')


def private_file(path):
    name = path.name.lower()
    return (any(private_dir(parent) for parent in path.parents)
            or (name.startswith('.env') and path.as_posix() not in {
                '.env.example', 'services/common/caddy/.env.example'})
            or name.startswith(('credentials.', 'secrets.')) or '.local.' in name
            or '.sqlite' in name or '.tar' in name
            or name in {'id_rsa', 'id_ed25519', 'id_ecdsa', '.netrc', '.npmrc', '.pypirc'}
            or path.suffix.lower() in BLOCKED_SUFFIXES)


def candidates():
    yield from (Path(name) for name in ROOT_FILES if (ROOT / name).is_file())
    for tree in TREES:
        start = ROOT / tree
        if start.is_symlink():
            yield Path(tree)
        elif start.is_dir():
            for directory, dirs, names in os.walk(start):
                base = Path(directory).relative_to(ROOT)
                dirs[:] = sorted(d for d in dirs if not private_dir(base / d))
                yield from (base / name for name in dirs if (ROOT / base / name).is_symlink())
                yield from (base / name for name in sorted(names) if not private_file(base / name))


def literal_secret(value, *, env_file=False):
    value = value.strip()
    if value.startswith(('"', "'")):
        quote = value[0]
        closing = value.find(quote, 1)
        value = value[1:closing] if closing > 0 else value[1:]
    elif env_file:
        value = re.split(r'\s+#', value, maxsplit=1)[0].strip()
    elif not re.fullmatch(r'[\w.!~+/=@:%-]+|\$\{[^}]+\}', value.rstrip(',')):
        return False
    if value.startswith('${') and ':-' in value and value.endswith('}'):
        return literal_secret(value[2:-1].split(':-', 1)[1], env_file=True)
    if value.startswith('${') and '-' in value.split('?', 1)[0] and value.endswith('}'):
        return literal_secret(value[2:-1].split('-', 1)[1], env_file=True)
    return bool(value and not PLACEHOLDER.fullmatch(value))


def scan_text(text, env_file):
    for number, line in enumerate(text.splitlines(), 1):
        for rule, pattern in SECRET_PATTERNS.items():
            if pattern.search(line):
                yield 'block', rule, number
        assignment = SECRET_VALUE.search(line)
        # Unquoted YAML booleans are switches, not credential strings.
        if (assignment and SECRET_FIELD.search(assignment[1])
                and (env_file or assignment[2].strip().lower() not in {'true', 'false'})
                and literal_secret(assignment[2], env_file=env_file)):
            yield 'block', 'credential-assignment', number
        for rule, pattern in PRIVACY_PATTERNS.items():
            if pattern.search(line):
                yield 'review', rule, number
        if any(ip in block for match in IPV4.finditer(line)
               for ip in [parse_ipv4(match[0])] if ip is not None for block in LAN_RANGES):
            yield 'review', 'private-ipv4', number


def parse_ipv4(value):
    try:
        return ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        return None


def workflow_rules(document):
    pending = [document]
    found = set()
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            node_type = item.get('type') or item.get('class_type')
            widgets = item.get('widgets_values', item.get('inputs', {}))
            if isinstance(node_type, str):
                if isinstance(widgets, dict):
                    values = widgets.values()
                elif isinstance(widgets, list):
                    values = widgets
                else:
                    values = ()
                if INPUT_NODE.search(node_type) and any(isinstance(v, str) and v.strip() for v in values):
                    found.add('workflow-input-selection')
                if node_type in TEXT_NODES and any(isinstance(v, str) and v.strip() for v in values):
                    found.add('workflow-authored-text')
            if {'workflow', 'prompt', 'history', 'client_id', 'user_id', 'session_id'} & item.keys():
                found.add('workflow-embedded-metadata')
            pending.extend(item.values())
        elif isinstance(item, str):
            if re.search(r'(?i)\bhttps?://', item):
                found.add('workflow-external-url')
            if re.search(r'(?i)\bdata:[^;,\s]+;base64,', item):
                found.add('workflow-embedded-asset')
    for rule in sorted(found):
        yield ('block' if rule == 'workflow-embedded-asset' else 'review'), rule, None


def audit(path):
    if not path.parts or path.is_absolute() or '..' in path.parts:
        return [('error', 'invalid-candidate-path', None)]
    # Explicit workflow scans are for sanitization, never permission to stage.
    if private_file(path.relative_to('workflows') if path.parts[0] == 'workflows' else path):
        return [('block', 'private-file-type', None)]
    source = ROOT / path
    if any((ROOT / part).is_symlink() for part in (path, *path.parents)):
        return [('block', 'symlink-candidate', None)]
    try:
        if not source.is_file():
            return [('error', 'candidate-not-regular-file', None)]
        with source.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return [('error', 'candidate-too-large', None)]
    except OSError:
        return [('error', 'candidate-unreadable-as-utf8', None)]
    return audit_bytes(path, data)


def audit_bytes(path, data):
    try:
        text = data.decode('utf-8-sig')
    except UnicodeError:
        return [('error', 'candidate-unreadable-as-utf8', None)]
    if '\x00' in text:
        return [('error', 'binary-candidate', None)]
    findings = list(scan_text(text, path.name == '.env.example'))
    if path.parts[0] == 'workflows' and path.suffix.lower() == '.json':
        try:
            findings.extend(workflow_rules(json.loads(text)))
        except (ValueError, RecursionError):
            findings.append(('error', 'invalid-workflow-json', None))
    return findings


def indexed_files():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, stderr=subprocess.DEVNULL)

    if git('rev-parse', '--show-prefix').strip():
        raise ValueError('not repository root')
    for record in git('ls-files', '--stage', '-z').split(b'\0'):
        if not record:
            continue
        header, filename = record.split(b'\t', 1)
        mode, oid, stage = header.split()
        path = Path(os.fsdecode(filename))
        if stage != b'0' or mode not in (b'100644', b'100755'):
            yield path, [('block', 'non-regular-index-entry', None)]
        elif private_file(path) or not (path.as_posix() in ROOT_FILES or path.parts[0] in TREES):
            yield path, [('block', 'private-or-unapproved-path', None)]
        elif int(git('cat-file', '-s', oid)) > MAX_BYTES:
            yield path, [('error', 'candidate-too-large', None)]
        else:
            yield path, audit_bytes(path, git('cat-file', 'blob', oid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path, help='exact repository-relative files to audit')
    parser.add_argument('--strict-review', action='store_true', help='fail on human-review findings')
    parser.add_argument('--staged', action='store_true', help='scan the entire Git index, not working files')
    args = parser.parse_args()
    if args.staged and args.paths:
        parser.error('--staged cannot be combined with paths')
    if args.staged:
        try:
            results = list(indexed_files())
        except (OSError, ValueError, subprocess.CalledProcessError):
            print('Cannot read Git index at project root.', file=sys.stderr)
            return 2
    else:
        results = [(path, audit(path)) for path in sorted(set(args.paths or candidates()))]
    counts = dict.fromkeys(('block', 'review', 'error'), 0)
    for path, findings in results:
        for severity, rule, number in findings:
            counts[severity] += 1
            # Never include matched text, values, exception details, or raw control characters.
            location = repr(path.as_posix()) if rule != 'invalid-candidate-path' else '<invalid path>'
            print(f'{severity}: {location}{f":{number}" if number else ""}: {rule}')
    print(f'{len(results)} candidate(s); {counts["block"]} blocker(s), '
          f'{counts["review"]} review finding(s), {counts["error"]} error(s).')
    if counts['error'] or not results:
        return 2
    return int(bool(counts['block'] or (args.strict_review and counts['review'])))


if __name__ == '__main__':
    sys.exit(main())
