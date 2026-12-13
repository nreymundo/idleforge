from pathlib import Path


# Proton games may rename their process but still use a Wine server.
NAMES = {b'wineserver', b'wineserver64', b'wine', b'wine64', b'proton', b'gw2-64.exe', b'gw2.exe'}


def matches(proc=Path('/proc')):
    for path in proc.glob('[0-9]*/comm'):
        try:
            name = path.read_bytes().strip()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if name.lower() in NAMES:
            yield path.parent.name, name.decode('ascii')


def blocked(setting):
    return setting != '0' and any(matches())
