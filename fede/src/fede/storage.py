"""Count stored artifact bytes without double-counting CAS hard links."""
from __future__ import annotations

import os
import stat
from pathlib import Path


def unique_file_bytes(root: str | Path) -> int:
    """Return regular-file sizes once per (device, inode) within ``root``.

    This is a fresh filesystem snapshot, not a cached writer counter. Symlinks
    are not followed into external artifacts or directory cycles. A file that
    disappears during concurrent finalization no longer consumes this quota;
    other filesystem errors propagate instead of silently undercounting.
    """
    pending = [Path(root)]
    seen = set()
    total = 0
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):
                        identity = (info.st_dev, info.st_ino)
                        if identity not in seen:
                            seen.add(identity)
                            total += info.st_size
        except FileNotFoundError:
            continue
    return total
