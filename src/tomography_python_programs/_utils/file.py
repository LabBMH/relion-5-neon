import os
from os import PathLike
from pathlib import Path
from typing import List, Sequence


_KNOWN_ALNUM_SUFFIXES = frozenset({
    '.bz2', '.dm3', '.dm4', '.h5', '.hdf5', '.lz4', '.zst', '.7z',
})


def _is_file_extension(suffix: str) -> bool:
    if len(suffix) < 2 or not suffix.startswith('.'):
        return False
    ext = suffix[1:]
    return ext.isalpha() or suffix.lower() in _KNOWN_ALNUM_SUFFIXES


def basename(path: os.PathLike) -> str:
    p = Path(Path(path).name)
    while _is_file_extension(p.suffix) and p.stem != str(p):
        p = Path(p.stem)
    return str(p)


def write_empty_file(filename: os.PathLike) -> None:
    open(filename, mode='w').close()


def match_filenames(
        source: Sequence[PathLike], to_match: Sequence[PathLike]
) -> List:
    """Match filenames which have common basenames."""
    cache = {basename(f): f for f in to_match}
    source_file_basenames = [basename(f) for f in source]
    return [cache.get(name, None) for name in source_file_basenames]
