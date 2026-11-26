"""Read NumPy ``.npz`` archives that something else may have written.

``np.load`` builds each array at the shape its header declares before it
reads the data, so a 254-byte file declaring 2**42 numbers asks for 32 TiB,
and a compressed member can unpack to far more than the file holds. SYNTHIA
saves with ``np.savez``, which stores members uncompressed, so here every
member must be stored, and every array must fit in the bytes its member
takes on disk, before any array is built. Reading a file then never takes
more memory than the file's own size.
"""

from __future__ import annotations

import io
import math
import os
import zipfile
from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

_ARRAY_SUFFIX: Final = ".npy"

# The dtype is whatever the file holds, as with np.load; each caller checks it.
type Saved = NDArray[Any]


def read_npz(path: Path) -> dict[str, Saved]:
    """Return the arrays ``np.savez`` saved in ``path``, by name, refusing pickles.

    Raises:
        ValueError: If a member is compressed, the members claim more bytes
            than the file holds, an array declares more data than its member
            holds, or a member is not an array.
        zipfile.BadZipFile: If ``path`` is not a zip archive.
        EOFError: If a member ends early.
        OSError: If ``path`` cannot be read.
    """
    with path.open("rb") as file, zipfile.ZipFile(file) as archive:
        members = archive.infolist()
        for member in members:
            if member.compress_type != zipfile.ZIP_STORED:
                message = f"{member.filename} is compressed; saved arrays are stored"
                raise ValueError(message)
        claimed = sum(member.compress_size for member in members)
        size = os.fstat(file.fileno()).st_size
        if claimed > size:
            message = f"{path.name} claims {claimed:,} bytes in a file of {size:,}"
            raise ValueError(message)
        return {
            member.filename.removesuffix(_ARRAY_SUFFIX): _array(archive, member)
            for member in members
        }


def _array(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> Saved:
    # One read, so the bytes checked are the bytes the array is built from.
    data = io.BytesIO(archive.read(member))
    version = np.lib.format.read_magic(data)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(data)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(data)
    else:
        message = f"{member.filename} is an array of format {version}"
        raise ValueError(message)
    declared = math.prod(shape) * dtype.itemsize
    if declared > len(data.getbuffer()) - data.tell():
        message = f"{member.filename} declares {declared:,} bytes it does not hold"
        raise ValueError(message)
    data.seek(0)
    return np.lib.format.read_array(data, allow_pickle=False)
