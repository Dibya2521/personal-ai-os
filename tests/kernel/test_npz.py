import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from synthia.kernel.npz import read_npz

# A zip central directory entry starts with this signature; its 4-byte
# compressed size sits 20 bytes in.
CENTRAL_ENTRY = b"PK\x01\x02"
COMPRESSED_SIZE_AT = 20


def array_bytes(array: np.ndarray, version: tuple[int, int] = (1, 0)) -> bytes:
    data = io.BytesIO()
    np.lib.format.write_array(data, array, version=version, allow_pickle=True)
    return data.getvalue()


def archive(
    tmp_path: Path, members: dict[str, bytes], compression: int = zipfile.ZIP_STORED
) -> Path:
    path = tmp_path / "saved.npz"
    with zipfile.ZipFile(path, "w", compression) as written:
        for name, data in members.items():
            written.writestr(name, data)
    return path


def test_arrays_come_back_by_name_in_either_header_format(tmp_path: Path) -> None:
    path = archive(
        tmp_path,
        {
            "small.npy": array_bytes(np.arange(3, dtype=np.int64)),
            "wide.npy": array_bytes(np.ones((2, 2)), version=(2, 0)),
        },
    )

    arrays = read_npz(path)

    assert arrays.keys() == {"small", "wide"}
    assert arrays["small"].tolist() == [0, 1, 2]
    assert arrays["wide"].tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_what_np_savez_writes_is_read(tmp_path: Path) -> None:
    path = tmp_path / "saved.npz"
    np.savez(path, text=np.array("hello"), numbers=np.arange(4))

    arrays = read_npz(path)

    assert (str(arrays["text"]), arrays["numbers"].tolist()) == ("hello", [0, 1, 2, 3])


def test_a_compressed_member_is_refused(tmp_path: Path) -> None:
    path = archive(
        tmp_path, {"zeros.npy": array_bytes(np.zeros(1000))}, zipfile.ZIP_DEFLATED
    )

    with pytest.raises(ValueError, match=r"zeros\.npy is compressed"):
        read_npz(path)


def test_members_claiming_more_than_the_file_are_refused(tmp_path: Path) -> None:
    path = archive(tmp_path, {"small.npy": array_bytes(np.arange(3))})
    data = bytearray(path.read_bytes())
    at = data.index(CENTRAL_ENTRY) + COMPRESSED_SIZE_AT
    data[at : at + 4] = struct.pack("<I", 1 << 30)
    path.write_bytes(data)

    with pytest.raises(ValueError, match=r"claims 1,073,741,824 bytes in a file of"):
        read_npz(path)


def test_an_array_declaring_more_than_it_holds_is_refused(tmp_path: Path) -> None:
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f8", "fortran_order": False, "shape": (2**42,)}
    )
    path = archive(tmp_path, {"huge.npy": header.getvalue() + bytes(8)})

    with pytest.raises(
        ValueError, match=r"huge\.npy declares 35,184,372,088,832 bytes"
    ):
        read_npz(path)


@pytest.mark.parametrize(
    "member",
    [
        pytest.param(b"not an array at all", id="not an array"),
        pytest.param(array_bytes(np.arange(2), version=(3, 0)), id="format 3.0"),
        pytest.param(array_bytes(np.array([{"a": 1}], dtype=object)), id="pickled"),
    ],
)
def test_a_member_that_is_not_a_plain_array_is_refused(
    tmp_path: Path, member: bytes
) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - each case words it its own way
        read_npz(archive(tmp_path, {"x.npy": member}))


def test_a_file_that_is_not_an_archive_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "saved.npz"
    path.write_bytes(b"not a zip")

    with pytest.raises(zipfile.BadZipFile):
        read_npz(path)
