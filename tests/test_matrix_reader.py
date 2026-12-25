import binascii
import gzip
import struct
import tarfile
import zipfile

import pytest

from actipy import reader


def _matrix_bytes(samples=100):
    """One packet of accelerometer samples at rest, over one second."""
    body = struct.pack("<IIIIII", 1700000000, 1700000001, samples, 0, 0, 0)
    body += struct.pack("<hhh", 0, 0, 8192) * samples
    packet = b"MDTCPACK" + struct.pack("<I", binascii.crc32(body)) + body
    return bytes(512) + struct.pack("<4sIHH", b"MDTC", 1, 4, 250) + packet


@pytest.mark.parametrize(
    "name", ["s.bin", "s.bin.gz", "s.bin.zip", "s.zip", "s.tar.gz", "s.tgz"]
)
def test_read_device_reads_compressed_matrix_files(tmp_path, name):
    source = tmp_path / "recording.bin"
    source.write_bytes(_matrix_bytes())
    path = tmp_path / name
    if name.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.write(source, "recording.bin")
    elif name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "w:gz") as archive:
            archive.add(source, "recording.bin")
    elif name.endswith(".gz"):
        path.write_bytes(gzip.compress(source.read_bytes()))
    else:
        path.write_bytes(source.read_bytes())

    data, info = reader.read_device(
        str(path),
        lowpass_hz=None,
        calibrate_gravity=False,
        detect_nonwear=False,
        resample_hz=None,
        verbose=False,
    )

    assert info["Device"] == "Matrix"
    assert len(data) == 100
    assert data["z"].iloc[0] == pytest.approx(8192 * 4 / 32767, abs=1e-6)
