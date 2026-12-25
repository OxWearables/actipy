import pytest

from actipy.read_cwa import resolve_path


@pytest.mark.parametrize(
    ("path", "name", "extension"),
    [
        ("data/sample.cwa.gz", "sample", ".cwa"),
        ("data/sample.bin.tar.gz", "sample", ".bin"),
        ("data/sample.dat", "sample", ".dat"),
        ("data/sample", "sample", ""),
        ("data/P01.visit1.cwa.gz", "P01.visit1", ".cwa"),
        ("data/P01.visit2.CWA", "P01.visit2", ".CWA"),
        ("data/P01.2024.01.05.gt3x", "P01.2024.01.05", ".gt3x"),
    ],
)
def test_resolve_path_keeps_dots_in_the_recording_name(path, name, extension):
    assert resolve_path(path)[1:] == (name, extension)
