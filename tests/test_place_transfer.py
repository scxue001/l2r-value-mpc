import tarfile

import pytest

from scripts.package_place_experiments import pack, verify


def test_transfer_round_trip_and_corruption(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "sample.pt"
    source.write_bytes(b"checkpoint bytes")
    output = tmp_path / "transfer.tar.gz"
    manifest = pack(root, [source], output, "manifest.json", "example-commit")
    verify(root, manifest)
    with tarfile.open(output) as archive:
        assert archive.getnames() == ["sample.pt", "manifest.json"]
        assert archive.extractfile("sample.pt").read() == source.read_bytes()
    with pytest.raises(FileExistsError):
        pack(root, [source], output, "manifest.json", "example-commit")
    source.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify(root, manifest)


def test_transfer_rejects_paths_outside_repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    with pytest.raises(ValueError):
        pack(root, [outside], tmp_path / "transfer.tar.gz", "manifest.json", "example-commit")
    with pytest.raises(ValueError):
        verify(root, {"files": {"../outside.pt": "anything"}})
