"""Existing brain files are kept, never auto-replaced (flybrain/data.py).

A locally built .npz never matches the pinned release sha256 (zip entries carry
the build time), so a mismatch must warn, not overwrite. A file that is not a
readable archive at all is the exception: it cannot be a local build, so it is
replaced instead of kept forever (PACKAGE.md: "a corrupt file is replaced
instead of kept").
"""
import hashlib
import io
import struct
import zipfile

from flybrain import data as data_mod


def _local_build():
    """Bytes of a readable .npz that is not the pinned release (a local build)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(zipfile.ZipInfo("ids.npy", date_time=(2026, 1, 1, 0, 0, 0)), b"a local build")
    return buf.getvalue()


def _setup(tmp_path, monkeypatch, existing):
    good = b"the real brain bytes"
    monkeypatch.setattr(data_mod, "FILES", {"brain.npz": hashlib.sha256(good).hexdigest()})
    source = tmp_path / "source"
    source.mkdir()
    (source / "brain.npz").write_bytes(good)
    target = tmp_path / "data"
    target.mkdir()
    (target / "brain.npz").write_bytes(existing)
    return good, source, target


def test_download_keeps_a_differing_existing_file_and_warns(tmp_path, monkeypatch, capsys):
    _, source, target = _setup(tmp_path, monkeypatch, _local_build())

    data_mod.download(target, url=source.as_uri())

    assert (target / "brain.npz").read_bytes() == _local_build()
    assert "differs from the prebuilt release; keeping it" in capsys.readouterr().err


def test_download_force_replaces_a_differing_existing_file(tmp_path, monkeypatch):
    good, source, target = _setup(tmp_path, monkeypatch, _local_build())

    data_mod.download(target, url=source.as_uri(), force=True)

    assert (target / "brain.npz").read_bytes() == good


def test_ensure_data_keeps_existing_files_without_downloading(tmp_path, monkeypatch):
    _, _, target = _setup(tmp_path, monkeypatch, _local_build())
    monkeypatch.setattr(data_mod, "RELEASE_URL", (tmp_path / "missing").as_uri())

    assert data_mod.ensure_data(target) == target
    assert (target / "brain.npz").read_bytes() == _local_build()


def test_download_survives_another_download_publishing_first(tmp_path, monkeypatch):
    good, source, target = _setup(tmp_path, monkeypatch, _local_build())
    original_replace = type(target).replace
    first_publish = True

    def replace_after_other_download(partial, destination):
        nonlocal first_publish
        if first_publish:
            first_publish = False
            # Finish a second download after the first verified its checksum,
            # but before it has moved the verified file into place.
            data_mod.download(target, url=source.as_uri(), force=True)
        return original_replace(partial, destination)

    monkeypatch.setattr(type(target), "replace", replace_after_other_download)
    data_mod.download(target, url=source.as_uri(), force=True)

    assert (target / "brain.npz").read_bytes() == good
    assert sorted(p.name for p in target.iterdir()) == ["brain.npz"]


def test_download_replaces_a_corrupt_existing_file(tmp_path, monkeypatch, capsys):
    good, source, target = _setup(tmp_path, monkeypatch, b"truncated download, not an archive")

    data_mod.download(target, url=source.as_uri())

    assert (target / "brain.npz").read_bytes() == good
    assert "not a readable archive" in capsys.readouterr().err


def test_ensure_data_replaces_a_corrupt_existing_file(tmp_path, monkeypatch):
    good, source, target = _setup(tmp_path, monkeypatch, b"")
    monkeypatch.setattr(data_mod, "RELEASE_URL", source.as_uri())

    assert data_mod.ensure_data(target) == target
    assert (target / "brain.npz").read_bytes() == good


def _corrupt_deflated():
    """A compressed .npz whose deflate stream itself is corrupt.

    testzip() decompresses entries, so this raises zlib.error rather than
    returning a bad-CRC name: setting the first block's BTYPE bits to the
    reserved value 0b11 makes the stream undecodable from byte one.
    """
    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, ids=np.arange(10000))
    raw = bytearray(buf.getvalue())
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    first_payload = 30 + name_len + extra_len
    raw[first_payload] = (raw[first_payload] & ~0b110) | 0b110
    return bytes(raw)


def test_download_replaces_a_corrupt_compressed_archive(tmp_path, monkeypatch, capsys):
    good, source, target = _setup(tmp_path, monkeypatch, _corrupt_deflated())

    data_mod.download(target, url=source.as_uri())

    assert (target / "brain.npz").read_bytes() == good
    assert "not a readable archive" in capsys.readouterr().err


def test_ensure_data_replaces_a_corrupt_compressed_archive(tmp_path, monkeypatch):
    good, source, target = _setup(tmp_path, monkeypatch, _corrupt_deflated())
    monkeypatch.setattr(data_mod, "RELEASE_URL", source.as_uri())

    assert data_mod.ensure_data(target) == target
    assert (target / "brain.npz").read_bytes() == good
