import numpy as np
import pytest
from PIL import Image

from fede.eal.native_frame_spool import DiskFrameSpool, new_frame_store


def test_camera_spool_retains_all_exact_pixels_with_one_resident_frame(tmp_path):
    spool = DiskFrameSpool(tmp_path / "frames")
    expected = []
    for index in range(60):
        pixels = np.full((32, 48, 3), index, dtype=np.uint8)
        expected.append(pixels.copy())
        spool.append((f"media/{index:06d}.png", pixels))
        pixels[:] = 0
        assert spool.resident_pixel_bytes == expected[-1].nbytes
    assert len(spool) == 60
    assert len(list((tmp_path / "frames").glob("*.png"))) == 60
    for index, (relative, pixels) in enumerate(spool):
        assert relative == f"media/{index:06d}.png"
        assert np.array_equal(pixels, expected[index])
        assert not pixels.flags.writeable
    assert reversed(spool).__next__()[0] == "media/000059.png"


def test_spool_stores_each_frame_once_as_the_bundle_payload(tmp_path):
    """The spool writes the bytes the sealed bundle keeps, so it links them."""
    spool = DiskFrameSpool(tmp_path / "frames")
    pixels = np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3)
    spool.append(("media/ego/frame.png", pixels))
    linked = list(spool.encoded_paths())
    assert [reference for reference, _ in linked] == ["media/ego/frame.png"]
    stored = linked[0][1]
    assert stored.suffix == ".png"
    with Image.open(stored) as image:
        image.load()
        assert np.array_equal(np.asarray(image.convert("RGB"), dtype=np.uint8), pixels)


def test_depth_spool_preserves_dtype_nan_and_signed_zero(tmp_path):
    spool = DiskFrameSpool(tmp_path / "depth")
    depth = np.array([[np.nan, -0., 1.25]], dtype=np.float32)
    spool.append(("depth/first.npy", depth))
    spool.append(("depth/second.npy", np.ones((1, 3), dtype=np.float32)))
    assert spool[0][1].tobytes() == depth.tobytes()
    with pytest.raises(TypeError, match="unbounded"):
        spool[:]


def test_runtime_spool_resets_preserve_earlier_frames(tmp_path, monkeypatch):
    monkeypatch.delenv("FEDE_EAL_FRAME_SPOOL_DIR", raising=False)
    assert new_frame_store("rgb") == []
    monkeypatch.setenv("FEDE_EAL_FRAME_SPOOL_DIR", str(tmp_path))
    first, second = new_frame_store("rgb"), new_frame_store("rgb")
    first.append(("first.png", np.zeros((2, 2, 3), dtype=np.uint8)))
    second.append(("second.png", np.ones((2, 2, 3), dtype=np.uint8)))
    assert first.directory != second.directory
    assert first[0][0] == "first.png"
