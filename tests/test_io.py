from pathlib import Path

import pytest
from cellpose import io
import numpy as np
import tifffile
import cv2


def test_get_image_files_filters_generated_outputs(tmp_path):
    image_files = ["cell1.png", "cell2.tif", "cell3.tiff"]
    excluded_files = ["cell1_masks.png", "cell2_flows.tif", "notes.txt"]

    for filename in image_files + excluded_files:
        (tmp_path / filename).touch()

    results = io.get_image_files(str(tmp_path), mask_filter="_masks")
    found_names = {Path(filename).name for filename in results}

    assert found_names == set(image_files)


def test_get_image_files_empty_directory(tmp_path):
    with pytest.raises(ValueError):
        io.get_image_files(str(tmp_path), mask_filter="_masks")


@pytest.mark.parametrize("explicit_dir, dir_above, in_folders", [
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (False, False, True),
])
def test_resolve_output_paths(tmp_path, explicit_dir, dir_above, in_folders):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    file_name = image_dir / "sample.tif"
    savedir = tmp_path / "output" if explicit_dir else None

    result = io._resolve_output_paths(
        file_name, savedir, dir_above, in_folders)

    if explicit_dir:
        expected_dir = tmp_path / "output"
    elif dir_above:
        expected_dir = tmp_path
    else:
        expected_dir = image_dir

    expected_dir = expected_dir.resolve()

    root, basename, maskdir, outlinedir, txtdir, flowdir = result

    assert root == expected_dir
    assert basename == "sample"
    assert root.is_dir()

    if in_folders:
        assert Path(maskdir) == expected_dir / "masks"
        assert Path(maskdir).is_dir()

        assert Path(outlinedir) == expected_dir / "outlines"
        assert not Path(outlinedir).exists()

        assert Path(txtdir) == expected_dir / "txt_outlines"
        assert not Path(txtdir).exists()

        assert Path(flowdir) == expected_dir / "flows"
        assert not Path(flowdir).exists()
    else:
        assert Path(maskdir) == expected_dir
        assert Path(outlinedir) == expected_dir
        assert Path(txtdir) == expected_dir
        assert Path(flowdir) == expected_dir

@pytest.mark.parametrize("ndim, extra_flow", [
    (2, False),
    (2, True),
    (3, False),
    (3, True),
])
def test_masks_flows_to_seg_preserves_format(tmp_path, ndim, extra_flow):
    shape = (2, 2) if ndim == 2 else (2, 2, 2)

    masks = np.zeros(shape, dtype=np.uint16)
    masks.flat[0] = 1
    images = np.zeros(shape, dtype=np.float32)

    rgb_flow = np.full(shape + (3,), 100, dtype=np.uint8)
    vector_flow = np.full((ndim,) + shape, 5, dtype=np.float32)
    cellprob = np.tile([0., 1.], shape[:-1] + (1,)).astype(np.float32)

    flows = [rgb_flow, vector_flow, cellprob]

    if extra_flow:
        flows.append(np.full(shape, 7, dtype=np.float32))

    file_name = str(tmp_path / "sample.tif")

    io.masks_flows_to_seg(images, masks, flows, file_name)

    saved = np.load(
        tmp_path / "sample_seg.npy", allow_pickle=True
    ).item()

    np.testing.assert_array_equal(saved["masks"], masks)
    assert saved["masks"].dtype == np.uint16
    assert len(saved["flows"]) == 5
    assert saved["filename"] == file_name
    assert np.isnan(saved["diameter"])

    assert set(saved) == {
        "outlines", "masks", "chan_choose", "ismanual",
        "filename", "flows", "diameter"
    }

    assert saved["chan_choose"] == [0, 0]
    np.testing.assert_array_equal(saved["ismanual"], [False])

    saved_flows = saved["flows"]

    expected_cellprob = (cellprob * 255).astype(np.uint8)

    if ndim == 2:
        expected_rgb = rgb_flow[np.newaxis, ...]
        expected_cellprob = expected_cellprob[np.newaxis, ...]
        expected_placeholder = np.zeros(
            (1,) + rgb_flow.shape, dtype=np.uint8
        )
    else:
        expected_rgb = rgb_flow
        expected_placeholder = np.full(shape, 190, dtype=np.uint8)

    np.testing.assert_array_equal(saved_flows[0], expected_rgb)
    np.testing.assert_array_equal(saved_flows[1], expected_cellprob)
    np.testing.assert_array_equal(saved_flows[2], expected_placeholder)

    assert saved_flows[0].dtype == np.uint8
    assert saved_flows[1].dtype == np.uint8
    assert saved_flows[2].dtype == np.uint8

    if extra_flow:
        np.testing.assert_array_equal(saved_flows[3], flows[3])
        assert saved_flows[3].dtype == flows[3].dtype
    else:
        assert saved_flows[3] == []

    expected_combined = np.concatenate(
        (vector_flow, cellprob[np.newaxis, ...]), axis=0
    )

    np.testing.assert_array_equal(saved_flows[4], expected_combined)
    assert saved_flows[4].dtype == np.float32

@pytest.mark.parametrize("extension, shape, metadata", [
    (".tif", (4, 5), {"axes": "YX"}),
    (".tiff", (3, 4, 5), {"axes": "ZYX"}),
    (".tif", (9, 4, 5), {"axes": "ZYX"}),
    (".tif", (10, 4, 5), {"axes": "ZYX"}),
    (".tiff", (11, 4, 5), None),
    (".FLEX", (10, 4, 5), {"axes": "ZYX"}),
])
def test_imread_preserves_tiff_data(tmp_path, extension, shape, metadata):
    expected = np.arange(
        np.prod(shape), dtype=np.uint16
    ).reshape(shape)

    filename = tmp_path / f"sample{extension}"

    tifffile.imwrite(
        filename,
        expected,
        photometric="minisblack",
        metadata=metadata
    )

    with tifffile.TiffFile(filename) as tif:
        expected_pages = 1 if len(shape) == 2 else shape[0]
        assert len(tif.pages) == expected_pages

    result = io.imread(str(filename))

    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)

def test_imread_png(tmp_path):
    expected = np.arange(20, dtype=np.uint8).reshape(4, 5)
    filename = tmp_path / "sample.png"

    assert cv2.imwrite(str(filename), expected)

    result = io.imread(str(filename))

    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_imread_invalid_tiff(tmp_path):
    filename = tmp_path / "invalid.tif"
    filename.write_bytes(b"invalid TIFF data")

    with pytest.raises(tifffile.TiffFileError):
        io.imread(str(filename))