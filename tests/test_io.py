from pathlib import Path

import pytest
from cellpose import io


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