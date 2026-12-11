from cellpose import io, train
from subprocess import check_output, STDOUT
import os, shutil
import torch
from pathlib import Path
import numpy as np
import pytest
from types import SimpleNamespace


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def test_class_train(data_dir, cellposemodel_fixture_2layer):
    train_dir = str(data_dir.joinpath('2D').joinpath('train'))
    model_dir = str(data_dir.joinpath('2D').joinpath('train').joinpath('models'))
    shutil.rmtree(model_dir, ignore_errors=True)
    output = io.load_train_test_data(train_dir, mask_filter='_cyto_masks')
    images, labels, image_names, test_images, test_labels, image_names_test = output
    model = cellposemodel_fixture_2layer
    cpmodel_path = train.train_seg(model.net, images, labels, train_files=image_names,
                                   test_data=test_images, test_labels=test_labels,
                                   test_files=image_names_test,
                                   save_path=train_dir, n_epochs=3)[0]
    io.add_model(cpmodel_path)
    io.remove_model(cpmodel_path, delete=True)
    print('>>>> model trained and saved to %s' % cpmodel_path)


def test_cli_train(data_dir):
    # import sys
    # path_root = Path(__file__).parents[1]
    # sys.path.append(str(path_root))
    # print(Path(__file__).parents[0],Path(__file__).parents[1],Path(__file__).parents[2])
    train_dir = str(data_dir.joinpath('2D').joinpath('train'))
    model_dir = str(data_dir.joinpath('2D').joinpath('train').joinpath('models'))
    shutil.rmtree(model_dir, ignore_errors=True)
    use_gpu = torch.cuda.is_available()
    gpu_str = "--use_gpu" if use_gpu else ""
    cmd = 'python -m cellpose %s --train --n_epochs 3 --dir %s --mask_filter _cyto_masks --pretrained_model cpdino-vitb' % (gpu_str, train_dir)
    try:
        cmd_stdout = check_output(cmd, stderr=STDOUT, shell=True).decode()
    except Exception as e:
        print(e)
        raise ValueError(e)


def test_cli_make_train(data_dir):
    script_name = Path().resolve() / 'cellpose/gui/make_train.py'
    image_path = data_dir / '3D/gray_3D.tif'

    cmd = f'python {script_name} --image_path {image_path}'
    res = check_output(cmd, stderr=STDOUT, shell=True)

    # there should be 30 slices:
    files = [f for f in (data_dir / '3D/train/').iterdir() if 'gray_3D' in f.name]
    assert 30 == len(files)

    shutil.rmtree((data_dir / '3D/train'))


def _mock_diameters(monkeypatch):
    def fake_diameters(label):
        diameters = {1: 7.0, 2: 11.0, 3: 13.0}
        diameter = diameters[int(label[0, 0])]
        return diameter, np.array([diameter])

    monkeypatch.setattr(train.utils, "diameters", fake_diameters)


def _assert_no_test_data(result):
    assert result.test_data is None
    assert result.test_labels is None
    assert result.test_files is None
    assert result.test_labels_files is None
    assert result.test_probs is None
    assert result.diam_test is None


@pytest.mark.parametrize(
    "with_test_data",
    [True, False],
    ids=["with_test_data", "without_test_data"]
)
def test_process_train_test_in_memory(monkeypatch, with_test_data):
    train_data = [
        np.full((3, 4, 4), 10, dtype=np.float32),
        np.full((3, 4, 4), 20, dtype=np.float32)
    ]

    train_labels = [
        np.full((4, 4), 1, dtype=np.int32),
        np.full((4, 4), 2, dtype=np.int32)
    ]

    train_files = ["train1.tif", "train2.tif"]
    train_labels_files = ["train1_flows.tif", "train2_flows.tif"]
    train_probs = np.array([1.0, 3.0])

    test_inputs = {}

    if with_test_data:
        test_inputs = {
            "test_data": [np.full((3, 4, 4), 30, dtype=np.float32)],
            "test_labels": [np.full((4, 4), 3, dtype=np.int32)],
            "test_files": ["test1.tif"],
            "test_labels_files": ["test1_flows.tif"],
            "test_probs": np.array([2.0])
        }

    def fake_labels_to_flows(labels, **kwargs):
        return [np.expand_dims(label, axis=0) for label in labels]

    monkeypatch.setattr(train.dynamics, "labels_to_flows", fake_labels_to_flows)
    _mock_diameters(monkeypatch)

    result = train._process_train_test(
        train_data=train_data,
        train_labels=train_labels,
        train_files=train_files,
        train_labels_files=train_labels_files,
        train_probs=train_probs,
        min_train_masks=0,
        normalize_params={"normalize": False},
        device=torch.device("cpu"),
        **test_inputs
    )

    assert len(result) == 13
    assert isinstance(result, train._TrainTestData)

    np.testing.assert_array_equal(result.train_data[0], train_data[0])
    np.testing.assert_array_equal(result.train_data[1], train_data[1])

    np.testing.assert_array_equal(
        result.train_labels[0], np.expand_dims(train_labels[0], axis=0))
    np.testing.assert_array_equal(
        result.train_labels[1], np.expand_dims(train_labels[1], axis=0))

    assert result.train_files == train_files
    assert result.train_labels_files == train_labels_files

    np.testing.assert_allclose(result.train_probs, [0.25, 0.75])
    np.testing.assert_array_equal(result.diam_train, [7.0, 11.0])

    if with_test_data:
        np.testing.assert_array_equal(
            result.test_data[0], test_inputs["test_data"][0])
        np.testing.assert_array_equal(
            result.test_labels[0],
            np.expand_dims(test_inputs["test_labels"][0], axis=0))

        assert result.test_files == test_inputs["test_files"]
        assert result.test_labels_files == test_inputs["test_labels_files"]

        np.testing.assert_allclose(result.test_probs, [1.0])
        np.testing.assert_array_equal(result.diam_test, [13.0])
    else:
        _assert_no_test_data(result)

    assert result.normed is True


def test_process_train_test_with_files(monkeypatch):
    train_files = ["train1.tif", "train2.tif"]
    train_labels_files = ["train1_flows.tif", "train2_flows.tif"]

    def fake_imread(filename):
        labels = {"train1_flows.tif": 1, "train2_flows.tif": 2}
        return np.full((1, 4, 4), labels[filename], dtype=np.int32)

    monkeypatch.setattr(train.io, "imread", fake_imread)
    _mock_diameters(monkeypatch)

    result = train._process_train_test(
        train_files=train_files,
        train_labels_files=train_labels_files,
        load_files=False,
        min_train_masks=0,
        device=torch.device("cpu")
    )

    assert len(result) == 13
    assert isinstance(result, train._TrainTestData)

    assert result.train_data is None
    assert result.train_labels is None

    assert result.train_files == train_files
    assert result.train_labels_files == train_labels_files

    np.testing.assert_allclose(result.train_probs, [0.5, 0.5])
    np.testing.assert_array_equal(result.diam_train, [7.0, 11.0])

    _assert_no_test_data(result)

    assert result.normed is False

@pytest.mark.parametrize("rescale, expected", [
    (True, [2.0, 0.5]),
    (False, [1.0, 1.0]),
])
def test_prepare_batch(monkeypatch, rescale, expected):
    inds = np.array([2, 0])
    diameters = np.array([10, 20, 40])
    net = SimpleNamespace(diam_mean=np.array(20.0))
    imgs = [np.zeros((3, 4, 4), dtype=np.float32) for _ in inds]
    lbls = [np.zeros((3, 4, 4), dtype=np.float32) for _ in inds]

    monkeypatch.setattr(train, "_get_batch",
                        lambda *args, **kwargs: (imgs, lbls))

    def fake_augmentation(imgs, **kwargs):
        np.testing.assert_allclose(kwargs["rescale"], expected)
        if not rescale:
            assert kwargs["rescale"].dtype == np.float32
        return imgs, lbls, None

    monkeypatch.setattr(train, "random_rotate_and_resize", fake_augmentation)

    X, lbl = train._prepare_batch(
        inds, None, None, None, None,
        diameters, net, rescale, 224, 0.5, "cpu")

    assert X is imgs
    assert lbl is lbls



@pytest.mark.parametrize(
    "nmasks, min_train_masks, expected_indices",
    [
        ([2, 5, 8], 5, [1, 2]),
        ([5, 6, 8], 5, [0, 1, 2]),
        ([1, 2, 3], 0, [0, 1, 2]),
        ([1, 2, 3], 5, []),
    ],
    ids=[
        "some_removed",
        "none_removed",
        "filtering_disabled",
        "all_removed",
    ],
)
def test_filter_training_samples(nmasks, min_train_masks, expected_indices):
    train_data = [np.full((2, 2), i) for i in range(3)]
    train_labels = [np.full((2, 2), i + 10) for i in range(3)]
    train_files = ["image1.tif", "image2.tif", "image3.tif"]
    train_labels_files = ["label1.tif", "label2.tif", "label3.tif"]
    train_probs = np.array([0.2, 0.3, 0.5])
    diam_train = np.array([10., 20., 30.])

    result = train._filter_training_samples(
        np.array(nmasks), min_train_masks,
        train_data, train_labels, train_files,
        train_labels_files, train_probs, diam_train, 3
    )

    np.testing.assert_array_equal(
        result.train_probs, train_probs[expected_indices]
    )

    np.testing.assert_array_equal(
        result.diam_train, diam_train[expected_indices]
    )

    assert result.train_files == [
        train_files[i] for i in expected_indices
    ]

    assert len(result.train_data) == len(expected_indices)

    for actual, index in zip(result.train_data, expected_indices):
        np.testing.assert_array_equal(actual, train_data[index])

    assert result.train_labels_files == [
        train_labels_files[i] for i in expected_indices
    ]

    assert len(result.train_labels) == len(expected_indices)

    for actual, index in zip(result.train_labels, expected_indices):
        np.testing.assert_array_equal(actual, train_labels[index])

    assert result.nimg == len(expected_indices)


def test_filter_training_samples_optional_fields(caplog):
    train_data = [np.full((2, 2), i) for i in range(3)]
    train_labels = [np.full((2, 2), i + 10) for i in range(3)]
    nmasks = np.array([2, 5, 8])
    diam_train = np.array([10., 20., 30.])

    result = train._filter_training_samples(
        nmasks, 5, train_data, train_labels,
        None, None, None, diam_train, 3
    )

    assert result.train_files is None
    assert result.train_labels_files is None
    assert result.train_probs is None
    assert result.nimg == 2

    np.testing.assert_array_equal(
        result.diam_train, [20., 30.]
    )

    assert "1 train images with number of masks less than min_train_masks" in caplog.text


def test_filter_training_samples_file_only():
    nmasks = np.array([2, 5, 8])
    train_files = ["image1.tif", "image2.tif", "image3.tif"]
    train_labels_files = ["label1.tif", "label2.tif", "label3.tif"]
    train_probs = np.array([0.2, 0.3, 0.5])
    diam_train = np.array([10., 20., 30.])

    result = train._filter_training_samples(
        nmasks, 5, None, None,
        train_files, train_labels_files,
        train_probs, diam_train, 3
    )

    assert result.train_data is None
    assert result.train_labels is None

    assert result.train_files == ["image2.tif", "image3.tif"]
    assert result.train_labels_files == ["label2.tif", "label3.tif"]

    np.testing.assert_array_equal(result.train_probs, [0.3, 0.5])
    np.testing.assert_array_equal(result.diam_train, [20., 30.])

    assert result.nimg == 2