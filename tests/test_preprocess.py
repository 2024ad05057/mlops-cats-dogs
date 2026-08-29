from pathlib import Path

from src.preprocess import collect_images


def test_collect_images(tmp_path):

    cats_dir = tmp_path / "cats"
    dogs_dir = tmp_path / "dogs"

    cats_dir.mkdir()
    dogs_dir.mkdir()

    (cats_dir / "cat1.jpg").touch()
    (cats_dir / "cat2.jpg").touch()

    (dogs_dir / "dog1.jpg").touch()
    (dogs_dir / "dog2.jpg").touch()

    images, labels = collect_images(tmp_path)

    assert len(images) == 4
    assert len(labels) == 4

    assert labels.count(0) == 2
    assert labels.count(1) == 2