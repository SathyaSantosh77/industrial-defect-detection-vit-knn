import pytest
from PIL import Image

from evaluate import labelled_images


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)


def test_mvtec_sub_folders_give_the_kind(tmp_path):
    image(tmp_path / "test/good/000.png")
    image(tmp_path / "test/bent/000.png")
    assert [kind for _, kind in labelled_images(tmp_path)] == ["bent", "good"]


def test_flat_folder_uses_the_last_letter(tmp_path):
    image(tmp_path / "test/000g.png")
    image(tmp_path / "test/000s.png")
    (tmp_path / "ground_truth/scratch").mkdir(parents=True)
    assert [kind for _, kind in labelled_images(tmp_path)] == ["good", "scratch"]


def test_ambiguous_letters_are_refused(tmp_path):
    image(tmp_path / "test/000c.png")
    for defect in ("crack", "cut"):
        (tmp_path / "ground_truth" / defect).mkdir(parents=True)
    with pytest.raises(SystemExit, match="same letter"):
        labelled_images(tmp_path)
