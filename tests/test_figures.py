from matplotlib.colors import to_hex
import numpy as np
import pytest
from toy import build_data, open_dataset

from geochange import figures
from geochange.baselines import baseline
from geochange.enlarge import enlarge_mask
from geochange.figures import (
    crop_corner,
    curve_figure,
    enlargement_figure,
    example_figure,
    overlay,
    pick_examples,
    survey_figure,
    zoom,
)
from geochange.survey import pair_statistics

PNG = b"\x89PNG"


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


# --- overlay: new buildings red, ignored pixels washed blue -----------------------------------


def test_overlay_paints_new_buildings_red_and_leaves_the_rest_alone():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    change = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    out = overlay(image, change, np.zeros((2, 2), dtype=bool))
    assert out.shape == (2, 2, 3)  # a picture: rows, columns, colours
    assert np.allclose(out[0, 0], [1, 0, 0])
    assert np.allclose(out[0, 1], [0.4, 0.4, 0.4])


def test_overlay_washes_ignored_pixels_blue_even_where_a_new_building_stands():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    change = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    ignore = np.array([[False, False], [True, True]])
    out = overlay(image, change, ignore)
    assert np.allclose(out[1, 0], [0.2, 0.2, 0.7])
    assert np.allclose(out[1, 1], [0.2, 0.2, 0.7])  # not counted, so not painted as new


def test_overlay_does_not_change_the_image_it_is_given():
    image = np.full((3, 2, 2), 0.4, dtype=np.float32)
    overlay(image, np.ones((2, 2), dtype=np.uint8), np.zeros((2, 2), dtype=bool))
    assert np.allclose(image, 0.4)


# --- crop_corner: where to zoom in --------------------------------------------------------------


def test_crop_corner_centres_the_crop_on_the_new_buildings_and_keeps_it_inside():
    change = np.zeros((20, 20), dtype=np.uint8)
    change[16:19, 2:5] = 1  # centre (17, 3): a crop of 8 would start at (13, -1)
    assert crop_corner(change, 8) == (12, 0)


def test_crop_corner_takes_the_middle_when_there_is_no_new_building():
    assert crop_corner(np.zeros((20, 20), dtype=np.uint8), 8) == (6, 6)


def test_crop_corner_refuses_a_crop_bigger_than_the_patch():
    with pytest.raises(ValueError, match="size"):
        crop_corner(np.zeros((4, 4), dtype=np.uint8), 5)


# --- the figures are written as PNG files ---------------------------------------------------------


def test_example_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "pictures" / "example.png"
    example_figure(open_dataset(paths)[3], out)
    assert out.read_bytes().startswith(PNG)


def test_enlargement_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "enlargement.png"
    plain, big = open_dataset(paths)[3], open_dataset(paths, factor=2)[3]
    enlargement_figure(plain, big, out, size=2)
    assert out.read_bytes().startswith(PNG)


def test_survey_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "survey.png"
    survey_figure(pair_statistics(open_dataset(paths), thresholds=(1, 10, 50)), out)
    assert out.read_bytes().startswith(PNG)


def test_curve_figure_writes_a_png(paths, tmp_path):
    out = tmp_path / "curves.png"
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)}, bins=20)
    chosen = {mode: row["threshold"] for mode, row in result["chosen"].items()}
    curve_figure(result["curves"], chosen, out)
    assert out.read_bytes().startswith(PNG)


@pytest.fixture
def drawn(monkeypatch):
    """Catches the figure instead of saving it, so a test can look at what was drawn."""
    caught = {}

    def keep(fig, path):
        caught["fig"] = fig
        return path

    monkeypatch.setattr(figures, "_save", keep)
    return caught


def curve_inputs(paths):
    result = baseline({"train": open_dataset(paths), "val": open_dataset(paths)}, bins=20)
    return result["curves"], {mode: row["threshold"] for mode, row in result["chosen"].items()}


def test_curve_figure_is_titled_b1_unless_told_otherwise(paths, tmp_path, drawn):
    curves, chosen = curve_inputs(paths)
    curve_figure(curves, chosen, tmp_path / "curves.png")
    assert drawn["fig"].get_suptitle() == "B1, image differencing: F1 against the threshold"


def test_curve_figure_takes_its_title_from_the_caller(paths, tmp_path, drawn):
    curves, chosen = curve_inputs(paths)
    curve_figure(curves, chosen, tmp_path / "curves.png", title="B3: F1 against the threshold")
    assert drawn["fig"].get_suptitle() == "B3: F1 against the threshold"


def test_curve_figure_names_the_panel_of_a_trained_model(paths, tmp_path, drawn):
    curves, chosen = curve_inputs(paths)
    rows = [{**row, "mode": "model"} for row in curves if row["mode"] == "abs"]
    curve_figure(rows, {"model": chosen["abs"]}, tmp_path / "curves.png")
    assert [ax.get_title() for ax in drawn["fig"].axes] == ["Siamese U-Net"]


# --- training_figure: the loss and the validation F1, epoch by epoch --------------------------

HISTORY = [
    {"epoch": 1, "train_loss": 1.2, "val_f1": 0.02},
    {"epoch": 2, "train_loss": 0.9, "val_f1": 0.05},
    {"epoch": 3, "train_loss": 0.7, "val_f1": 0.04},
]


def horizontal_values(ax):
    """The heights of the full-width lines in a panel (what `axhline` draws)."""
    return sorted(
        float(line.get_ydata()[0])
        for line in ax.lines
        if len(line.get_ydata()) == 2
        and line.get_ydata()[0] == line.get_ydata()[1]
        and list(line.get_xdata()) == [0, 1]
    )


def test_training_figure_writes_a_png(tmp_path):
    out = tmp_path / "training.png"
    figures.training_figure(HISTORY, out, references={"B1 plain": 0.0555})
    assert out.read_bytes().startswith(PNG)


def test_training_figure_plots_the_loss_in_the_first_panel(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    loss_panel = drawn["fig"].axes[0]
    assert list(loss_panel.lines[0].get_xdata()) == [1, 2, 3]
    assert list(loss_panel.lines[0].get_ydata()) == [1.2, 0.9, 0.7]


def test_training_figure_plots_the_validation_f1_in_the_second_panel(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    f1_panel = drawn["fig"].axes[1]
    assert list(f1_panel.lines[0].get_xdata()) == [1, 2, 3]
    assert list(f1_panel.lines[0].get_ydata()) == [0.02, 0.05, 0.04]


def test_training_figure_marks_the_best_epoch(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    marked = [line for line in drawn["fig"].axes[1].lines if len(line.get_xdata()) == 1]
    assert [(list(m.get_xdata()), list(m.get_ydata())) for m in marked] == [([2], [0.05])]


def test_training_figure_marks_the_first_epoch_when_two_epochs_tie(tmp_path, drawn):
    tied = [{**row, "val_f1": 0.05} for row in HISTORY]
    figures.training_figure(tied, tmp_path / "t.png")
    marked = [line for line in drawn["fig"].axes[1].lines if len(line.get_xdata()) == 1]
    assert [list(m.get_xdata()) for m in marked] == [[1]]


def test_training_figure_draws_each_reference_as_a_labelled_line(tmp_path, drawn):
    references = {"B1 plain": 0.0555, "B1 matched": 0.0727}
    figures.training_figure(HISTORY, tmp_path / "t.png", references=references)
    f1_panel = drawn["fig"].axes[1]
    assert horizontal_values(f1_panel) == [0.0555, 0.0727]
    labels = f1_panel.get_legend_handles_labels()[1]
    assert any("B1 plain" in label for label in labels)
    assert any("B1 matched" in label for label in labels)


def test_training_figure_names_the_best_epoch_in_the_panel_title(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    title = drawn["fig"].axes[1].get_title()
    assert "epoch 2" in title
    assert "0.050" in title


def test_training_figure_keeps_its_legend_out_of_the_plot_so_it_hides_no_data(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png", references={"B1 plain": 0.0555})
    fig = drawn["fig"]
    assert fig.axes[1].get_legend() is None
    assert len(fig.legends) == 1
    texts = [text.get_text() for text in fig.legends[0].get_texts()]
    assert "Siamese U-Net, validation" in texts
    assert any("B1 plain" in text for text in texts)


def test_training_figure_needs_no_legend_without_references(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")  # one series: the title names it
    assert drawn["fig"].legends == []
    assert drawn["fig"].axes[1].get_legend() is None


def test_training_figure_draws_no_reference_line_when_there_are_none(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    assert horizontal_values(drawn["fig"].axes[1]) == []


def test_training_figure_leaves_room_for_a_reference_above_every_score(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png", references={"high bar": 0.5})
    low, high = drawn["fig"].axes[1].get_ylim()
    assert low == 0
    assert high > 0.5


def test_training_figure_copes_with_a_single_epoch(tmp_path):
    out = tmp_path / "t.png"
    figures.training_figure(HISTORY[:1], out)
    assert out.read_bytes().startswith(PNG)


def test_training_figure_copes_with_a_validation_f1_of_zero(tmp_path):
    out = tmp_path / "t.png"
    figures.training_figure([{"epoch": 1, "train_loss": 1.0, "val_f1": 0.0}], out)
    assert out.read_bytes().startswith(PNG)


def test_training_figure_keeps_a_visible_axis_when_every_f1_is_zero(tmp_path, drawn):
    flat = [
        {"epoch": 1, "train_loss": 1.0, "val_f1": 0.0},
        {"epoch": 2, **HISTORY[1], "val_f1": 0.0},
    ]
    figures.training_figure(flat, tmp_path / "t.png")
    low, high = drawn["fig"].axes[1].get_ylim()
    assert low == 0
    assert high > 0


def test_training_figure_colours_the_lines_like_the_other_figures_colour_their_splits(
    tmp_path, drawn
):
    figures.training_figure(HISTORY, tmp_path / "t.png")
    loss_panel, f1_panel = drawn["fig"].axes
    assert to_hex(loss_panel.lines[0].get_color()) == figures.SPLIT_COLOURS["train"]
    assert to_hex(f1_panel.lines[0].get_color()) == figures.SPLIT_COLOURS["val"]


def test_training_figure_takes_its_title_from_the_caller(tmp_path, drawn):
    figures.training_figure(HISTORY, tmp_path / "t.png", title="B3, Siamese U-Net: training")
    assert drawn["fig"].get_suptitle() == "B3, Siamese U-Net: training"


def test_training_figure_refuses_an_empty_history(tmp_path):
    with pytest.raises(ValueError, match="history"):
        figures.training_figure([], tmp_path / "t.png")


# --- pick_examples: which patches to look at ---------------------------------------------------


def test_pick_examples_takes_one_clear_one_small_and_one_empty_patch():
    some = [True, True, False, False, True]  # at least one new pixel
    many = [True, False, False, False, False]  # at least the "clear" number of new pixels
    picked = pick_examples(some, many, seed=1)
    assert picked["clear"] == 0
    assert picked["small"] in (1, 4)
    assert picked["empty"] in (2, 3)


def test_pick_examples_gives_the_same_patches_for_the_same_seed():
    some = [True] * 50 + [False] * 50
    many = [True] * 20 + [False] * 80
    assert pick_examples(some, many, seed=7) == pick_examples(some, many, seed=7)
    assert pick_examples(some, many, seed=7) != pick_examples(some, many, seed=8)


def test_pick_examples_says_which_kind_of_patch_is_missing():
    with pytest.raises(ValueError, match="small"):
        pick_examples([True, False], [True, False], seed=1)  # no patch with only a few pixels


def test_crop_corner_centres_on_the_middle_of_the_new_buildings_when_nothing_pushes_it_back():
    change = np.zeros((30, 30), dtype=np.uint8)
    change[8:11, 10:13] = 1  # middle (9, 11), well inside: no clamping happens
    assert crop_corner(change, 8) == (5, 7)


# --- zoom: the same spot, in original or in enlarged pixels --------------------------------------


def test_zoom_in_the_enlarged_example_covers_the_same_spot_as_in_the_plain_one(paths):
    plain, big = open_dataset(paths)[3], open_dataset(paths, factor=2)[3]
    expected = enlarge_mask(plain["change"][1:3, 1:3], 2)
    assert expected.any() and not expected.all()  # a window with something to tell apart
    image, change, ignore = zoom(big, top=1, left=1, size=2, scale=2)
    assert np.array_equal(change, expected)
    assert image.shape == (3, 4, 4) and ignore.shape == (4, 4)
