"""The B3 report: tables, threshold and figures made from a finished (or part-finished) run."""

import csv
import json
from pathlib import Path
import shutil

import pytest

torch = pytest.importorskip("torch")
from test_training import EnlargedSet, ToySet, run
import typer
from typer.testing import CliRunner

from geochange.baselines import CURVE_COLUMNS
from geochange.modeling import report as report_module
from geochange.modeling.report import (
    main,
    make_report,
    matches_training,
    read_history,
    read_references,
)
from geochange.modeling.train import load_checkpoint, score_model

PNG = b"\x89PNG"
BINS = 50  # the run is trained with 50 bins, so the report must score with 50 too


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny finished run on toy pairs that say they were enlarged 2x.

    It trains long enough to learn the toy task, so the best threshold is above 0 and the best
    epoch is not the first: otherwise the tests below could not tell a right threshold or epoch
    from a wrong one.
    """
    folder = tmp_path_factory.mktemp("b3")
    train = EnlargedSet(24, "train", seed=1)
    val = EnlargedSet(12, "val", seed=2)
    run(folder, train=train, val=val, epochs=30, lr=1e-2, bins=BINS)
    history = read_history(folder / "history.csv")
    best = max(history, key=lambda row: row["val_f1"])
    assert best["val_threshold"] > 0 and best["epoch"] > 2
    return {"folder": folder, "train": train, "val": val, "history": history}


def build(trained, tmp_path, datasets=None, **options):
    """Run `make_report` on the tiny run, writing into fresh folders under `tmp_path`."""
    datasets = {"val": trained["val"]} if datasets is None else datasets
    return make_report(
        trained["folder"] / "best.pt",
        trained["history"],
        datasets,
        tmp_path / "tables",
        tmp_path / "figures",
        **options,
    )


# --- read_history ------------------------------------------------------------------------------


def test_read_history_gives_whole_epochs_and_decimal_scores(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("epoch,train_loss,val_f1\n1,1.5,0.02\n2,1.25,0.05\n")
    rows = read_history(path)
    assert rows == [
        {"epoch": 1, "train_loss": 1.5, "val_f1": 0.02},
        {"epoch": 2, "train_loss": 1.25, "val_f1": 0.05},
    ]
    assert type(rows[0]["epoch"]) is int
    assert type(rows[0]["train_loss"]) is float


def test_read_history_reads_what_training_wrote(trained):
    rows = trained["history"]
    assert [row["epoch"] for row in rows] == list(range(1, 31))
    assert set(rows[0]) == {
        "epoch",
        "train_loss",
        "val_f1",
        "val_precision",
        "val_recall",
        "val_iou",
        "val_threshold",
        "lr",
    }


# --- read_references: the B1 scores the model has to beat ---------------------------------------


def test_read_references_gives_the_b1_f1_scores_by_name(tmp_path):
    path = tmp_path / "b1_threshold.json"
    path.write_text(
        json.dumps({"abs": {"f1": 0.0555, "threshold": 0.45}, "matched": {"f1": 0.0727}})
    )
    assert read_references(path) == {
        "B1 plain difference": 0.0555,
        "B1 matched difference": 0.0727,
    }


def test_read_references_skips_what_the_file_does_not_have(tmp_path):
    path = tmp_path / "b1_threshold.json"
    path.write_text(json.dumps({"abs": {"f1": 0.0555}, "somethingelse": {"f1": 0.9}}))
    assert read_references(path) == {"B1 plain difference": 0.0555}


def test_read_references_is_empty_when_there_is_no_b1_file(tmp_path):
    assert read_references(tmp_path / "missing.json") == {}


# --- matches_training: does the report reproduce the number the run recorded? -------------------


def test_matches_training_allows_a_small_difference_either_way():
    assert matches_training(0.0800, 0.0800)
    assert matches_training(0.0800, 0.0840)
    assert matches_training(0.0840, 0.0800)


def test_matches_training_refuses_a_bigger_difference_either_way():
    assert not matches_training(0.0800, 0.0900)
    assert not matches_training(0.0900, 0.0800)


# --- make_report -------------------------------------------------------------------------------


def test_the_report_writes_three_tables_and_two_figures(trained, tmp_path):
    build(trained, tmp_path)
    for name in ("b3_curves.csv", "b3_areas.csv", "b3_threshold.json"):
        assert (tmp_path / "tables" / name).is_file()
    for name in ("b3_curves.png", "b3_training.png"):
        assert (tmp_path / "figures" / name).read_bytes().startswith(PNG)


def test_the_curve_table_has_the_columns_of_the_b1_table(trained, tmp_path):
    build(trained, tmp_path)
    rows = read_csv(tmp_path / "tables" / "b3_curves.csv")
    assert list(rows[0]) == list(CURVE_COLUMNS)
    assert {row["mode"] for row in rows} == {"model"}
    assert {row["split"] for row in rows} == {"val"}


def test_the_report_scores_with_the_number_of_bins_the_run_was_trained_with(trained, tmp_path):
    build(trained, tmp_path)
    rows = read_csv(tmp_path / "tables" / "b3_curves.csv")
    assert float(rows[1]["threshold"]) - float(rows[0]["threshold"]) == pytest.approx(1 / BINS)


def test_the_frozen_threshold_is_the_best_one_on_val_for_the_chosen_checkpoint(trained, tmp_path):
    result = build(trained, tmp_path)
    model, info = load_checkpoint(trained["folder"] / "best.pt")
    best = score_model(model, trained["val"], bins=BINS, split="val")["best"]
    saved = json.loads((tmp_path / "tables" / "b3_threshold.json").read_text())
    assert saved == result["frozen"]
    assert list(saved) == ["model"]
    assert saved["model"]["threshold"] == pytest.approx(best["threshold"])
    assert saved["model"]["f1"] == pytest.approx(best["f1"])
    for name in ("precision", "recall", "iou"):
        assert saved["model"][name] == pytest.approx(best[name])
    assert saved["model"]["chosen_on"] == "val"
    assert saved["model"]["epoch"] == info["epoch"]
    assert saved["model"]["checkpoint"] == "best.pt"


def test_the_report_names_the_checkpoint_it_scored(trained, tmp_path):
    result = make_report(
        trained["folder"] / "epoch_002.pt",
        trained["history"],
        {"val": trained["val"]},
        tmp_path / "tables",
        tmp_path / "figures",
    )
    assert result["frozen"]["model"]["checkpoint"] == "epoch_002.pt"
    assert result["frozen"]["model"]["epoch"] == 2


def test_every_area_is_scored_at_the_frozen_threshold(trained, tmp_path):
    result = build(trained, tmp_path)
    rows = read_csv(tmp_path / "tables" / "b3_areas.csv")
    assert {row["area"] for row in rows} == {"A", "B"}
    assert {row["split"] for row in rows} == {"val"}
    assert {row["mode"] for row in rows} == {"model"}
    for row in rows:
        assert float(row["threshold"]) == pytest.approx(result["frozen"]["model"]["threshold"])


@pytest.mark.parametrize("order", [("train", "val"), ("val", "train")])
def test_scoring_train_as_well_never_moves_the_threshold_chosen_on_val(trained, tmp_path, order):
    only_val = build(trained, tmp_path / "one")
    no_buildings = ToySet(8, "train", seed=5, square_share=0.0)  # F1 is 0 at every threshold
    everything = {"train": no_buildings, "val": trained["val"]}
    both = build(trained, tmp_path / "two", {split: everything[split] for split in order})
    assert both["frozen"] == only_val["frozen"]
    curves = read_csv(tmp_path / "two" / "tables" / "b3_curves.csv")
    assert {row["split"] for row in curves} == {"train", "val"}
    areas = read_csv(tmp_path / "two" / "tables" / "b3_areas.csv")
    assert {row["split"] for row in areas} == {"train", "val"}


def test_the_report_refuses_the_test_areas(trained, tmp_path):
    datasets = {"val": trained["val"], "test": ToySet(4, "test", seed=3)}
    with pytest.raises(ValueError, match="test"):
        build(trained, tmp_path, datasets)
    assert not (tmp_path / "tables").exists()


def test_the_report_needs_the_val_areas_to_choose_the_threshold(trained, tmp_path):
    with pytest.raises(ValueError, match="val"):
        build(trained, tmp_path, {"train": trained["train"]})


def test_an_empty_history_is_refused_before_anything_is_scored(trained, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("scoring started")

    monkeypatch.setattr(report_module, "score_model", refuse)
    with pytest.raises(ValueError, match="history"):
        make_report(
            trained["folder"] / "best.pt",
            [],
            {"val": trained["val"]},
            tmp_path / "tables",
            tmp_path / "figures",
        )


def test_the_report_says_when_it_reproduces_the_score_recorded_in_training(trained, tmp_path):
    result = build(trained, tmp_path)
    assert result["recorded_f1"] == pytest.approx(
        load_checkpoint(trained["folder"] / "best.pt")[1]["val_f1"]
    )
    assert result["agrees"] is True


def test_the_report_says_when_it_does_not_reproduce_the_recorded_score(trained, tmp_path):
    other = ToySet(12, "val", seed=99, square_share=0.0)  # no new building: F1 is 0
    result = build(trained, tmp_path, {"val": other})
    assert result["recorded_f1"] > 0.05
    assert result["agrees"] is False


def test_the_report_hands_its_scoring_settings_to_score_model(trained, tmp_path, monkeypatch):
    seen = []
    real = report_module.score_model

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **{**kwargs, "workers": 0})  # record the request, keep the test quick

    monkeypatch.setattr(report_module, "score_model", spy)

    def marker(items):
        return iter(items)

    build(trained, tmp_path, batch_size=4, workers=3, device="cpu", progress=marker)
    assert seen[0]["batch_size"] == 4
    assert seen[0]["workers"] == 3
    assert seen[0]["device"] == "cpu"
    assert seen[0]["bins"] == BINS
    assert seen[0]["progress"] is marker


def test_the_figures_are_headed_b3_and_get_the_b1_references(trained, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        report_module, "curve_figure", lambda *args, **kwargs: seen.update(curve=(args, kwargs))
    )
    monkeypatch.setattr(
        report_module,
        "training_figure",
        lambda *args, **kwargs: seen.update(training=(args, kwargs)),
    )
    references = {"B1 plain difference": 0.0555}
    result = build(trained, tmp_path, references=references)

    args, kwargs = seen["curve"]
    assert {row["mode"] for row in args[0]} == {"model"}
    assert args[1] == {"model": result["frozen"]["model"]["threshold"]}
    assert args[2] == tmp_path / "figures" / "b3_curves.png"
    assert "B3" in kwargs["title"]

    args, kwargs = seen["training"]
    assert args[0] == trained["history"]
    assert args[1] == tmp_path / "figures" / "b3_training.png"
    assert kwargs["references"] == references
    assert "B3" in kwargs["title"]


def test_without_references_the_training_figure_gets_none(trained, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(report_module, "curve_figure", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        report_module,
        "training_figure",
        lambda *args, **kwargs: seen.update(references=kwargs.get("references", "missing")),
    )
    build(trained, tmp_path)
    assert not seen["references"]


# --- the command line --------------------------------------------------------------------------


class RecordedDataset:
    """Stands in for `PatchDataset` and remembers how it was built."""

    made = []

    def __init__(self, split, **options):
        self.split = split
        RecordedDataset.made.append((split, options))


def invoke(monkeypatch, tmp_path, folder, *arguments, outcome=None, paths=True):
    """Run the command with the real checkpoint folder but a fake dataset and a fake report.

    With `paths=False` the folder options are left out, so the command works out its own.
    """
    RecordedDataset.made = []
    calls = []

    def fake_report(checkpoint, history, datasets, out_dir, figures_dir, **options):
        calls.append(
            {
                "checkpoint": checkpoint,
                "history": history,
                "datasets": datasets,
                "out_dir": out_dir,
                "figures_dir": figures_dir,
                **options,
            }
        )
        return outcome or {
            "frozen": {"model": {"threshold": 0.25, "f1": 0.5}},
            "recorded_f1": 0.5,
            "agrees": True,
        }

    monkeypatch.setattr(report_module, "PatchDataset", RecordedDataset)
    monkeypatch.setattr(report_module, "make_report", fake_report)
    app = typer.Typer()
    app.command()(main)
    result = CliRunner().invoke(
        app,
        [
            *(
                [
                    "--checkpoint-dir",
                    str(folder),
                    "--out-dir",
                    str(tmp_path / "tables"),
                    "--figures-dir",
                    str(tmp_path / "figures"),
                ]
                if paths
                else []
            ),
            "--references-file",
            str(tmp_path / "no_b1.json"),
            *arguments,
        ],
    )
    return result, calls


def test_by_default_the_command_scores_only_the_val_areas(monkeypatch, tmp_path, trained):
    result, calls = invoke(monkeypatch, tmp_path, trained["folder"])
    assert result.exit_code == 0, result.output
    assert [split for split, _ in RecordedDataset.made] == ["val"]
    assert list(calls[0]["datasets"]) == ["val"]


def test_with_train_the_command_scores_train_too_but_never_test(monkeypatch, tmp_path, trained):
    result, calls = invoke(monkeypatch, tmp_path, trained["folder"], "--with-train")
    assert result.exit_code == 0, result.output
    assert sorted(split for split, _ in RecordedDataset.made) == ["train", "val"]
    assert sorted(calls[0]["datasets"]) == ["train", "val"]


def test_the_command_enlarges_the_images_as_the_run_did(monkeypatch, tmp_path, trained):
    result, _ = invoke(
        monkeypatch,
        tmp_path,
        trained["folder"],
        "--images-dir",
        "/data/images",
        "--changes-dir",
        "/data/changes",
        "--expected-masks",
        "132",
    )
    assert result.exit_code == 0, result.output
    assert RecordedDataset.made[0][1] == {
        "images_dir": Path("/data/images"),
        "changes_dir": Path("/data/changes"),
        "expected_masks": 132,
        "factor": 2,
    }


def test_a_checkpoint_from_before_the_factor_was_saved_means_no_enlargement(
    monkeypatch, tmp_path, trained
):
    old = tmp_path / "old"
    old.mkdir()
    state = torch.load(trained["folder"] / "best.pt", weights_only=True)
    del state["settings"]["factor"]
    torch.save(state, old / "best.pt")
    (old / "history.csv").write_text((trained["folder"] / "history.csv").read_text())
    result, _ = invoke(monkeypatch, tmp_path, old)
    assert result.exit_code == 0, result.output
    assert RecordedDataset.made[0][1]["factor"] == 1


def test_the_command_reports_on_best_pt_and_the_history_beside_it(monkeypatch, tmp_path, trained):
    result, calls = invoke(monkeypatch, tmp_path, trained["folder"])
    assert result.exit_code == 0, result.output
    assert calls[0]["checkpoint"] == trained["folder"] / "best.pt"
    assert calls[0]["history"] == trained["history"]
    assert calls[0]["out_dir"] == tmp_path / "tables"
    assert calls[0]["figures_dir"] == tmp_path / "figures"
    assert calls[0]["batch_size"] == 8
    assert calls[0]["workers"] == 0


def test_the_command_can_report_on_another_checkpoint(monkeypatch, tmp_path, trained):
    result, calls = invoke(
        monkeypatch, tmp_path, trained["folder"], "--checkpoint", "epoch_002.pt"
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["checkpoint"] == trained["folder"] / "epoch_002.pt"


def test_the_command_hands_the_loading_settings_to_the_report(monkeypatch, tmp_path, trained):
    result, calls = invoke(
        monkeypatch, tmp_path, trained["folder"], "--batch-size", "4", "--workers", "1"
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["batch_size"] == 4
    assert calls[0]["workers"] == 1


def test_the_command_hands_the_b1_scores_to_the_report(monkeypatch, tmp_path, trained):
    b1 = tmp_path / "b1.json"
    b1.write_text(json.dumps({"abs": {"f1": 0.0555}}))
    result, calls = invoke(monkeypatch, tmp_path, trained["folder"], "--references-file", str(b1))
    assert result.exit_code == 0, result.output
    assert calls[0]["references"] == {"B1 plain difference": 0.0555}


def test_the_command_prints_the_frozen_threshold(monkeypatch, tmp_path, trained):
    result, _ = invoke(monkeypatch, tmp_path, trained["folder"])
    assert '"threshold": 0.25' in result.output
    assert "does not match" not in result.output


def test_the_command_warns_when_the_score_is_not_the_one_recorded_in_training(
    monkeypatch, tmp_path, trained
):
    outcome = {
        "frozen": {"model": {"threshold": 0.25, "f1": 0.3}},
        "recorded_f1": 0.5,
        "agrees": False,
    }
    result, _ = invoke(monkeypatch, tmp_path, trained["folder"], outcome=outcome)
    assert result.exit_code == 0, result.output
    assert "does not match" in result.output
    assert "0.3000" in result.output
    assert "0.5000" in result.output


def test_the_command_says_so_when_history_csv_is_missing(monkeypatch, tmp_path, trained):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "best.pt").write_bytes((trained["folder"] / "best.pt").read_bytes())
    result, calls = invoke(monkeypatch, tmp_path, bare)
    assert result.exit_code == 1
    assert "history.csv" in result.output
    assert calls == []


def test_the_command_says_so_when_the_checkpoint_is_missing(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result, calls = invoke(monkeypatch, tmp_path, empty)
    assert result.exit_code == 1
    assert "best.pt" in result.output
    assert calls == []


# --- reports for runs that are not B3 ----------------------------------------------------------


def test_a_run_can_be_reported_under_its_own_name(trained, tmp_path):
    build(trained, tmp_path, name="h1_e60", title="Hybrid")
    for name in ("h1_e60_curves.csv", "h1_e60_areas.csv", "h1_e60_threshold.json"):
        assert (tmp_path / "tables" / name).is_file()
    for name in ("h1_e60_curves.png", "h1_e60_training.png"):
        assert (tmp_path / "figures" / name).read_bytes().startswith(PNG)
    assert not list((tmp_path / "tables").glob("b3_*"))
    assert not list((tmp_path / "figures").glob("b3_*"))


def test_the_figures_carry_the_title_given_for_the_run(trained, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        report_module, "curve_figure", lambda *args, **kwargs: seen.update(curve=kwargs)
    )
    monkeypatch.setattr(
        report_module, "training_figure", lambda *args, **kwargs: seen.update(training=kwargs)
    )
    build(trained, tmp_path, name="h1_e60", title="Hybrid CNN-Transformer")
    assert seen["curve"]["title"] == "Hybrid CNN-Transformer: F1 against the threshold"
    assert seen["training"]["title"] == "Hybrid CNN-Transformer: training"
    assert "B3" not in seen["curve"]["title"] + seen["training"]["title"]


def test_the_command_hands_the_name_and_title_to_the_report(monkeypatch, tmp_path, trained):
    result, calls = invoke(
        monkeypatch, tmp_path, trained["folder"], "--name", "h1_e60", "--title", "Hybrid"
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["name"] == "h1_e60" and calls[0]["title"] == "Hybrid"


def test_the_command_still_means_b3_when_no_name_is_given(monkeypatch, tmp_path, trained):
    result, calls = invoke(monkeypatch, tmp_path, trained["folder"])
    assert result.exit_code == 0, result.output
    assert calls[0]["name"] == "b3" and calls[0]["title"] == "B3, Siamese U-Net"


def test_without_folders_the_command_reads_models_name_and_writes_reports_name(
    monkeypatch, tmp_path, trained
):
    models, reports = tmp_path / "models", tmp_path / "reports"
    shutil.copytree(trained["folder"], models / "h1_e60")
    monkeypatch.setattr(report_module, "MODELS_DIR", models)
    monkeypatch.setattr(report_module, "REPORTS_DIR", reports)
    result, calls = invoke(monkeypatch, tmp_path, None, "--name", "h1_e60", paths=False)
    assert result.exit_code == 0, result.output
    assert calls[0]["checkpoint"] == models / "h1_e60" / "best.pt"
    assert calls[0]["out_dir"] == reports / "h1_e60"


def test_the_missing_checkpoint_message_names_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(report_module, "MODELS_DIR", tmp_path / "models")
    result, _ = invoke(monkeypatch, tmp_path, None, "--name", "h1_e60", paths=False)
    assert result.exit_code == 1
    assert "models/h1_e60" in result.output.replace("\\", "/")
