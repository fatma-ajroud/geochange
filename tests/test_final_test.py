"""The final scoring of the test areas: once, with the threshold frozen on val."""

import csv
import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_training import EnlargedSet, ToySet, run
import typer  # noqa: F401  (the command line tests use its test runner)
from typer.testing import CliRunner

from geochange import final_test as final_module
from geochange.baselines import BINS as B1_BINS
from geochange.baselines import MODES, difference_map, score_bins
from geochange.final_test import score_b1, score_network
from geochange.modeling.report import make_report, read_history
from geochange.modeling.train import load_checkpoint

BINS = 50  # the toy run is trained with 50 bins, so its threshold must be read with 50 too
NAME = "toy"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def toy_test_set(n=16, seed=3, split="test"):
    return ToySet(n, split, seed=seed)


# --- a tiny finished run with its threshold frozen on val -------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny run that learns the toy task, and the report that freezes its threshold on val."""
    folder = tmp_path_factory.mktemp("run")
    val = ToySet(12, "val", seed=2)
    run(folder, train=ToySet(24, "train", seed=1), val=val, epochs=30, lr=1e-2, bins=BINS)
    reports = tmp_path_factory.mktemp("reports")
    make_report(
        folder / "best.pt",
        read_history(folder / "history.csv"),
        {"val": val},
        reports,
        reports / "figures",
        name=NAME,
        title="Toy",
    )
    frozen = json.loads((reports / f"{NAME}_threshold.json").read_text())
    assert 0 < frozen["model"]["threshold"] < 1
    return {"folder": folder, "reports": reports, "frozen": reports / f"{NAME}_threshold.json"}


def changed_frozen(trained, tmp_path, **changes):
    """A copy of the frozen file with some entries of its "model" part replaced."""
    frozen = json.loads(trained["frozen"].read_text())
    frozen["model"].update(changes)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    return path


def score(trained, tmp_path, dataset=None, frozen=None, **options):
    options.setdefault("batch_size", 1)  # one patch at a time: the same numbers as the reference
    return score_network(
        trained["folder"] / "best.pt",
        trained["frozen"] if frozen is None else frozen,
        toy_test_set() if dataset is None else dataset,
        tmp_path / "out",
        name=NAME,
        **options,
    )


def counts_by_hand(trained, dataset, threshold):
    """tp, fp, fn at a threshold, counted pixel by pixel without any of the module's code."""
    model, info = load_checkpoint(trained["folder"] / "best.pt")
    bins = info["settings"]["bins"]
    k = round(threshold * bins)
    tp = fp = fn = 0
    with torch.no_grad():
        for item in dataset.items:
            logits = model(
                torch.from_numpy(item["image_a"])[None], torch.from_numpy(item["image_b"])[None]
            )
            flagged = score_bins(torch.sigmoid(logits[0, 0]).numpy(), bins) >= k
            valid, new = ~item["ignore"], item["change"] == 1
            tp += int((flagged & new & valid).sum())
            fp += int((flagged & ~new & valid).sum())
            fn += int((~flagged & new & valid).sum())
    return tp, fp, fn


def frozen_threshold(trained):
    return json.loads(trained["frozen"].read_text())["model"]["threshold"]


# --- scoring a network ------------------------------------------------------------------------


def test_the_test_areas_are_scored_at_the_threshold_frozen_on_val(trained, tmp_path):
    dataset = toy_test_set()
    result = score(trained, tmp_path, dataset)
    tp, fp, fn = counts_by_hand(trained, dataset, frozen_threshold(trained))
    assert (result["tp"], result["fp"], result["fn"]) == (tp, fp, fn)
    assert tp > 0  # the toy task is learned, so the check is not about nothing
    assert result["threshold"] == frozen_threshold(trained)
    assert result["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    assert result["precision"] == pytest.approx(tp / (tp + fp))
    assert result["recall"] == pytest.approx(tp / (tp + fn))
    assert result["iou"] == pytest.approx(tp / (tp + fp + fn))


def test_another_frozen_threshold_gives_another_score_never_the_best_one_on_test(
    trained, tmp_path
):
    dataset = toy_test_set()
    frozen = changed_frozen(trained, tmp_path, threshold=0.9)
    result = score(trained, tmp_path, dataset, frozen=frozen)
    assert result["threshold"] == 0.9
    assert (result["tp"], result["fp"], result["fn"]) == counts_by_hand(trained, dataset, 0.9)
    assert counts_by_hand(trained, dataset, 0.9) != counts_by_hand(
        trained, dataset, frozen_threshold(trained)
    )


def test_the_result_says_which_checkpoint_and_which_val_scores_it_comes_from(trained, tmp_path):
    dataset = toy_test_set(n=14)
    result = score(trained, tmp_path, dataset)
    frozen = json.loads(trained["frozen"].read_text())["model"]
    _, info = load_checkpoint(trained["folder"] / "best.pt")
    assert set(result) == {
        "split",
        "name",
        "threshold",
        "chosen_on",
        "precision",
        "recall",
        "f1",
        "iou",
        "tp",
        "fp",
        "fn",
        "patches",
        "areas",
        "epoch",
        "checkpoint",
        "val",
    }  # in particular: no threshold found on test
    assert result["split"] == "test" and result["chosen_on"] == "val"
    assert result["name"] == NAME
    assert result["patches"] == 14 and result["areas"] == 2
    assert result["epoch"] == info["epoch"] and result["checkpoint"] == "best.pt"
    assert result["val"] == frozen


def test_it_writes_the_result_and_the_per_area_table_and_nothing_else(trained, tmp_path):
    result = score(trained, tmp_path)
    folder = tmp_path / "out"
    assert sorted(path.name for path in folder.iterdir()) == [
        f"{NAME}_test.json",
        f"{NAME}_test_areas.csv",
    ]
    assert json.loads((folder / f"{NAME}_test.json").read_text()) == result


def test_the_per_area_table_has_one_row_per_area_and_adds_up_to_the_result(trained, tmp_path):
    result = score(trained, tmp_path)
    rows = read_csv(tmp_path / "out" / f"{NAME}_test_areas.csv")
    assert sorted(row["area"] for row in rows) == ["A", "B"]
    assert {row["split"] for row in rows} == {"test"} and {row["mode"] for row in rows} == {
        "model"
    }
    assert {float(row["threshold"]) for row in rows} == {result["threshold"]}
    for column in ("tp", "fp", "fn"):
        assert sum(int(row[column]) for row in rows) == result[column]


@pytest.mark.parametrize("split", ["train", "val"])
def test_only_the_test_areas_are_scored_here(trained, tmp_path, split):
    dataset = ToySet(8, split, seed=4)
    with pytest.raises(ValueError, match="test"):
        score(trained, tmp_path, dataset)
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_a_threshold_frozen_for_another_epoch_is_refused(trained, tmp_path):
    _, info = load_checkpoint(trained["folder"] / "best.pt")
    frozen = changed_frozen(trained, tmp_path, epoch=info["epoch"] + 1)
    dataset = toy_test_set()
    with pytest.raises(ValueError, match="epoch"):
        score(trained, tmp_path, dataset, frozen=frozen)
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_a_threshold_frozen_for_another_checkpoint_is_refused(trained, tmp_path):
    frozen = changed_frozen(trained, tmp_path, checkpoint="last.pt")
    dataset = toy_test_set()
    with pytest.raises(ValueError, match="checkpoint"):
        score(trained, tmp_path, dataset, frozen=frozen)
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_a_threshold_that_is_not_a_step_of_the_runs_bins_is_refused(trained, tmp_path):
    frozen = changed_frozen(trained, tmp_path, threshold=0.905)  # 45.25 steps of 1/50
    dataset = toy_test_set()
    with pytest.raises(ValueError, match="bins"):
        score(trained, tmp_path, dataset, frozen=frozen)
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_a_threshold_of_one_is_refused_because_no_bin_flags_nothing(trained, tmp_path):
    frozen = changed_frozen(trained, tmp_path, threshold=1.0)
    dataset = toy_test_set()
    with pytest.raises(ValueError, match="bins"):
        score(trained, tmp_path, dataset, frozen=frozen)
    assert dataset.seen == []


def test_a_failure_while_writing_leaves_no_result_so_the_scoring_can_be_retried(
    trained, tmp_path, monkeypatch
):
    def fail(rows, path):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(final_module, "write_table", fail)
        with pytest.raises(OSError):
            score(trained, tmp_path)
    assert not (tmp_path / "out" / f"{NAME}_test.json").exists()  # the sign of "done" is last
    again = score(trained, tmp_path)  # so it is not refused as "already scored"
    assert again["tp"] > 0


def test_a_missing_frozen_file_points_to_the_report_that_makes_it(trained, tmp_path):
    dataset = toy_test_set()
    with pytest.raises(FileNotFoundError, match="report"):
        score(trained, tmp_path, dataset, frozen=tmp_path / "no_such_file.json")
    assert dataset.seen == []


def test_the_test_areas_are_scored_once_and_a_second_try_reads_nothing(trained, tmp_path):
    first = score(trained, tmp_path)
    saved = (tmp_path / "out" / f"{NAME}_test.json").read_bytes()
    again = toy_test_set()
    with pytest.raises(FileExistsError, match="already"):
        score(trained, tmp_path, again)
    assert again.seen == []
    assert (tmp_path / "out" / f"{NAME}_test.json").read_bytes() == saved
    assert json.loads(saved) == first


def test_the_model_is_scored_with_the_batch_size_and_device_it_is_given(
    trained, tmp_path, monkeypatch
):
    seen = {}
    real = final_module.score_model

    def spy(model, dataset, **options):
        seen.update(options)
        return real(model, dataset, **options)

    monkeypatch.setattr(final_module, "score_model", spy)
    marker = iter
    score(trained, tmp_path, batch_size=3, workers=0, device="cpu", progress=marker)
    assert seen["batch_size"] == 3 and seen["device"] == "cpu" and seen["workers"] == 0
    assert seen["progress"] is marker and seen["bins"] == BINS


# --- scoring B1 -------------------------------------------------------------------------------

B1_THRESHOLDS = {"abs": 0.2, "matched": 0.01}  # 0.01 flags noise too, so the two modes differ


def write_b1_frozen(path, thresholds=B1_THRESHOLDS):
    frozen = {
        mode: {
            "threshold": threshold,
            "chosen_on": "val",
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "iou": 0.33,
        }
        for mode, threshold in thresholds.items()
    }
    path.write_text(json.dumps(frozen))
    return path


def b1_counts_by_hand(dataset, mode, threshold):
    k = round(threshold * B1_BINS)
    tp = fp = fn = 0
    for item in dataset.items:
        flagged = (
            score_bins(
                difference_map(item["image_a"], item["image_b"], item["ignore"], mode), B1_BINS
            )
            >= k
        )
        valid, new = ~item["ignore"], item["change"] == 1
        tp += int((flagged & new & valid).sum())
        fp += int((flagged & ~new & valid).sum())
        fn += int((~flagged & new & valid).sum())
    return tp, fp, fn


def test_b1_is_scored_at_the_frozen_threshold_of_each_mode(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json")
    dataset = toy_test_set()
    result = score_b1(frozen, dataset, tmp_path / "out")
    assert list(result) == list(MODES)
    for mode, threshold in B1_THRESHOLDS.items():
        tp, fp, fn = b1_counts_by_hand(dataset, mode, threshold)
        assert tp > 0
        assert result[mode]["threshold"] == threshold
        assert (result[mode]["tp"], result[mode]["fp"], result[mode]["fn"]) == (tp, fp, fn)
        assert result[mode]["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    # the frozen threshold matters: another one would give other counts
    assert b1_counts_by_hand(dataset, "matched", 0.01) != b1_counts_by_hand(
        dataset, "matched", 0.2
    )


def test_b1_results_say_where_the_threshold_came_from_and_how_much_was_scored(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json")
    result = score_b1(frozen, toy_test_set(n=14), tmp_path / "out")
    saved = json.loads(frozen.read_text())
    for mode in MODES:
        assert result[mode]["split"] == "test" and result[mode]["chosen_on"] == "val"
        assert result[mode]["patches"] == 14 and result[mode]["areas"] == 2
        assert result[mode]["val"] == saved[mode]


def test_b1_writes_the_result_and_one_row_per_mode_and_area(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json")
    result = score_b1(frozen, toy_test_set(), tmp_path / "out")
    folder = tmp_path / "out"
    assert sorted(path.name for path in folder.iterdir()) == ["b1_test.json", "b1_test_areas.csv"]
    assert json.loads((folder / "b1_test.json").read_text()) == result
    rows = read_csv(folder / "b1_test_areas.csv")
    assert sorted((row["mode"], row["area"]) for row in rows) == [
        (mode, area) for mode in sorted(MODES) for area in ("A", "B")
    ]
    assert {row["split"] for row in rows} == {"test"}
    for mode in MODES:
        assert sum(int(r["tp"]) for r in rows if r["mode"] == mode) == result[mode]["tp"]


def test_b1_scores_only_the_modes_that_were_frozen(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json", {"abs": 0.2})
    result = score_b1(frozen, toy_test_set(), tmp_path / "out")
    assert list(result) == ["abs"]
    assert {row["mode"] for row in read_csv(tmp_path / "out" / "b1_test_areas.csv")} == {"abs"}


@pytest.mark.parametrize("split", ["train", "val"])
def test_b1_scores_only_the_test_areas(tmp_path, split):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json")
    dataset = ToySet(8, split, seed=4)
    with pytest.raises(ValueError, match="test"):
        score_b1(frozen, dataset, tmp_path / "out")
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_b1_is_scored_once_and_a_second_try_reads_nothing(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json")
    score_b1(frozen, toy_test_set(), tmp_path / "out")
    saved = (tmp_path / "out" / "b1_test.json").read_bytes()
    again = toy_test_set()
    with pytest.raises(FileExistsError, match="already"):
        score_b1(frozen, again, tmp_path / "out")
    assert again.seen == []
    assert (tmp_path / "out" / "b1_test.json").read_bytes() == saved


def test_b1_refuses_a_threshold_that_is_not_a_step_of_its_bins(tmp_path):
    frozen = write_b1_frozen(tmp_path / "b1_threshold.json", {"abs": 0.2005})
    dataset = toy_test_set()
    with pytest.raises(ValueError, match="bins"):
        score_b1(frozen, dataset, tmp_path / "out")
    assert dataset.seen == [] and not (tmp_path / "out").exists()


def test_b1_needs_its_frozen_file(tmp_path):
    dataset = toy_test_set()
    with pytest.raises(FileNotFoundError, match="baselines"):
        score_b1(tmp_path / "missing.json", dataset, tmp_path / "out")
    assert dataset.seen == []


# --- the command line -------------------------------------------------------------------------


class RecordedDataset:
    """Stands in for `PatchDataset` and remembers how it was built."""

    made = []

    def __init__(self, split, **options):
        self.split = split
        RecordedDataset.made.append((split, options))


def layout(tmp_path, trained, name=NAME, factor_run=None, frozen=True):
    """models/<name> with a real run, reports/<name> with its frozen file, and the B1 file.

    With `frozen=False` neither frozen file is made (the folders are still there).
    """
    models, reports, baselines = tmp_path / "models", tmp_path / "reports", tmp_path / "baselines"
    shutil.copytree(factor_run or trained["folder"], models / name)
    (reports / name).mkdir(parents=True)
    baselines.mkdir()
    if frozen:
        shutil.copy(trained["frozen"], reports / name / f"{name}_threshold.json")
        write_b1_frozen(baselines / "b1_threshold.json")
    return models, reports, baselines


@pytest.fixture
def invoke(monkeypatch, tmp_path, trained):
    """Run a command with the real run and frozen files but a fake dataset and fake scoring."""

    def go(
        arguments, answer="y\n", outcome=None, error=None, name=NAME, factor_run=None, frozen=True
    ):
        models, reports, baselines = layout(tmp_path, trained, name, factor_run, frozen)
        RecordedDataset.made = []
        calls = []

        def fake(*args, **options):
            calls.append((args, options))
            if error:
                raise error
            return outcome or {"f1": 0.25}

        monkeypatch.setattr(final_module, "PatchDataset", RecordedDataset)
        monkeypatch.setattr(final_module, "score_network", fake)
        monkeypatch.setattr(final_module, "score_b1", fake)
        monkeypatch.setattr(final_module, "MODELS_DIR", models)
        monkeypatch.setattr(final_module, "REPORTS_DIR", reports)
        monkeypatch.setattr(final_module, "BASELINES_DIR", baselines)
        result = CliRunner().invoke(final_module.app, arguments, input=answer)
        return result, calls, {"models": models, "reports": reports, "baselines": baselines}

    return go


def test_the_network_command_scores_the_run_of_that_name_with_its_own_frozen_file(invoke):
    result, calls, folders = invoke(["network", "--name", NAME])
    assert result.exit_code == 0, result.output
    ((args, options),) = calls
    assert args[0] == folders["models"] / NAME / "best.pt"
    assert args[1] == folders["reports"] / NAME / f"{NAME}_threshold.json"
    assert args[2].split == "test"
    assert args[3] == folders["reports"] / NAME
    assert options["name"] == NAME


def test_the_network_command_loads_the_test_areas_as_the_run_was_trained(invoke, tmp_path):
    enlarged = tmp_path / "enlarged"
    run(
        enlarged,
        train=EnlargedSet(8, "train", seed=1),
        val=EnlargedSet(8, "val", seed=2),
        epochs=1,
    )
    result, _, _ = invoke(["network", "--name", NAME], factor_run=enlarged)
    assert result.exit_code == 0, result.output
    ((split, options),) = RecordedDataset.made
    assert split == "test" and options["factor"] == 2


def test_the_network_command_can_write_elsewhere_and_use_another_checkpoint(invoke, tmp_path):
    result, calls, folders = invoke(
        ["network", "--name", NAME, "--checkpoint", "last.pt", "--out-dir", str(tmp_path / "x")]
    )
    assert result.exit_code == 0, result.output
    ((args, _),) = calls
    assert args[0] == folders["models"] / NAME / "last.pt" and args[3] == tmp_path / "x"


def test_the_network_command_asks_first_and_does_nothing_on_no(invoke):
    result, calls, _ = invoke(["network", "--name", NAME], answer="n\n")
    assert result.exit_code != 0
    assert calls == [] and RecordedDataset.made == []
    assert "once" in result.output


def test_the_network_command_prints_the_result(invoke):
    result, _, _ = invoke(["network", "--name", NAME], outcome={"f1": 0.4321})
    assert "0.4321" in result.output


def test_the_network_command_says_so_when_the_checkpoint_is_missing(invoke):
    result, calls, _ = invoke(["network", "--name", NAME, "--checkpoint", "nope.pt"])
    assert result.exit_code == 1 and "No checkpoint nope.pt" in result.output
    assert calls == [] and RecordedDataset.made == []


def test_the_network_command_says_so_when_the_frozen_file_is_missing(invoke):
    result, calls, _ = invoke(["network", "--name", NAME], frozen=False)
    assert result.exit_code == 1 and f"No {NAME}_threshold.json" in result.output
    assert "geochange.modeling.report" in result.output  # tells her which command makes it
    assert calls == [] and RecordedDataset.made == []


def test_the_b1_command_says_so_when_the_frozen_file_is_missing(invoke):
    result, calls, _ = invoke(["b1"], frozen=False)
    assert result.exit_code == 1 and "No b1_threshold.json" in result.output
    assert "geochange.baselines" in result.output
    assert calls == [] and RecordedDataset.made == []


def test_the_network_command_reports_a_refusal_in_words(invoke):
    result, _, _ = invoke(
        ["network", "--name", NAME], error=FileExistsError("the test areas were already scored")
    )
    assert result.exit_code == 1
    assert "already scored" in result.output and "Traceback" not in result.output


def test_the_b1_command_scores_with_the_frozen_file_of_b1(invoke):
    result, calls, folders = invoke(["b1"])
    assert result.exit_code == 0, result.output
    ((args, _),) = calls
    assert args[0] == folders["baselines"] / "b1_threshold.json"
    assert args[1].split == "test"
    assert args[2] == folders["baselines"]
    ((split, options),) = RecordedDataset.made
    assert split == "test" and options.get("factor", 1) == 1


def test_the_b1_command_asks_first_and_does_nothing_on_no(invoke):
    result, calls, _ = invoke(["b1"], answer="n\n")
    assert result.exit_code != 0 and calls == [] and RecordedDataset.made == []


def test_the_b1_command_reports_a_refusal_in_words(invoke):
    result, _, _ = invoke(["b1"], error=ValueError("only the test areas are scored here"))
    assert result.exit_code == 1 and "only the test areas" in result.output


@pytest.mark.parametrize("command", [["network", "--name", NAME], ["b1"]])
def test_both_commands_load_the_data_from_the_given_folders(invoke, command):
    result, _, _ = invoke(
        [*command, "--images-dir", "I", "--changes-dir", "C", "--expected-masks", "99"]
    )
    assert result.exit_code == 0, result.output
    ((split, options),) = RecordedDataset.made
    assert split == "test"
    assert str(options["images_dir"]) == "I" and str(options["changes_dir"]) == "C"
    assert options["expected_masks"] == 99


def test_the_np_import_is_used():  # keeps `numpy` imported for the helpers above
    assert np.float32


def test_both_commands_work_end_to_end_and_the_second_run_is_refused(
    trained, tmp_path, monkeypatch
):
    models, reports, baselines = layout(tmp_path, trained)
    for module, value in (("MODELS_DIR", models), ("REPORTS_DIR", reports)):
        monkeypatch.setattr(final_module, module, value)
    monkeypatch.setattr(final_module, "BASELINES_DIR", baselines)
    monkeypatch.setattr(
        final_module, "PatchDataset", lambda split, **options: toy_test_set(split=split)
    )
    for command, saved in (
        (["network", "--name", NAME], reports / NAME / f"{NAME}_test.json"),
        (["b1"], baselines / "b1_test.json"),
    ):
        first = CliRunner().invoke(final_module.app, command, input="y\n")
        assert first.exit_code == 0, first.output
        before = saved.read_bytes()
        assert json.loads(before)  # a real result, written where the report reads it
        second = CliRunner().invoke(final_module.app, command, input="y\n")
        assert second.exit_code == 1 and "already scored" in second.output
        assert saved.read_bytes() == before
