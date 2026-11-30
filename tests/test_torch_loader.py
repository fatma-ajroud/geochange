"""The loader inside PyTorch's DataLoader: batches, shuffling, workers and oversampling.

These tests are skipped, not failed, when torch is not installed. The conda environment lists
it, so with the environment active nothing here is skipped.
"""

import pickle

import numpy as np
import pytest
from toy import PATCH, PER_TILE, build_data, open_dataset

from geochange.sampling import draw_patches

torch = pytest.importorskip("torch")
DataLoader = torch.utils.data.DataLoader

ARRAYS = ("image_a", "image_b", "change", "ignore")
TEXT = ("area", "earlier", "later")
NUMBERS = ("row", "column")


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


def assert_batch_is(batch, examples):
    """Check a batch against the examples it should hold, key by key."""
    for key in ARRAYS:
        expected = torch.stack([torch.from_numpy(example[key]) for example in examples])
        assert torch.equal(batch[key], expected), key
    for key in TEXT:
        assert list(batch[key]) == [example[key] for example in examples], key
    for key in NUMBERS:
        assert batch[key].tolist() == [example[key] for example in examples], key


def who(batch):
    """Name each example of a batch by its pair and its corner."""
    return list(zip(batch["earlier"], batch["row"].tolist(), batch["column"].tolist()))


# --- batches --------------------------------------------------------------------------------


def test_a_batch_stacks_the_examples_into_tensors_of_the_right_types(paths):
    dataset = open_dataset(paths)
    batch = next(iter(DataLoader(dataset, batch_size=3)))
    assert batch["image_a"].shape == batch["image_b"].shape == (3, 3, PATCH, PATCH)
    assert batch["change"].shape == batch["ignore"].shape == (3, PATCH, PATCH)
    assert batch["image_a"].dtype == batch["image_b"].dtype == torch.float32
    assert batch["change"].dtype == torch.uint8
    assert batch["ignore"].dtype == torch.bool
    assert_batch_is(batch, [dataset[i] for i in range(3)])


def test_without_shuffling_every_example_comes_once_and_in_order(paths):
    dataset = open_dataset(paths)
    batches = list(DataLoader(dataset, batch_size=3))
    assert [len(batch["row"]) for batch in batches] == [3, 3, 2]  # 8 examples, last one short
    served = [name for batch in batches for name in who(batch)]
    assert served == [
        (e["earlier"], e["row"], e["column"]) for e in map(dataset.__getitem__, range(8))
    ]


def test_enlarged_examples_make_enlarged_batches(paths):
    dataset = open_dataset(paths, factor=2)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch["image_a"].shape == (2, 3, 2 * PATCH, 2 * PATCH)
    assert batch["ignore"].shape == (2, 2 * PATCH, 2 * PATCH)
    assert_batch_is(batch, [dataset[0], dataset[1]])


def test_changing_a_served_tensor_does_not_change_what_is_read_next(paths):
    dataset = open_dataset(paths)
    before = dataset[0]["image_a"].copy()
    item = next(iter(DataLoader(dataset, batch_size=None)))  # no batching: tensors of the example
    item["image_a"].zero_()
    item["change"].fill_(1)
    assert np.array_equal(dataset[0]["image_a"], before)
    assert not dataset[0]["change"].all()


# --- shuffling ------------------------------------------------------------------------------


def shuffled(dataset, seed):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
    return [name for batch in loader for name in who(batch)]


def test_shuffling_shows_every_example_once_and_repeats_with_the_same_seed(paths):
    dataset = open_dataset(paths)
    everything = sorted(name for batch in DataLoader(dataset, batch_size=2) for name in who(batch))
    assert sorted(shuffled(dataset, 1)) == everything
    assert shuffled(dataset, 1) == shuffled(dataset, 1)
    assert shuffled(dataset, 1) != shuffled(dataset, 2)


# --- workers --------------------------------------------------------------------------------


def test_the_dataset_survives_pickling_even_with_pairs_in_its_cache(paths):
    dataset = open_dataset(paths)
    dataset[PER_TILE]  # the second pair is now in memory
    copy = pickle.loads(pickle.dumps(dataset))
    for key in ARRAYS:
        assert np.array_equal(copy[5][key], dataset[5][key])


def test_worker_processes_serve_the_same_batches_as_the_main_process(paths):
    dataset = open_dataset(paths)
    plain = list(DataLoader(dataset, batch_size=3))
    parallel = list(DataLoader(dataset, batch_size=3, num_workers=2))
    assert len(parallel) == len(plain)
    for got, want in zip(parallel, plain):
        for key in ARRAYS:
            assert torch.equal(got[key], want[key]), key
        assert who(got) == who(want)


# --- oversampling ---------------------------------------------------------------------------


def test_a_list_of_indices_with_repeats_is_served_in_that_order(paths):
    dataset = open_dataset(paths)
    indices = [5, 1, 5, 7, 0, 2]  # not sorted, and 5 twice: oversampling draws look like this
    batches = list(DataLoader(dataset, batch_size=4, sampler=indices))
    assert [len(batch["row"]) for batch in batches] == [4, 2]
    assert_batch_is(batches[0], [dataset[i] for i in indices[:4]])
    assert_batch_is(batches[1], [dataset[i] for i in indices[4:]])


def test_patches_drawn_by_draw_patches_are_accepted_by_the_loader(paths):
    dataset = open_dataset(paths)
    drawn = draw_patches(dataset.flags(), 6, positive_share=0.75, seed=3).tolist()
    batches = list(DataLoader(dataset, batch_size=3, sampler=drawn))
    assert [name for batch in batches for name in who(batch)] == [
        (dataset[i]["earlier"], dataset[i]["row"], dataset[i]["column"]) for i in drawn
    ]
