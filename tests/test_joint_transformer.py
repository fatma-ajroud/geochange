"""The hybrid: a Transformer at the deepest stage lets both dates look at each other."""

import math

import pytest

torch = pytest.importorskip("torch")

from geochange.modeling.siamese_unet import (
    FUSIONS,
    JointTransformer,
    SiameseUNet,
    fuse,
    sinusoidal_positions,
)

BASE = 4  # a tiny network: these tests check wiring, not accuracy
SIZE = 16
DIM = 8 * BASE  # the channels of the deepest stage, which is the width of the Transformer


def pair(batch=2, rows=SIZE, columns=SIZE, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(2, batch, 3, rows, columns, generator=generator).unbind(0)


def feature_pair(batch=2, rows=3, columns=5, seed=0):
    """Two feature maps that are not square, so that rows and columns cannot be confused."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, batch, DIM, rows, columns, generator=generator).unbind(0)


def transformer(layers=1, heads=4, dim=DIM):
    torch.manual_seed(0)
    return JointTransformer(dim, layers, heads).eval()


def hybrid(layers=1, fusion="both", **options):
    torch.manual_seed(0)
    return SiameseUNet(base=BASE, fusion=fusion, transformer_layers=layers, **options).eval()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


# --- the Transformer on its own --------------------------------------------------------------


def test_it_gives_back_one_feature_map_per_date_of_the_shape_it_was_given():
    a, b = feature_pair()
    out_a, out_b = transformer()(a, b)
    assert out_a.shape == a.shape and out_b.shape == b.shape
    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()


def test_each_date_is_changed_by_what_the_other_date_shows():
    a, b = feature_pair(seed=1)
    c, d = feature_pair(seed=2)
    model = transformer()
    out_a, out_b = model(a, b)
    assert not torch.allclose(out_a, model(a, d)[0], atol=1e-6)  # another later date
    assert not torch.allclose(out_b, model(c, b)[1], atol=1e-6)  # another earlier date


def test_a_position_sees_a_change_at_the_other_end_of_the_image():
    a, b = feature_pair(seed=1)
    model = transformer()
    changed = a.clone()
    # the top left corner of the earlier date, given other features. Adding the same number to
    # every channel would not do: layer normalisation removes a shift that is the same everywhere.
    changed[:, :, 0, 0] = 3 * torch.randn(2, DIM, generator=torch.Generator().manual_seed(9))
    before, after = model(a, b)[1], model(changed, b)[1]
    far = (slice(None), slice(None), -1, -1)  # the bottom right corner of the later date
    assert not torch.allclose(before[far], after[far], atol=1e-6)


def test_the_two_dates_are_told_apart_so_that_swapping_them_changes_the_answer():
    a, b = feature_pair(seed=3)
    model = transformer()
    out_a = model(a, b)[0]
    a_as_later_date = model(b, a)[1]
    assert not torch.allclose(out_a, a_as_later_date, atol=1e-4)


def test_every_position_is_told_where_it_is_so_that_flipping_the_image_changes_the_answer():
    a, b = feature_pair(seed=4)
    model = transformer()
    out_a, _ = model(a, b)
    flipped_a, _ = model(a.flip(-1), b.flip(-1))
    assert not torch.allclose(out_a.flip(-1), flipped_a, atol=1e-4)


def test_with_every_layer_switched_off_each_position_comes_back_in_its_own_place():
    # Zero the last step of both residual branches: a layer then adds nothing, and what comes
    # out is what went in plus the embeddings, whatever the features are.
    model = transformer(layers=2)
    for layer in model.layers:
        for part in (layer.self_attn.out_proj, layer.linear2):
            torch.nn.init.zeros_(part.weight)
            torch.nn.init.zeros_(part.bias)
    a1, b1 = feature_pair(seed=1)
    a2, b2 = feature_pair(seed=2)
    (out_a1, out_b1), (out_a2, out_b2) = model(a1, b1), model(a2, b2)
    torch.testing.assert_close(out_a1 - a1, out_a2 - a2)
    torch.testing.assert_close(out_b1 - b1, out_b2 - b2)


def test_each_layer_has_its_own_weights_and_starts_from_different_ones():
    one, two = transformer(layers=1), transformer(layers=2)
    assert parameters(two) > parameters(one)  # a layer used twice would not add numbers
    first, second = two.layers
    assert not torch.allclose(first.linear1.weight, second.linear1.weight)


def test_the_number_of_heads_changes_what_the_layers_compute():
    a, b = feature_pair(seed=5)  # same seed, same weights: only the split into heads differs
    assert not torch.allclose(
        transformer(heads=2)(a, b)[0], transformer(heads=4)(a, b)[0], atol=1e-4
    )


@pytest.mark.parametrize(
    ("dim", "layers", "heads", "message"),
    [
        (DIM, 0, 4, "at least 1 layer"),
        (DIM, 1, 0, "at least 1 head"),
        (30, 1, 4, "divide"),
    ],
)
def test_a_nonsense_setting_is_refused_and_the_message_says_why(dim, layers, heads, message):
    with pytest.raises(ValueError, match=message):
        JointTransformer(dim, layers, heads)


# --- where each position is: the sine and cosine code of Vaswani et al. (2017) ---------------


def test_every_position_of_the_grid_gets_its_own_vector():
    positions = sinusoidal_positions(3, 5, DIM)
    assert positions.shape == (15, DIM)
    assert torch.unique(positions, dim=0).shape[0] == 15


def test_the_code_follows_the_formula_with_the_row_first_and_the_grid_read_row_by_row():
    # with a width of 4 there is one frequency (1) for the rows and one for the columns
    grid = sinusoidal_positions(2, 3, 4).reshape(2, 3, 4)
    expected = [math.sin(1), math.cos(1), math.sin(2), math.cos(2)]  # row 1, column 2
    torch.testing.assert_close(grid[1, 2], torch.tensor(expected), atol=1e-6, rtol=1e-6)


def test_a_step_means_the_same_whatever_the_size_of_the_grid():
    small = sinusoidal_positions(3, 5, DIM).reshape(3, 5, DIM)
    large = sinusoidal_positions(6, 8, DIM).reshape(6, 8, DIM)
    torch.testing.assert_close(small[2, 4], large[2, 4])  # a 2x enlarged image can reuse them


def test_a_width_that_is_not_a_multiple_of_4_is_refused():
    with pytest.raises(ValueError, match="multiple of 4"):
        sinusoidal_positions(3, 5, 6)


# --- the Transformer inside the network ------------------------------------------------------


def test_without_the_transformer_nothing_is_added_to_the_network():
    for model in (hybrid(0), SiameseUNet(base=BASE)):
        assert not any("transformer" in name for name in model.state_dict())


@pytest.mark.parametrize("fusion", FUSIONS)
def test_with_the_transformer_the_output_is_still_one_score_per_pixel(fusion):
    a, b = pair(batch=3)
    out = hybrid(fusion=fusion)(a, b)
    assert out.shape == (3, 1, SIZE, SIZE)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_with_the_transformer_the_input_does_not_have_to_be_square_or_of_the_training_size():
    a, b = pair(rows=16, columns=32)
    assert hybrid()(a, b).shape == (2, 1, 16, 32)


def test_the_convolutional_part_starts_from_the_weights_of_the_plain_network():
    # so that "with" and "without" the Transformer differ by the Transformer and nothing else
    torch.manual_seed(0)
    plain = SiameseUNet(base=BASE).state_dict()
    mixed = hybrid(1).state_dict()
    shared = {name for name in mixed if not name.startswith("transformer.")}
    assert shared == set(plain)
    for name in shared:
        torch.testing.assert_close(mixed[name], plain[name])


def test_the_network_hands_its_number_of_heads_to_the_transformer():
    assert hybrid(1, transformer_heads=2).transformer.layers[0].self_attn.num_heads == 2


def test_the_transformer_adds_numbers_to_learn_and_every_layer_adds_its_own():
    assert parameters(hybrid(1)) > parameters(hybrid(0))
    assert parameters(hybrid(2)) > parameters(hybrid(1))


@pytest.mark.parametrize("fusion", FUSIONS)
def test_the_bottleneck_receives_what_the_transformer_made_of_the_deepest_features(fusion):
    model = hybrid(fusion=fusion)
    a, b = pair(seed=7)
    seen = []
    handle = model.bottleneck.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model(a, b)
    handle.remove()
    deepest = model.encode(torch.cat([a, b]))[-1]
    expected = fuse(*model.transformer(*deepest.chunk(2)), fusion)  # earlier date first
    torch.testing.assert_close(seen[0], expected)


def test_with_the_transformer_difference_fusion_no_longer_ignores_which_date_is_which():
    # The plain network with "diff" hands the bottleneck the same thing for (a, b) and (b, a).
    # With the Transformer the date vectors tell the dates apart, which is what makes a new
    # building different from a demolished one. Looked at where it enters the decoder: the
    # score of a network that has not learned anything is too flat to show it.
    a, b = pair(seed=3)
    model = hybrid(fusion="diff")
    seen = []
    handle = model.bottleneck.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model(a, b)
    model(b, a)
    handle.remove()
    assert not torch.allclose(seen[0], seen[1], atol=1e-3)


def test_every_number_in_the_hybrid_receives_a_gradient():
    a, b = pair(seed=4)
    torch.manual_seed(0)
    model = SiameseUNet(base=BASE, transformer_layers=2)  # in training mode
    weights = torch.randn(2, 1, SIZE, SIZE, generator=torch.Generator().manual_seed(4))
    (model(a, b) * weights).sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    dead = [
        name for name, p in model.named_parameters() if p.grad is not None and not p.grad.any()
    ]
    assert not missing
    assert not dead
    assert any(name.startswith("transformer.") for name, _ in model.named_parameters())


def test_the_hybrid_can_be_rebuilt_from_its_settings():
    model = SiameseUNet(base=BASE, transformer_layers=2, transformer_heads=2)
    rebuilt = SiameseUNet(**model.config)
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.config == {
        "base": BASE,
        "blocks": 1,
        "fusion": "both",
        "prior": 0.01,
        "transformer_layers": 2,
        "transformer_heads": 2,
    }


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"transformer_layers": -1}, "at least 0"),
        ({"transformer_layers": 1, "transformer_heads": 0}, "at least 1"),
        ({"transformer_layers": 1, "transformer_heads": 3}, "divide"),
    ],
)
def test_a_nonsense_transformer_setting_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        SiameseUNet(base=BASE, **options)
