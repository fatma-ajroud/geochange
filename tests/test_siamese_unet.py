"""The Siamese U-Net: shapes, shared weights, the three ways of fusing the two dates."""

import pytest

torch = pytest.importorskip("torch")

from geochange.modeling.siamese_unet import FUSIONS, ResidualBlock, SiameseUNet

BASE = 4  # a tiny network: these tests check wiring, not accuracy
SIZE = 16  # the input must be a multiple of 8, the network shrinks it three times


def pair(batch=2, rows=SIZE, columns=SIZE, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(2, batch, 3, rows, columns, generator=generator).unbind(0)


def build(fusion="both", **options):
    torch.manual_seed(0)
    return SiameseUNet(base=BASE, fusion=fusion, **options).eval()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


# --- what goes in and what comes out ---------------------------------------------------------


@pytest.mark.parametrize("fusion", FUSIONS)
def test_the_output_is_one_score_per_pixel_at_the_size_of_the_input(fusion):
    a, b = pair(batch=3)
    out = build(fusion)(a, b)
    assert out.shape == (3, 1, SIZE, SIZE)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_the_input_does_not_have_to_be_square():
    a, b = pair(rows=16, columns=32)
    assert build()(a, b).shape == (2, 1, 16, 32)


@pytest.mark.parametrize("rows, columns", [(20, 16), (16, 12), (7, 7)])
def test_an_input_that_is_not_a_multiple_of_8_is_refused_and_the_message_says_why(rows, columns):
    a, b = pair(rows=rows, columns=columns)
    with pytest.raises(ValueError, match="multiple of 8"):
        build()(a, b)


def test_two_images_of_different_sizes_are_refused():
    a, _ = pair()
    _, b = pair(rows=32, columns=32)
    with pytest.raises(ValueError, match="same shape"):
        build()(a, b)


def test_an_unknown_fusion_is_refused_by_name():
    with pytest.raises(ValueError, match="average"):
        SiameseUNet(base=BASE, fusion="average")


def test_the_network_starts_by_predicting_a_rare_change_everywhere():
    # Lin et al. (2017): start the last layer so that p = 0.01, or the first steps are wasted
    a, b = pair()
    probability = torch.sigmoid(build()(a, b))
    assert probability.mean().item() == pytest.approx(0.01, rel=0.3)
    assert probability.max().item() < 0.05


# --- the encoder: four stages, shared by the two dates ---------------------------------------


def test_the_encoder_has_four_stages_that_halve_the_size_and_double_the_channels():
    a, _ = pair(batch=2)
    features = build().encode(a)
    assert [tuple(f.shape) for f in features] == [
        (2, BASE, SIZE, SIZE),  # the first stage stays at full size, for tiny buildings
        (2, 2 * BASE, SIZE // 2, SIZE // 2),
        (2, 4 * BASE, SIZE // 4, SIZE // 4),
        (2, 8 * BASE, SIZE // 8, SIZE // 8),
    ]


def test_what_the_encoder_says_about_an_image_does_not_depend_on_the_other_images():
    a, b = pair(batch=2)
    model = build()
    together = model.encode(torch.cat([a, b]))
    alone = model.encode(a)
    for from_both, from_a in zip(together, alone):
        torch.testing.assert_close(from_both[:2], from_a, atol=1e-5, rtol=1e-4)


def test_with_only_differences_two_identical_dates_carry_no_information_whatever_the_image():
    # The same encoder reads both dates, so a == b gives features that cancel out exactly.
    # Two separate encoders (a "pseudo-Siamese" network) would not cancel.
    a, _ = pair(seed=1)
    c, _ = pair(seed=2)
    model = build("diff")
    torch.testing.assert_close(model(a, a), model(c, c))


@pytest.mark.parametrize("fusion", ["concat", "both"])
def test_with_concatenation_the_images_themselves_still_reach_the_decoder(fusion):
    a, _ = pair(seed=1)
    c, _ = pair(seed=2)
    model = build(fusion)
    assert not torch.allclose(model(a, a), model(c, c), atol=1e-4)


def test_the_encoder_exists_once_not_once_per_date():
    names = {name.split(".")[0] for name, _ in build().named_parameters()}
    assert "encoder" in names and not {"encoder_a", "encoder_b", "encoder_later"} & names


# --- fusion ----------------------------------------------------------------------------------


def test_difference_fusion_does_not_care_which_date_is_which():
    a, b = pair(seed=3)
    model = build("diff")
    torch.testing.assert_close(model(a, b), model(b, a), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("fusion", ["concat", "both"])
def test_concatenation_keeps_track_of_which_date_is_which(fusion):
    a, b = pair(seed=3)
    model = build(fusion)
    assert not torch.allclose(model(a, b), model(b, a), atol=1e-4)


def test_fusing_by_both_costs_more_numbers_than_concatenation_and_that_more_than_difference():
    sizes = {fusion: parameters(build(fusion)) for fusion in FUSIONS}
    assert sizes["both"] > sizes["concat"] > sizes["diff"]


# --- size and learning -----------------------------------------------------------------------


def test_more_blocks_or_more_channels_mean_more_numbers_to_learn():
    assert parameters(build(blocks=2)) > parameters(build(blocks=1))
    assert parameters(SiameseUNet(base=8)) > parameters(SiameseUNet(base=4))


def test_every_number_in_the_network_receives_a_gradient():
    # a loss that weighs every pixel differently, so that no gradient cancels out by symmetry
    # (inside batch normalisation, a loss of equal weights has gradient 0 for the layers before it)
    a, b = pair(seed=4)
    model = SiameseUNet(base=BASE)  # in training mode
    weights = torch.randn(2, 1, SIZE, SIZE, generator=torch.Generator().manual_seed(4))
    (model(a, b) * weights).sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    dead = [
        name for name, p in model.named_parameters() if p.grad is not None and not p.grad.any()
    ]
    assert not missing
    assert not dead


def test_the_network_can_be_rebuilt_from_its_settings():
    model = SiameseUNet(base=BASE, blocks=2, fusion="concat")
    rebuilt = SiameseUNet(**model.config)
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.config == {"base": BASE, "blocks": 2, "fusion": "concat", "prior": 0.01}


def test_a_residual_block_adds_its_input_back():
    block = ResidualBlock(4, 4).eval()
    for conv in (block.conv1, block.conv2):
        torch.nn.init.zeros_(conv.weight)
    x = torch.randn(1, 4, 8, 8)
    torch.testing.assert_close(block(x), torch.relu(x))  # nothing learned: the shortcut remains


def test_a_residual_block_that_changes_size_still_has_a_shortcut():
    block = ResidualBlock(4, 8, stride=2).eval()
    assert block(torch.randn(1, 4, 8, 8)).shape == (1, 8, 4, 4)
    assert not isinstance(block.shortcut, torch.nn.Identity)


@pytest.mark.parametrize("fusion", FUSIONS)
def test_both_dates_matter_whichever_way_they_are_fused(fusion):
    model = build(fusion)
    a, b = pair(seed=5)
    c, _ = pair(seed=6)
    answer = model(a, b)
    assert not torch.allclose(answer, model(a, c))  # a different later date
    assert not torch.allclose(answer, model(c, b))  # a different earlier date


@pytest.mark.parametrize("fusion", FUSIONS)
def test_the_bottleneck_receives_the_deepest_features_fused_in_a_fixed_order(fusion):
    model = build(fusion)
    a, b = pair(seed=7)
    seen = []
    handle = model.bottleneck.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model(a, b)
    handle.remove()
    deep_a, deep_b = model.encode(a)[-1], model.encode(b)[-1]
    difference = (deep_a - deep_b).abs()
    expected = {
        "concat": [deep_a, deep_b],  # earlier date first
        "diff": [difference],
        "both": [deep_a, deep_b, difference],
    }[fusion]
    torch.testing.assert_close(seen[0], torch.cat(expected, dim=1))


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_each_encoder_stage_has_the_requested_number_of_residual_blocks(blocks):
    model = build(blocks=blocks)
    assert [len(stage) for stage in model.encoder.stages] == [blocks] * 4


def test_the_two_dates_are_normalised_together_in_one_pass():
    # one forward pass updates each normalisation layer once, with the statistics of both dates
    model = SiameseUNet(base=BASE)  # training mode
    a, b = pair(seed=8)
    model(a, b)
    assert model.encoder.stem[1].num_batches_tracked.item() == 1


@pytest.mark.parametrize("training", [False, True])
def test_a_fresh_network_gives_every_pixel_about_one_percent_in_both_modes(training):
    torch.manual_seed(0)
    model = SiameseUNet(base=BASE).train(training)
    a, b = pair(batch=4, seed=9)
    probability = torch.sigmoid(model(a, b)).detach()
    assert probability.mean().item() == pytest.approx(0.01, rel=0.3)
    assert probability.max().item() < 0.05


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"base": 0}, "at least 1"),
        ({"blocks": 0}, "at least 1"),
        ({"prior": 0.0}, "between 0 and 1"),
        ({"prior": 1.0}, "between 0 and 1"),
    ],
)
def test_a_nonsense_setting_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        SiameseUNet(**options)


def test_a_residual_block_that_only_changes_the_channels_still_has_a_shortcut():
    block = ResidualBlock(4, 8).eval()
    assert block(torch.randn(1, 4, 8, 8)).shape == (1, 8, 8, 8)
