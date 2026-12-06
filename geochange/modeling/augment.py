"""Random flips and quarter turns of the training patches.

A satellite image has no "up": a building seen from above is still a building when the patch
is turned by 90, 180 or 270 degrees or mirrored. So every training patch can be moved by any of
the 8 symmetries of a square (4 quarter turns, with or without a mirror image) and is still a
true example. This is standard practice for overhead images; how much it helps this project is
measured, not assumed.

The same move must be made on both dates and on both masks, or the label would no longer sit on
the building. The two dates must never be swapped: a building that appears between them would
become a building that disappears, which is a different label.
"""

import torch

SYMMETRIES = 8  # 4 quarter turns, each with or without a mirror image


def dihedral(patch, index):
    """Move the last two dimensions of `patch` by the `index`-th symmetry, 0 to 7.

    Index 0 changes nothing. Indexes 4 to 7 mirror left to right first, then every index turns
    the patch by `index % 4` quarter turns. Only the arrangement of the pixels changes, never
    their values or their kind of number (float, integer or Boolean).
    """
    if not 0 <= index < SYMMETRIES:
        raise ValueError(f"index must be from 0 to {SYMMETRIES - 1}, got {index}")
    if patch.shape[-1] != patch.shape[-2]:
        raise ValueError(f"a patch must be square, got {tuple(patch.shape[-2:])}")
    if index >= 4:
        patch = torch.flip(patch, dims=(-1,))
    return torch.rot90(patch, index % 4, dims=(-2, -1))


def augment_batch(tensors, generator):
    """Give every sample of a batch its own random symmetry, the same for all the `tensors`.

    `tensors` holds the pieces of one batch (image a, image b, change mask, ignore mask), each
    with the batch first and the square patch last. The choices come from `generator`, so a
    seeded generator repeats them. Returns the moved tensors, in the same order.
    """
    first = tensors[0]
    size = first.shape[0]
    for tensor in tensors:
        if tensor.shape[0] != size:
            raise ValueError("every tensor must have the same batch size")
        if tensor.shape[-2:] != first.shape[-2:]:
            raise ValueError("all patches must be square and of the same size")
    choices = torch.randint(0, SYMMETRIES, (size,), generator=generator).tolist()
    return tuple(
        torch.stack([dihedral(tensor[i], choice) for i, choice in enumerate(choices)])
        for tensor in tensors
    )
