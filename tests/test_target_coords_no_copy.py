"""`target_coords_no_copy`: the target coordinates of a one-sample batch are used as they are
(model.py:_cat_unless_one): the same values as torch.cat, without the copy; several tensors are
concatenated as before. The model-level check is the numerics test.
"""

import torch

from weathergen.model.model import _cat_unless_one


def test_one_tensor_is_not_copied():
    x = torch.randn(5, 3)
    y = _cat_unless_one([x])
    assert y is x
    assert torch.equal(y, torch.cat([x]))


def test_several_tensors_are_concatenated():
    xs = [torch.randn(4, 3), torch.randn(2, 3)]
    assert torch.equal(_cat_unless_one(xs), torch.cat(xs))


def test_same_gradients_through_a_checkpoint():
    embed = torch.nn.Linear(3, 8)
    x = torch.randn(6, 3)
    grads = []
    for t_coords in (torch.cat([x]), _cat_unless_one([x])):
        embed.zero_grad()
        out = torch.utils.checkpoint.checkpoint(embed, t_coords, use_reentrant=False)
        out.square().sum().backward()
        grads.append(embed.weight.grad.clone())
    assert torch.equal(grads[0], grads[1])
