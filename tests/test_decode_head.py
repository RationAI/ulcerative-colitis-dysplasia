"""The decode head: a linear probe or an MLP over the embedding."""

import pytest
import torch
from torch import nn

from ml.modeling.decode_head import EmbeddingClassifier


def test_without_hidden_dims_it_is_a_linear_probe() -> None:
    head = EmbeddingClassifier(1536)
    linear = [m for m in head.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linear] == [(1536, 1)]
    assert not any(isinstance(m, nn.ReLU) for m in head.modules())
    assert head(torch.randn(4, 1536)).shape == (4, 1)


def test_the_mlp_is_relu_layers_before_the_logit() -> None:
    torch.manual_seed(0)
    head = EmbeddingClassifier(8, hidden_dims=(5, 3)).eval()
    first, second = head.hidden[0], head.hidden[2]
    assert isinstance(first, nn.Linear)
    assert isinstance(second, nn.Linear)
    assert (first.in_features, first.out_features) == (8, 5)
    assert (second.in_features, second.out_features) == (5, 3)
    x = torch.randn(6, 8)
    expected = head.proj(torch.relu(second(torch.relu(first(x)))))
    torch.testing.assert_close(head(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("hidden_dims", [(), (5, 3)])
def test_dropout_is_on_the_embedding_only_in_training(
    hidden_dims: tuple[int, ...],
) -> None:
    head = EmbeddingClassifier(8, hidden_dims=hidden_dims, dropout=1.0)
    x = torch.randn(6, 8)
    zeros = torch.zeros(6, 8)
    # every input dropped: the output is what a zero embedding gives
    torch.testing.assert_close(head.train()(x), head.eval()(zeros))
    assert not torch.equal(head.eval()(x), head.eval()(zeros))


def test_the_default_dropout_is_one_half() -> None:
    assert EmbeddingClassifier(8).dropout.p == 0.5


def test_a_batch_must_be_two_dimensional() -> None:
    with pytest.raises(ValueError, match="2D"):
        EmbeddingClassifier(8)(torch.randn(2, 3, 8))
