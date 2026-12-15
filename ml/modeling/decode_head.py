"""The classification head over a frozen tile embedding."""

from collections.abc import Sequence

from torch import Tensor, nn


class EmbeddingClassifier(nn.Module):
    """Dropout on the embedding, ReLU hidden layers, then one logit per tile.

    Without ``hidden_dims`` it is a linear probe (dropout and one ``Linear``);
    with them an MLP, so the two heads differ only in capacity.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int] = (),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        dims = [in_features, *hidden_dims]
        self.dropout = nn.Dropout(p=dropout)
        self.hidden = nn.Sequential(
            *(
                module
                for i in range(len(dims) - 1)
                for module in (nn.Linear(dims[i], dims[i + 1]), nn.ReLU())
            )
        )
        self.proj = nn.Linear(dims[-1], 1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError(f"expected a 2D batch of embeddings, got {x.ndim}D")
        return self.proj(self.hidden(self.dropout(x)))
