from typing import TypedDict

from torch import Tensor


class TileMetadata(TypedDict):
    slide: str
    x: int
    y: int


class TileMetadataBatch(TypedDict):
    slide: list[str]
    x: Tensor
    y: Tensor


type Sample = tuple[Tensor, Tensor, TileMetadata]  # embedding, label, metadata

type Input = tuple[Tensor, Tensor, TileMetadataBatch]

type PredictSample = tuple[Tensor, TileMetadata]  # embedding, metadata

type PredictInput = tuple[Tensor, TileMetadataBatch]

type Outputs = ...  # TODO define the model output type
