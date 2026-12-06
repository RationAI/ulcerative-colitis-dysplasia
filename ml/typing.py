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


class PredictMetadata(TypedDict):
    slide: str
    x: int
    y: int
    label: int  # 1, 0 or -1 (excluded)
    reason: str  # why -1, else ""


class PredictMetadataBatch(TypedDict):
    slide: list[str]
    x: Tensor
    y: Tensor
    label: Tensor
    reason: list[str]


type Sample = tuple[Tensor, Tensor, TileMetadata]  # embedding, label, metadata

type Input = tuple[Tensor, Tensor, TileMetadataBatch]

type PredictSample = tuple[Tensor, PredictMetadata]  # embedding, metadata

type PredictInput = tuple[Tensor, PredictMetadataBatch]

type Outputs = ...  # TODO define the model output type
