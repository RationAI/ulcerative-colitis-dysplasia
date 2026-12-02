"""The test_final guard; every read of split data must pass through it."""

from collections.abc import Iterable


FORBIDDEN_SPLITS = frozenset({"test_final"})


def check_splits(splits: Iterable[str]) -> None:
    """Call before downloading or opening the data of ``splits``.

    Raises:
        PermissionError: If ``splits`` contains test_final.
    """
    if FORBIDDEN_SPLITS & set(splits):
        raise PermissionError("test_final must not be read")
