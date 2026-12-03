"""The test_final guard in ml.data.splits."""

import pytest

from ml.data.splits import check_splits


@pytest.mark.parametrize("splits", [["test_final"], ("train", "test_final")])
def test_test_final_is_refused(splits: list[str] | tuple[str, ...]) -> None:
    with pytest.raises(PermissionError):
        check_splits(splits)


def test_other_splits_pass() -> None:
    check_splits(["train", "test_preliminary"])
    check_splits(iter(["train"]))  # also a one-shot iterable
