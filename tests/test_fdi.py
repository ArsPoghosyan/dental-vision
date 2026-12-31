import pytest

from dental_vision.data.fdi import FDI_TEETH, to_fdi


def test_fdi_combines_quadrant_and_position():
    assert to_fdi(1, 1) == 11
    assert to_fdi(3, 6) == 36


def test_adult_dentition_has_32_distinct_teeth():
    assert len(set(FDI_TEETH)) == 32
    assert (min(FDI_TEETH), max(FDI_TEETH)) == (11, 48)


@pytest.mark.parametrize(("quadrant", "position"), [(0, 1), (5, 1), (1, 0), (1, 9)])
def test_rejects_teeth_that_do_not_exist(quadrant, position):
    with pytest.raises(ValueError, match="no permanent tooth"):
        to_fdi(quadrant, position)
