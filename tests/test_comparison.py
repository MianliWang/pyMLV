"""Keep the cross-language tolerance narrow, transparent and testable."""
import numpy as np
import pytest

from compare_geometry import compare_reference


def test_near_zero_curvature_exception_only_applies_to_roundoff(capsys):
    fields = {"curvatures": [1e14 + 0.125], "lengths": [1e-13]}
    reference = {"curvatures": [1e14], "lengths": [1e-13]}
    compare_reference(fields, reference, 1, {})
    assert "absolute error" in capsys.readouterr().out
    with pytest.raises(AssertionError):
        compare_reference(fields, reference, 1, {}, strict=True)
    for length, value in [(1.0, 1e14 + 0.125), (1e-13, 1e14 + 10),
                          (1e-11, 1e18 + 256), (0, 1e14 + 0.125), (1e-13, np.nan)]:
        bad = {"curvatures": [value], "lengths": [length]}
        with pytest.raises(AssertionError):
            compare_reference(bad, dict(reference, lengths=[length]), 1, {})
