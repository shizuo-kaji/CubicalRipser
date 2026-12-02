"""Options of the CLI programs (see cli_helpers)."""

import numpy as np
import pytest
from cli_helpers import requires_cli, run_cli, run_cli_process

from cripser import datasets

pytestmark = requires_cli


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_algorithm_option_keeps_top_dim(tmp_path, filtration):
    arr = datasets.uniform_noise((9, 10), seed=1)
    top = run_cli(tmp_path, arr, filtration, "--top_dim")
    assert len(top) > 0 and np.all(top[:, 0] == 1)
    for options in (["--top_dim", "-a", "link_find"], ["-a", "link_find", "--top_dim"]):
        np.testing.assert_array_equal(run_cli(tmp_path, arr, filtration, *options), top)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_threshold_and_maxdim_are_checked_as_in_python(tmp_path, filtration):
    arr = datasets.uniform_noise((6, 7, 5), seed=2)
    arr[0, 0, 0] = np.finfo(np.float64).max  # never enters without a threshold
    plain = run_cli(tmp_path, arr, filtration)
    # inf means no threshold, as in Python; maxdim is bounded by the input.
    np.testing.assert_array_equal(run_cli(tmp_path, arr, filtration, "--threshold", "inf"), plain)
    np.testing.assert_array_equal(run_cli(tmp_path, arr, filtration, "--maxdim", "256"), plain)
    for options, message in ((["--threshold", "nan"], "threshold must not be NaN"),
                             (["--maxdim", "-1"], "maxdim must not be negative")):
        result = run_cli_process(tmp_path, arr, filtration, *options)
        assert result.returncode == 1 and message in result.stderr
