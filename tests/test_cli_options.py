"""Options of the CLI programs (see cli_helpers)."""

import numpy as np
import pytest
from cli_helpers import requires_cli, run_cli

from cripser import datasets

pytestmark = requires_cli


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_algorithm_option_keeps_top_dim(tmp_path, filtration):
    arr = datasets.uniform_noise((9, 10), seed=1)
    top = run_cli(tmp_path, arr, filtration, "--top_dim")
    assert len(top) > 0 and np.all(top[:, 0] == 1)
    for options in (["--top_dim", "-a", "link_find"], ["-a", "link_find", "--top_dim"]):
        np.testing.assert_array_equal(run_cli(tmp_path, arr, filtration, *options), top)
