"""Run the optimizer parity check with host-resident moments on a GPU."""

import pytest
import torch

from lossslice.tests.test_training_adapters import check_offloaded_moments


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_device_moments():
    check_offloaded_moments("cuda")
