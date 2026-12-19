import pytest

from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor


def test_change_backend_gempy_chooses_pykeops_per_call():
    """use_pykeops=None keeps the DEFAULT_PYKEOPS default; True/False override it for the call."""
    from gempy_engine.config import is_pytorch_installed, is_pykeops_installed
    from gempy_engine.core import backend_tensor
    if not is_pytorch_installed:
        pytest.skip("needs PyTorch")

    BackendTensor.change_backend_gempy(AvailableBackends.PYTORCH, use_pykeops=False)
    assert BackendTensor.use_pykeops is False

    BackendTensor.change_backend_gempy(AvailableBackends.PYTORCH)
    assert BackendTensor.use_pykeops is backend_tensor.PYKEOPS

    if is_pykeops_installed:
        BackendTensor.change_backend_gempy(AvailableBackends.PYTORCH, use_pykeops=True)
        assert BackendTensor.use_pykeops is True
