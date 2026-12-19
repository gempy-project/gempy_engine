import pytest

from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor


def test_numpy_backend_resets_gradient_flag():
    pytest.importorskip('torch')
    BackendTensor._change_backend(AvailableBackends.PYTORCH, grads=True)
    assert BackendTensor.COMPUTE_GRADS
    BackendTensor._change_backend(AvailableBackends.numpy)
    assert not BackendTensor.COMPUTE_GRADS


@pytest.mark.parametrize("use_gpu", [False, True])
def test_patched_torch_constructors_keep_torch_semantics(use_gpu):
    """The PyTorch backend replaces torch.zeros/ones/eye on the torch module itself, so code
    outside the engine (e.g. gempy_plugins in the same process) must still get torch's behaviour:
    size varargs work and an explicit device wins over the engine's device."""
    from gempy_engine.config import is_pytorch_installed
    if not is_pytorch_installed:
        pytest.skip("needs PyTorch")
    import torch
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    BackendTensor.change_backend_gempy(AvailableBackends.PYTORCH, use_gpu=use_gpu)

    assert torch.ones(3, 4).shape == (3, 4)
    assert torch.zeros(2, 5, dtype=torch.float64).dtype == torch.float64
    assert torch.eye(3, 4).shape == (3, 4)
    assert torch.ones((2, 2)).device.type == BackendTensor.device.type

    for constructor in (torch.zeros, torch.ones, torch.eye):
        assert constructor(3, device="cpu").device.type == "cpu"
    cpu_matrix = torch.randn(4, 3, dtype=torch.float64, device="cpu")
    assert (cpu_matrix.T @ torch.ones(4, dtype=torch.float64, device="cpu")).device.type == "cpu"
