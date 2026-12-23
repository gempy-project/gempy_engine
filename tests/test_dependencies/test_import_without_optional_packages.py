import subprocess
import sys

import pytest

# The packages in requirements.txt are the only ones a plain "pip install gempy_engine" brings
CODE = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == {package!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

sys.meta_path.insert(0, Block())
import gempy_engine
from gempy_engine.API.model.model_api import compute_model
from gempy_engine.modules.faults import finite_faults
"""


@pytest.mark.parametrize("package", ["scipy", "pandas", "matplotlib", "skimage"])
def test_engine_imports_without(package):
    result = subprocess.run([sys.executable, "-c", CODE.format(package=package)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
