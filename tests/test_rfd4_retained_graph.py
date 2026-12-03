import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
spec=importlib.util.spec_from_file_location('retained',Path(__file__).parents[1]/'scripts/hpc/run_rfd4_retained_graph.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_retained_graph_changes_only_buffer_donation():
    c=SimpleNamespace(donated_buffer=True,unrelated='unchanged')
    assert module.retain_buffers(c) is True
    assert vars(c)=={'donated_buffer':False,'unrelated':'unchanged'}
    assert module.retain_buffers(c) is False
    with pytest.raises(ValueError):module.retain_buffers(SimpleNamespace(donated_buffer='True'))
