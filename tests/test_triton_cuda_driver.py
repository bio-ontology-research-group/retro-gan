"""Discovery never substitutes toolkit stubs or modifies a global driver path."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('cuda_driver', Path(__file__).parents[1]/'scripts/hpc/prepare_triton_cuda_driver.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def maps(*paths):
    return '\n'.join('1000-2000 r-xp 0000 08:01 123 '+str(p) for p in paths)


def test_loaded_driver_is_unique_real_file_not_stub(tmp_path):
    p=tmp_path/'libcuda.so.580';p.write_bytes(b'fixture path only, not a driver')
    assert module.mapped_driver(maps(p,p)) == p.resolve()
    other=tmp_path/'libcuda.so.590';other.write_bytes(b'other path fixture')
    with pytest.raises(ValueError,match='Exactly one'):module.mapped_driver(maps(p,other))
    with pytest.raises(ValueError,match='Exactly one'):module.mapped_driver('')
    with pytest.raises(ValueError,match='Deleted'):module.mapped_driver(maps(str(p)+' (deleted)'))
    stub=tmp_path/'stubs'/'libcuda.so';stub.parent.mkdir();stub.write_bytes(b'stub path fixture')
    with pytest.raises(ValueError,match='stub'):module.mapped_driver(maps(stub))


def test_mapped_symlink_cannot_hide_stub(tmp_path):
    stub=tmp_path/'stubs'/'libcuda.so.1';stub.parent.mkdir();stub.write_bytes(b'fixture')
    alias=tmp_path/'libcuda.so.1';alias.symlink_to(stub)
    with pytest.raises(ValueError,match='real library'):module.mapped_driver(maps(alias))


def test_only_fresh_local_aliases_are_created(tmp_path):
    real=tmp_path/'system'/'libcuda.so.580';real.parent.mkdir();real.write_bytes(b'unchanged fixture')
    before=real.read_bytes();root=tmp_path/'job-local-driver'
    aliases=module.create_aliases(real,root)
    assert {Path(p).name for p in aliases}=={'libcuda.so','libcuda.so.1'}
    assert all(Path(p).is_symlink() and Path(p).resolve()==real for p in aliases)
    assert real.read_bytes()==before
    with pytest.raises(FileExistsError):module.create_aliases(real,root)
