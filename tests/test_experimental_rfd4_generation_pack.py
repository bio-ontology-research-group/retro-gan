import json
from pathlib import Path
import sys

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts/hpc"))
from run_experimental_rfd4_generation_pack import UtilizationGuard, utilization_low


def test_replays_436306_cold_compile_without_early_stop():
    result = json.loads((ROOT / "reports/joint-codesign/experimental-rfd4-packed-reload-436306-result.json").read_text())
    trace = result["active_generation_utilization_samples_pct"][-15:]
    assert trace == [0, 0, 0, 5, 0, 0] + [100] * 9
    assert utilization_low(trace)
    guard = UtilizationGuard(started=0)
    for index, sample in enumerate(trace, start=1):
        guard.observe(sample, native_sampling=True)
        assert guard.stop_reason(index * 2, native_sampling=True) is None
    assert guard.startup_samples == trace[:6]
    assert guard.active_samples == trace[6:]


def test_gpu_load_without_native_sampling_does_not_end_startup():
    guard = UtilizationGuard(started=10)
    assert guard.observe(100, native_sampling=False) == "startup"
    assert guard.observe(74, native_sampling=True) == "startup"
    assert guard.stop_reason(129, native_sampling=True) is None
    assert guard.stop_reason(130, native_sampling=True) == "startup_without_qualified_GPU_sample"


def test_sustained_active_underutilization_still_stops():
    guard = UtilizationGuard(started=0)
    assert guard.observe(75, native_sampling=True) == "active"
    for _ in range(9):
        guard.observe(70, native_sampling=True)
    assert guard.stop_reason(20, native_sampling=True) is None
    assert guard.observe(99, native_sampling=False) == "outside_native_sampling"
    guard.observe(70, native_sampling=True)
    assert guard.stop_reason(22, native_sampling=True) == "persistent_low_utilization"
