import math

import pytest

from mrta.sim import METHODS, make_scenario, run


@pytest.mark.parametrize("method", METHODS)
def test_all_tasks_finish_under_stress(method):
    assert run(method, 10, loss=0.5, fail_rate=0.25, seed=1)["completed"] == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_deterministic(method):
    a, b = (run(method, 5, 0.3, 0.25, seed=7) for _ in range(2))
    assert all(a[k] == b[k] or math.isnan(a[k]) for k in a)


def test_scenario_is_shared_between_methods():
    a, b = make_scenario(10, 0.25, 3), make_scenario(10, 0.25, 3)
    assert a[1] == b[1]
    assert [r.fail_at for r in a[0]] == [r.fail_at for r in b[0]]
    assert sum(r.fail_at is not None for r in a[0]) == 3


def test_unknown_method():
    with pytest.raises(ValueError):
        run("magic")
