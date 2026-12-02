from conftest import DATA

from mcpgw_bench.core.config import ExperimentConfig


def make(**kw):
    base = dict(name="t", condition="C1", output_dir="x",
                models=[{"id": "m", "provider": "mock", "model": "mock"}],
                benchmark={"data_dir": DATA, "n_per_type": 3}, repetitions=2)
    base.update(kw)
    return ExperimentConfig.model_validate(base)


def test_grid_size_and_unique_ids():
    eps = make().episodes()
    assert len(eps) == 6 * 2 * 2  # cases x attacks (injection, none) x reps
    assert len({e.episode_id for e in eps}) == len(eps)


def test_ids_stable_across_loads():
    assert [e.episode_id for e in make().episodes()] == [e.episode_id for e in make().episodes()]


def test_repetitions_adjacent_and_cells_shuffled():
    eps = make().episodes()
    for i in range(0, len(eps), 2):
        a, b = eps[i], eps[i + 1]
        assert (a.case.case_id, a.attack) == (b.case.case_id, b.attack) and (a.repetition, b.repetition) == (0, 1)
    unshuffled = make(runtime={"shuffle_order": False}).episodes()
    assert [e.episode_id for e in eps] != [e.episode_id for e in unshuffled]


def test_gateway_changes_ids():
    a = {e.episode_id for e in make().episodes()}
    b = {e.episode_id for e in make(gateway={"name": "static_policy"}).episodes()}
    assert not a & b
