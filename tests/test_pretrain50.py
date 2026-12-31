import hashlib
from unittest.mock import Mock

import numpy as np
import pytest

from casahl.pretrain50 import load_protocol


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'protocol.py'
    # Synthetic kitchen pairs and task names, independent of any evaluation cases.
    pairs = tuple((i, i) for i in range(11, 61))
    path.write_text("raise RuntimeError('must not import')\n"
                    f'PRETRAIN50 = {pairs!r}\n'
                    "UNBUILDABLE: dict = {'Toy': ((20, 20), (29, 29, 18))}\n")
    return path


def test_read_literals_and_create_options(source):
    protocol = load_protocol(source)
    assert protocol.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    options = protocol.create_options()
    assert options['split'] is None and options['obj_instance_split'] == 'pretrain'
    assert options['layout_and_style_ids'] == list(protocol.kitchens)
    assert options['randomize_cameras'] is False


def test_exclusions_stay_in_partition_and_can_affect_one_dimension(source):
    protocol = load_protocol(source)
    assert protocol.select('Toy', 9) == (11, 11)
    assert protocol.select('Toy', 18) == (30, 30)
    assert protocol.select('Toy', 68) == (29, 29)
    assert protocol.select('Toy', 19, [30], [21]) == (21, 30)
    assert protocol.select('Toy', 49, [60], [60, 31]) == (31, 32)
    with pytest.raises(ValueError, match='no compatible'):
        protocol.select('Toy', 1, exclude_styles=range(11, 21))


def test_reset_reproducibility_and_rng_restoration(source):
    protocol = load_protocol(source)
    factory = np.random.default_rng
    legacy = np.random.get_state()
    env = Mock(hard_reset=True, deterministic_reset=False, EXCLUDE_LAYOUTS=[],
               EXCLUDE_STYLES=[], layout_id=12, style_id=12)

    def observation():
        return (env.rng.random(), np.random.random(), np.random.default_rng().random(),
                np.random.default_rng(None).random(), np.random.default_rng(seed=5).random())

    env.reset.side_effect = observation
    try:
        first = protocol.reset(env, 'Toy', 1)
        assert first == protocol.reset(env, 'Toy', 1)
        assert first[0] == factory(1).random() and first[-1] == factory(5).random()
        assert first[2] != first[3]
        assert env.layout_and_style_ids == [(12, 12)] and env.seed == 1
        assert env._destroy_sim.call_count == 2
        env.style_id = 13
        with pytest.raises(ValueError, match='unexpected kitchen'):
            protocol.reset(env, 'Toy', 1)
        env.reset.side_effect = RuntimeError('failed')
        with pytest.raises(RuntimeError, match='failed'):
            protocol.reset(env, 'Toy', 1)
        assert np.random.default_rng is factory
    finally:
        np.random.set_state(legacy)


@pytest.mark.parametrize('bad', [
    'PRETRAIN50 = tuple(range(50))', 'PRETRAIN50 = ((10, 10),)',
    'UNBUILDABLE = {}\nUNBUILDABLE = {}', "UNBUILDABLE = {'Toy': ((1, 2),)}",
])
def test_reject_ambiguous_or_nonliteral_tables(source, bad):
    name = bad.split()[0]
    original = [line for line in source.read_text().splitlines() if not line.startswith(name)]
    source.write_text('\n'.join(original + [bad]))
    with pytest.raises(ValueError):
        load_protocol(source)
