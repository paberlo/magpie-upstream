import configparser
import random

import pytest

import magpie
from magpie.algos import UMDA4GI
from magpie.core import AbstractEdit, Patch, ScenarioError


class DummyEdit(AbstractEdit):
    def apply(self, ref, variant):
        pass
    @classmethod
    def auto_create(cls, ref):
        pass

class DummyRun:
    def __init__(self, status, fitness=None):
        self.status = status
        self.fitness = fitness

class DummyLogger:
    def debug(self, *args):
        pass

class DummySoftware:
    logger = DummyLogger()

class DummyUMDA(UMDA4GI):
    """Random patches are numbered, so that they never repeat"""
    def __init__(self):
        super().__init__()
        self.software = DummySoftware()
        self.random_count = 0

    def random_patch(self):
        self.random_count += 1
        return Patch([DummyEdit('random', self.random_count)])

def is_random(patch):
    return len(patch.edits) == 1 and patch.edits[0].target == 'random'

@pytest.fixture
def algo():
    random.seed(0)
    return DummyUMDA()

@pytest.fixture
def config():
    config = configparser.ConfigParser()
    config.read_dict(magpie.core.default_scenario)
    config['search']['possible_edits'] = 'LineDeletion'
    return config

def test_known_algo():
    assert magpie.utils.algo_from_string('UMDA4GI') == UMDA4GI

def test_setup(config):
    config['search.eda']['pop_size'] = '30'
    config['search.eda']['k_max'] = '3'
    config['search.eda']['select'] = 'Improving'
    config['search.eda']['batch_reset'] = 'false'
    algo = UMDA4GI()
    algo.setup(config)
    assert algo.config['pop_size'] == 30
    assert algo.config['k_max'] == 3
    assert algo.config['select'] == 'improving'
    assert algo.config['batch_reset'] is False

@pytest.mark.parametrize(('key', 'value'), [
    ('k_max', '0'),
    ('select', 'best'),
    ('batch_reset', 'maybe'),
])
def test_setup_fail(config, key, value):
    config['search.eda'][key] = value
    with pytest.raises(ScenarioError):
        UMDA4GI().setup(config)

def test_estimate_distribution(algo):
    """Marginal probability of each edit, counted once per patch it is in"""
    e1 = DummyEdit('file', 1)
    e2 = DummyEdit('file', 2)
    e3 = DummyEdit('file', 3)
    selected = [Patch([e1]), Patch([DummyEdit('file', 1), e2]), Patch([e3])]
    assert algo.estimate_distribution(selected) == {e1: 0.5, e2: 0.25, e3: 0.25}

def test_estimate_distribution_empty(algo):
    assert algo.estimate_distribution([]) == {}

def test_select_valid(algo):
    p1 = Patch([DummyEdit('file', 1)])
    p2 = Patch([DummyEdit('file', 2)])
    p3 = Patch([DummyEdit('file', 3)])
    pop = {p1: DummyRun('SUCCESS', [12]), p2: DummyRun('TEST_ERROR'), p3: DummyRun('SUCCESS', [5])}
    algo.report['reference_fitness'] = [10]
    assert algo.select(pop) == [p1, p3]

def test_select_improving(algo):
    p1 = Patch([DummyEdit('file', 1)])
    p2 = Patch([DummyEdit('file', 2)])
    p3 = Patch([DummyEdit('file', 3)])
    pop = {p1: DummyRun('SUCCESS', [12]), p2: DummyRun('TEST_ERROR'), p3: DummyRun('SUCCESS', [5])}
    algo.report['reference_fitness'] = [10]
    algo.config['select'] = 'improving'
    assert algo.select(pop) == [p3]

def test_update_distribution_keeps_previous(algo):
    """Without selected patches the previous distribution is kept"""
    e1 = DummyEdit('file', 1)
    pop = {Patch([DummyEdit('file', 2)]): DummyRun('COMPILE_ERROR')}
    assert algo.update_distribution(pop, {e1: 1.0}) == {e1: 1.0}
    assert algo.update_distribution(pop, {}) == {}

def test_sample_patch(algo):
    e1 = DummyEdit('file', 1)
    assert algo.sample_patch({e1: 1.0}, []) == Patch([e1])

def test_sample_patch_extra_edit(algo):
    """A patch already in the population gets another edit"""
    e1 = DummyEdit('file', 1)
    e2 = DummyEdit('file', 2)
    offsprings = [Patch([e1]), Patch([e2])]
    sol = algo.sample_patch({e1: 0.5, e2: 0.5}, offsprings)
    assert sol in [Patch([e1, e2]), Patch([e2, e1])]

def test_sample_patch_k_max(algo):
    """No more than k_max edits: random patch instead of a duplicate"""
    e1 = DummyEdit('file', 1)
    e2 = DummyEdit('file', 2)
    offsprings = [Patch([e1]), Patch([e2])]
    algo.config['k_max'] = 1
    assert is_random(algo.sample_patch({e1: 0.5, e2: 0.5}, offsprings))

def test_sample_patch_exhausted(algo):
    """Random patch when every patch of the distribution is already in the population"""
    e1 = DummyEdit('file', 1)
    assert is_random(algo.sample_patch({e1: 1.0}, [Patch([e1])]))

def test_sample_patch_empty_distribution(algo):
    assert is_random(algo.sample_patch({}, []))

def test_sample_population(algo):
    e1 = DummyEdit('file', 1)
    e2 = DummyEdit('file', 2)
    e3 = DummyEdit('file', 3)
    best = Patch([e1])
    algo.report['best_patch'] = best
    algo.config['pop_size'] = 10
    offsprings = algo.sample_population({e1: 0.6, e2: 0.3, e3: 0.1})
    assert len(offsprings) == 10
    assert offsprings[0] == best
    assert len(set(offsprings)) == 10
    assert all(len(sol.edits) <= algo.config['k_max'] for sol in offsprings)
