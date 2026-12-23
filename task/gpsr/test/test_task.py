from unittest.mock import Mock

import numpy as np
import pytest

from athomesim_gpsr.planner import VIEWS, LanguagePolicy
from athomesim_gpsr.task import candidates, grounded


def test_intent_and_view_choices():
    policy = LanguagePolicy.__new__(LanguagePolicy)
    policy.choose = Mock(side_effect=['fetch', 'find', 'find', 'counter', 'dining table'])
    mission = policy.understand('Get me a coke from the kitchen.')
    assert (mission.intent, mission.target, mission.room) == ('fetch', 'Coke', 'kitchen')
    other = policy.understand('Locate the Coke on the dining table in the kitchen.')
    assert (other.intent, other.room) == ('find', 'kitchen')
    apartment = policy.understand('Find the Coke in the apartment.')
    assert (apartment.intent, apartment.room) == ('find', 'apartment')
    assert set(apartment.available({})) == set(VIEWS)
    assert set(mission.available({})) == {'counter', 'dining table', 'counter left', 'shelves'}

    distances = {'counter': 5.4, 'dining table': 3.3, 'counter left': 5.1}
    assert policy.next_view(mission, {}, distances) == 'counter'
    history = {'counter': None, 'counter left': 'Blue can.'}
    assert policy.next_view(mission, history, distances) == 'dining table'
    history['dining table'] = 'Empty.'
    assert policy.next_view(mission, history, distances) is None


@pytest.mark.parametrize('command', [
    'Do not get me a coke from the kitchen.',
    'Go to the cabinet and tell me how many objects are on it.',
    'Count Coke cans in the kitchen.',
    'Get me water from the kitchen.',
])
def test_scope_guard(command):
    with pytest.raises(ValueError):
        LanguagePolicy.__new__(LanguagePolicy).understand(command)


def test_rgbd_and_grounding():
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 0.8, dtype=np.float32)
    k = [320, 0, 320, 0, 320, 240]
    rgb[216:264, 307:333] = [220, 5, 8]
    assert not next(candidates(rgb, depth, k)).label
    rgb[245:249, 307:333] = 220
    region, = candidates(rgb, depth, k)
    assert region.point == pytest.approx((0, 0, 0.8))
    assert region.box == (307, 216, 26, 48)
    assert grounded(region, 'A red can.', 'Two cylinders.')
    assert grounded(region, 'A red and white object.', 'Two cans.')
    assert grounded(region, 'The object is a red and white striped object.',
                    'There are two coffee cups on the coffee table.')
    assert not grounded(region, 'Red.', 'Two cans.')
    assert not grounded(region, 'A red apple.', 'Two cans.')
    assert not grounded(region, 'A blue can.', 'A red can.')
    rgb[216:264, 307:333] = [22, 36, 201]
    rgb[245:249, 307:333] = 220
    blue, = candidates(rgb, depth, k)
    assert not grounded(blue, 'A red can.', 'Two cans.')
    depth[:] = np.nan
    assert not list(candidates(rgb, depth, k))
    depth[:] = 2.5
    assert not list(candidates(rgb, depth, k))
