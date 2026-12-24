from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vision.detector import CONFIG, Grounder, YoloWorldGrounder
from vision.pipeline import (
    VisionPipeline, VisionRuntime, candidates, detection_terms, grounded, is_flat,
    parse_terms, project, proposal_crop, purpose_matches, reject_proposal,
    related, scene_terms, select_region, verify_object,
)


def test_rgbd_and_grounding():
    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    depth = np.full((480, 640), 0.8, dtype=np.float32)
    k = [320, 0, 320, 0, 320, 240]
    detections = [([260, 220, 380, 260], 0.21, 'book')]
    region, = candidates(rgb, depth, k, detections)
    assert region.point == pytest.approx((0, 0, 0.8))
    assert region.box == (260, 220, 120, 40)
    assert grounded('Yes.')
    assert not grounded('No.')
    assert not grounded('Yes, maybe.')
    assert not list(candidates(rgb, depth, k, []))
    depth[:] = np.nan
    assert not list(candidates(rgb, depth, k, detections))


def test_invalid_threshold():
    for threshold in (-1, 0, 1.1, float('nan')):
        with pytest.raises(ValueError):
            Grounder(threshold)


def test_spatial_grounding():
    def at(x, z=1):
        return SimpleNamespace(point=(x, 0, z))

    center, left, right = at(0), at(-0.2), at(0.2)
    assert related(left, 'beside', [center])
    assert not related(center, 'beside', [center])
    assert not related(at(-1), 'beside', [center])
    assert related(left, 'left of', [center])
    assert not related(left, 'right of', [center])
    assert related(at(0, 1.3), 'behind', [center])
    assert related(at(0, 0.7), 'in front of', [center])
    assert related(center, 'between', [left, right])
    assert not related(left, 'between', [center, right])
    assert not related(center, 'between', [left, left])


def test_caption_and_selection():
    a = SimpleNamespace(box=(10, 0, 10, 10), point=(-0.2, 0, 2), score=0.9)
    b = SimpleNamespace(box=(100, 0, 10, 10), point=(0.2, 0, 1), score=0.7)
    assert select_region([a, b], 'nearest') is b
    assert select_region([a, b], 'leftmost') is a
    assert select_region([a, b], 'rightmost') is b


def test_dynamic_queries_and_verification():
    target = 'something to brush my teeth'
    assert parse_terms(target, '1. Toothbrush, toothbrush, <bad>') == (target, 'toothbrush')
    assert parse_terms(target, '') == (target,)
    assert 'green apple' in scene_terms(('something to eat',), 'A green apple, a cup.')
    assert purpose_matches('something to eat', 'You can eat it.')
    assert not purpose_matches('something to eat', 'Do not eat this.')
    assert not purpose_matches('something to eat', 'You can drink from this.')


def test_vlm_checks_user_intent_independently_of_proposal():
    node, region = Mock(), Mock(label="pizza")
    vision = VisionPipeline(Mock(), node.ask)
    node.ask.return_value = 'Yes.'
    assert vision.verify_crop(region.crop, 'fruit')
    assert 'fruit' in node.ask.call_args.args[1]
    assert 'pizza' not in node.ask.call_args.args[1]
    node.ask.side_effect = ['You can eat this.', 'Use it to hold water.']
    assert not vision.verify_crop(region.crop, 'something to eat')
    node.ask.side_effect = ['It is a fruit to eat.', 'You can eat it.']
    assert vision.verify_crop(region.crop, 'something to eat')


def test_book_proposals_compete_with_drink_packaging():
    assert detection_terms('book', 'A blue book, a box.')[:4] == (
        'book', 'can', 'soda can', 'bottle')
    assert reject_proposal('book', 'can')
    assert reject_proposal('book', 'bottle')
    assert not reject_proposal('book', 'book')
    assert not reject_proposal('bottle', 'bottle')


@pytest.mark.parametrize('query, answers, expected', [
    ('book', ['A book.'], True),
    ('book', ['A bottle.'], False),
    ('book', ['A book or a soda can'], False),
    ('book', ['None of these.'], False),
    ('tissue box', ['Tissue box.'], True),
    ('tissue box', ['Box'], False),
    ('can', ['Soda can.'], True),
    ('can', ['Soda', 'A bottle of soda.'], False),
    ('can', ['Soda', 'A blue container labeled SODA.'], True),
    ('can', ['Book', 'The main object is a red can.'], True),
    ('can', ['Furniture', 'It is not a can.'], False),
    ('purple book', ['No.'], False),
    ('apple', ['Yes.'], True),
])
def test_visual_verification(query, answers, expected):
    ask = Mock(side_effect=answers)
    assert verify_object(ask, None, query) is expected
    if query in ('purple book', 'apple'):
        assert query in ask.call_args.args[1]


def test_tissue_context_does_not_move_depth_point():
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.ones((100, 100))
    detection = [([3, 5, 53, 35], .8, 'tissue box')]
    k = [100, 0, 50, 0, 100, 50]
    plain, = candidates(rgb, depth, k, detection)
    wide, = candidates(rgb, depth, k, detection, 'tissue box')
    assert wide.crop.shape == (55, 73, 3)
    assert wide.box == plain.box and wide.point == plain.point


def test_overlapping_context_requires_confirmation_for_flat_tissue_proposal():
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    box = (40, 40, 120, 80)
    assert is_flat(80, 40)
    assert not is_flat(40, 80)
    crop = proposal_crop(rgb, box, 'book')
    assert crop.shape == (80, 120, 3)
    ask = Mock(return_value='A flat book.')
    assert verify_object(ask, crop, 'book', flat=True)
    assert 'flat book' in ask.call_args.args[1]
    ask = Mock(side_effect=['Tissue box.', 'No.'])
    assert not verify_object(ask, crop, 'tissue box', flat=True)
    assert ask.call_count == 2
    ask = Mock(return_value='A drink can.')
    assert not verify_object(ask, crop, 'book', flat=True)


def test_pipeline_uses_book_confirmation_and_spatial_reference():
    detector = Mock(spec=YoloWorldGrounder)
    book = ([10, 10, 30, 30], .8, 'book')
    mug = ([40, 10, 60, 30], .7, 'mug')
    detector.detect.side_effect = [[book], [mug]]
    ask = Mock(side_effect=['Blue book', 'Book', 'Red mug', 'Yes'])
    vision = VisionPipeline(detector, ask)
    vision.book_grounder = Mock()
    vision.book_grounder.detect.return_value = [book]
    region, evidence = vision.locate(
        np.zeros((80, 80, 3), dtype=np.uint8), np.ones((80, 80)),
        [100, 0, 40, 0, 100, 40], 'book', references=('mug',), relation='left of')
    vision.book_grounder.detect.assert_called_once()
    assert region.label == 'book'
    assert region.point == pytest.approx((-.2, -.2, 1))
    assert 'Red mug' in evidence


def test_pipeline_scores_functional_query_only_after_verification():
    detector = Mock()
    detector.detect.return_value = [([0, 0, 10, 10], .8, 'apple')]
    ask = Mock(side_effect=['apple', 'eat', 'eat', 'apple', 'cannot eat'])
    vision = VisionPipeline(detector, ask)
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    assert vision.score_image(image, 'something to eat') == .8
    assert vision.score_image(image, 'something to eat') == 0


def test_runtime_score_only_skips_vlm_and_reuses_detector(monkeypatch):
    vlm = Mock()
    detector = Mock()
    monkeypatch.setattr("vision.vlm.SmolVLM", vlm)
    monkeypatch.setattr("vision.detector.Grounder", detector)
    detector.return_value.detect.return_value = [([0, 0, 8, 8], .75, 'apple')]
    runtime = VisionRuntime('model', 512, 'weights.pt')
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    default = CONFIG['owlvit']['threshold']
    for threshold in (0, default):
        assert runtime.score(image, 'apple', 'owlvit', threshold) == .75
    detector.assert_called_once_with(default)
    vlm.return_value.ask_rgb.assert_not_called()
    with pytest.raises(ValueError):
        runtime.get_pipeline('unknown', 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_native_depth_projection_with_padding_and_missing_pixels(dtype):
    depth = np.zeros((6, 9), dtype=dtype)[:, :6]
    depth[2:4, 2:4] = [[1, np.inf], [np.nan, 3]]
    k = [10, 0, 2, 0, 20, 4]
    assert project(depth, k, [0, 0, 6, 6]) == pytest.approx((.2, -.1, 2))
    depth[2, 2] = -1
    assert project(depth, k, [0, 0, 6, 6]) is None
    assert project(depth, k, [-1, 0, 6, 6]) is None
    with pytest.raises(ValueError):
        project(depth, [], [0, 0, 6, 6])


def test_pipeline_between_uses_both_references_before_selection():
    detector = Mock()
    detector.detect.side_effect = [
        [([0, 0, 10, 10], .99, 'apple'), ([35, 0, 45, 10], .6, 'apple')],
        [([15, 0, 25, 10], .8, 'mug')],
        [([55, 0, 65, 10], .7, 'bottle')],
    ]
    vision = VisionPipeline(detector, Mock(return_value='Yes'))
    region, _ = vision.locate(
        np.zeros((20, 80, 3), dtype=np.uint8), np.ones((20, 80)),
        [100, 0, 40, 0, 100, 5], 'apple', references=('mug', 'bottle'),
        relation='between', selector='leftmost')
    assert region.box == (35, 0, 10, 10)
    assert region.point == pytest.approx((0., 0., 1.))
