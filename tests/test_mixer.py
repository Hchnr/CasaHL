"""Stand mixer geometry and contact feedback in robot coordinates."""
import json

import numpy as np
import pytest

from casahl import mixer


def kitchen(side):
    def surface(x, y, z):
        return np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)

    counter = surface(np.linspace(.12, .62, 50), np.linspace(-.5, .5, 90), .222)
    if not side:
        return counter
    housing = surface(.29, side*np.linspace(-.14, .15, 70), np.linspace(.47, .54, 20))
    bowl = surface(.26, side*np.linspace(-.02, .18, 40), np.linspace(.30, .385, 15))
    pillar = surface(.29, side*np.linspace(-.1, -.03, 15), np.linspace(.30, .48, 40))
    return np.vstack([counter, housing, bowl, pillar])


def test_mixer_instruction_and_missing_geometry():
    assert mixer.supports('Open the stand mixer head.')
    assert mixer.supports('Raise the head of the mixer.')
    assert not mixer.supports('Close the mixer head.')
    assert not mixer.supports('Open the stand mixer bowl.')
    assert mixer.observe_head(kitchen(None)) is None
    assert mixer.observe_head(np.zeros((2, 256, 256, 3))) is None
    with pytest.raises(ValueError):
        mixer.MixerPolicy(tilt=-1)


@pytest.mark.parametrize('height', [.19, .21])
def test_select_opening_between_rim_and_head(height):
    pts = kitchen(1)
    head = mixer.observe_head(pts)
    y = head.lip[1] - .4*head.span
    rows = np.r_[np.arange(.14, height, .001), np.arange(height+.035, .275, .001)]
    band = np.stack(np.meshgrid(.28, [y-.01, y, y+.01], rows+.222), axis=-1).reshape(-1, 3)
    assert mixer.opening_height(band, head, .4) == pytest.approx(height+.0175, abs=.005)


@pytest.mark.parametrize('side', [-1, 1])
def test_track_head_and_sweep(monkeypatch, side):
    pts = kitchen(side)
    head = mixer.observe_head(pts)
    assert head.side == side
    np.testing.assert_allclose(head.lip, [.29, .15*side, .222], atol=.01)
    assert head.span == pytest.approx(.29, abs=.015)
    monkeypatch.setattr(mixer, 'cloud', lambda depth: pts)
    state = np.array([1., 2., .7, 0., 0., 1., 0., .24, 0., .6, 1., 0., 0., 0., .02, -.02])
    policy = mixer.MixerPolicy()
    obs = dict(command='Open the stand mixer head', depth=True, state16=state)
    route = []
    for _ in range(300):
        action = policy.act(obs)
        json.dumps(policy.diagnostics(), allow_nan=False)
        assert action.shape == (1, 12) and np.max(np.abs(action)) <= 1
        state[7:10] += action[0, :3]*.05
        # The robot's forward axis points along world negative x.
        state[:2] -= action[0, 7:9]*.045
        state[2] += action[0, 10]*.035
        if not route or route[-1] != policy.stage.value:
            route.append(policy.stage.value)
        if policy.stage in (mixer.Phase.FAILED, mixer.Phase.DONE):
            break
    assert route == ['back', 'align', 'insert', 'lift', 'done']
    assert side*(state[8] - policy.diagnostics()['contact_y']) < -.025
    policy.reset()
    assert not policy.diagnostics() and policy.lip_world is None


def test_no_motion_without_depth():
    policy = mixer.MixerPolicy()
    state = np.array([0., 0., .7, 0., 0., 0., 1., .25, 0., .6, 1., 0., 0., 0., .02, -.02])
    action = policy.act(dict(command='Open the stand mixer head', state16=state))
    assert policy.stage == mixer.Phase.FAILED
    np.testing.assert_array_equal(action[0, 7:11], 0)
