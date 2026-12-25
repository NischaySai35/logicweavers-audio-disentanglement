"""Fast checks that need no dataset and no pretrained weights:  python -m pytest -q"""
import numpy as np
import torch
from fmad.config import N_ROOM_PARAMS, SR
from fmad.losses import distance_correlation, same_speaker_contrastive
from fmad.metrics import norm_text, si_snr
from fmad.model import FMAD, grl
from fmad.rooms import apply_room, render_rir, room_params, simulate_rir, t60_of
from fmad.splits import speakers


def batch(b=2, t=64):
    return (torch.randn(b, t // 2, 256), torch.randn(b, 128, t) - 5,
            torch.stack([torch.full((b, t), 5.), torch.ones(b, t), torch.randn(b, t)], 1), torch.rand(b, 8, 256), torch.ones(b, 8, dtype=torch.bool))


def test_latent_shapes_and_decode():
    m = FMAD(64, 2).eval(); e = m.encode(*batch())
    assert e["codes"].shape == (2, 32) and e["spk"].shape == (2, 64) and e["style"].shape == (2, 8, 16)
    assert torch.allclose(e["spk"].norm(dim=-1), torch.ones(2), atol=1e-4)
    assert m.decode(e["sem"], e["spk"], e["style"]).shape == (2, 128, 64)


def test_swapping_voice_leaves_other_latents_untouched():
    from fmad.pipeline import Latents
    z = Latents(torch.arange(5), torch.ones(128), torch.zeros(8, 3), 1, torch.zeros(8))
    y = z.with_(spk=torch.zeros(128))
    assert y.codes is z.codes and y.style is z.style and y.bg_code == z.bg_code and z.spk.sum() == 128


def test_gradient_reversal():
    x = torch.ones(3, requires_grad=True); grl(x, .5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -.5))


def test_distance_correlation():
    x = torch.randn(400, 4)
    assert distance_correlation(x, x) > .99 and distance_correlation(x, torch.randn(400, 4)) < .25


def test_contrastive_prefers_same_speaker():
    z = torch.eye(4)[[0, 0, 1, 1]]; s = torch.tensor([0, 0, 1, 1])
    assert same_speaker_contrastive(z, s) < same_speaker_contrastive(z, torch.tensor([0, 1, 0, 1]))


def test_rendered_room_matches_requested_t60():
    for want in (.4, 1.2):
        p = np.r_[0., np.full(5, np.log(want)), np.full(5, -1.), np.full(16, -70.)]
        assert len(p) == N_ROOM_PARAMS and abs(t60_of(render_rir(p)[60:]) - want) / want < .2


def test_room_round_trip_and_noise_free_studio():
    h = simulate_rir("hall", np.random.default_rng(0)); p = room_params(h, None, .05)
    assert abs(np.exp(p[3]) - t60_of(render_rir(p))) < .5
    x = np.random.default_rng(0).normal(size=SR).astype("float32") * .05
    dry = room_params(simulate_rir("studio", np.random.default_rng(0)), None, .05)
    assert si_snr(x, apply_room(x, dry)) > 25


def test_speaker_split_is_disjoint():
    a, b, c = map(set, (speakers("train"), speakers("val"), speakers("test")))
    assert not (a & b | b & c | a & c) and len(a | b | c) == 91


def test_text_normaliser():
    assert norm_text("It's 11 o'clock.") == "it's eleven o'clock"


def test_unloop():
    from fmad.judges import unloop
    assert unloop("don don don don don") == "don"
    assert unloop("we'll stop will stop will will will will") == "we'll stop will stop will"
    assert unloop("I think I have a doctor's appointment") == "I think I have a doctor's appointment"
    assert unloop("go on go on go on now") == "go on now"
    assert unloop("no no thanks") == "no no thanks"
