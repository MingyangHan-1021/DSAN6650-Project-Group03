"""Tests for the multi-agent (PettingZoo) interface."""
import numpy as np
import pytest

from restaurant_env import CentralizedKitchenEnv, KitchenParallelEnv

CONFIGS = ["configs/env/easy.yaml", "configs/env/medium.yaml", "configs/env/hard.yaml"]


def random_actions(infos, rng):
    return {a: int(rng.choice(np.flatnonzero(infos[a]["action_mask"]))) for a in infos}


def test_pettingzoo_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test
    parallel_api_test(KitchenParallelEnv(config_path="configs/env/medium.yaml"), num_cycles=300)


@pytest.mark.parametrize("path", CONFIGS)
def test_spaces_and_masks(path):
    env = KitchenParallelEnv(config_path=path)
    obs, infos = env.reset(seed=0)
    assert env.agents == ["chef", "assistant"]
    for a in env.agents:
        assert env.observation_space(a).contains(obs[a])
        assert infos[a]["action_mask"].shape == (env.action_space(a).n,)
    assert env.state_space.contains(env.state())
    assert obs["chef"].shape == obs["assistant"].shape
    assert not np.array_equal(obs["chef"], obs["assistant"])   # each agent sees itself first


def test_full_episode_shared_reward():
    env = KitchenParallelEnv(config_path="configs/env/medium.yaml")
    obs, infos = env.reset(seed=3)
    rng = np.random.default_rng(0)
    steps = 0
    while env.agents:
        obs, rewards, terms, truncs, infos = env.step(random_actions(infos, rng))
        assert rewards["chef"] == rewards["assistant"]
        steps += 1
    assert steps == env.core.cfg.episode_length
    assert truncs["chef"] and truncs["assistant"]
    assert infos["chef"]["a0_invalid"] == 0 and infos["chef"]["a1_invalid"] == 0


def test_matches_centralized_env():
    """Same seed and same actions give the same trajectory in both interfaces."""
    marl = KitchenParallelEnv(config_path="configs/env/medium.yaml")
    cent = CentralizedKitchenEnv(config_path="configs/env/medium.yaml")
    _, infos = marl.reset(seed=5)
    cent.reset(seed=5)
    rng = np.random.default_rng(1)
    for _ in range(100):
        acts = random_actions(infos, rng)
        _, r_m, _, _, infos = marl.step(acts)
        obs_c, r_c, _, _, _ = cent.step([acts["chef"], acts["assistant"]])
        assert r_m["chef"] == pytest.approx(r_c)
        np.testing.assert_array_equal(marl.state(), obs_c)      # global state = centralized obs
    assert marl.core.snapshot() == cent.core.snapshot()


def test_reset_is_reproducible():
    env = KitchenParallelEnv(config_path="configs/env/medium.yaml")
    runs = []
    for _ in range(2):
        _, infos = env.reset(seed=11)
        rng = np.random.default_rng(2)
        total = 0.0
        while env.agents:
            _, r, _, _, infos = env.step(random_actions(infos, rng))
            total += r["chef"]
        runs.append(total)
    assert runs[0] == runs[1]