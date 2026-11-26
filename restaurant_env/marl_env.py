"""
Multi-agent interface (PettingZoo ParallelEnv API): the chef and the assistant each
act on their own observation.

- Agents: "chef" (agent 0) and "assistant" (agent 1)
- Action space: Discrete(S+1) per agent; 0 = wait, s+1 = go to station s and interact
- Observation: Box in [0, 1], the same size for both agents, built from the agent's
  own point of view: [own features, partner features, stations, plates, orders, time,
  one-hot agent id]. Both agents see the whole kitchen (full observability); putting
  "self" first lets one shared network serve both roles, and the id tells it which one.
- Reward: the shared team reward, identical for both agents
- Action masks: infos[agent]["action_mask"] (bool array of length S+1), and also
  env.action_masks() -> {agent: mask}
- Global state for a centralized critic (MAPPO): env.state(), the same vector the
  centralized Gym env uses as its observation

Usage:
    from restaurant_env import KitchenParallelEnv
    env = KitchenParallelEnv(config_path="configs/env/medium.yaml")
    obs, infos = env.reset(seed=0)
    while env.agents:
        actions = {a: policy(obs[a], infos[a]["action_mask"]) for a in env.agents}
        obs, rewards, terminations, truncations, infos = env.step(actions)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from gymnasium import spaces

from .centralized_env import encode_agent, encode_orders, encode_state, encode_station
from .core import KitchenConfig, KitchenCore
from .orders import arrival_rate_at

try:                                   # PettingZoo is optional: subclass it when installed
    from pettingzoo import ParallelEnv as _Base
except ImportError:                    # pragma: no cover
    _Base = object

AGENTS = ["chef", "assistant"]


def encode_agent_obs(core: KitchenCore, a: int) -> np.ndarray:
    """Observation of agent a: itself first, then its partner, then the shared kitchen."""
    cfg = core.cfg
    feats = encode_agent(core, a) + encode_agent(core, 1 - a)
    for s in core.layout.stateful:
        feats += encode_station(core, s)
    feats += [
        core.clean_plates / cfg.n_plates,
        core.sink_dirty / cfg.n_plates,
        len(core.returning) / cfg.n_plates,
    ]
    feats += encode_orders(core)
    feats += [core.t / cfg.episode_length, arrival_rate_at(cfg.orders, core.t) / core.max_rate]
    feats += [1.0, 0.0] if a == 0 else [0.0, 1.0]
    return np.clip(np.asarray(feats, dtype=np.float32), 0.0, 1.0)


class KitchenParallelEnv(_Base):
    metadata = {"name": "kitchen_v0", "render_modes": ["ansi", "human"], "is_parallelizable": True}

    def __init__(self, config: Optional[KitchenConfig] = None,
                 config_path: Optional[str] = None, render_mode: Optional[str] = None):
        if config is None:
            config = KitchenConfig.from_yaml(config_path) if config_path else KitchenConfig()
        self.core = KitchenCore(config)
        self.render_mode = render_mode
        self.possible_agents = list(AGENTS)
        self.agents = []
        self.core.reset(seed=0)
        obs_dim = encode_agent_obs(self.core, 0).shape[0]
        state_dim = encode_state(self.core).shape[0]
        self._obs_space = spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self._act_space = spaces.Discrete(self.core.n_actions)
        self.state_space = spaces.Box(0.0, 1.0, shape=(state_dim,), dtype=np.float32)
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # PettingZoo API
    # ------------------------------------------------------------------
    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        else:                          # derive one so runs stay reproducible after a seeded reset
            seed = int(self._rng.integers(0, 2**31 - 1))
        self.core.reset(seed=seed)
        self.agents = list(self.possible_agents)
        summary = self.core.summary()
        return self._observations(), self._infos(summary)

    def step(self, actions: dict):
        acts = (int(actions.get("chef", 0)), int(actions.get("assistant", 0)))
        _, reward, terminated, truncated, info = self.core.step(acts)
        obs = self._observations()
        rewards = {a: reward for a in self.possible_agents}
        terminations = {a: terminated for a in self.possible_agents}
        truncations = {a: truncated for a in self.possible_agents}
        infos = self._infos(info)
        if terminated or truncated:
            self.agents = []
        if self.render_mode == "human":
            print(self.render())
        return obs, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        """Global state for a centralized critic (same as the centralized env's observation)."""
        return encode_state(self.core)

    def render(self):
        return self.core.render_text()

    def close(self):
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def action_masks(self) -> dict:
        return {name: np.array(self.core.action_mask(a), dtype=bool)
                for a, name in enumerate(self.possible_agents)}

    def _observations(self) -> dict:
        return {name: encode_agent_obs(self.core, a) for a, name in enumerate(self.possible_agents)}

    def _infos(self, info: dict) -> dict:
        """Each agent gets the action mask plus the episode metrics (shared)."""
        masks = self.action_masks()
        return {name: {"action_mask": masks[name], **info} for name in self.possible_agents}