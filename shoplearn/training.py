"""Training state and versioned, checksummed JSON checkpoints."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from dataclasses import dataclass

import numpy as np
from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95
VERSION = 1


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        if type(self.fee) is not int or self.fee < 0:
            raise ValueError("fee must be a nonnegative integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not self.half_life > 0:
            raise ValueError("half-life must be positive")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")

    def as_json(self):
        return dict(fee=self.fee, seed=self.seed, alpha=self.alpha,
                    half_life="inf" if math.isinf(self.half_life) else self.half_life,
                    epsilon=self.epsilon)


class Training:
    def __init__(self, settings):
        self.settings = settings
        self.params = ShopParams(order_fixed_cost=settings.fee)
        self.mask = legal_mask(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.days = 0
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = InventoryEnv(self.params)
        self.state, _ = self.env.reset(seed=env_seed)

    def advance(self, days):
        if type(days) is not int or days < 1:
            raise ValueError("days must be a positive integer")
        s = self.settings
        for _ in range(days):
            action = epsilon_greedy(self.q, self.state, s.epsilon,
                                    self.mask, self.agent_rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[self.state, action] / s.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state,
                     step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()
            self.days += 1

    def payload(self):
        return {
            "version": VERSION,
            "settings": self.settings.as_json(),
            "days": self.days,
            "q": np.where(self.mask, self.q, 0.0).tolist(),
            "visits": self.visits.tolist(),
            "environment": self.env.get_state(),
            "agent_rng": self.agent_rng.bit_generator.state,
        }


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def save_checkpoint(training, filename):
    payload = training.payload()
    envelope = {"payload": payload,
                "sha256": hashlib.sha256(canonical(payload)).hexdigest()}
    path = Path(filename)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="wb", delete=False) as fh:
            temporary = fh.name
            fh.write(canonical(envelope))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(filename):
    try:
        envelope = json.loads(Path(filename).read_text(encoding="utf-8"))
        payload = envelope["payload"]
        if type(payload["version"]) is not int or payload["version"] != VERSION:
            raise ValueError("unsupported checkpoint version")
        if envelope["sha256"] != hashlib.sha256(canonical(payload)).hexdigest():
            raise ValueError("checkpoint checksum mismatch")
        settings = dict(payload["settings"])
        if settings["half_life"] == "inf":
            settings["half_life"] = math.inf
        training = Training(Settings(**settings))
        days = payload["days"]
        if type(days) is not int or days < 1:
            raise ValueError("invalid saved day count")
        q = np.asarray(payload["q"], dtype=float)
        visits = np.asarray(payload["visits"], dtype=float)
        mask = training.mask
        if q.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError("invalid checkpoint array shape")
        if not np.isfinite(q).all() or np.any(q[~mask] != 0):
            raise ValueError("invalid saved Q values")
        if (not np.isfinite(visits).all() or np.any(visits < 0)
                or np.any(visits != np.floor(visits))
                or np.any(visits[~mask] != 0) or visits.sum() != days):
            raise ValueError("invalid saved visit counts")
        env_state = payload["environment"]
        training.env.set_state(env_state)
        if (env_state["stock"] is None or env_state["rng"] is None
                or env_state["day"] != days % training.params.horizon):
            raise ValueError("invalid saved environment position")
        training.agent_rng.bit_generator.state = payload["agent_rng"]
        training.state = env_state["stock"]
        training.days = days
        training.q = q
        training.q[~mask] = -np.inf
        training.visits = visits
        return training
    except (OSError, ValueError, TypeError, KeyError, AttributeError,
            OverflowError, IndexError) as exc:
        raise ValueError(f"checkpoint {filename}: {exc}") from None
