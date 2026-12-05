"""
boss_env.py

Python port of the "Boss Rush" game (originally C++, CS 110 group project)
as a gym-style environment for reinforcement learning.

Differences from the original game (on purpose, for RL):
  - No ASCII art, sound, menus, or keyboard input.
  - The "Escape" action is removed (otherwise an agent can just run away).
  - A turn limit is added (hitting it counts as a loss), so an agent cannot
    stall forever by healing.

Everything else (HP, damage formulas, critical hits, special attack timing)
follows the original C++ code, including its integer division.

Interface matches the frogger code from the course projects:
    obs, info = env.reset()
    obs, reward, done, info = env.step(action)

Observation (3 numbers, all scaled to 0-1):
    [player HP / 100, boss HP / boss max HP, special countdown / start value]
    A countdown of 0 means the boss special attack lands THIS turn.

Actions (3):
    0 = attack, 1 = defend, 2 = heal

Reward:
    +1 for beating the boss, -1 for dying or hitting the turn limit.
    Every other step gets `step_reward` (default 0.0).
"""

import random
import numpy as np

# Use gym's space classes if gym is installed; otherwise use tiny stand-ins
# so this file can still be tested on its own.
try:
    import gym
    from gym import spaces
    _Base = gym.Env
except ImportError:
    gym = None
    spaces = None
    _Base = object


class _Box:
    def __init__(self, low, high, shape):
        self.low, self.high, self.shape = low, high, shape


class _Discrete:
    def __init__(self, n):
        self.n = n


ATTACK, DEFEND, HEAL = 0, 1, 2
ACTION_NAMES = ["attack", "defend", "heal"]

PLAYER_MAX_HP = 100
PLAYER_ATTACK = 25

# Boss settings copied from main() in the C++ code.
#   boss HP     = hp_base + rand() % hp_spread
#   boss damage = attack + rand() % dmg_spread
#   special     = lands once every (countdown + 1) turns
BOSSES = {
    "easy":     dict(hp_base=101, hp_spread=50,  attack=6,  countdown=20, dmg_spread=5),
    "moderate": dict(hp_base=201, hp_spread=100, attack=11, countdown=15, dmg_spread=10),
    "hard":     dict(hp_base=501, hp_spread=200, attack=21, countdown=10, dmg_spread=15),
    "secret":   dict(hp_base=999, hp_spread=1,   attack=26, countdown=5,  dmg_spread=20),
}


class BossFightEnv(_Base):

    def __init__(self, boss="easy", max_turns=200, step_reward=0.0, seed=None):
        if boss not in BOSSES:
            raise ValueError("boss must be one of {}".format(list(BOSSES)))
        self.boss_name = boss
        self.cfg = BOSSES[boss]
        self.max_turns = max_turns
        self.step_reward = step_reward
        self.rng = random.Random(seed)
        self.boss_max_hp = self.cfg["hp_base"] + self.cfg["hp_spread"] - 1

        if spaces is not None:
            self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
            self.action_space = spaces.Discrete(3)
        else:
            self.observation_space = _Box(0.0, 1.0, (3,))
            self.action_space = _Discrete(3)

        self.player_hp = PLAYER_MAX_HP
        self.boss_hp = 0
        self.countdown = self.cfg["countdown"]
        self.turns = 0

    def _obs(self):
        return np.array([
            max(self.player_hp, 0) / PLAYER_MAX_HP,
            max(self.boss_hp, 0) / self.boss_max_hp,
            self.countdown / self.cfg["countdown"],
        ], dtype=np.float32)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.player_hp = PLAYER_MAX_HP
        self.boss_hp = self.cfg["hp_base"] + self.rng.randrange(self.cfg["hp_spread"])
        self.countdown = self.cfg["countdown"]
        self.turns = 0
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        if action not in (ATTACK, DEFEND, HEAL):
            raise ValueError("action must be 0 (attack), 1 (defend), or 2 (heal)")

        # ----- player acts -----
        if action == ATTACK:
            damage = PLAYER_ATTACK + self.rng.randrange(20)
            if self.rng.randint(1, 20) == 1:      # 1 in 20 critical hit
                damage *= 2
            self.boss_hp -= damage
        elif action == HEAL:
            self.player_hp = min(PLAYER_MAX_HP, self.player_hp + 51 + self.rng.randrange(10))
        # DEFEND does nothing here; its effect is applied to the boss attack below

        # ----- boss acts (only if still alive) -----
        if self.boss_hp > 0:
            hit = self.cfg["attack"] + self.rng.randrange(self.cfg["dmg_spread"])
            if self.countdown == 0:               # special attack turn
                hit = hit * 5 // 2
            if action == DEFEND:
                hit = hit // 4
            self.player_hp -= hit

        # ----- end of turn -----
        self.turns += 1
        self.countdown -= 1
        if self.countdown < 0:
            self.countdown = self.cfg["countdown"]

        done = False
        reward = self.step_reward
        info = {}
        if self.boss_hp <= 0:
            done, reward, info = True, 1.0, {"won": True}
        elif self.player_hp <= 0:
            done, reward, info = True, -1.0, {"won": False}
        elif self.turns >= self.max_turns:
            done, reward, info = True, -1.0, {"won": False, "timeout": True}

        return self._obs(), reward, done, info


if __name__ == "__main__":
    # Quick self-test: win rates for two simple players on every boss.
    def play(env, policy, episodes=2000):
        wins = 0
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                obs, r, done, info = env.step(policy(obs))
            wins += info["won"]
        return wins / episodes

    rand_rng = random.Random(0)
    players = {
        "random": lambda obs: rand_rng.randrange(3),
        "always attack": lambda obs: ATTACK,
    }
    for boss in BOSSES:
        env = BossFightEnv(boss, seed=1)
        for name, policy in players.items():
            print("{:9s} | {:13s} | win rate {:.3f}".format(boss, name, play(env, policy)))
