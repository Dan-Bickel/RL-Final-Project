"""
expert.py  (first version)

A hand-written "expert" player for the boss fight game: a short list of if/then rules.
It only uses the same 3 numbers the RL agent will see.

Run it:   python expert.py
"""

import numpy as np
from boss_env import BossFightEnv, BOSSES, ATTACK, DEFEND, HEAL

# boss -> (heal_below, pre_special_hp)
EXPERT_PARAMS = {
    "easy":     (40, 60),
    "moderate": (40, 60),
    "hard":     (40, 60),
    "secret":   (60, 80),
}

def expert_action(obs, boss):
    """Pick 0 (attack), 1 (defend) or 2 (heal) from the observation."""

    heal_below, pre_special_hp = EXPERT_PARAMS[boss]

    player_hp = obs[0] * 100
    countdown = round(obs[2] * BOSSES[boss]["countdown"])

    # Rule 1: the boss special attack lands this turn -> defend
    if countdown == 0:
        return DEFEND

    # Rule 1b: the special attack is next turn -> make sure we have enough HP
    if countdown == 1 and player_hp < pre_special_hp:
        return HEAL

    # Rule 2: HP is low -> heal
    if player_hp < heal_below:
        return HEAL

    # Rule 3: otherwise attack
    return ATTACK


def win_rate(boss, games=1000):
    """Play many games with the expert. Returns (win rate, average number of turns)."""
    env = BossFightEnv(boss, seed=1)
    wins = 0
    total_turns = 0

    for _ in range(games):
        obs, _ = env.reset()
        done = False
        while not done:
            action = expert_action(obs, boss)
            obs, reward, done, info = env.step(action)
        wins += info["won"]
        total_turns += env.turns

    return wins / games, total_turns / games


def record_demos(boss, games=100, path=None, seed=2024):
    """Play games with the expert and save the winning ones to a .npz file."""
    env = BossFightEnv(boss, seed=seed)
    transitions = []

    for _ in range(games):
        game = []
        obs, _ = env.reset()
        done = False
        while not done:
            action = expert_action(obs, boss)
            next_obs, reward, done, info = env.step(action)
            game.append((obs, action, reward, next_obs, float(done)))
            obs = next_obs
        if info["won"]:                 # keep winning games only
            transitions.extend(game)

    path = path or "demos_{}.npz".format(boss)
    np.savez(path,
             states=np.array([t[0] for t in transitions], dtype=np.float32),
             actions=np.array([t[1] for t in transitions], dtype=np.int64),
             rewards=np.array([t[2] for t in transitions], dtype=np.float32),
             next_states=np.array([t[3] for t in transitions], dtype=np.float32),
             dones=np.array([t[4] for t in transitions], dtype=np.float32))
    print("{}: saved {} transitions to {}".format(boss, len(transitions), path))


if __name__ == "__main__":
    for boss in BOSSES:
        rate, turns = win_rate(boss)
        print("{:9s} win rate {:.1%}, average game length {:.1f} turns".format(boss, rate, turns))