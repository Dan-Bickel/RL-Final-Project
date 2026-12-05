# RL-Final-Project
Final project for CS258 - Introduction to Reinforcement Learning

We train reinforcement learning agents to beat the bosses in a turn-based boss fight game
(originally a C++ game from a community college class, now ported to Python).

## Files

| File | What it does |
|---|---|
| `boss_env.py` | The game as a gym-style environment (player vs. boss, 3 actions) |

## Setup

```
pip install numpy gym==0.25.2
```

`gym` is optional for `boss_env.py` itself, but the course DQN code expects it.

## Using the environment

```python
from boss_env import BossFightEnv

env = BossFightEnv("moderate")        # "easy", "moderate", "hard", or "secret"
obs, info = env.reset()
done = False
while not done:
    action = 0                         # 0 = attack, 1 = defend, 2 = heal (always attack here)
    obs, reward, done, info = env.step(action)
print(info)                            # {"won": True/False}
```

Quick self-test (win rates for a random player and an always-attack player on every boss):

```
python boss_env.py
```

### Environment details

- **Actions (3):** `0` attack, `1` defend, `2` heal
- **Observation (3 numbers, scaled 0 to 1):** player HP, boss HP, special attack countdown
  (a countdown of 0 means the boss special attack lands this turn)
- **Reward:** +1 for beating the boss, -1 for dying or hitting the turn limit, 0 otherwise
  (optional `step_reward` argument adds a small reward each turn)
- **Options:** `BossFightEnv(boss="easy", max_turns=200, step_reward=0.0, seed=None)`
- **Interface** matches the course frogger code: `reset()` returns `(obs, info)` and
  `step()` returns `(obs, reward, done, info)`

### Differences from the original C++ game

- No ASCII art, sound, menus, or keyboard input
- The "Escape" option is removed
- A turn limit is added (reaching it counts as a loss)
- Damage rules, critical hits (1 in 20), and special attack timing follow the original code

## Status

- [x] Python boss fight environment
- [ ] Hand-written expert player and demo recording
- [ ] Dueling Double DQN baseline
- [ ] Dueling Double DQN with expert demos (prioritized replay)
- [ ] Experiments, plots, report

## Credits

`boss_env.py` and this README were written with the help of Claude (Anthropic).
Course DQN code is based on notes from CS258/EE227 at UC Riverside.
