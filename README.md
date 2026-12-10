# RL-Final-Project
Final project for CS258/EE227 (Deep Reinforcement Learning), UC Riverside.

We train Dueling Double DQN agents to beat the bosses in a turn-based boss fight game
(originally a C++ game from a community college class, now ported to Python).
Following the professor's feedback, we add **expert demonstrations to the replay buffer
with prioritized importance sampling**, as in "Leveraging Demonstrations for Deep
Reinforcement Learning" (DQfD).

## Files

| File | What it does |
|---|---|
| `boss_env.py` | The game as a gym-style environment (player vs. boss, 3 actions) |
| `expert.py` | Hand-written rule-based expert player, win-rate checks, demo recorder |
| `demos_hard.npz`, `demos_secret.npz` | Recorded expert games (winning games only) |
| `ddqn_boss.py` | Dueling Double DQN with optional demos, prioritized replay, and margin loss |
| `value_boss.py` | Discretized empirical value iteration for the boss environment |
| `qlearn_boss.py` | Tabular Q-learning on a discretized boss environment |
| `ppo_boss.py` | PPO with a KL-penalty on the boss environment |
| `plot_results.py` | Reads the logs and makes the plots and summary table |
| `results/logs/` | Training logs (`.npy`): step, average train return, eval win rate |
| `results/outputs/` | Text output of each training run |
| `results/plots/` | Plots made by `plot_results.py` |
| `results/scratch/` | Throwaway test runs (not tracked by git) |
| `checkpoints/` | Best saved networks (`.pt`, not tracked by git) |

## Setup

Versions we used: Python with `numpy 2.3.5`, `torch 2.14.1`, `gym 0.25.2`, `matplotlib 3.11.1`.

```
pip install numpy torch gym==0.25.2 matplotlib
```

(Gym prints a warning about being unmaintained. It is harmless here.)

## The game

- **Actions (3):** `0` attack, `1` defend, `2` heal
- **Observation (3 numbers, scaled 0 to 1):** player HP, boss HP, special attack countdown
  (a countdown of 0 means the boss special attack lands this turn)
- **Reward:** +1 for beating the boss, -1 for dying or hitting the 200-turn limit, 0 otherwise
- **Bosses:** `easy`, `moderate`, `hard`, `secret`
- **Interface:** `reset()` returns `(obs, info)`, `step()` returns `(obs, reward, done, info)`

```python
from boss_env import BossFightEnv

env = BossFightEnv("hard")
obs, info = env.reset()
done = False
while not done:
    obs, reward, done, info = env.step(0)   # always attack
print(info)                                  # {"won": True/False, ...}
```

Differences from the original C++ game: no ASCII art, sound, or menus; the "Escape"
option is removed; a turn limit is added (reaching it counts as a loss). Damage rules,
critical hits (1 in 20), and special attack timing follow the original code.

## Expert player and demos

`expert.py` plays with simple rules (defend when the special attack lands, heal when HP is
low or when a special attack is about to hit, otherwise attack). Win rates over 1000 games:
easy 100%, moderate 100%, hard 100%, secret 99.2%.

Demos were recorded from winning games only: `demos_hard.npz` (100 games, 3764 transitions)
and `demos_secret.npz` (50 games, 7739 transitions).

## Methods compared

| Name (`--name`) | Demos | Prioritized replay | Margin loss |
|---|---|---|---|
| `ddqn` | no | no | no |
| `demos_uniform` | yes | no | no |
| `ddqn_per` | no | yes | no |
| `demos_per` | yes | yes | no |
| `demos_per_margin` | yes | yes | yes |

Prioritized replay uses priority = |TD error| + small constant (+ a bonus for demos),
sampling probability proportional to priority^0.6, and importance-sampling weights with
beta annealed from 0.4 to 1.0. The margin loss is the DQfD supervised loss on demo samples
(margin 0.8, weight 1.0).

## How to run

Hard boss (20000 steps, evaluated every 1000 steps; run seeds 0, 1, 2 for each method):

```
python ddqn_boss.py --boss hard --seed 0 --name ddqn
python ddqn_boss.py --boss hard --seed 0 --name demos_uniform --demos demos_hard.npz
python ddqn_boss.py --boss hard --seed 0 --name ddqn_per --prioritized
python ddqn_boss.py --boss hard --seed 0 --name demos_per --demos demos_hard.npz --prioritized
python ddqn_boss.py --boss hard --seed 0 --name demos_per_margin --demos demos_hard.npz --prioritized --margin 1.0
```

Secret boss: same commands with `--boss secret --demos demos_secret.npz --steps 30000 --eval_every 2000`.

Each run saves a log to `results/logs/` and the best network to `checkpoints/`.
Then make the plots and summary table:

```
python plot_results.py hard
python plot_results.py secret
```

For discretized value iteration:

```
python value_boss.py --boss hard --seed 0 --name value --steps 200
python value_boss.py --boss secret --seed 0 --name value --steps 200
```

For tabular Q-learning:

```
python qlearn_boss.py --boss hard --seed 0 --name qlearn --steps 30000
python qlearn_boss.py --boss secret --seed 0 --name qlearn --steps 30000
```

For PPO-KL:

```
python ppo_boss.py --boss hard --seed 0 --name ppo --steps 30000
python ppo_boss.py --boss secret --seed 0 --name ppo --steps 30000
```

## Results

Win rate over 50 greedy evaluation games, mean ± std over 3 seeds.
"Last 5" is the mean of the last 5 evaluations; "Whole run" is the mean of all evaluations.

| Method | Hard, last 5 | Hard, whole run | Secret, last 5 | Secret, whole run |
|---|---|---|---|---|
| DDQN | 0.71 ± 0.04 | 0.57 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Demos, uniform replay | 0.49 ± 0.07 | 0.40 ± 0.07 | 0.17 ± 0.10 | 0.10 ± 0.05 |
| DDQN + PER | 0.49 ± 0.27 | 0.53 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Demos + PER | 0.23 ± 0.33 | 0.16 ± 0.11 | 0.20 ± 0.26 | 0.08 ± 0.11 |
| Demos + PER + margin loss | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.95 ± 0.06 |

Main finding: demos alone (even with prioritized replay) did not help. The agents learned
to stall until the turn limit, because actions the expert never takes have unconstrained
Q-values. Adding the margin loss fixed this.

Caveats: only 3 seeds per method; no hyperparameter tuning; the margin-loss agent behaves
a lot like the expert, so the hard boss may be too easy to show what RL itself adds.

## AI use disclosure

Claude (Anthropic) helped with this project: it helped port the game to `boss_env.py`, helped write parts of the code (`plot_results.py`), helped debug parts of the code (`ddqn_boss.py`), and explained concepts. The expert rules in `expert.py`, all training runs, and all result collection were done by us.
Course DQN code is based on notes from CS258/EE227 at UC Riverside.