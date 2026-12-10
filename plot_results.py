# Plots generated with the help of Claude.
#
# Reads the saved log files and makes:
#   results_<boss>_<key>.png : one plot per method (thin lines = each seed, thick = mean, band = +/- 1 std)
#   results_<boss>.png       : all methods together (means and bands only, so it stays readable)
#   results_<boss>_value.png : value iteration mean win rate and +/- 1 std over seeds
#   results_<boss>_qlearn.png : Q-learning mean win rate and +/- 1 std over seeds
#   results_<boss>_ppo.png   : PPO KL-penalty mean win rate and +/- 1 std over seeds
# and prints a summary table.
#
# Usage:
#   python plot_results.py            # uses the default boss below
#   python plot_results.py secret     # pick a boss

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed; just save the figures
import matplotlib.pyplot as plt

BOSS = sys.argv[1] if len(sys.argv) > 1 else "hard"
SEEDS = [0, 1, 2]
LOG_DIR = "results/logs"
PLOT_DIR = "results/plots"
os.makedirs(PLOT_DIR, exist_ok=True)
LAST_N = 5   # the summary averages the last LAST_N evaluations of each run

# (key used in the plot file name, legend label, log file pattern)
# Add more methods here later.
METHODS = [
    ("ddqn",          "DDQN (no demos)",       "log_{boss}_ddqn_seed{seed}.npy"),
    ("demos_uniform", "Demos, uniform replay", "log_{boss}_demos_uniform_seed{seed}.npy"),
    ("ddqn_per",   "DDQN + PER (no demos)", "log_{boss}_ddqn_per_seed{seed}.npy"),
    ("demos_per",  "Demos + PER",           "log_{boss}_demos_per_seed{seed}.npy"),
    ("demos_per_margin", "Demos + PER + margin loss", "log_{boss}_demos_per_margin_seed{seed}.npy"),
]


def load_runs(pattern):
    runs = []
    for seed in SEEDS:
        fname = os.path.join(LOG_DIR, pattern.format(boss=BOSS, seed=seed))
        if os.path.exists(fname):
            runs.append(np.load(fname))
        else:
            print("Missing {}, skipping".format(fname))
    return runs


def draw(ax, steps, wins, label, color, show_seeds):
    mean, std = wins.mean(axis=0), wins.std(axis=0)
    if show_seeds:
        for w in wins:
            ax.plot(steps, w, color=color, linewidth=0.8, alpha=0.35)
    ax.plot(steps, mean, color=color, linewidth=2.2, label="{} (n={})".format(label, len(wins)))
    ax.fill_between(steps, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), color=color, alpha=0.15)


def style(ax, title):
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Evaluation win rate")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")


def draw_independent_method(ax, method, label, color):
    runs = []
    for seed in SEEDS:
        fname = os.path.join(
            LOG_DIR,
            "log_{}_{}_seed{}.npy".format(BOSS, method, seed),
        )
        if os.path.exists(fname):
            runs.append(np.load(fname))
        else:
            print("Missing {}, skipping".format(fname))

    if not runs:
        return

    common_steps = set(runs[0][:, 0])
    for r in runs[1:]:
        common_steps.intersection_update(r[:, 0])
    evaluation_steps = np.array(sorted(common_steps))

    aligned_wins = []
    for r in runs:
        by_step = {float(step): float(win) for step, _, win in r}
        aligned_wins.append(
            np.array([by_step[float(step)] for step in evaluation_steps])
        )
    wins = aligned_wins

    wins = np.stack(wins)
    mean = wins.mean(axis=0)
    std = wins.std(axis=0)

    for seed_wins in wins:
        ax.plot(
            evaluation_steps,
            seed_wins,
            color=color,
            linewidth=0.8,
            alpha=0.35,
        )
    ax.plot(
        evaluation_steps,
        mean,
        color=color,
        linewidth=2.2,
        label="{} (n={})".format(label, len(wins)),
    )
    ax.fill_between(
        evaluation_steps,
        np.clip(mean - std, 0, 1),
        np.clip(mean + std, 0, 1),
        color=color,
        alpha=0.15,
    )


data = []   # (key, label, color, steps, wins)
for i, (key, label, pattern) in enumerate(METHODS):
    runs = load_runs(pattern)
    if runs:
        steps = runs[0][:, 0]
        wins = np.stack([r[:, 2] for r in runs])     # column 2 = eval win rate; shape (n_seeds, n_points)
        data.append((key, label, "C{}".format(i), steps, wins))

# ---- one plot per method ----
for key, label, color, steps, wins in data:
    fig, ax = plt.subplots(figsize=(8, 5))
    draw(ax, steps, wins, label, color, show_seeds=True)
    style(ax, "Boss fight ({} boss): {}".format(BOSS, label))
    fig.tight_layout()
    out = os.path.join(PLOT_DIR, "results_{}_{}.png".format(BOSS, key))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)

# ---- all methods together ----
fig, ax = plt.subplots(figsize=(8, 5))
for key, label, color, steps, wins in data:
    draw(ax, steps, wins, label, color, show_seeds=False)
style(ax, "Boss fight ({} boss): all methods (mean +/- std over seeds)".format(BOSS))
fig.tight_layout()
out = os.path.join(PLOT_DIR, "results_{}.png".format(BOSS))
fig.savefig(out, dpi=200)
plt.close(fig)
print("Saved", out)

# ---- value iteration only ----
fig, ax = plt.subplots(figsize=(8, 5))
draw_independent_method(ax, "value", "Value iteration", "C5")
ax.set_ylim(-0.03, 1.03)
ax.set_xlabel("Value iteration sweep")
ax.set_ylabel("Evaluation win rate")
ax.set_title(
    "Boss fight ({} boss): value iteration (mean +/- std over seeds)".format(
        BOSS
    )
)
ax.grid(True, alpha=0.3)
if ax.lines:
    ax.legend(loc="lower right")
fig.tight_layout()
out = os.path.join(PLOT_DIR, "results_{}_value.png".format(BOSS))
fig.savefig(out, dpi=200)
plt.close(fig)
print("Saved", out)

# ---- Q-learning only ----
fig, ax = plt.subplots(figsize=(8, 5))
draw_independent_method(ax, "qlearn", "Q-learning", "C6")
ax.set_ylim(-0.03, 1.03)
ax.set_xlabel("Environment steps")
ax.set_ylabel("Evaluation win rate")
ax.set_title(
    "Boss fight ({} boss): Q-learning (mean +/- std over seeds)".format(
        BOSS
    )
)
ax.grid(True, alpha=0.3)
if ax.lines:
    ax.legend(loc="lower right")
fig.tight_layout()
out = os.path.join(PLOT_DIR, "results_{}_qlearn.png".format(BOSS))
fig.savefig(out, dpi=200)
plt.close(fig)
print("Saved", out)

# ---- PPO KL-penalty only ----
fig, ax = plt.subplots(figsize=(8, 5))
draw_independent_method(ax, "ppo", "PPO KL-penalty", "C7")
ax.set_ylim(-0.03, 1.03)
ax.set_xlabel("Environment steps")
ax.set_ylabel("Evaluation win rate")
ax.set_title(
    "Boss fight ({} boss): PPO KL-penalty (mean +/- std over seeds)".format(
        BOSS
    )
)
ax.grid(True, alpha=0.3)
if ax.lines:
    ax.legend(loc="lower right")
fig.tight_layout()
out = os.path.join(PLOT_DIR, "results_{}_ppo.png".format(BOSS))
fig.savefig(out, dpi=200)
plt.close(fig)
print("Saved", out)

# ---- summary table ----
print()
print("{:24s} {:>26s} {:>26s}".format("Method", "Last {} evals (mean+/-std)".format(LAST_N), "Whole run (mean+/-std)"))
for key, label, color, steps, wins in data:
    last = wins[:, -LAST_N:].mean(axis=1)    # one number per seed
    whole = wins.mean(axis=1)                # one number per seed
    print("{:24s} {:>15.2f} +/- {:<6.2f} {:>15.2f} +/- {:<6.2f}".format(
        label, last.mean(), last.std(), whole.mean(), whole.std()))
