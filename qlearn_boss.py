import argparse
import os

import numpy as np

from boss_env import ACTION_NAMES, BossFightEnv


class DiscreteBossQLearning:
    def __init__(self, env, player_bins=11, boss_bins=21, alpha=0.1,
                 gamma=0.99, eps_start=1.0, eps_end=0.05,
                 eps_decay_steps=50000, seed=0):
        self.env = env
        self.player_bins = player_bins
        self.boss_bins = boss_bins
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.seed = seed

        countdown_bins = env.cfg["countdown"] + 1
        self.states = [
            (player_bin, boss_bin, countdown_bin)
            for player_bin in range(player_bins)
            for boss_bin in range(boss_bins)
            for countdown_bin in range(countdown_bins)
        ]
        self.state_indices = {
            state: state_index
            for state_index, state in enumerate(self.states)
        }
        self.q = np.zeros(
            (len(self.states), env.action_space.n),
            dtype=np.float64,
        )
        self.last_timeouts = 0.0

    def observation_to_state(self, observation):
        player_hp = float(observation[0]) * 100.0
        boss_hp = float(observation[1]) * self.env.boss_max_hp
        countdown = round(float(observation[2]) * self.env.cfg["countdown"])

        player_bin = int(round(player_hp / 100.0 * (self.player_bins - 1)))
        boss_bin = int(
            round(boss_hp / self.env.boss_max_hp * (self.boss_bins - 1))
        )
        countdown_bin = int(round(countdown))

        player_bin = max(0, min(self.player_bins - 1, player_bin))
        boss_bin = max(0, min(self.boss_bins - 1, boss_bin))
        countdown_bin = max(
            0,
            min(self.env.cfg["countdown"], countdown_bin),
        )
        return player_bin, boss_bin, countdown_bin

    def epsilon_greedy_action(self, state, epsilon):
        if np.random.random() < epsilon:
            return int(np.random.randint(self.env.action_space.n))
        return int(np.argmax(self.q[self.state_indices[state]]))

    def greedy_action(self, observation):
        state = self.observation_to_state(observation)
        state_index = self.state_indices[state]
        return int(np.argmax(self.q[state_index]))

    def evaluate(self, env, episodes=50):
        wins = 0
        timeouts = 0

        for _ in range(episodes):
            observation, _ = env.reset()
            done = False

            while not done:
                action = self.greedy_action(observation)
                observation, _, done, info = env.step(action)

            wins += int(info["won"])
            timeouts += int(info.get("timeout", False))

        self.last_timeouts = timeouts / episodes
        return wins / episodes

    def train(self, env, eval_env, total_steps=30000, eval_every=1000,
              checkpoint_name="qlearn.npz"):
        np.random.seed(self.seed)
        episode_returns = []
        log = []
        best_eval = -np.inf
        episode_return = 0.0

        observation, _ = env.reset()
        state = self.observation_to_state(observation)

        for step in range(1, total_steps + 1):
            epsilon = max(
                self.eps_end,
                self.eps_start
                - (self.eps_start - self.eps_end)
                * step
                / self.eps_decay_steps,
            )
            action = self.epsilon_greedy_action(state, epsilon)
            next_observation, reward, done, _ = env.step(action)
            next_state = self.observation_to_state(next_observation)

            state_index = self.state_indices[state]
            if done:
                target = float(reward)
            else:
                next_state_index = self.state_indices[next_state]
                target = float(reward) + self.gamma * np.max(
                    self.q[next_state_index]
                )

            self.q[state_index, action] += self.alpha * (
                target - self.q[state_index, action]
            )
            episode_return += reward

            if done:
                episode_returns.append(episode_return)
                episode_return = 0.0
                observation, _ = env.reset()
                state = self.observation_to_state(observation)
            else:
                state = next_state

            if step % eval_every == 0:
                eval_avg = self.evaluate(eval_env)
                train_avg = (
                    np.mean(episode_returns[-100:])
                    if episode_returns
                    else np.nan
                )
                log.append((step, train_avg, eval_avg))
                print(
                    "Step {}, eps {:.2f}, train {}, eval {:.2f}, "
                    "timeouts {:.2f}".format(
                        step,
                        epsilon,
                        "nan" if np.isnan(train_avg) else "{:.2f}".format(train_avg),
                        eval_avg,
                        self.last_timeouts,
                    )
                )

                if eval_avg > best_eval:
                    best_eval = eval_avg
                    np.savez(
                        checkpoint_name,
                        q=self.q,
                        player_bins=np.array([self.player_bins]),
                        boss_bins=np.array([self.boss_bins]),
                        countdown=np.array([self.env.cfg["countdown"]]),
                        boss_name=np.array([self.env.boss_name]),
                    )

        return np.array(log, dtype=np.float64)

    def print_policy_summary(self):
        policy = np.argmax(self.q, axis=1)
        counts = np.bincount(policy, minlength=len(ACTION_NAMES))
        print("Greedy policy counts:")
        for action, count in enumerate(counts):
            print("  {}: {}".format(ACTION_NAMES[action], count))


def main():
    parser = argparse.ArgumentParser(
        description="Tabular Q-learning on the boss-fight environment"
    )
    parser.add_argument("--boss", type=str, default="hard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--name", type=str, default="qlearn",
                        help="method name used in output file names")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_decay_steps", type=int, default=15000)
    parser.add_argument("--player_bins", type=int, default=11)
    parser.add_argument("--boss_bins", type=int, default=21)
    args = parser.parse_args()

    np.random.seed(args.seed)

    env = BossFightEnv(args.boss, seed=args.seed)
    eval_env = BossFightEnv(args.boss, seed=args.seed + 1000)
    agent = DiscreteBossQLearning(
        env,
        player_bins=args.player_bins,
        boss_bins=args.boss_bins,
        alpha=args.alpha,
        gamma=args.gamma,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay_steps=args.eps_decay_steps,
        seed=args.seed,
    )

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    log = agent.train(
        env,
        eval_env,
        total_steps=args.steps,
        eval_every=args.eval_every,
        checkpoint_name=(
            "checkpoints/best_{}_{}_seed{}.npz".format(
                args.boss, args.name, args.seed
            )
        ),
    )
    agent.print_policy_summary()

    np.save(
        "results/logs/log_{}_{}_seed{}.npy".format(
            args.boss, args.name, args.seed
        ),
        log,
    )


if __name__ == "__main__":
    main()