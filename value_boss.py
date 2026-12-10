import argparse
import os

import numpy as np

from boss_env import ACTION_NAMES, BossFightEnv


class DiscreteBossValueIteration:
    def __init__(self, env, player_bins=11, boss_bins=21, samples_per_state_action=25,
                 gamma=0.99, theta=1e-4, seed=0):
        self.env = env
        self.player_bins = player_bins
        self.boss_bins = boss_bins
        self.samples_per_state_action = samples_per_state_action
        self.gamma = gamma
        self.theta = theta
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
        self.values = np.zeros(len(self.states), dtype=np.float64)
        self.policy = np.zeros(len(self.states), dtype=np.int64)

    def observation_to_state(self, observation):
        player_hp = float(observation[0]) * 100.0
        boss_hp = float(observation[1]) * self.env.boss_max_hp
        countdown = round(float(observation[2]) * self.env.cfg["countdown"])

        player_bin = int(round(player_hp / 100.0 * (self.player_bins - 1)))
        boss_bin = int(round(boss_hp / self.env.boss_max_hp * (self.boss_bins - 1)))
        countdown_bin = max(0, min(self.env.cfg["countdown"], int(round(countdown))))

        player_bin = max(0, min(self.player_bins - 1, player_bin))
        boss_bin = max(0, min(self.boss_bins - 1, boss_bin))
        return player_bin, boss_bin, countdown_bin

    def state_to_values(self, state):
        player_bin, boss_bin, countdown_bin = state
        player_hp = round(player_bin * 100.0 / (self.player_bins - 1))
        boss_hp = round(boss_bin * self.env.boss_max_hp / (self.boss_bins - 1))
        return int(player_hp), int(boss_hp), int(countdown_bin)

    def build_transition_model(self):
        model = {}
        state_count = len(self.states)

        for state_index, state in enumerate(self.states):
            if state_index % 100 == 0:
                print("Building transitions: {}/{}".format(state_index, state_count))

            player_hp, boss_hp, countdown = self.state_to_values(state)
            for action in range(self.env.action_space.n):
                outcomes = {}

                for sample in range(self.samples_per_state_action):
                    sample_seed = (
                        self.seed * 1000003
                        + state_index * 100
                        + action * 1001
                        + sample
                    )
                    simulation = BossFightEnv(
                        boss=self.env.boss_name,
                        max_turns=self.env.max_turns,
                        step_reward=self.env.step_reward,
                        seed=sample_seed,
                    )
                    simulation.player_hp = player_hp
                    simulation.boss_hp = boss_hp
                    simulation.countdown = countdown
                    simulation.turns = 0

                    observation, reward, done, _ = simulation.step(action)
                    next_state = self.observation_to_state(observation)
                    key = (next_state, float(reward), bool(done))
                    outcomes[key] = outcomes.get(key, 0) + 1

                total = float(self.samples_per_state_action)
                model[(state_index, action)] = [
                    (count / total, next_state, reward, done)
                    for (next_state, reward, done), count in outcomes.items()
                ]

        return model

    def bellman_backup(self, transition_model, values):
        next_values = np.zeros_like(values)
        policy = np.zeros_like(self.policy)

        for state_index in range(len(self.states)):
            action_values = np.zeros(self.env.action_space.n, dtype=np.float64)

            for action in range(self.env.action_space.n):
                for probability, next_state, reward, done in transition_model[(state_index, action)]:
                    next_index = self.state_indices[next_state]
                    continuation = 0.0 if done else values[next_index]
                    action_values[action] += probability * (
                        reward + self.gamma * continuation
                    )

            policy[state_index] = int(np.argmax(action_values))
            next_values[state_index] = action_values[policy[state_index]]

        return next_values, policy

    def run(self, transition_model, max_iterations, eval_env, eval_every,
            checkpoint_name):
        log = []
        best_eval = -np.inf

        for iteration in range(1, max_iterations + 1):
            next_values, policy = self.bellman_backup(
                transition_model, self.values
            )
            delta = float(np.max(np.abs(next_values - self.values)))
            self.values = next_values
            self.policy = policy

            should_evaluate = iteration == 1 or iteration % eval_every == 0
            if should_evaluate:
                eval_avg = self.evaluate(eval_env)
                log.append((iteration, np.mean(self.values), eval_avg))
                print(
                    "Iteration {}, delta {:.6f}, mean value {:.3f}, "
                    "eval {:.3f}".format(
                        iteration, delta, float(np.mean(self.values)), eval_avg
                    )
                )

                if eval_avg > best_eval:
                    best_eval = eval_avg
                    np.savez(
                        checkpoint_name,
                        policy=self.policy,
                        values=self.values,
                        player_bins=np.array([self.player_bins]),
                        boss_bins=np.array([self.boss_bins]),
                        countdown=np.array([self.env.cfg["countdown"]]),
                        boss_name=np.array([self.env.boss_name]),
                    )

            if delta < self.theta:
                print("Converged after {} iterations (delta {:.6f})".format(
                    iteration, delta
                ))
                break

        return np.array(log, dtype=np.float64)

    def greedy_action(self, observation):
        state = self.observation_to_state(observation)
        state_index = self.state_indices[state]
        return int(self.policy[state_index])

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

    def print_policy_summary(self):
        counts = np.bincount(self.policy, minlength=len(ACTION_NAMES))
        print("Greedy policy counts:")
        for action, count in enumerate(counts):
            print("  {}: {}".format(ACTION_NAMES[action], count))


def main():
    parser = argparse.ArgumentParser(
        description="Discretized value iteration on the boss-fight environment"
    )
    parser.add_argument("--boss", type=str, default="hard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200,
                        help="maximum number of value-iteration sweeps")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--name", type=str, default="value",
                        help="method name used in output file names")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-4)
    parser.add_argument("--player_bins", type=int, default=11)
    parser.add_argument("--boss_bins", type=int, default=21)
    parser.add_argument("--samples", type=int, default=25)
    args = parser.parse_args()

    np.random.seed(args.seed)

    env = BossFightEnv(args.boss, seed=args.seed)
    eval_env = BossFightEnv(args.boss, seed=args.seed + 1000)
    solver = DiscreteBossValueIteration(
        env,
        player_bins=args.player_bins,
        boss_bins=args.boss_bins,
        samples_per_state_action=args.samples,
        gamma=args.gamma,
        theta=args.theta,
        seed=args.seed,
    )

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    transition_model = solver.build_transition_model()
    log = solver.run(
        transition_model,
        max_iterations=args.steps,
        eval_env=eval_env,
        eval_every=args.eval_every,
        checkpoint_name=(
            "checkpoints/best_{}_{}_seed{}.npz".format(
                args.boss, args.name, args.seed
            )
        ),
    )
    solver.print_policy_summary()

    np.save(
        "results/logs/log_{}_{}_seed{}.npy".format(
            args.boss, args.name, args.seed
        ),
        log,
    )


if __name__ == "__main__":
    main()