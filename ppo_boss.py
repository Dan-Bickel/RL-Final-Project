import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from boss_env import ACTION_NAMES, BossFightEnv


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)


class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size, fc1_units=128, fc2_units=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

    def forward(self, states):
        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=device,
        )
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def sample(self, state):
        logits = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    def greedy_action(self, state):
        logits = self.forward(state)
        return int(torch.argmax(logits, dim=-1).item())


class ValueNetwork(nn.Module):
    def __init__(self, state_size, fc1_units=128, fc2_units=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)

    def forward(self, states):
        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=device,
        )
        x = F.relu(self.fc1(states))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class PPOKLAgent:
    def __init__(
        self,
        state_size,
        action_size,
        pi_lr=3e-4,
        vf_lr=1e-3,
        value_epochs=2,
        kl_beta=1.0,
        ppo_epochs=5,
        gae_lambda=0.96,
        gamma=0.99,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.value_epochs = value_epochs
        self.kl_beta = kl_beta
        self.ppo_epochs = ppo_epochs
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.last_timeouts = 0.0

        self.pnetwork = PolicyNetwork(state_size, action_size).to(device)
        self.vnetwork = ValueNetwork(state_size).to(device)
        self.policy_optimizer = optim.Adam(
            self.pnetwork.parameters(),
            lr=pi_lr,
        )
        self.value_optimizer = optim.Adam(
            self.vnetwork.parameters(),
            lr=vf_lr,
        )

        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.old_log_probs = []
        self.bootstrap_value = 0.0

    def evaluate(self, env, n_rollouts=50):
        wins = 0
        timeouts = 0

        for _ in range(n_rollouts):
            state, _ = env.reset()
            done = False

            while not done:
                action = self.pnetwork.greedy_action(state)
                state, _, done, info = env.step(action)

            wins += int(info["won"])
            timeouts += int(info.get("timeout", False))

        self.last_timeouts = timeouts / n_rollouts
        return wins / n_rollouts

    def learn(self):
        states = torch.as_tensor(
            np.asarray(self.states),
            dtype=torch.float32,
            device=device,
        )
        actions = torch.as_tensor(
            np.asarray(self.actions),
            dtype=torch.long,
            device=device,
        )
        old_log_probs = torch.stack(self.old_log_probs).reshape(-1).detach()

        with torch.no_grad():
            values = self.vnetwork(states).squeeze(-1)
            advantages = torch.zeros_like(values)
            gae = torch.zeros((), dtype=values.dtype, device=device)
            next_value = torch.as_tensor(
                self.bootstrap_value,
                dtype=values.dtype,
                device=device,
            )

            for index in reversed(range(len(self.rewards))):
                reward = torch.as_tensor(
                    self.rewards[index],
                    dtype=values.dtype,
                    device=device,
                )
                done = torch.as_tensor(
                    self.dones[index],
                    dtype=values.dtype,
                    device=device,
                )
                delta = reward + self.gamma * next_value * (1.0 - done) - values[index]
                gae = delta + self.gamma * self.gae_lambda * (1.0 - done) * gae
                advantages[index] = gae
                next_value = values[index]

            returns = advantages + values

        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

        for _ in range(self.ppo_epochs):
            logits = self.pnetwork(states)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            log_ratio = new_log_probs - old_log_probs
            ratio = torch.exp(log_ratio)
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            policy_loss = -(ratio * advantages).mean() + self.kl_beta * approx_kl

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()

        for _ in range(self.value_epochs):
            values_pred = self.vnetwork(states).squeeze(-1)
            value_loss = F.mse_loss(values_pred, returns)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()

    def train(
        self,
        env,
        eval_env,
        seed,
        total_steps=30000,
        eval_every=1000,
        rollout_steps=200,
        checkpoint_name="best_ppo.npz",
    ):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        log = []
        episode_returns = []
        episode_return = 0.0
        best_eval = -np.inf
        state, _ = env.reset()
        step = 0

        while step < total_steps:
            self.states = []
            self.actions = []
            self.rewards = []
            self.dones = []
            self.old_log_probs = []

            for _ in range(rollout_steps):
                if step >= total_steps:
                    break

                action, log_prob = self.pnetwork.sample(state)
                next_state, reward, done, info = env.step(action)

                self.states.append(state)
                self.actions.append(action)
                self.rewards.append(reward)
                self.dones.append(done)
                self.old_log_probs.append(log_prob.detach())

                episode_return += reward

                state = next_state
                step += 1

                if done:
                    episode_returns.append(episode_return)
                    episode_return = 0.0
                    state, _ = env.reset()

            self.bootstrap_value = 0.0
            if not done:
                with torch.no_grad():
                    next_state_tensor = torch.as_tensor(
                        state,
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0)
                    self.bootstrap_value = self.vnetwork(
                        next_state_tensor
                    ).item()

            self.learn()

            if step % eval_every == 0 or step >= total_steps:
                eval_avg = self.evaluate(eval_env)
                train_avg = (
                    np.mean(episode_returns[-100:])
                    if episode_returns
                    else np.nan
                )
                log.append((step, train_avg, eval_avg))
                print(
                    "Step {}, train {}, eval {:.2f}, timeouts {:.2f}".format(
                        step,
                        "nan" if np.isnan(train_avg) else "{:.2f}".format(train_avg),
                        eval_avg,
                        self.last_timeouts,
                    )
                )

                if eval_avg > best_eval:
                    best_eval = eval_avg
                    torch.save(
                        {
                            "policy_state_dict": self.pnetwork.state_dict(),
                            "value_state_dict": self.vnetwork.state_dict(),
                        },
                        checkpoint_name,
                    )

            if step >= total_steps:
                break

        return np.array(log, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(
        description="PPO with a KL penalty on the boss-fight environment"
    )
    parser.add_argument("--boss", type=str, default="hard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--name", type=str, default="ppo",
                        help="method name used in output file names")
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae_lambda", type=float, default=0.98)
    parser.add_argument("--pi_lr", type=float, default=1e-4)
    parser.add_argument("--vf_lr", type=float, default=3e-4)
    parser.add_argument("--kl_beta", type=float, default=0.1)
    parser.add_argument("--ppo_epochs", type=int, default=5)
    parser.add_argument("--value_epochs", type=int, default=2)
    parser.add_argument("--rollout_steps", type=int, default=200)
    args = parser.parse_args()

    env = BossFightEnv(args.boss, seed=args.seed)
    eval_env = BossFightEnv(args.boss, seed=args.seed + 1000)
    agent = PPOKLAgent(
        state_size=3,
        action_size=3,
        pi_lr=args.pi_lr,
        vf_lr=args.vf_lr,
        value_epochs=args.value_epochs,
        kl_beta=args.kl_beta,
        ppo_epochs=args.ppo_epochs,
        gae_lambda=args.gae_lambda,
        gamma=args.gamma,
    )

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    log = agent.train(
        env,
        eval_env,
        seed=args.seed,
        total_steps=args.steps,
        eval_every=args.eval_every,
        rollout_steps=args.rollout_steps,
        checkpoint_name=(
            "checkpoints/best_{}_{}_seed{}.npz".format(
                args.boss,
                args.name,
                args.seed,
            )
        ),
    )

    np.save(
        "results/logs/log_{}_{}_seed{}.npy".format(
            args.boss,
            args.name,
            args.seed,
        ),
        log,
    )


if __name__ == "__main__":
    main()