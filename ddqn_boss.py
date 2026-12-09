import os
import numpy as np
from boss_env import BossFightEnv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)

def save_checkpoint(model, filename):
    """
    Saves a model to a file

    Parameters
    ----------
    model: your Q network
    filename: the name of the checkpoint file
    """
    torch.save(model.state_dict(), filename)


# Some code has been reused from the notes

class ReplayBuffer:

    def __init__(self, capacity):

        self.memory = deque(maxlen=capacity)


    def add(self, state, action, reward, next_state, done):

        self.memory.append((state, action, reward, next_state, float(done)))


    def sample(self, batch_size):

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

        return states, actions, rewards, next_states, dones


    def __len__(self):

        return len(self.memory)


class PrioritizedReplayBuffer:
    """Replay buffer that samples by priority. Demo transitions get a priority bonus and are never overwritten."""

    def __init__(self, capacity, state_size, alpha=0.6, demo_bonus=1.0, priority_eps=1e-3):

        self.capacity = capacity
        self.alpha = alpha
        self.demo_bonus = demo_bonus
        self.priority_eps = priority_eps
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.is_demo = np.zeros(capacity, dtype=bool)
        self.size = 0
        self.pos = 0
        self.n_demo = 0
        self.max_priority = 1.0


    def add(self, state, action, reward, next_state, done, demo=False):

        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.is_demo[i] = demo
        self.priorities[i] = self.max_priority + (self.demo_bonus if demo else 0.0)

        if demo:
            self.n_demo += 1

        self.pos += 1

        if self.pos >= self.capacity:
            self.pos = self.n_demo

        self.size = max(self.size, self.pos)


    def sample(self, batch_size, beta):

        scaled = self.priorities[:self.size] ** self.alpha
        probs = scaled / scaled.sum()
        idx = np.random.choice(self.size, batch_size, p=probs)

        weights = (self.size * probs[idx]) ** (-beta)
        weights = weights / weights.max()

        states = torch.tensor(self.states[idx], dtype=torch.float32, device=device)
        actions = torch.tensor(self.actions[idx], dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor(self.rewards[idx], dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(self.next_states[idx], dtype=torch.float32, device=device)
        dones = torch.tensor(self.dones[idx], dtype=torch.float32, device=device).unsqueeze(1)
        weights = torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(1)

        return states, actions, rewards, next_states, dones, idx, weights


    def update_priorities(self, idx, td_errors):

        new = np.abs(td_errors) + self.priority_eps
        self.max_priority = max(self.max_priority, float(new.max()))
        self.priorities[idx] = new + self.demo_bonus * self.is_demo[idx]


    def __len__(self):

        return self.size


class QNetwork(nn.Module):

    def __init__(self, s_size, a_size, fc1_units=128, fc2_units=128):

        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, a_size)


    def forward(self, state):

        x = state

        if not isinstance(x, torch.Tensor):

            x = torch.tensor(x, device=device, dtype=torch.float32)
            x = x.unsqueeze(0)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class DuelingQNetwork(nn.Module):

    def __init__(self, s_size, a_size, fc1_units=128, fc2_units=128):
        super(DuelingQNetwork, self).__init__()
        self.fc1 = nn.Linear(s_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.value = nn.Linear(fc2_units, 1)
        self.adv = nn.Linear(fc2_units, a_size)

    def forward(self, state):
        x = state
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, device=device, dtype=torch.float32)
            x = x.unsqueeze(0)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        v, a = self.value(x), self.adv(x)
        return v + (a - a.mean(1, keepdim=True))


class DQNAgent():

    def __init__(self, state_size, action_size, batch_size=64, lr=1e-3,
                 gamma=0.99, target_update_freq=1000, buffer_capacity=50000,
                 double=False, dueling=False, prioritized=False, alpha=0.6,
                 beta_start=0.4, demo_bonus=1.0, margin=0.0, margin_size=0.8):

        self.state_size = state_size
        self.action_size = action_size
        self.batch_size = batch_size
        self.lr = lr
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.double = double
        self.memory = ReplayBuffer(buffer_capacity)
        Net = DuelingQNetwork if dueling else QNetwork
        self.qnetwork = Net(state_size, action_size).to(device)
        self.target_network = Net(state_size, action_size).to(device)
        self.target_network.load_state_dict(self.qnetwork.state_dict())
        self.optimizer = optim.RMSprop(self.qnetwork.parameters(), lr=self.lr)
        self.prioritized = prioritized
        self.beta_start = beta_start
        self.beta = beta_start
        self.margin = margin
        self.margin_size = margin_size

        if prioritized:
            self.memory = PrioritizedReplayBuffer(buffer_capacity, state_size, alpha=alpha, demo_bonus=demo_bonus)

        else:
            self.memory = ReplayBuffer(buffer_capacity)


    def epsilon_greedy_action(self, state, eps):

        with torch.no_grad():
            q_values = self.qnetwork(state).cpu().data.numpy().squeeze()

        if np.random.rand() > eps:
            action = np.argmax(q_values)

        else:
            action = np.random.randint(len(q_values))

        return action


    def greedy_action(self, state):

        with torch.no_grad():
            q_values = self.qnetwork(state).cpu().data.numpy().squeeze()

        return np.argmax(q_values)


    def update_target(self):

        self.target_network.load_state_dict(self.qnetwork.state_dict())


    def evaluate(self, env, n_rollouts=50):
        """Play greedy games and return the fraction of games won."""
        wins = 0
        timeouts = 0

        for _ in range(n_rollouts):

            state, _ = env.reset()
            done = False

            while not done:

                action = self.greedy_action(state)
                state, reward, done, info = env.step(action)

            wins += info["won"]
            timeouts += info.get("timeout", False)

        self.last_timeouts = timeouts / n_rollouts

        return wins / n_rollouts


    def train(self, env, eval_env, seed, total_steps=200000, eval_every=5000,
              eps_start=1.0, eps_end=0.05, eps_decay_steps=50000,
              learn_every=1, checkpoint_name="best_q1.pt"):

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        episode_returns = []
        log = []
        best_eval = -np.inf
        state, _ = env.reset()
        ep_return = 0.0

        for step in range(1, total_steps + 1):

            eps = max(eps_end, eps_start - (eps_start - eps_end) * step / eps_decay_steps)
            self.beta = self.beta_start + (1.0 - self.beta_start) * step / total_steps
            action = self.epsilon_greedy_action(state, eps)
            next_state, reward, done, _ = env.step(action)
            self.memory.add(state, action, reward, next_state, done)
            state = next_state
            ep_return += reward

            if done:

                episode_returns.append(ep_return)
                ep_return = 0.0
                state, _ = env.reset()

            if step % learn_every == 0:
                self.learn()

            if step % self.target_update_freq == 0:
                self.update_target()

            if step % eval_every == 0:

                eval_avg = self.evaluate(eval_env)
                train_avg = np.mean(episode_returns[-100:]) if episode_returns else np.nan
                log.append((step, train_avg, eval_avg))
                print(f"Step {step}, eps {eps:.2f}, train {train_avg:.2f}, eval {eval_avg:.2f}, timeouts {self.last_timeouts:.2f}")

                if eval_avg > best_eval:

                    best_eval = eval_avg
                    save_checkpoint(self.qnetwork, checkpoint_name)

        return np.array(log)


    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        if self.prioritized:
            states, actions, rewards, next_states, dones, idx, weights = self.memory.sample(self.batch_size, self.beta)

        else:
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        if self.double:

            best_actions = self.qnetwork(next_states).argmax(1, keepdim=True)
            q_max_next_states = self.target_network(next_states).gather(1, best_actions).detach()

        else:

            q_next_states = self.target_network(next_states).detach()
            q_max_next_states = q_next_states.max(1)[0].unsqueeze(1)

        q_targets = rewards + (self.gamma * q_max_next_states * (1 - dones))
        q_all = self.qnetwork(states)
        q_predicted = q_all.gather(1, actions)
        td_errors = q_targets - q_predicted

        if self.prioritized:
            loss = (weights * td_errors.pow(2)).mean()

        else:
            loss = F.mse_loss(q_predicted, q_targets)

        if self.margin > 0:

            is_demo = torch.tensor(self.memory.is_demo[idx], dtype=torch.float32, device=device)
            margins = torch.full_like(q_all, self.margin_size)
            margins.scatter_(1, actions, 0.0)
            expert_loss = (q_all + margins).max(1)[0] - q_predicted.squeeze(1)
            loss = loss + self.margin * (expert_loss * is_demo).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.prioritized:
            self.memory.update_priorities(idx, td_errors.detach().cpu().numpy().squeeze(1))


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--boss", type=str, default="hard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--demos", type=str, default=None, help="path to a demo .npz file")
    parser.add_argument("--name", type=str, default="ddqn", help="method name used in the output file names")
    parser.add_argument("--prioritized", action="store_true", help="use prioritized replay")
    parser.add_argument("--margin", type=float, default=0.0, help="weight of the margin loss on demos (needs --prioritized)")
    args = parser.parse_args()
    assert args.margin == 0 or args.prioritized, "--margin needs --prioritized"

    env = BossFightEnv(args.boss, seed=args.seed)
    eval_env = BossFightEnv(args.boss, seed=args.seed + 1000)
    agent = DQNAgent(3, 3, double=True, dueling=True, target_update_freq=500,
                     prioritized=args.prioritized, margin=args.margin)

    if args.demos:
        d = np.load(args.demos)
        for s, a, r, s2, done in zip(d["states"], d["actions"], d["rewards"],
                                     d["next_states"], d["dones"]):
            if args.prioritized:
                agent.memory.add(s, a, r, s2, done, demo=True)

            else:
                agent.memory.add(s, a, r, s2, done)

        print("Loaded demos: replay buffer now holds {} transitions".format(len(agent.memory)))

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log = agent.train(env, eval_env, seed=args.seed, total_steps=args.steps,
                      eval_every=args.eval_every, eps_decay_steps=args.steps // 2,
                      learn_every=1,
                      checkpoint_name=f"checkpoints/best_{args.boss}_{args.name}_seed{args.seed}.pt")

    np.save(f"results/logs/log_{args.boss}_{args.name}_seed{args.seed}.npy", log)
