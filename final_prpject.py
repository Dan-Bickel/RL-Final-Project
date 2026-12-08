from collections import deque, defaultdict
import os
import pickle
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from pathlib import Path
from boss_env import BossFightEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# ---------------------------------------------------------------------------
# Shared environment utilities
# ---------------------------------------------------------------------------
def reset_env(env, seed=None):
  result = env.reset(seed=seed)
  return result[0] if isinstance(result, tuple) else result

def evaluate(env, policy, n_episodes=100, seed=None):
  wins = 0
  returns = []
  lengths = []
  for i in range(n_episodes):
    episode_seed = None if seed is None else seed + i
    state, _ = env.reset(seed=episode_seed)
    episode_return = 0.0
    episode_length = 0
    done = False
    while not done:
      action = policy(state)
      state, reward, done, info = env.step(action)
      episode_return += reward
      episode_length += 1

    wins += int(info.get("won", False))
    returns.append(episode_return)
    lengths.append(episode_length)

  return {
    "win_rate": wins / n_episodes,
    "mean_return": float(np.mean(returns)),
    "std_return": float(np.std(returns)),
    "mean_length": float(np.mean(lengths)),
  }

def state_key(state):
  player, boss, countdown = np.asarray(state, dtype=np.float32)
  player_bin = int(np.clip(player * 10, 0, 10))
  boss_bin = int(np.clip(boss * 25, 0, 25))
  countdown_bin = int(np.clip(countdown * 20, 0, 20))
  return player_bin, boss_bin, countdown_bin


class TrainingProgress:
  def __init__(self, env, policy, eval_interval, seed, eval_episodes=30):
    self.env = BossFightEnv(
      boss=env.boss_name,
      max_turns=env.max_turns,
      step_reward=env.step_reward,
      seed=seed,
    )
    self.policy = policy
    self.eval_interval = eval_interval
    self.seed = seed
    self.eval_episodes = eval_episodes
    self.next_eval_step = eval_interval
    self.history = {
      "env_steps": [],
      "average_reward": [],
      "std_reward": [],
      "win_rate": [],
    }

  def record_if_due(self, env_steps, force=False):
    if env_steps < self.next_eval_step and not force:
      return
    if self.history["env_steps"] and self.history["env_steps"][-1] == env_steps:
      return

    result = evaluate(
      self.env,
      self.policy,
      n_episodes=self.eval_episodes,
      seed=self.seed + env_steps,
    )
    self.history["env_steps"].append(env_steps)
    self.history["average_reward"].append(result["mean_return"])
    self.history["std_reward"].append(result["std_return"])
    self.history["win_rate"].append(result["win_rate"])
    self.next_eval_step = ((env_steps // self.eval_interval) + 1) * self.eval_interval

  def as_dict(self):
    return {
      key: np.asarray(values)
      for key, values in self.history.items()
    }

  def close(self):
    self.env.close() if hasattr(self.env, "close") else None


def run_timed_method(name, method):
  start_time = time.perf_counter()
  result = method()
  elapsed = time.perf_counter() - start_time
  print("{} completed in {:.2f} seconds ({:.2f} minutes)".format(
    name, elapsed, elapsed / 60.0,
  ))
  return result, elapsed

# ---------------------------------------------------------------------------
# Value Iteration
# ---------------------------------------------------------------------------
class EmpiricalBossModel:
  def __init__(self, n_player_bins=11, n_boss_bins=26, n_countdown_bins=21):
    self.n_player_bins = n_player_bins
    self.n_boss_bins = n_boss_bins
    self.n_countdown_bins = n_countdown_bins
    self.transitions = defaultdict(list)

  def collect(self, env, n_steps=500_000, seed=0):
    rng = np.random.default_rng(seed)
    state, _ = env.reset(seed=seed)
    for _ in range(n_steps):
      action = int(rng.integers(env.action_space.n))
      next_state, reward, done, info = env.step(action)
      s = state_key(state)
      s_next = state_key(next_state)
      terminal = bool(done)
      won = bool(info.get("won", False))
      terminal_reward = float(reward)
      self.transitions[(s, action)].append((s_next, terminal_reward, terminal, won))
      if done:
        state, _ = env.reset()
      else:
        state = next_state

  def value_iteration(self, gamma=0.99, theta=1e-4,max_iterations=500):
    states = [
      (player, boss, countdown)
      for player in range(self.n_player_bins)
      for boss in range(self.n_boss_bins)
      for countdown in range(self.n_countdown_bins)
    ]
    values = {state: 0.0 for state in states}
    policy = {state: 0 for state in states}
    history = []
    for _ in range(max_iterations):
      new_values = values.copy()
      policy_changes = 0
      max_delta = 0.0
      for state in states:
        action_values = []
        for action in range(3):
          transitions = self.transitions.get((state, action), [])
          if not transitions:
            action_values.append(-1.0)
            continue

          action_value = 0.0
          for next_state, reward, terminal, won in transitions:
            continuation = 0.0
            if not terminal:
              continuation = gamma * values[next_state]

            action_value += reward + continuation

          action_value /= len(transitions)
          action_values.append(action_value)

        best_action = int(np.argmax(action_values))
        best_value = action_values[best_action]
        if policy[state] != best_action:
          policy_changes += 1

        policy[state] = best_action
        new_values[state] = best_value
        max_delta = max(max_delta, abs(best_value - values[state]))

      values = new_values
      history.append(max_delta)

      if max_delta < theta:
        break

    return policy, values, history

  def greedy_policy(self, policy):
    def policy_fn(observation):
      key = state_key(observation)
      return policy.get(key, 0)
    return policy_fn

def run_value_iteration(boss="easy", seed=0, total_steps=500_000):
  env = BossFightEnv(boss=boss, max_turns=200, seed=seed)
  model = EmpiricalBossModel()
  model.collect(env, n_steps=total_steps, seed=seed)
  policy, values, history = model.value_iteration(gamma=0.99, theta=1e-4, max_iterations=500,)
  result = evaluate(env, model.greedy_policy(policy), n_episodes=100, seed=seed,)
  env.close() if hasattr(env, "close") else None
  progress = {
    "env_steps": np.asarray([total_steps]),
    "average_reward": np.asarray([result["mean_return"]]),
    "std_reward": np.asarray([result["std_return"]]),
    "win_rate": np.asarray([result["win_rate"]]),
  }
  return policy, values, history, result, progress

# ---------------------------------------------------------------------------
# Tabular Q-Learning
# ---------------------------------------------------------------------------
class TabularQLearningAgent:
  def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_min=0.01, seed=0):
    self.alpha = alpha
    self.gamma = gamma
    self.epsilon = epsilon
    self.epsilon_min = epsilon_min
    self.Q = defaultdict(lambda: np.zeros(3, dtype=np.float32))
    self.rng = np.random.default_rng(seed)

  def select_action(self, state, greedy=False):
    key = state_key(state)
    if not greedy and self.rng.random() < self.epsilon:
      return int(self.rng.integers(3))

    q_values = self.Q[key]
    max_value = np.max(q_values)
    candidates = np.flatnonzero(q_values == max_value)
    return int(self.rng.choice(candidates))

  def update(self, state, action, reward, next_state, done):
    key = state_key(state)
    next_key = state_key(next_state)
    target = float(reward)
    if not done:
      target += self.gamma * float(np.max(self.Q[next_key]))

    td_error = target - self.Q[key][action]
    self.Q[key][action] += self.alpha * td_error

  def greedy_policy(self):
    def policy_fn(state):
      return self.select_action(state, greedy=True)
    return policy_fn

  def train(self, env, total_steps=500_000, eval_interval=25_000, seed=0):
    state, _ = env.reset(seed=seed)
    progress = TrainingProgress(env, self.greedy_policy(), eval_interval, seed,)
    env_steps = 0
    while env_steps < total_steps:
      action = self.select_action(state)
      next_state, reward, done, info = env.step(action)
      self.update(state, action, reward, next_state, done)
      state = next_state
      env_steps += 1
      self.epsilon = max(self.epsilon_min, 1.0 - (env_steps / total_steps) * (1.0 - self.epsilon_min),)

      if done:
        if env_steps < total_steps:
          state, _ = env.reset()

      progress.record_if_due(env_steps)

    progress.record_if_due(total_steps, force=True)
    history = progress.as_dict()
    progress.close()
    return history

# ---------------------------------------------------------------------------
# Neural networks
# ---------------------------------------------------------------------------
class MLPQNetwork(nn.Module):
  def __init__(self, state_size, action_size, hidden_size=128):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(state_size, hidden_size),
      nn.ReLU(),
      nn.Linear(hidden_size, hidden_size),
      nn.ReLU(),
      nn.Linear(hidden_size, action_size),
    )

  def forward(self, states):
    return self.net(states)

class PolicyNetwork(nn.Module):
  def __init__(self, state_size, action_size, hidden_size=128):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(state_size, hidden_size),
      nn.Tanh(),
      nn.Linear(hidden_size, hidden_size),
      nn.Tanh(),
      nn.Linear(hidden_size, action_size),
    )

  def forward(self, states):
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    if states.dim() == 1:
      states = states.unsqueeze(0)
    return self.net(states)

  def action(self, state):
    logits = self.forward(state)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)

  def greedy_action(self, state):
    with torch.no_grad():
      logits = self.forward(state)
      return int(torch.argmax(logits, dim=-1).item())

class ValueNetwork(nn.Module):
  def __init__(self, state_size, hidden_size=128):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(state_size, hidden_size),
      nn.Tanh(),
      nn.Linear(hidden_size, hidden_size),
      nn.Tanh(),
      nn.Linear(hidden_size, 1),
    )

  def forward(self, states):
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    if states.dim() == 1:
      states = states.unsqueeze(0)
    return self.net(states).squeeze(-1)

# ---------------------------------------------------------------------------
# PPO-KL
# ---------------------------------------------------------------------------
class PPOKLAgent:
  def __init__(
    self,
    state_size=3,
    action_size=3,
    pi_lr=3e-4,
    vf_lr=1e-3,
    kl_beta=0.2,
    ppo_epochs=5,
    value_epochs=5,
    gae_lambda=0.95,
    gamma=0.99,
    seed=0,
  ):
    seed_everything(seed)
    self.action_size = action_size
    self.gamma = gamma
    self.kl_beta = kl_beta
    self.ppo_epochs = ppo_epochs
    self.value_epochs = value_epochs
    self.gae_lambda = gae_lambda
    self.target_kl = 0.01
    self.policy = PolicyNetwork(state_size, action_size).to(device)
    self.value = ValueNetwork(state_size).to(device)
    self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=pi_lr)
    self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=vf_lr)

  def collect_rollout(self, env, state, rollout_length):
    states = []
    actions = []
    rewards = []
    dones = []
    old_log_probs = []
    done = False
    for _ in range(rollout_length):
      states.append(np.asarray(state, dtype=np.float32))
      state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
      with torch.no_grad():
        logits = self.policy(state_t)
        dist = Categorical(logits=logits)
        action_tensor = dist.sample()
        action = int(action_tensor.item())
        log_prob = dist.log_prob(action_tensor)
        
      next_state, reward, done, info = env.step(action)
      actions.append(action)
      rewards.append(float(reward))
      dones.append(float(done))
      old_log_probs.append(float(log_prob.item()))
      if done:
        state, _ = env.reset()
      else:
        state = next_state
          
    return (
        states,
        actions,
        rewards,
        dones,
        old_log_probs,
        state,
        done,
    )

  def learn(self, states, actions, rewards, dones, old_log_probs, final_state, rollout_done):
    states_t = torch.as_tensor(
      np.asarray(states, dtype=np.float32),
      dtype=torch.float32,
      device=device,
    )
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device)
    old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=device)
    with torch.no_grad():
      values = self.value(states_t)
      bootstrap_value = 0.0
      if not rollout_done:
        bootstrap_value = float(self.value(final_state).item())
      
      advantages = torch.zeros_like(rewards_t)
      gae = 0.0
      next_value = bootstrap_value
      for t in reversed(range(len(rewards))):
        delta = (rewards_t[t] + self.gamma * next_value * (1.0 - dones_t[t]) - values[t])
        gae = (delta + self.gamma * self.gae_lambda * (1.0 - dones_t[t]) * gae)
        advantages[t] = gae
        next_value = values[t]
      
      returns = advantages + values
      advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    
    final_kl = 0.0
    for _ in range(self.ppo_epochs):
      logits = self.policy(states_t)
      dist = Categorical(logits=logits)
      new_log_probs = dist.log_prob(actions_t)
      entropy = dist.entropy().mean()
      
      log_ratio = new_log_probs - old_log_probs_t
      ratio = torch.exp(log_ratio)
      approx_kl = torch.mean((ratio - 1.0) - log_ratio)
      final_kl = float(approx_kl.item())
      policy_loss = (-(ratio * advantages).mean() + self.kl_beta * approx_kl - 0.01 * entropy)
      self.policy_optimizer.zero_grad()
      policy_loss.backward()
      nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
      self.policy_optimizer.step()
      if final_kl > 1.5 * self.target_kl:
        break
    
    if final_kl > 1.5 * self.target_kl:
      self.kl_beta = min(10.0, self.kl_beta * 1.5)
    elif final_kl < 0.5 * self.target_kl:
      self.kl_beta = max(0.01, self.kl_beta / 1.5)
    
    for _ in range(self.value_epochs):
      value_predictions = self.value(states_t)
      value_loss = F.mse_loss(value_predictions, returns)
      self.value_optimizer.zero_grad()
      value_loss.backward()
      nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)
      self.value_optimizer.step()

  def train(
    self,
    env,
    total_steps=500_000,
    rollout_length=512,
    eval_interval=25_000,
    seed=0,
  ):
    seed_everything(seed)
    state, _ = env.reset(seed=seed)
    progress = TrainingProgress(
      env, self.policy.greedy_action, eval_interval, seed,
    )
    env_steps = 0
    while env_steps < total_steps:
      batch_length = min(rollout_length, total_steps - env_steps)
      (
        states,
        actions,
        rewards,
        dones,
        old_log_probs,
        final_state,
        rollout_done,
      ) = self.collect_rollout(env, state, batch_length)
      state = final_state
      env_steps += batch_length
      self.learn(states, actions, rewards, dones, old_log_probs, final_state, rollout_done,)
      progress.record_if_due(env_steps)

    progress.record_if_due(total_steps, force=True)
    history = progress.as_dict()
    progress.close()
    return history

# ---------------------------------------------------------------------------
# Standard Double DQN
# ---------------------------------------------------------------------------
class ReplayBuffer:
  def __init__(self, capacity=50_000):
    self.buffer = deque(maxlen=capacity)

  def __len__(self):
    return len(self.buffer)

  def add(self, state, action, reward, next_state, done):
    self.buffer.append((np.asarray(state, dtype=np.float32), int(action), float(reward), np.asarray(next_state, dtype=np.float32), float(done),))

  def sample(self, batch_size):
    indices = np.random.randint(len(self.buffer), size=batch_size)
    batch = [self.buffer[index] for index in indices]
    states, actions, rewards, next_states, dones = zip(*batch)
    return (
      torch.as_tensor(states, dtype=torch.float32, device=device),
      torch.as_tensor(actions, dtype=torch.long, device=device),
      torch.as_tensor(rewards, dtype=torch.float32, device=device),
      torch.as_tensor(next_states, dtype=torch.float32, device=device),
      torch.as_tensor(dones, dtype=torch.float32, device=device),
    )

class DDQNAgent:
  def __init__(
    self,
    state_size=3,
    action_size=3,
    hidden_size=128,
    lr=1e-3,
    gamma=0.99,
    buffer_capacity=50_000,
    batch_size=128,
    target_update=500,
    update_every=4,
    seed=0,
  ):
    seed_everything(seed)
    self.action_size = action_size
    self.gamma = gamma
    self.batch_size = batch_size
    self.target_update = target_update
    self.update_every = update_every
    self.steps = 0
    self.epsilon = 1.0
    self.epsilon_min = 0.02
    self.online = MLPQNetwork(state_size, action_size, hidden_size).to(device)
    self.target = MLPQNetwork(state_size, action_size, hidden_size).to(device)
    self.target.load_state_dict(self.online.state_dict())
    self.target.eval()
    self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
    self.buffer = ReplayBuffer(buffer_capacity)

  def select_action(self, state, greedy=False):
    if not greedy and random.random() < self.epsilon:
      return random.randrange(self.action_size)

    state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
      q_values = self.online(state_t)

    return int(torch.argmax(q_values, dim=-1).item())

  def greedy_action(self, state):
    return self.select_action(state, greedy=True)

  def learn(self):
    if len(self.buffer) < self.batch_size:
      return None

    states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
    with torch.no_grad():
      next_actions = self.online(next_states).argmax(dim=-1, keepdim=True)
      next_q = self.target(next_states).gather(1, next_actions).squeeze(-1)
      targets = rewards + self.gamma * next_q * (1.0 - dones)

    predicted = self.online(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
    loss = F.smooth_l1_loss(predicted, targets)
    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
    self.optimizer.step()
    self.steps += 1
    if self.steps % self.target_update == 0:
      self.target.load_state_dict(self.online.state_dict())

    return float(loss.item())

  def train(
    self,
    env,
    total_steps=500_000,
    start_training=1000,
    eval_interval=25_000,
    seed=0,
  ):
    seed_everything(seed)
    state, _ = env.reset(seed=seed)
    progress = TrainingProgress(
      env, self.greedy_action, eval_interval, seed,
    )
    env_steps = 0
    while env_steps < total_steps:
      action = self.select_action(state)
      next_state, reward, done, info = env.step(action)
      self.buffer.add(state, action, reward, next_state, done,)
      state = next_state
      env_steps += 1

      if len(self.buffer) >= start_training and env_steps % self.update_every == 0:
        self.learn()

      self.epsilon = max(
        self.epsilon_min,
        1.0 - (env_steps / total_steps) * (1.0 - self.epsilon_min),
      )

      if done and env_steps < total_steps:
        state, _ = env.reset()

      progress.record_if_due(env_steps)

    progress.record_if_due(total_steps, force=True)
    history = progress.as_dict()
    progress.close()
    return history


# ---------------------------------------------------------------------------
# Behavior Cloning
# ---------------------------------------------------------------------------
def heuristic_expert_policy(state):
  player_hp, boss_hp, countdown_ratio = np.asarray(state)
  countdown_is_zero = countdown_ratio * 20 < 0.5
  if player_hp < 0.35:
    return 2
  if countdown_is_zero:
    return 1
  return 0

def generate_expert_data(env, n_steps=500_000, seed=0,):
  rng = np.random.default_rng(seed)
  observations = []
  actions = []
  state, _ = env.reset(seed=seed)
  for _ in range(n_steps):
    action = heuristic_expert_policy(state)
    if rng.random() < 0.05:
      action = int(rng.integers(3))

    observations.append(np.asarray(state, dtype=np.float32))
    actions.append(action)
    state, reward, done, info = env.step(action)
    if done:
      state, _ = env.reset()
  
  return {
      "observations": np.asarray(observations, dtype=np.float32),
      "actions": np.asarray(actions, dtype=np.int64),
  }

class BCAgent:
  def __init__(
    self,
    state_size=3,
    action_size=3,
    hidden_size=128,
    lr=1e-3,
    batch_size=128,
    seed=0,
  ):
    seed_everything(seed)
    self.batch_size = batch_size
    self.policy = PolicyNetwork(state_size, action_size, hidden_size).to(device)
    self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

  def load_expert_data(self, expert_file_or_dict):
    if isinstance(expert_file_or_dict, dict):
      data = expert_file_or_dict
    else:
      with open(expert_file_or_dict, "rb") as f:
        data = pickle.load(f)

    self.states = np.asarray(data["observations"], dtype=np.float32)
    self.actions = np.asarray(data["actions"], dtype=np.int64)

  def learn_epoch(self, states=None, actions=None):
    if states is None:
      states = self.states
    if actions is None:
      actions = self.actions
    n = len(states)
    indices = np.random.permutation(n)
    losses = []
    for start in range(0, n, self.batch_size):
      batch_indices = indices[start:start + self.batch_size]
      batch_states = torch.as_tensor(states[batch_indices], dtype=torch.float32, device=device,)
      batch_actions = torch.as_tensor(actions[batch_indices], dtype=torch.long, device=device,)
      logits = self.policy(batch_states)
      loss = F.cross_entropy(logits, batch_actions)
      self.optimizer.zero_grad()
      loss.backward()
      self.optimizer.step()
      losses.append(float(loss.item()))

    return float(np.mean(losses))

  def train(
    self,
    env,
    expert_data,
    total_steps=500_000,
    eval_interval=25_000,
    seed=0,
  ):
    observations = np.asarray(expert_data["observations"], dtype=np.float32)
    expert_actions = np.asarray(expert_data["actions"], dtype=np.int64)
    if len(observations) != total_steps or len(expert_actions) != total_steps:
      raise ValueError("Expert data must contain exactly total_steps transitions")

    progress = TrainingProgress(
      env, self.greedy_action, eval_interval, seed,
    )
    losses = []
    for end in range(eval_interval, total_steps + eval_interval, eval_interval):
      end = min(end, total_steps)
      start = max(0, end - eval_interval)
      loss = self.learn_epoch(
        observations[start:end],
        expert_actions[start:end],
      )
      losses.append(loss)
      progress.record_if_due(end, force=True)

    history = progress.as_dict()
    history["training_loss"] = np.asarray(losses)
    progress.close()
    return history

  def greedy_action(self, state):
    return self.policy.greedy_action(state)

  def save(self, filename):
    torch.save(self.policy.state_dict(), filename)

  def load(self, filename):
    self.policy.load_state_dict(torch.load(filename, map_location=device))

# ---------------------------------------------------------------------------
# DDQN with expert demonstrations and prioritized replay
# ---------------------------------------------------------------------------
class SumTree:
  def __init__(self, capacity):
    self.capacity = capacity
    self.tree = np.zeros(2 * capacity, dtype=np.float64)
    self.data = np.zeros(capacity, dtype=object)
    self.next_index = 0
    self.size = 0

  def __len__(self):
    return self.size

  def _propagate(self, index, change):
    parent = index // 2
    while parent:
      self.tree[parent] += change
      parent //= 2

  def _retrieve(self, index, target):
    left = 2 * index
    right = left + 1

    if left >= len(self.tree):
      return index

    if target <= self.tree[left]:
      return self._retrieve(left, target)
    
    return self._retrieve(right, target - self.tree[left])

  def total_priority(self):
    return float(self.tree[1])

  def add(self, priority, data):
    index = self.next_index
    tree_index = index + self.capacity
    old_value = self.tree[tree_index]
    self.data[index] = data
    self.tree[tree_index] = priority
    self._propagate(tree_index, priority - old_value,)
    self.next_index = (self.next_index + 1) % self.capacity
    self.size = min(self.size + 1, self.capacity)

  def update(self, data_index, priority):
    tree_index = data_index + self.capacity
    old_value = self.tree[tree_index]
    self.tree[tree_index] = priority
    self._propagate(tree_index, priority - old_value,)

  def get(self, target):
    tree_index = self._retrieve(1, target)
    data_index = tree_index - self.capacity
    priority = self.tree[tree_index]
    data = self.data[data_index]
    return data_index, priority, data

class PrioritizedReplayBuffer:
  def __init__(
    self,
    capacity=50_000,
    alpha=0.6,
    beta=0.4,
    beta_growth=1.00005,
    epsilon=1e-5,
  ):
    self.tree = SumTree(capacity)
    self.capacity = capacity
    self.alpha = alpha
    self.beta = beta
    self.beta_growth = beta_growth
    self.epsilon = epsilon
    self.max_priority = 1.0

  def __len__(self):
    return len(self.tree)

  def add(self, state, action, reward, next_state, done, expert=False):
    transition = (np.asarray(state, dtype=np.float32), int(action), float(reward), np.asarray(next_state, dtype=np.float32), float(done), bool(expert),)
    priority = self.max_priority
    self.tree.add(priority ** self.alpha, transition,)

  def add_expert_batch(self, observations, actions):
    for state, action in zip(observations, actions):
      self.add(state, int(action), 0.0, state, True, expert=True,)

  def sample(self, batch_size):
    if len(self.tree) == 0:
      raise ValueError("Cannot sample an empty replay buffer")
    
    batch = []
    priorities = []
    data_indices = []
    total = self.tree.total_priority()
    segment = total / batch_size
    for i in range(batch_size):
      low = segment * i
      high = segment * (i + 1)
      target = random.uniform(low, high)
      data_index, priority, transition = self.tree.get(target)
      data_indices.append(data_index)
      priorities.append(priority)
      batch.append(transition)
    
    sampling_probabilities = np.asarray(priorities, dtype=np.float64,) / max(total, 1e-12)
    weights = (len(self.tree) * sampling_probabilities) ** (-self.beta)
    weights /= np.max(weights)
    self.beta = min(1.0, self.beta * self.beta_growth,)
    states, actions, rewards, next_states, dones, expert_flags = zip(*batch)
    return (
      torch.as_tensor(states, dtype=torch.float32, device=device),
      torch.as_tensor(actions, dtype=torch.long, device=device),
      torch.as_tensor(rewards, dtype=torch.float32, device=device),
      torch.as_tensor(next_states, dtype=torch.float32, device=device),
      torch.as_tensor(dones, dtype=torch.float32, device=device),
      torch.as_tensor(expert_flags, dtype=torch.float32, device=device),
      torch.as_tensor(weights, dtype=torch.float32, device=device),
      data_indices,
    )

  def update_priorities(self, data_indices, td_errors):
    for data_index, td_error in zip(data_indices,td_errors,):
      priority = (float(abs(td_error.item())) + self.epsilon) ** self.alpha
      self.tree.update(data_index, priority)
      self.max_priority = max(self.max_priority, priority,)


class ExpertDDQNAgent:
  def __init__(
    self,
    state_size=3,
    action_size=3,
    hidden_size=128,
    lr=1e-3,
    gamma=0.99,
    batch_size=128,
    target_update=500,
    update_every=4,
    expert_loss_weight=0.25,
    seed=0,
  ):
    seed_everything(seed)
    self.action_size = action_size
    self.gamma = gamma
    self.batch_size = batch_size
    self.target_update = target_update
    self.update_every = update_every
    self.expert_loss_weight = expert_loss_weight
    self.steps = 0
    self.epsilon = 1.0
    self.epsilon_min = 0.02
    self.online = MLPQNetwork(state_size, action_size, hidden_size).to(device)
    self.target = MLPQNetwork(state_size, action_size, hidden_size).to(device)
    self.target.load_state_dict(self.online.state_dict())
    self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
    self.buffer = PrioritizedReplayBuffer()

  def add_expert_data(self, expert_data):
    observations = expert_data["observations"]
    actions = expert_data["actions"]
    self.buffer.add_expert_batch(observations, actions)

  def select_action(self, state, greedy=False):
    if not greedy and random.random() < self.epsilon:
      return random.randrange(self.action_size)

    state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
      q_values = self.online(state_t)

    return int(torch.argmax(q_values, dim=-1).item())

  def greedy_action(self, state):
    return self.select_action(state, greedy=True)

  def learn(self):
    if len(self.buffer) < self.batch_size:
      return None
    
    (states, actions, rewards, next_states, dones, expert_flags, importance_weights, data_indices,) = self.buffer.sample(self.batch_size)
    with torch.no_grad():
      next_actions = self.online(next_states).argmax(dim=-1, keepdim=True)
      next_q = self.target(next_states).gather(1, next_actions).squeeze(-1)
      targets = rewards + self.gamma * next_q * (1.0 - dones)
    
    predicted_all = self.online(states)
    predicted = predicted_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    td_errors = predicted - targets
    bellman_loss = (td_errors.square() * importance_weights).mean()
    expert_mask = expert_flags > 0.5
    if torch.any(expert_mask):
      expert_actions = actions[expert_mask]
      expert_logits = predicted_all[expert_mask]
      expert_loss = F.cross_entropy(expert_logits, expert_actions,)
    else:
      expert_loss = torch.zeros((), dtype=torch.float32, device=device,)
    
    loss = (bellman_loss + self.expert_loss_weight * expert_loss)
    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
    self.optimizer.step()
    self.buffer.update_priorities(data_indices, td_errors.detach(),)
    self.steps += 1
    if self.steps % self.target_update == 0:
      self.target.load_state_dict(self.online.state_dict())
    
    return float(loss.item())

  def train(
    self,
    env,
    expert_data,
    total_steps=500_000,
    eval_interval=25_000,
    seed=0,
  ):
    seed_everything(seed)
    self.add_expert_data(expert_data)
    state, _ = env.reset(seed=seed)
    progress = TrainingProgress(
      env, self.greedy_action, eval_interval, seed,
    )
    env_steps = 0
    while env_steps < total_steps:
      action = self.select_action(state)
      next_state, reward, done, info = env.step(action)
      self.buffer.add(state, action, reward, next_state, done, expert=False,)
      state = next_state
      env_steps += 1
      if env_steps % self.update_every == 0:
        self.learn()

      self.epsilon = max(
        self.epsilon_min,
        1.0 - (env_steps / total_steps) * (1.0 - self.epsilon_min),
      )

      if done and env_steps < total_steps:
        state, _ = env.reset()

      progress.record_if_due(env_steps)

    progress.record_if_due(total_steps, force=True)
    history = progress.as_dict()
    progress.close()
    return history

# ---------------------------------------------------------------------------
# Training and graph generation
# ---------------------------------------------------------------------------
def plot_results(histories):
  output_dir = Path(__file__).resolve().parent / "plots"
  output_dir.mkdir(parents=True, exist_ok=True)

  def save_figure(fig, filename):
    output_file = output_dir / filename
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to:", output_file)

  fig, ax = plt.subplots(figsize=(10, 6))
  for name, history in histories.items():
    ax.plot(
      history["env_steps"],
      history["average_reward"],
      marker=".",
      label=name,
    )
  ax.set_title("Average Evaluation Reward During Training")
  ax.set_xlabel("Environment Steps")
  ax.set_ylabel("Average Episode Reward")
  ax.grid(True, alpha=0.3)
  ax.legend()
  save_figure(fig, "average_reward_comparison.png")

  for name, history in histories.items():
    filename = name.lower().replace(" ", "_").replace("+", "plus")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
      history["env_steps"],
      history["average_reward"],
      marker=".",
      label="Mean evaluation reward",
    )
    ax.fill_between(
      history["env_steps"],
      history["average_reward"] - history["std_reward"],
      history["average_reward"] + history["std_reward"],
      alpha=0.2,
      label="±1 standard deviation",
    )
    ax.set_title("{}: Evaluation Reward".format(name))
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Episode Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, "{}_reward_mean_std.png".format(filename))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
      history["env_steps"],
      history["win_rate"],
      marker=".",
    )
    ax.set_title("{}: Win Rate".format(name))
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Win Rate")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    save_figure(fig, "{}_win_rate.png".format(filename))

  print("\nFinal evaluation win rates:")
  for name, history in histories.items():
    print("{}: {:.3f}".format(name, history["win_rate"][-1]))

if __name__ == "__main__":
  TOTAL_STEPS = 500_000
  EVAL_INTERVAL = 25_000
  boss_name = "hard"
  seed = 42
  seed_everything(seed)
  env = BossFightEnv(boss=boss_name, max_turns=200, step_reward=0.0, seed=seed,)

  method_times = {}
  histories = {}

  print("\nRunning Value Iteration...")
  _, method_times["Value Iteration"] = run_timed_method(
    "Value Iteration",
    lambda: run_value_iteration(
      boss=boss_name,
      seed=seed,
      total_steps=TOTAL_STEPS,
    ),
  )
  print("\nRunning Tabular Q-Learning...")
  q_agent = TabularQLearningAgent(seed=seed)
  histories["Q-Learning"], method_times["Q-Learning"] = run_timed_method(
    "Q-Learning",
    lambda: q_agent.train(
      env,
      total_steps=TOTAL_STEPS,
      eval_interval=EVAL_INTERVAL,
      seed=seed,
    ),
  )

  print("\nRunning PPO-KL...")
  ppo_agent = PPOKLAgent(seed=seed)
  histories["PPO-KL"], method_times["PPO-KL"] = run_timed_method(
    "PPO-KL",
    lambda: ppo_agent.train(
      env,
      total_steps=TOTAL_STEPS,
      rollout_length=512,
      eval_interval=EVAL_INTERVAL,
      seed=seed,
    ),
  )

  print("\nRunning DDQN...")
  ddqn_agent = DDQNAgent(seed=seed)
  histories["DDQN"], method_times["DDQN"] = run_timed_method(
    "DDQN",
    lambda: ddqn_agent.train(
      env,
      total_steps=TOTAL_STEPS,
      start_training=1000,
      eval_interval=EVAL_INTERVAL,
      seed=seed,
    ),
  )

  print("\nGenerating Expert Demonstrations...")
  expert_data, expert_data_time = run_timed_method(
    "Expert demonstration collection",
    lambda: generate_expert_data(
      env,
      n_steps=TOTAL_STEPS,
      seed=seed,
    ),
  )

  print("\nRunning Behavior Cloning...")
  bc_agent = BCAgent(seed=seed)
  histories["Behavior Cloning"], method_times["Behavior Cloning"] = run_timed_method(
    "Behavior Cloning",
    lambda: bc_agent.train(
      env,
      expert_data,
      total_steps=TOTAL_STEPS,
      eval_interval=EVAL_INTERVAL,
      seed=seed,
    ),
  )

  print("\nRunning DDQN with Expert Data and PER...")
  expert_ddqn_agent = ExpertDDQNAgent(seed=seed)
  histories["DDQN + Expert + PER"], method_times["DDQN + Expert + PER"] = run_timed_method(
    "DDQN + Expert + PER",
    lambda: expert_ddqn_agent.train(
      env,
      expert_data=expert_data,
      total_steps=TOTAL_STEPS,
      eval_interval=EVAL_INTERVAL,
      seed=seed,
    ),
  )

  env.close() if hasattr(env, "close") else None
  print("\nTraining time summary:")
  for name, elapsed in method_times.items():
    print("{:<24s} {:.2f} seconds".format(name, elapsed))
  print("Expert demonstrations    {:.2f} seconds (shared dataset)".format(
    expert_data_time,
  ))
  plot_results(histories)