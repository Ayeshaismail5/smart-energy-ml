"""DQN agent + training loop (Member 3).

Run from the repo root:
    python -m src.dqn_agent

Uses Member 2's HouseholdEnv (src/env.py). Train on split="train",
select the best checkpoint on split="val". Test is touched only in src/evaluate.py.
"""
import csv
import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src import config
from src.env import HouseholdEnv, evaluate_policy

MODEL_PATH = "results/dqn_model.pt"
LOG_PATH = "results/metrics/dqn_training_log.csv"

# Must match between training and evaluation (see evaluate.py)
INCLUDE_DELAY_IN_STATE = True


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.as_tensor(np.array(s), dtype=torch.float32),
            torch.as_tensor(a, dtype=torch.int64).unsqueeze(1),
            torch.as_tensor(r, dtype=torch.float32).unsqueeze(1),
            torch.as_tensor(np.array(s2), dtype=torch.float32),
            torch.as_tensor(d, dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, state_dim, n_actions=2, lr=1e-3, gamma=0.99,
                 batch_size=64, buffer_size=50_000, target_update=200):
        self.state_dim, self.n_actions = state_dim, n_actions
        self.gamma, self.batch_size, self.target_update = gamma, batch_size, target_update
        self.q = QNetwork(state_dim, n_actions)
        self.q_target = QNetwork(state_dim, n_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.learn_steps = 0

    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return int(self.q(s).argmax(dim=1).item())

    def policy(self, obs):
        """Greedy policy, for evaluate_policy / evaluation."""
        return self.act(obs, epsilon=0.0)

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        q_sa = self.q(s).gather(1, a)
        with torch.no_grad():
            target = r + self.gamma * (1.0 - d) * self.q_target(s2).max(dim=1, keepdim=True)[0]
        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return loss.item()

    def save(self, path=MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"state_dict": self.q.state_dict(),
                    "state_dim": self.state_dim,
                    "n_actions": self.n_actions}, path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(int(ckpt["state_dim"]), int(ckpt["n_actions"]))
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.q_target.load_state_dict(ckpt["state_dict"])
        return agent


def make_env(split):
    return HouseholdEnv(split=split, include_delay_in_state=INCLUDE_DELAY_IN_STATE)


def mean_return(agent, env):
    """Mean greedy return over EVERY (day, arrival hour) of the env's split.
    Deterministic, so checkpoints are compared fairly (used on val only)."""
    return evaluate_policy(env, agent.policy)["mean_return"]


def train(n_episodes=20_000, eps_start=1.0, eps_end=0.05, eps_decay_frac=0.6,
          eval_every=1000, seed=config.SEED):
    set_seed(seed)
    env, val_env = make_env("train"), make_env("val")
    obs, _ = env.reset(seed=seed)
    state_dim = env.observation_space.shape[0]
    agent = DQNAgent(state_dim, n_actions=env.action_space.n)

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    best_val, rows = -np.inf, []
    decay_eps = max(1, int(n_episodes * eps_decay_frac))

    for ep in range(1, n_episodes + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        if ep > 1:
            obs, _ = env.reset()
        done, ep_ret = False, 0.0
        while not done:
            a = agent.act(obs, eps)
            obs2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            # bootstrap is cut only on a true terminal state
            agent.buffer.push(obs, a, r, obs2, float(terminated))
            agent.learn()
            obs, ep_ret = obs2, ep_ret + r
        val_ret = ""
        if ep % eval_every == 0:
            val_ret = mean_return(agent, val_env)
            if val_ret > best_val:
                best_val = val_ret
                agent.save()
            print(f"ep {ep:6d} | eps {eps:.2f} | train return {ep_ret:8.3f} | val return {val_ret:8.3f} | best {best_val:8.3f}")
        rows.append((ep, eps, ep_ret, val_ret))

    with open(LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "epsilon", "train_return", "val_return"])
        w.writerows(rows)
    print(f"Done. Best val return {best_val:.3f}. Model saved to {MODEL_PATH}")
    return agent


if __name__ == "__main__":
    train()
