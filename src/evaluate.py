"""Final comparison on the TEST split (Member 3).

Run from the repo root, after training:
    python -m src.evaluate

Compares: (1) no scheduling, (2) fixed rule (delay in peak hours), (3) DQN.
Also plots the DQN training curve from results/metrics/dqn_training_log.csv.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.dqn_agent import DQNAgent, make_env, MODEL_PATH, LOG_PATH
from src.env import evaluate_policy

OUT_METRICS = "results/metrics/policy_comparison.csv"
OUT_FIG_BARS = "results/figures/policy_comparison.png"
OUT_FIG_CURVE = "results/figures/dqn_training_curve.png"

HOUR_IDX = config.STATE_ORDER.index("hour")


def decode_hour(obs):
    # env.py scales hour as hour/23 (checked against Member 2's env.py)
    return int(round(float(obs[HOUR_IDX]) * 23)) % 24


def no_scheduling(obs):
    return 0  # always run now


def fixed_rule(obs):
    # delay during peak hours, otherwise run (env forces the run after max delay)
    return 1 if decode_hour(obs) in config.PEAK_HOURS else 0


def run_all(split="test"):
    env = make_env(split)
    agent = DQNAgent.load(MODEL_PATH)
    policies = {
        "No scheduling": no_scheduling,
        "Fixed rule (delay at peak)": fixed_rule,
        "DQN agent": agent.policy,
    }
    rows = {}
    for name, pol in policies.items():
        res = evaluate_policy(env, pol)   # mean cost, peak load, PAR, delay
        rows[name] = res
        print(name, "->", res)
    df = pd.DataFrame(rows).T
    os.makedirs(os.path.dirname(OUT_METRICS), exist_ok=True)
    df.to_csv(OUT_METRICS)
    return df


def plot_bars(df):
    os.makedirs(os.path.dirname(OUT_FIG_BARS), exist_ok=True)
    cols = [c for c in ["mean_cost", "mean_peak_load", "mean_par", "mean_delay_h", "share_run_in_peak"]
            if c in df.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        ax.bar(range(len(df)), df[col].values, color=["#888", "#e8a33d", "#2a7fba"][: len(df)])
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df.index, rotation=20, ha="right", fontsize=8)
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(OUT_FIG_BARS, dpi=150)
    plt.close()


def plot_training_curve(window=200):
    if not os.path.exists(LOG_PATH):
        return
    log = pd.read_csv(LOG_PATH)
    plt.figure(figsize=(7, 4))
    plt.plot(log["episode"], log["train_return"], alpha=0.2, label="episode reward")
    plt.plot(log["episode"], log["train_return"].rolling(window).mean(), label=f"{window}-ep average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN training: reward per episode")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG_CURVE, dpi=150)
    plt.close()


if __name__ == "__main__":
    table = run_all("test")
    print(table)
    plot_bars(table)
    plot_training_curve()
    print(f"Saved {OUT_METRICS}, {OUT_FIG_BARS}, {OUT_FIG_CURVE}")
