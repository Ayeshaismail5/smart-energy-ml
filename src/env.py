"""Member 2 - Gym-style household environment for flexible-load scheduling.

MDP
---
Episode : one flexible task (e.g. washing machine, 1 hour at `task_kw`) arrives at some
          hour in `arrival_hours` of a day and must be run within MAX_DELAY_HOURS of
          arrival (the comfort window). With wrap_midnight=True (default) arrivals can be
          at any hour 0-23 and a delayed task may run after midnight (e.g. 22:00 -> 01:00,
          off-peak); the environment then uses the next calendar day's data.
          With wrap_midnight=False the task must finish on the arrival day.
Step    : at every hour while the task is pending the agent chooses
              0 = run_now          -> task is executed this hour, episode ends
              1 = delay_one_hour   -> wait one more hour (delay counter + 1)
          When the delay counter reaches MAX_DELAY_HOURS the task is forced to run
          (comfort window is a hard constraint) whatever the action.
State   : config.STATE_ORDER, scaled to roughly [0, 1]:
              hour/23, day_type (0 weekday, 1 weekend), current_load/load_max,
              forecast_kw/load_max, demand_class/2, tariff_level/2 (0 off-peak,
              1 normal, 2 peak), pending_task (1.0)
          `current_load`  = actual household load of the current hour (measured).
          `forecast_kw`   = LSTM forecast for the NEXT hour (made at the current hour).
          `demand_class`  = Random Forest class (Low/Medium/High -> 0/1/2) of the
                            current hour.
          Plus delays_used/MAX_DELAY_HOURS (default, include_delay_in_state=True) so the
          state is Markov. Add "delays_used" to config.STATE_ORDER to make it official.
Reward  : -( TARIFF[level] * task_kw          energy cost of running now
           + peak_penalty        if run in a peak-tariff hour
           + high_demand_penalty if run while demand class is High
           ) - delay_penalty per hour of delay (charged when the agent delays).

Gymnasium API: reset() -> (obs, info); step() -> (obs, reward, terminated, truncated, info).
When an episode ends, `info` holds: cost, delay_hours, run_hour, tariff_level, forced,
peak_load, par (peak-to-average ratio of the day's load incl. the task), plus the reward parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from src import config as C

LSTM_FILE = "data/processed/lstm_forecasts.csv"
RF_FILE = "data/processed/rf_predictions.csv"
LEVELS = {"offpeak": 0, "normal": 1, "peak": 2}


def tariff_level(hour: int) -> str:
    if hour in C.PEAK_HOURS:
        return "peak"
    if hour in C.OFFPEAK_HOURS:
        return "offpeak"
    return "normal"


# ------------------------------------------------------------------ data assembly
def _to_class(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=int)
    return series.map(C.CLASS_MAP).to_numpy(dtype=int)


def load_env_frame(hourly_file=C.HOURLY_FILE, lstm_file=LSTM_FILE, rf_file=RF_FILE) -> pd.DataFrame:
    """Merge Member 1 / Member 2 hand-off files into one hourly frame with columns:
    timestamp, consumption_kw, forecast_next_kw, demand_class, split."""
    base = pd.read_csv(hourly_file, usecols=lambda c: c in {C.TIMESTAMP_COL, C.TARGET_COL, "split"})
    base[C.TIMESTAMP_COL] = pd.to_datetime(base[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    base = base.sort_values(C.TIMESTAMP_COL).reset_index(drop=True)
    if "split" not in base.columns:
        n = len(base)
        i1, i2 = int(n * C.TRAIN_FRAC), int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
        base["split"] = np.where(np.arange(n) < i1, "train", np.where(np.arange(n) < i2, "val", "test"))

    lstm = pd.read_csv(lstm_file, usecols=[C.TIMESTAMP_COL, "predicted_kw"])
    lstm[C.TIMESTAMP_COL] = pd.to_datetime(lstm[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    rf = pd.read_csv(rf_file)
    rf[C.TIMESTAMP_COL] = pd.to_datetime(rf[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    cls_col = "predicted_class" if "predicted_class" in rf.columns else "predicted_label"
    rf = pd.DataFrame({C.TIMESTAMP_COL: rf[C.TIMESTAMP_COL], "demand_class": _to_class(rf[cls_col])})

    df = base.merge(lstm, on=C.TIMESTAMP_COL, how="left").merge(rf, on=C.TIMESTAMP_COL, how="left")
    # forecast available at hour t for hour t+1 = LSTM row of t+1 (its window ends at t)
    df["forecast_next_kw"] = df["predicted_kw"].shift(-1)
    df["forecast_next_kw"] = df["forecast_next_kw"].fillna(df[C.TARGET_COL])   # edges: fall back to load
    df["demand_class"] = df["demand_class"].fillna(1).astype(int)             # edges: Medium
    return df[[C.TIMESTAMP_COL, C.TARGET_COL, "forecast_next_kw", "demand_class", "split"]]


class DayData:
    """Each entry is a 48-hour window: calendar day d (hours 0-23) followed by day d+1
    (hours 24-47), so a delayed task can cross midnight. Only complete, consecutive days
    that lie in the same split are kept (windows never mix train/val/test)."""

    def __init__(self, frame: pd.DataFrame):
        f = frame.copy()
        f["date"] = f[C.TIMESTAMP_COL].dt.normalize()
        days = {}
        for date, g in f.groupby("date"):
            if len(g) != 24 or g[C.TIMESTAMP_COL].dt.hour.tolist() != list(range(24)) or g["split"].nunique() != 1:
                continue
            days[date] = (g[C.TARGET_COL].to_numpy(), g["forecast_next_kw"].to_numpy(),
                          g["demand_class"].to_numpy(), int(date.dayofweek), g["split"].iloc[0])
        loads, fcs, clss, dows, splits = [], [], [], [], []
        for date in sorted(days):
            nxt = date + pd.Timedelta(days=1)
            if nxt not in days or days[nxt][4] != days[date][4]:
                continue
            a, b = days[date], days[nxt]
            loads.append(np.concatenate([a[0], b[0]]))
            fcs.append(np.concatenate([a[1], b[1]]))
            clss.append(np.concatenate([a[2], b[2]]))
            dows.append((a[3], b[3]))
            splits.append(a[4])
        self.load, self.fc, self.cls = np.array(loads), np.array(fcs), np.array(clss)
        self.dow, self.split = np.array(dows), np.array(splits)       # dow: (D, 2)
        train = self.load[self.split == "train"]
        self.load_max = float(train.max()) if train.size else float(self.load.max())


# ------------------------------------------------------------------- environment
class HouseholdEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data: DayData | pd.DataFrame | None = None, split: str = "train",
                 task_kw: float = 2.0, peak_penalty: float = 1.0, delay_penalty: float = 0.3,
                 high_demand_penalty: float = 0.5, arrival_hours=None,
                 wrap_midnight: bool = True, include_delay_in_state: bool = True):
        super().__init__()
        if data is None:
            data = load_env_frame()
        if isinstance(data, pd.DataFrame):
            data = DayData(data)
        self.data = data
        self.split = split
        self.days = np.flatnonzero(data.split == split)
        if len(self.days) == 0:
            raise ValueError(f"No complete days in split '{split}'.")
        if arrival_hours is None:
            arrival_hours = range(0, 24) if wrap_midnight else range(0, 24 - C.MAX_DELAY_HOURS)
        self.arrival_hours = list(arrival_hours)
        self.wrap_midnight = wrap_midnight
        if not wrap_midnight and max(self.arrival_hours) + C.MAX_DELAY_HOURS > 23:
            raise ValueError("With wrap_midnight=False, arrival_hours + MAX_DELAY_HOURS must be <= 23.")
        self.task_kw = task_kw
        self.peak_penalty = peak_penalty
        self.delay_penalty = delay_penalty
        self.high_demand_penalty = high_demand_penalty
        self.include_delay_in_state = include_delay_in_state

        self.n_days = len(self.days)
        # "delays_used" may already be in config.STATE_ORDER (once the group updates it);
        # otherwise it is appended as the last feature when include_delay_in_state=True.
        self.state_order = list(C.STATE_ORDER)
        if include_delay_in_state and "delays_used" not in self.state_order:
            self.state_order.append("delays_used")
        self.n_state = len(self.state_order)
        self.observation_space = spaces.Box(0.0, 2.0, shape=(self.n_state,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(C.ACTIONS))
        self.state_index = {k: i for i, k in enumerate(self.state_order)}
        self._day = self._hour = self._arrival = self._delays = None
        self._done = True

    # ---- helpers
    def _obs(self) -> np.ndarray:
        d, h, D = self._day, self._hour, self.data
        hod = h % 24                                   # hour of day (h can run past 23)
        vals = {
            "hour": hod / 23.0,
            "day_type": float(D.dow[d, h // 24] >= 5),
            "current_load": D.load[d, h] / D.load_max,
            "forecast_kw": D.fc[d, h] / D.load_max,
            "demand_class": D.cls[d, h] / 2.0,
            "tariff_level": LEVELS[tariff_level(hod)] / 2.0,
            "pending_task": 1.0,
            "delays_used": self._delays / C.MAX_DELAY_HOURS,
        }
        obs = [vals[k] for k in self.state_order]
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 2.0)

    # ---- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self._day = int(self.days[options["day"]] if "day" in options
                        else self.days[self.np_random.integers(self.n_days)])
        self._arrival = int(options["arrival_hour"] if "arrival_hour" in options
                            else self.np_random.choice(self.arrival_hours))
        self._hour, self._delays, self._done = self._arrival, 0, False
        return self._obs(), {"arrival_hour": self._arrival, "day_index": self._day}

    def step(self, action: int):
        if self._done:
            raise RuntimeError("Episode finished; call reset().")
        action = int(action)
        forced = action == 1 and self._delays >= C.MAX_DELAY_HOURS

        if action == 1 and not forced:                       # delay one hour
            self._hour += 1
            self._delays += 1
            return self._obs(), -self.delay_penalty, False, False, {"delays": self._delays}

        # run now (chosen or forced)
        d, h = self._day, self._hour
        level = tariff_level(h % 24)
        cost = C.TARIFF[level] * self.task_kw                      # one hour at task_kw
        peak_pen = self.peak_penalty if level == "peak" else 0.0
        high_pen = self.high_demand_penalty if self.data.cls[d, h] == 2 else 0.0
        delay_pen_total = self.delay_penalty * self._delays        # already paid step by step
        reward = -(cost + peak_pen + high_pen)

        k = h // 24                                                # calendar day the task runs on
        profile = self.data.load[d, 24 * k:24 * k + 24].copy()
        profile[h % 24] += self.task_kw
        info = {
            "cost": cost, "delay_hours": self._delays, "run_hour": h % 24, "tariff_level": level,
            "forced": forced, "peak_load": float(profile.max()),
            "par": float(profile.max() / profile.mean()), "day_mean_load": float(profile.mean()),
            "peak_penalty": peak_pen, "high_demand_penalty": high_pen,
            "delay_penalty_total": delay_pen_total,
            "episode_return": reward - delay_pen_total,
        }
        self._done = True
        return self._obs(), reward, True, False, info


# ------------------------------------------------------- evaluation / sanity helpers
def evaluate_policy(env: HouseholdEnv, policy) -> dict:
    """Run `policy(obs) -> action` on every (day, arrival hour) of env's split, deterministically.
    Returns mean total cost, peak load, PAR, task delay, return and share of runs in peak hours."""
    rows = []
    for d in range(env.n_days):
        for a in env.arrival_hours:
            obs, _ = env.reset(options={"day": d, "arrival_hour": a})
            done, ret = False, 0.0
            while not done:
                obs, r, term, trunc, info = env.step(policy(obs))
                ret += r
                done = term or trunc
            rows.append((info["cost"], info["peak_load"], info["par"], info["delay_hours"],
                         ret, float(info["tariff_level"] == "peak")))
    m = np.mean(rows, axis=0)
    return dict(zip(["mean_cost", "mean_peak_load", "mean_par", "mean_delay_h",
                     "mean_return", "share_run_in_peak"], map(float, m)), episodes=len(rows))


def policy_run_now(obs):
    """Reference only (Member 1 owns the official baselines): never delay."""
    return 0


def make_policy_delay_during_peak(env: HouseholdEnv):
    """Reference only: delay while the tariff is peak."""
    i = env.state_index["tariff_level"]
    return lambda obs: 1 if obs[i] >= 1.0 else 0
