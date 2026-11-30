"""Sanity tests for HouseholdEnv.  Run:  python -m tests.test_household_env
Needs data/processed/{features_hourly,rf_predictions,lstm_forecasts}.csv
(run `python -m src.lstm_forecast` first, or `python -m src.dummy_data`)."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from src import config as C
from src.household_env import (HouseholdEnv, evaluate_policy, make_policy_delay_during_peak,
                               policy_run_now, tariff_level)


def test_tariff_levels():
    assert tariff_level(18) == "peak" and tariff_level(22) == "peak"
    assert tariff_level(23) == "normal" and tariff_level(12) == "normal"
    assert tariff_level(0) == "offpeak" and tariff_level(5) == "offpeak"


def test_gym_api(env):
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=C.SEED)
    assert obs.shape == (env.n_state,) and env.state_order[-1] == "delays_used" and env.observation_space.contains(obs)


def test_run_now_reward(env):
    obs, _ = env.reset(options={"day": 0, "arrival_hour": 19})
    _, r, term, _, info = env.step(0)
    expected = -(C.TARIFF["peak"] * env.task_kw + env.peak_penalty
                 + (env.high_demand_penalty if env.data.cls[env._day, 19] == 2 else 0.0))
    assert term and abs(r - expected) < 1e-9 and info["delay_hours"] == 0


def test_forced_run_at_max_delay(env):
    env.reset(options={"day": 0, "arrival_hour": 10})
    for k in range(C.MAX_DELAY_HOURS):
        _, r, term, _, _ = env.step(1)
        assert not term and abs(r + env.delay_penalty) < 1e-9
    _, _, term, _, info = env.step(1)          # delaying again must force a run
    assert term and info["forced"] and info["delay_hours"] == C.MAX_DELAY_HOURS and info["run_hour"] == 13


def test_delay_across_midnight_reaches_offpeak(env):
    env.reset(options={"day": 0, "arrival_hour": 21})   # 21:00 peak; +3h = 00:00 next day, off-peak
    obs, _, _, _, _ = env.step(1)
    obs, _, _, _, _ = env.step(1)
    obs, _, term, _, _ = env.step(1)
    assert not term and abs(obs[env.state_index["hour"]]) < 1e-9          # hour wrapped to 0
    assert abs(obs[env.state_index["tariff_level"]]) < 1e-9               # off-peak
    _, _, term, _, late = env.step(0)
    assert term and late["run_hour"] == 0 and late["tariff_level"] == "offpeak"
    assert late["cost"] == C.TARIFF["offpeak"] * env.task_kw


def test_no_wrap_mode():
    e = HouseholdEnv(split="test", wrap_midnight=False)
    assert max(e.arrival_hours) + C.MAX_DELAY_HOURS <= 23


def test_deterministic_reset(env):
    a, _ = env.reset(options={"day": 5, "arrival_hour": 9})
    b, _ = env.reset(options={"day": 5, "arrival_hour": 9})
    assert np.array_equal(a, b)


def test_reference_policies(env):
    run = evaluate_policy(env, policy_run_now)
    dly = evaluate_policy(env, make_policy_delay_during_peak(env))
    print("run-now          :", {k: round(v, 3) for k, v in run.items()})
    print("delay-during-peak:", {k: round(v, 3) for k, v in dly.items()})
    assert dly["mean_cost"] < run["mean_cost"]
    assert dly["share_run_in_peak"] < run["share_run_in_peak"]
    assert dly["mean_delay_h"] > 0 == run["mean_delay_h"]


if __name__ == "__main__":
    test_tariff_levels()
    e = HouseholdEnv(split="test")
    print(f"test split: {e.n_days} complete days, {len(e.arrival_hours)} arrival hours")
    for t in (test_gym_api, test_run_now_reward, test_forced_run_at_max_delay,
              test_delay_across_midnight_reaches_offpeak, test_deterministic_reset,
              test_reference_policies):
        t(e)
        print("ok  ", t.__name__)
    test_no_wrap_mode()
    print("ok   test_no_wrap_mode")
    print("ALL TESTS PASSED")
