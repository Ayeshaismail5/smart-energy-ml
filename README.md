
# Forecasting and Simulation Environment

## Run order (from the project root)

```bash
pip install -r requirements.txt
python -m src.lstm_forecast --tune      # grid search on validation MAE, then final training
python -m src.lstm_forecast             # (optional) quick run with default hyper-parameters
python -m tests.test_household_env      # environment sanity tests
```

Inputs (Member 1): `data/processed/features_hourly.csv` (uses `timestamp`, `consumption_kw`, `split`)
and `data/processed/rf_predictions.csv` (uses `timestamp`, `predicted_class`).

## Hand-off

| File | Contents |
|---|---|
| `data/processed/lstm_forecasts.csv` | `timestamp`, `predicted_kw`, `split` |
| `src/household_env.py` | `HouseholdEnv`, `load_env_frame`, `evaluate_policy` |
| `models/lstm.pt`, `reports/lstm_metrics.json`, `reports/lstm_*.png` | model, MAE/RMSE/MAPE, plots |

`predicted_kw` at time *t* is the forecast of hour *t* using data up to *t-1*. The first
`lookback` hours have no forecast (the environment falls back to the actual load there).

## Using the environment (Member 3)

```python
from src.household_env import HouseholdEnv, evaluate_policy
env = HouseholdEnv(split="train")                  # "val" / "test" for evaluation
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)   # 0 run_now, 1 delay_one_hour
```

* Observation: 7 floats in the order of `config.STATE_ORDER` (scaled to about [0, 1]).
* Episode = one flexible task, 1-4 steps. At the end `info` has `cost`, `delay_hours`,
  `peak_load`, `par`, `run_hour`, `forced`, `episode_return`.
* `evaluate_policy(env, policy)` runs a policy over every (day, arrival hour) of the split and
  returns mean cost, peak load, PAR and delay: use it for the final comparison.
* For the final comparison use `split="test"`; tune the DQN on `split="val"`.

## Design decisions to confirm with the group

1. **Episode = one task, arrival at any hour 0-23, may cross midnight.** With a 06:00-20:00
   arrival window and MAX_DELAY_HOURS = 3 almost nothing can be saved by delaying (off-peak
   is unreachable). Set `wrap_midnight=False` for the stricter same-day version.
2. **Task**: 1 hour at `task_kw = 2.0` kW (washing-machine-like).
3. **Reward** = -(tariff x task_kw + 1.0 peak penalty + 0.5 if demand class is High) - 0.3 per
   hour of delay. The 1.0 / 0.5 / 0.3 values are tunable constructor arguments.
4. **State** follows `STATE_ORDER` exactly. It does not contain the number of delays used, so
   the state is not fully Markov. `HouseholdEnv(include_delay_in_state=True)` appends it as an
   8th feature; recommended for the DQN if the group agrees to change the contract.
5. `demand_class` for the train split comes from an in-sample Random Forest, so it is more
   accurate there than on val/test.
