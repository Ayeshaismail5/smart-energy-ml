# Smart Energy Scheduling Project

A machine-learning and reinforcement-learning project for forecasting household energy consumption and scheduling a flexible appliance to reduce cost and avoid peak demand. The project supports **SDG 7: Affordable and Clean Energy**.

## Interactive GUI

The project includes a Streamlit dashboard at `src/app.py` with a dark, interactive interface.

### Launch the GUI

From the project root:

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

Open the local URL printed by Streamlit in your browser.

The GUI includes:

- **Overview** — project summary, pipeline, tariff, and headline test results
- **Scheduler Lab** — interactive comparison of no scheduling, fixed-rule scheduling, and the DQN
- **Forecast & Classes** — LSTM forecast metrics and Random Forest demand-class results
- **Policy Comparison** — detailed test and validation performance comparisons
- **Training** — DQN learning curve, epsilon schedule, and validation checkpoints
- **About** — project method, MDP design, limitations, and team information

The dashboard reads the processed data and trained model artifacts automatically. The required files are:

- `data/processed/features_hourly.csv`
- `data/processed/lstm_forecasts.csv`
- `data/processed/rf_predictions.csv`
- `results/dqn_model.pt`
- `results/metrics/dqn_training_log.csv`

## Run order (from the project root)

Prepare the environment and run the Python modules:

```bash
pip install -r requirements.txt
python -m src.forecaster
python -m src.dqn_agent
python -m src.evaluate
python -m test.test_env
streamlit run src/app.py
```

The optional Streamlit command launches the GUI after the forecast, DQN, and evaluation artifacts are available.

Inputs (Member 1): `data/processed/features_hourly.csv` uses `timestamp`, `consumption_kw`, and `split`; `data/processed/rf_predictions.csv` uses `timestamp`, `actual_class`, and `predicted_class`.

## Project outputs

| File | Contents |
|---|---|
| `data/processed/lstm_forecasts.csv` | `timestamp`, `predicted_kw` |
| `data/processed/rf_predictions.csv` | `timestamp`, `actual_class`, `predicted_class` |
| `src/app.py` | Streamlit interactive GUI |
| `src/env.py` | `HouseholdEnv`, `DayData`, `load_env_frame`, and environment helpers |
| `src/dqn_agent.py` | DQN network, training loop, and model loading/saving |
| `src/evaluate.py` | Baseline and DQN policy evaluation |
| `results/dqn_model.pt` | Trained DQN model |
| `results/lstm_metrics.json` | LSTM forecasting metrics |
| `results/metrics/dqn_training_log.csv` | DQN training and validation history |
| `results/metrics/policy_comparison.csv` | Test policy comparison |
| `results/figures/` | Forecasting, training, and policy-comparison plots |

`predicted_kw` at time *t* is the forecast of hour *t* using data up to *t-1*. The environment uses the actual load as a fallback where a forecast is unavailable.

## Using the environment

```python
from src.env import HouseholdEnv

env = HouseholdEnv(split="train")  # "val" or "test" for evaluation
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)
# action: 0 = run_now, 1 = delay_one_hour
```

- Observation: 8 floats containing `hour`, `day_type`, `current_load`, `forecast_kw`, `demand_class`, `tariff_level`, `pending_task`, and `delays_used`.
- Episode: one flexible task, from 1 to 4 steps.
- Episode information includes `cost`, `delay_hours`, `peak_load`, `par`, `run_hour`, `forced`, `episode_return`, and `tariff_level`.
- `evaluate_policy(env, policy)` compares mean cost and load-related metrics across all episodes.
- Use `split="test"` for the final comparison and `split="val"` for DQN checkpoint selection.

## Design decisions

1. **Episode = one task, arrival at any hour 0-23, may cross midnight.** `MAX_DELAY_HOURS = 3`; set a same-day-only mode if cross-midnight scheduling is not desired.
2. **Task:** 1 hour at `task_kw = 2.0` kW (washing-machine-like).
3. **Reward:** `-(tariff × task_kw + 1.0 peak penalty + 0.5 if demand class is High) - 0.3 per hour of delay`.
4. **State:** `delays_used` is included so the environment state captures the remaining comfort window.
5. **Demand class:** training-split classes may be more accurate because they come from in-sample Random Forest predictions; validation and test predictions are not in-sample.
