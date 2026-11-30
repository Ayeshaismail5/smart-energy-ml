# src/config.py - shared by all members. Do not change without telling the group.

SEED = 42

# Data
HOURLY_FILE = "data/processed/features_hourly.csv"
TIMESTAMP_COL = "timestamp"
TARGET_COL = "consumption_kw"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Chronological split (fractions of the timeline)
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# Demand classes
CLASS_MAP = {"Low": 0, "Medium": 1, "High": 2}
CLASS_PERCENTILES = (33, 66)   # computed on train only

# Time-of-use tariff (simulated assumption) - values to be agreed
PEAK_HOURS = list(range(18, 23))       # 6pm-10pm
OFFPEAK_HOURS = list(range(0, 6))      # 12am-6am
TARIFF = {"peak": 3.0, "normal": 2.0, "offpeak": 1.0}   # cost per kWh

# RL environment
ACTIONS = {0: "run_now", 1: "delay_one_hour"}
MAX_DELAY_HOURS = 3
STATE_ORDER = [
    "hour", "day_type", "current_load",
    "forecast_kw", "demand_class", "tariff_level", "pending_task",
    "delays_used",
]
