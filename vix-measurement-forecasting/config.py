"""Settings shared by all scripts. Edit here, not inside the scripts."""

# ---------------- India VIX ----------------
SYMBOL = "NIFTY"
# Risk-free rates (NSE uses the 30-day / 90-day MIBOR-type rate). India VIX is almost
# insensitive to this input (about 0.013 index points per 100 bp in the white-paper example),
# so a flat value close to current Indian money-market rates is fine.
R_NEAR = 0.0550
R_NEXT = 0.0560
ROLL_DAYS = 3            # roll to next/far month when <= 3 trading days remain
SPREAD_CUT = 0.30        # quotes with (ask-bid)/mid > 30% are rejected

# Part C: historical end-of-day replication window (bhavcopy). ~6 months by default.
# Each trading day is one download (~3-6 MB); only NIFTY rows are cached.
HIST_START = "2026-05-01"
HIST_END = None          # None = up to the latest published bhavcopy
# Optional stress window in the legacy bhavcopy format (COVID crash). Set to None to skip.
STRESS_START = "2020-02-03"
STRESS_END = "2020-04-30"

# ---------------- Bai & Cai (2025) ML replication ----------------
ML_START = "1990-01-01"          # first date of raw data
TEST_START = "2010-01-01"        # implementation period starts (as in the paper)
PAPER_TEST_END = "2020-12-31"    # paper's sample ends here; later dates = our extension
TRAIN_WINDOW = 3600              # rolling training window (observations)
VALID_WINDOW = 400               # out-of-sample validation block before 2010
RETRAIN_ERROR = 0.425            # retrain when rolling error rate exceeds 42.5 % ...
MIN_DAYS_BEFORE_RETRAIN = 120    # ... but only after at least 120 days in production
CV_FOLDS = 5                     # Bergmeir-style K-fold (blocked, not shuffled)
BALANCED = True                  # equal numbers of up and down days in every training set
FAST = False                     # True = smaller hyper-parameter grids (quick test run)
RANDOM_STATE = 42
TRADING_COST_BP = 5              # cost per unit change in position for the VIXY test

# ---------------- FRED access ----------------
# Optional. If fred.stlouisfed.org times out on your network, get a free API key at
# https://fredaccount.stlouisfed.org/apikey and set it as an environment variable:
#     export FRED_API_KEY=your_key        (macOS / Linux)
#     setx FRED_API_KEY your_key          (Windows)
# The environment variable is read first. Keep this value empty in any committed copy.
FRED_API_KEY = ""
