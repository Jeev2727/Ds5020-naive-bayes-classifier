"""
config.py -- Every parameter of the project in one place.

Change a value here and every script uses it. The values below are the ones behind all
numbers in the Iteration 2 and 3 reports; changing any of them changes those numbers.
"""
import os

# ------------------------------------------------------------------ paths (no absolute paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
DOCS_DIR = os.path.join(ROOT, "docs")

# ------------------------------------------------------------------ data source
DATA_FILE = "SMSSpamCollection"                    # UCI file name inside the zip
DATA_URLS = (                                      # tried in order by download_data.py
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)
N_MESSAGES = 5574                                  # expected size of the UCI file (sanity check)

# ------------------------------------------------------------------ model and split
SEED = 0                    # every random number generator: np.random.default_rng(SEED)
ALPHA = 1.0                 # Laplace smoothing pseudo-count (Theorem 4)
TEST_FRAC = 0.2             # stratified 80/20 train/test split
SPARSE = True               # store count matrices as scipy.sparse CSR (0.16% non-zero)

# ------------------------------------------------------------------ analysis choices
MIN_COUNT_TOP_WORDS = 10    # words listed in the weight plot must occur >= 10 times in training
PAIR_MIN_EXPECTED_REAL = 20     # Q5 frequent pairs, real data (sparse)
PAIR_MIN_EXPECTED_SIM = 200     # Q5 frequent pairs, simulation (200,000 messages)
SHORT_SPAM_TOKENS = 20      # A5: "short" spam has fewer tokens than this
EXTREME_POSTERIOR = 0.999   # A1: posteriors beyond 0.999 or below 0.001 count as extreme

# ------------------------------------------------------------------ simulation (Iteration 2 model)
SIM_N_DOCS = 2000           # simulated messages
SIM_N_TRAIN = 1600          # first 1600 for training, last 400 for testing
SIM_V = 20                  # vocabulary size
SIM_L = 3                   # words per message
SIM_PRIOR = (0.8, 0.2)      # (ham, spam)
SIM_SIZES = (50, 150, 500, 1500, 5000, 15000)   # error-vs-n experiment
SIM_BIG_N = 200_000         # large sample for the Q5 pair-ratio check
SIM_STRESS_TEST_N = 20_000  # test messages at each mixing level of the stress test
