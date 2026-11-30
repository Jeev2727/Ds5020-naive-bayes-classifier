"""
config.py -- Every parameter of the project in one place.

Change a value here and every script uses it. The values below are the ones behind all
numbers in the Iteration 2 and 3 reports; changing any of them changes those numbers.
"""
import os

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
DOCS_DIR = os.path.join(ROOT, "docs")

# Data
DATA_FILE = "SMSSpamCollection"
DATA_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)
N_MESSAGES = 5574               # used to check the downloaded file

# Model and split
SEED = 0
ALPHA = 1.0                     # Laplace smoothing
TEST_FRAC = 0.2
SPARSE = True                   # store count matrices as scipy.sparse CSR

# Analysis
MIN_COUNT_TOP_WORDS = 10        # words in the weight plot occur at least this often in training
PAIR_MIN_EXPECTED_REAL = 20     # Q5: minimum expected pair count, real data
PAIR_MIN_EXPECTED_SIM = 200     # Q5: minimum expected pair count, simulation
SHORT_SPAM_TOKENS = 20          # A5: spam with fewer tokens is "short"
EXTREME_POSTERIOR = 0.999       # A1: P(spam) above this or below 1 - this is extreme

# Simulation (Iteration 2 model)
SIM_N_DOCS = 2000
SIM_N_TRAIN = 1600              # first 1600 messages train, the other 400 test
SIM_V = 20
SIM_L = 3                       # words per message
SIM_PRIOR = (0.8, 0.2)          # (ham, spam)
SIM_SIZES = (50, 150, 500, 1500, 5000, 15000)
SIM_BIG_N = 200_000             # messages for the Q5 pair-ratio check
SIM_STRESS_TEST_N = 20_000      # test messages at each mixing level of the stress test
