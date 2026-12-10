# DS5020 Final Project: Naive Bayes Spam Classifier from Scratch

**Team:** Jeevan Mandala, Anand Joel Battula  
**Project Leader (Iteration 2):** Jeevan Mandala  
**Project Leader (Iteration 3):** Anand Joel Battula  
**Repository:** https://github.com/Jeev2727/Ds5020-naive-bayes-classifier  
**Course:** DS5020 Intro Linear Algebra & Probability, Fall 2026  
**Current stage:** final submission (code, technical report, presentation)

We classify SMS messages as spam or ham with a Multinomial Naive Bayes classifier that we
derive by hand and implement with NumPy. scikit-learn is used **only to check** our results.

## Repository layout

```
src/
  config.py            every parameter in one place: seed, alpha, split, paths, simulation settings
  download_data.py     downloads and checks the dataset (one command)
  methods.py           from-scratch Naive Bayes: one my_ function per algorithm step,
                       with the equation it computes in a comment above it (NumPy only)
  simulate.py          simulate_nb(n_docs, V, L, seed): the Iteration 2 simulation model
  small_example.py     Iteration 3 Q1 (tiny example, step by step, exact fractions) and Q2 (underflow)
  check_simulation.py  simulation test: truth and library comparisons, error vs n, stress test
  run_real.py          real data: cleaning, fit, comparison with scikit-learn, assumption checks
  report_questions.py  final report Q1-Q5: preprocessing ablation, underflow, top LLR words,
                       Naive Bayes vs logistic regression (ROC, AUC, learning curve), calibration
  sensitivity.py       sweeps of the smoothing alpha and the decision threshold
  demo.py              live demo: classify typed messages, show P(spam) and the words behind it
  verify.py            report() comparison helper and result-file writer (checks only)
  load_data.py         Iteration 2: loads and describes the data, makes data plots, stratified split
  hand_example.py      Iteration 2: hand-worked example (report Appendix A)
tests/
  test_methods.py      18 automated checks: hand examples, theorems, library match, dense vs sparse,
                       AUC/ROC, Platt scaling and calibration metrics
data/                  raw data goes here (NOT committed, see below)
figures/               plots and printed results written by the scripts
docs/                  Overleaf reports (.tex, PDF), result files (*_results.tex), Excel plan
report/                final technical report: main.tex, references.bib (course template)
```

## Getting the data

**Dataset:** SMS Spam Collection (5,574 English SMS messages labelled ham or spam), UCI Machine Learning Repository.  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0).  
**Citation:** Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

The raw dataset is not stored in Git. Download it with one command:

```bash
python src/download_data.py
```

It fetches the UCI zip, extracts `SMSSpamCollection` into `data/`, and checks that it has 5,574 messages labelled ham or spam. If the download fails (no internet, URL moved), get the file by hand from one of these and place it in `data/`:

1. **UCI (preferred):** SMS Spam Collection, https://archive.ics.uci.edu/dataset/228/sms+spam+collection  
   Unzip and copy the file `SMSSpamCollection` (no extension) to `data/SMSSpamCollection`.
2. **Kaggle mirror:** https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset  
   Copy `spam.csv` to `data/spam.csv` (the loader handles its latin-1 encoding).

## How to run

Python 3.12+ with the packages in `requirements.txt` (numpy, pandas, matplotlib, scipy, and
scikit-learn for the comparisons). With pip: `pip install -r requirements.txt`; with uv: `uv sync`
and prefix each command with `uv run`.

From the repository root:

```bash
python src/download_data.py      # once: get the data
python -m unittest discover -s tests -v   # 18 checks, about 1 s, no data needed
python src/small_example.py      # Q1, Q2 step by step -> figures/small_example_output.txt, docs/small_results.tex
python src/check_simulation.py   # simulation test      -> figures/sim3_*.png, figures/check_simulation.txt, docs/sim_results.tex
python src/run_real.py           # real data + sklearn   -> figures/real_*.png, figures/real_results.txt, docs/real_results.tex
python src/sensitivity.py        # alpha and threshold   -> figures/sensitivity.png, docs/sensitivity_results.tex
python src/report_questions.py   # final report Q1-Q5    -> figures/q*.png, figures/report_questions.txt, docs/questions_results.tex
```

Live demo (needs the data in `data/`):

```bash
python src/demo.py                 # type messages; empty line or Ctrl+C to quit
python src/demo.py --examples      # four built-in examples
python src/demo.py "Txt WIN now"   # classify given messages
```

Iteration 2 scripts (still runnable): `python src/hand_example.py`, `python src/load_data.py`.

Every number in the reports comes from the `docs/*_results.tex` files written by these scripts;
nothing is retyped by hand. The final report (`report/main.tex`) compiles inside the repository
(it reads `../docs/` and `../figures/`); for Overleaf, upload `report/` together with copies of
`figures/*.png` in `report/figures/` and `docs/*_results.tex` in `report/results/`.
All parameters (seed 0, smoothing alpha = 1, 80/20 split, simulation settings) are set once in `src/config.py`, and all randomness uses `np.random.default_rng(config.SEED)`, so every run gives the same numbers.

**Efficiency.** The count matrix is stored as a scipy.sparse CSR array (`config.SPARSE = True`): only 0.18% of its entries are non-zero, so the 4,460 x 7,818 training matrix needs under 1 MB instead of about 266 MB dense. All formulas are NumPy matrix products and are identical for dense and sparse storage (checked by the tests).

## Iteration status

| Iteration | Contents | Status |
|---|---|---|
| 1 | Proposal and math plan | Submitted |
| 2 | Notation, definitions, assumptions, derivations, math questions, algorithm, data description, simulation check | Submitted |
| 3 | Small worked example, from-scratch implementation, simulation test, verification vs scikit-learn, assumption checks | Submitted |
| 4 | Presentation, final technical report (`report/`) and code | Complete |


