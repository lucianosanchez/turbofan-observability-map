**Which gas-path measurements reveal turbofan degradation,
andi under what operating conditions?**

*Code and configuration* 

The remaining useful life of an engine is estimated from the drift of gas-path
variables (signals) as the engine degrades. For the same degradation, a signal
drifts clearly under some operating conditions and barely under others, so
only part of the observations of an engine carry the evidence. This code
implements a learning algorithm that finds, for every signal, the operating
conditions under which it responds most strongly to degradation, and returns
them as a readable rule on the operating variables, in physical units (for
example, "fuel flow to static pressure ratio: sensitivity 2.7 times higher at
sea level and at 10 kft than at higher altitudes"). A rule is accepted only if
it holds on engines that were not used to learn it.

The algorithm combines two ideas from machine learning. *Outcome-guided
clustering*: in run-to-failure records, the periods of operation of each signal
are clustered by how strongly the signal responded to the degradation, as
survival clustering groups patients by their survival. *Amortized inference*:
since degradation is not known for an engine in service, a model that sees
only the operating variables is trained to reproduce the clusters, and it is
kept simple enough to be read as a rule. The algorithm applies to any engine for
which run-to-failure records and operating variables are available; the NASA
benchmarks are the test bed.

## Algorithm

For every signal:

1. **Residuals.** A model of the healthy engine, quadratic in the standardized
   operating variables and fitted on the first cycles of the training units, is
   subtracted from the signal. The residuals are scaled by their standard
   deviation in the healthy period. D is the degradation level: 0 before the
   reference onset of degradation, rising linearly to 1 at failure.
2. **Outcome-guided clustering (latent classes by degradation response).** The
   degraded periods of the training units are clustered into two classes by
   how their residual responds to D (classification EM for a mixture of
   regressions through the origin), not by their operating context.
3. **Amortized rule.** A depth-2 decision tree on the operating context, never
   on the signals, is trained to reproduce the more sensitive class. Its
   leaves, merged into two groups, give the readable rule.
4. **Internal validation.** The rule is kept only if it passes a cross-fitted
   permutation test on the training units. A signal that fails keeps a single
   group.
5. **Validation on the test units.** The statistic is the studentized
   difference between the two group sensitivities, with a variance that is
   robust by unit. Its p-value comes from permuting the group labels among the
   periods of each unit. Benjamini-Hochberg is applied over all
   (subset, signal) pairs.

`observability.py` also includes a varying-coefficient tree fitted directly
(`fit_signal_rule_direct`): a regression tree on y/D with weights D². It is
compared with the latent formulation in the robustness phase.

The group sensitivities define a weighted drift: each period is weighted by
s_g/σ²_g of its group. This weighted drift feeds a readable prognostic model
(`ObsLinear`) and is added as an input to black-box models: gradient boosting,
an average of five multilayer perceptrons, and an average of five 1-D
convolutional networks (`prognosis.py`).

## Layout

| Path | Contents |
|---|---|
| `opctx/residuals.py` | healthy-engine model, residuals, degradation level, drift, ridge head |
| `opctx/observability.py` | latent classes, rules, direct tree, permutation tests, readable rules |
| `opctx/prognosis.py` | readable model and black-box models |
| `opctx/reference.py` | reference models: clock (`[1, t/100]`) and normalized (drift of every residual) |
| `opctx/maintenance.py` | alarm threshold and maintenance cost |
| `opctx/obsstudy.py` | main phase: hypotheses E1, E2, E3, P1 |
| `opctx/robstudy.py` | robustness phase: real-noise experiments (R1, R2), direct tree, corrected parameters, other shapes of D, convolutional network (P2) |
| `opctx/data/` | reading of C-MAPSS and N-CMAPSS, sampling by power level, controlled experiments |
| `configs/study.yaml` | every parameter of the study and the acceptance criteria |
| `scripts/` | download, the phases of the study, and the figures (`figures.py`) |
| `reports/` | the reports from which the article was written |
| `tests/` | data-free tests |

## Installation

Python 3.10–3.12.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Data

The study uses two public data sets from the NASA Prognostics Center of
Excellence data set repository
(<https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/>):

- **C-MAPSS**, item 6, "Turbofan Engine Degradation Simulation". Only the
  training files `train_FD001.txt` … `train_FD004.txt` are used; they contain
  complete run-to-failure trajectories.
  Citation: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation
  Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research
  Center, Moffett Field, CA.
- **N-CMAPSS**, item 17, "Turbofan Engine Degradation Simulation-2". Subsets
  DS01–DS07, DS08a and DS08c. DS08d is not used because its public file is
  truncated.
  Citation: M. Arias Chao, C. Kulkarni, K. Goebel and O. Fink (2021),
  "Aircraft Engine Run-to-Failure Dataset under real flight conditions", NASA
  Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

To download them and put the files in place:

```bash
bash scripts/download_data.sh          # or: cmapss | ncmapss
```

The N-CMAPSS files take about 28 GB once extracted. To place the files by hand
instead, use this layout:

```
data_source/N-CMAPSS_DS01-005.h5, ..., data_source/N-CMAPSS_DS08c-008.h5
data_source/cmapss/train_FD001.txt, ..., data_source/cmapss/train_FD004.txt
```

`python -m opctx prepare`, which the first script runs, reduces every
N-CMAPSS flight to ten observations in `data_processed/`. The samples of the
flight are ranked by throttle resolver angle and split into ten groups of equal
size, from the lowest power to takeoff, and each group is averaged.

## Running the study

The study runs in separate phases so that the test units are never read while
the method is developed. The acceptance criteria in `configs/study.yaml` were
fixed from the development reports before the test phases were run.

```bash
bash scripts/reference.sh   # data preparation and reference models -> results/reference/
bash scripts/obs_dev.sh     # main phase, training units -> results/obs/DEVELOPMENT.md
bash scripts/obs_test.sh    # main phase, test units     -> results/obs/TEST.md
bash scripts/rob_dev.sh     # robustness, training units -> results/rob/DEVELOPMENT.md
bash scripts/rob_test.sh    # robustness, test units     -> results/rob/TEST.md
```

The figures of the article are drawn from those outputs, with no new
computation:

```bash
python scripts/figures.py             # -> results/figures/fig-map.pdf, fig-calibration.pdf
python scripts/figures.py --lang es   # the same, with labels in Spanish
```

To run every phase in that order, figures included, use `bash scripts/reproduce.sh`. Every script
accepts `[CONFIG] [JOBS]`; the development scripts also accept `resume`. Each
script runs the subsets and seeds in parallel processes (`JOBS`, by default
the number of cores). On the multi-core desktop computer where it was run, the
whole study took a little over an hour, most of it in the development phase of
the robustness study (convolutional networks); with fewer cores it takes
proportionally longer.

## Where each result of the article is

| Result | Report |
|---|---|
| E1 (calibration), E2 (power), E3 (rules on the public benchmarks), P1 (black boxes with and without the map) | `reports/obs/TEST.md` |
| Readable rules of every signal (training units) | `reports/obs/DEVELOPMENT.md`, section "Rules" |
| R1, R2 (real noise), direct tree, corrected parameters, D^0.5 and D², P2 (convolutional network) | `reports/rob/TEST.md` |
| Development and fixing of the criteria | `reports/obs/DEVELOPMENT.md`, `reports/rob/DEVELOPMENT.md` |
| Map of the confirmed rules by operating condition and by throttle angle; calibration and power against β | `scripts/figures.py` (`fig-map.pdf`, `fig-calibration.pdf`) |

A new run writes the same reports to `results/`. On another platform, the
numbers can differ in the last decimals (floating-point rounding of the linear
algebra libraries), and the convolutional networks by a few hundredths of a
cycle (PyTorch is not bit-reproducible across platforms). The permutation tests
use fixed seeds.

## License

MIT (see `LICENSE`).
