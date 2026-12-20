## Which gas-path measurements reveal turbofan degradation, and under what operating conditions?

**Code and configuration**

For each measurement, we learn a rule that links operating conditions
to the signed response of its residual to a degradation index. For example,
in FD002 the fuel-flow to static-pressure ratio decreases about 2.7 times
as much in the lower-altitude region as elsewhere for a given increase
in the index. The training screen decides which rules enter the map.
Evaluation on held-out engines checks how the regional responses transfer.

The most frequent response class may be the same in both regions even
when their mean responses have opposite signs. The encoder compares the
frequency of the class with the larger absolute slope in each leaf with
its frequency in the clustering sample. It merges leaves on either side
of that reference. We then re-estimate signed slopes for the two groups.
This combines outcome-guided clustering with a shared encoder for new
readings, drawing on amortized inference.

## Algorithm

For every signal:

1. **Residuals.** A model of the healthy engine, quadratic in the standardized
   operating variables and fitted on the first cycles of the training units, is
   subtracted from the signal. The residuals are scaled by their standard
   deviation in the healthy period. D is the degradation level: 0 through the
   reference onset and rising linearly to 1 at the endpoint just after
   the last recorded cycle. It remains 0 if no onset is available.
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
5. **Validation on the test units.** The statistic is the squared
   difference between the group sensitivities, scaled by the sum of the two
   engine-clustered variance estimates. This scale omits the cross-covariance.
   The test permutes labels within each engine. Exact validity requires
   conditional exchangeability of those labels. Benjamini–Hochberg (BH)
   uses finite p-values within each analysis.

The main map yielded 104 candidate pairs, 28 tests and 18 BH detections.
Under the structured global null, mean rejection rates at the nominal 5%
level were 5.3% on C-MAPSS and 15.0% on N-CMAPSS. Interpret the nine
N-CMAPSS detections as candidates. In 145 of 500 simulated fleets at least
one of the 28 tests passed BH. This diagnostic is conditional on the fixed
rules, test histories and noise generator.

In the internal validation (step 4), the training units are split into folds;
the rule is refitted without each fold and assigns the omitted units, which are
standardized with the scale of that refitted rule.

`observability.py` also includes a varying-coefficient tree fitted directly
(`fit_signal_rule_direct`): a regression tree on y/D with weights D². It is
compared with the latent formulation in the robustness analyses.

The reported G is a model-based squared signal-to-noise ratio comparison
using test slopes and test-period shares at a common degradation level,
assuming uncorrelated noise of equal variance. It does not evaluate the
smoothed drift with estimated training weights.

The group sensitivities define a weighted drift (`weighted_drift` in
`observability.py`): each period is weighted by s_g/σ²_g of its group.

## Layout

| Path | Contents |
|---|---|
| `opctx/residuals.py` | healthy-engine model, residuals, degradation level, drift |
| `opctx/observability.py` | latent classes, rules, direct tree, permutation tests, readable rules |
| `opctx/obsstudy.py` | controlled experiments (E1, E2), rules on the test units |
| `opctx/robstudy.py` | robustness analyses: real-noise experiments (R1, R2), direct tree, corrected parameters, other shapes of D |
| `opctx/calibration.py` | null simulation of the external permutation test |
| `opctx/data/` | reading of C-MAPSS and N-CMAPSS, sampling by power level, controlled experiments |
| `configs/study.yaml` | every parameter of the study and the acceptance criteria |
| `scripts/` | download, data preparation, the study, and the figures (`figures.py`) |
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

The whole study, figures included, runs with a single command:

```bash
bash scripts/reproduce.sh [CONFIG] [JOBS]
```

`JOBS` is the number of parallel processes (by default, the number of cores).
The loader reads and preprocesses histories before the engine split.
The rules are fitted on training engines. The study reuses an exploratory
split. R1 and R2 were added after the Gaussian results were known.

E1/E2 generate raw synthetic channels with random channel amplitudes, a
quadratic operating effect and an engine offset. The generator standardizes
the operating variable and normalizes the sensitivity over the full subset.
R1/R2 instead add the same c times sensitivity times D to four detrended
residual channels. Scales and sensitivity normalization come from training
histories. The null simulation uses residual patterns from held-out engines.

The script writes the reports to
`results/` and the figures to `results/figures/`. The individual steps
(`scripts/prepare.sh`, `obs_dev.sh`, `obs_test.sh`, `rob_dev.sh`,
`rob_test.sh`, `calibration.sh`, `figures.py` and `fig_dilution.py`) can also be run one by one.

The null simulation of the external test (`scripts/calibration.sh`) keeps the
two-stage rules fixed, keeps the test units with their histories and the order
of their periods, and replaces every signal by a common slope times D plus
noise, so that the two groups share the slope. The external test is then
repeated on 500 simulated fleets with independent noise and with a structured scenario
using an AR(1) multiplier shared across bands and signals in each flight.
The scenarios differ in more than serial dependence.

## Where each result of the article is

| Result | Report |
|---|---|
| E1 (calibration), E2 (power), rules on the test units of the public benchmarks (slopes, explained fraction and gain G of weighting over averaging) | `reports/obs/TEST.md` |
| Readable rules of every signal (training units) | `reports/obs/DEVELOPMENT.md`, section "Rules" |
| R1, R2 (real noise), direct tree, corrected parameters, D^0.5 and D² | `reports/rob/TEST.md` |
| Development results | `reports/obs/DEVELOPMENT.md`, `reports/rob/DEVELOPMENT.md` |
| Null simulation of the external permutation test | `reports/calibration/REPORT.md`, `reports/calibration/calibration.csv` (p-values of every replicate in `reports/calibration/raw/`) |
| Map of rules passing BH by operating condition and by throttle angle; calibration and power against β | `scripts/figures.py` (`fig-map.pdf`, `fig-calibration.pdf`) |
| Introductory example | `scripts/fig_dilution.py` (`fig-dilution.pdf`), using the paper estimates and illustrative histories |

To check the archived tables and the 500 null replicates without NASA data,
run `python scripts/check_reports.py reports`. To check a full new run,
use `python scripts/check_reports.py results`. The introductory illustration
uses rounded paper estimates. Check its inputs against a new run before
reusing it for a different map. The map and calibration plots are generated
from each run.

A new run writes the same reports to `results/`; `scripts/calibration.sh` writes
`results/calibration/REPORT.md`. On another platform, the
numbers can differ in the last decimals (floating-point rounding of the linear
algebra libraries). The permutation tests use fixed seeds.
