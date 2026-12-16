# PhysTGSRec

Code and data products for *Physics-Constrained Temporal Graph Learning for Regional 1-6 Day
Precipitation Forecasting over East Asia*.

The repository contains the model, the frozen evaluation protocol, the results files from
which every table and figure in the manuscript is rebuilt, and the verification scripts used
to audit the numbers.

## What the paper reports

Three claims, each with a stated failure mode:

1. **Skill saturates below the parameter budget.** Retraining a U-Net at three widths from
   96,612 to 244,428 parameters returns an equitable threat score at 1 mm per day of 0.138,
   0.133 and 0.138; the paired differences are indistinguishable from zero.
2. **Structure moves the score.** Within one forecaster family, adding a spatial
   graph-attention stack and a multi-scale branch raises the ETS at 1 mm per day from 0.096
   to 0.136, a gain of 41.9 % of the baseline, t = 3.70 over five paired seeds. Removing the
   multi-scale branch from the reported model collapses the ETS to 0.007 (t = −44.3).
3. **The physical constraints do not deliver a reproducible gain.** Two independent routes
   are tested: disabling the modulation gate on frozen weights (0.004 mm/day over a seed
   range of 0.045), and retraining with the physics residual removed from the objective
   (−0.005 ETS, t = −0.43). Neither is resolvable.

The paper does **not** claim state of the art. A two-line persistence–climatology blend
reaches 5.20 mm/day of RMSE against 5.285 for the proposed model.

## Layout

```
src/src_v2/          model, training loop, metrics, figure code
src/paper/           manuscript builder: text, tables, slots
src/code/            data preparation, evaluation, audit scripts
results/             JSON from which every number in the paper is filled
audit/               rejected experiments and their measurements
figures/             PNG figures as embedded in the manuscript
deliverables/        compiled manuscript (docx, pdf)
codex_review/        self-contained review dossier
```

`paper/content.py` fills a slot for every number in the manuscript and the builder refuses to
save a document containing an unfilled slot, so the text cannot silently disagree with the
results files.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/code/download_cpc.py        # NOAA CPC unified gauge analysis
python src/code/download_ncep.py       # NCEP/NCAR R1 predictors
python src/code/build_dataset.py       # -> data_proc/

python -m src_v2.train --exp main --model PhysTGSRec --seed 0 --level 1 --scheme mc_dropout
python src/code/aggregate.py           # -> results/master_results.json
python -m src_v2.figures               # -> figures/
python -m paper.build_manuscript       # -> deliverables/
```

All models are trained on CPU; no accelerator is required. A single run takes roughly two
hours on a 24-core workstation and early-stops between epoch 25 and 50.

## Verification

Every quantitative claim was checked against the run directories rather than against previous
drafts. These scripts are the check, and they are run before any figure is rebuilt:

```bash
python src/code/verify_all_numbers.py   # 18 derived statistics recomputed
python src/code/verify_counts.py        # parameter counts, split sizes, data statistics
python src/code/check_xrefs.py          # section / table / figure cross-references
python src/code/full_audit.py           # figure geometry, caption consistency
```

Five rounds of review found errors that prose reading does not surface — a single training
seed reported as a five-seed mean, a one-arm standard deviation used where a paired one was
needed, a hard-coded t statistic, and two exceedance fractions divided by all grid cells
rather than the analysed land cells. Each correction is documented in `audit/`.

## Data

| Product | Source | Period |
|---|---|---|
| CPC unified gauge analysis, 0.25° | NOAA PSL | 2019-06-01 to 2022-03-08 |
| NCEP/NCAR R1 predictors | NOAA PSL | same |
| IFS HRES | WeatherBench 2 | same |

The domain is 20-45 °N, 105-130 °E on a 50 × 50 grid, of which 1,791 cells are analysed land.

Three chronologically ordered blocks are used, with no shared target date:

| Block | Start dates | Window |
|---|---|---|
| Training | 639 | 2019-06-01 to 2021-02-28 |
| Validation | 166 | 2021-03-19 to 2021-08-31 |
| Test | 176 | 2021-09-06 to 2022-02-28 |

## Licensing and citation

Code: MIT (see `LICENSE`). Text and figures: CC BY 4.0.

If you use this work, cite the manuscript; a Zenodo DOI for the archived release is recorded
in `DATA_AVAILABILITY.txt`.