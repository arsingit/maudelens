# Analysis code for the two papers

These are the scripts that produced every number, table and figure in

- Paper 1, "Text-Based Security Monitoring of Medical AI in MAUDE Weakens on Unseen Manufacturers"
- Paper 2, "Linking CISA Vulnerability Advisories to FDA Reports on AI Medical Devices"

They are short research scripts, kept as they were run. The MAUDElens tool itself is not part of this folder. Results of the runs are in [`../supplement/`](../supplement/).

## Set-up

```
pip install -r requirements.txt
python -m spacy download en_core_web_md
git clone --depth 1 https://github.com/cisagov/CSAF csaf
mkdir -p data out
```

Put three public inputs into `data/`:

1. `aiml-devices-csv.csv`: the FDA list of AI-enabled medical devices (fda.gov, decisions to 30 Sep 2026).
2. The MAUDE reports: `python fetch_maude.py data/aiml-devices-csv.csv data` downloads them from openFDA (about two minutes, no key needed).
3. OICSAD v0.1.0 (doi:10.5281/zenodo.22985480), unpacked anywhere.

Then build the tables and run everything:

```
python build.py data <OICSAD folder>/data/processed data
sh run_all.sh
```

`supplement/input_manifest.csv` has the size and SHA-256 checksum of every input file we used. openFDA and the CSAF repository change over time, so a later download can differ from ours.

## What each script does

| Script | Paper | Output |
|---|---|---|
| `fetch_maude.py`, `build.py`, `common.py`, `api.py` | both | download, the tables `reports.csv` and `devices.csv`, manufacturer groups (`vendor_root` in `common.py`) |
| `p1_codes.py` | 1 | target, models, three kinds of folds, intervals, masking, split by time (Tables II and III, Fig. 4) |
| `p1_codes_extra.py` | 1 | product lookup, exact repeats |
| `p1_setup.py` | 1 | shared start of the check scripts |
| `p1_checks_a.py` | 1 | make-up of the folds, ranking and review budget (Fig. 3), weighting, product categories |
| `p1_checks_b.py` | 1 | near repeats, naming the manufacturer from masked text, code variants |
| `p1_fixed_test.py`, `p1_swap_product_code.py` | 1 | fixed test with equal training size and class balance (Fig. 5a), and the same where another maker shares the product code |
| `p1_refit_bootstrap.py`, `p1_refit_summary.py` | 1 | interval with refitting |
| `p1_followup_dates.py`, `p1_time_split.py` | 1 | follow-up dates from openFDA, split by time with and without later text (Fig. 5b) |
| `p1_encoder.py`, `p1_encoder_tune.py`, `p1_encoder_ci.py` | 1 | RoBERTa encoder, frozen and with two tuned layers |
| `p1_budget_alarms.py`, `p1_alarm_counts.py`, `p1_swap_alarm_details.py` | 1 | ranking within folds, alarms by company (Fig. 6) |
| `p1_fig_f1.py` | 1 | Fig. 2 |
| `p2_followup.py` | 2 | who has a report, cohorts, fixed windows (Table II) |
| `p1_clinical_bert_colab.ipynb`, `p1_clinical_bert_scores.py` | 1 | Bio_ClinicalBERT with all layers tuned (needs a GPU; the notebook reads `supplement/p1_colab_folds.csv` joined to the report text) and its scores (Table II) |
| `p1_wider_fetch.py`, `p1_wider_cohort.py` | 1 | other devices with the same product codes: download and the three kinds of folds (section "A wider cohort") |
| `p2_nonai_cohort.py`, `p2_nonai_paired.py` | 2 | matched devices without AI: MAUDE visibility and advisory families |
| `p2_csaf_products.py`, `p2_product_screen.py`, `p2_levels.py` | 2 | affected products in the advisories, candidate pairs, levels of match (Figs. 3 and 6, Table III) |
| `p2_security_control.py` | 2 | reports with a security problem code |
| `p2_audit_fetch.py`, `p2_audits.py` | 2 | audit of devices without a report (Fig. 4), control shares |
| `p2_checks.py` | 2 | projection of the audit, same devices with and without a window, scope by first release date, general advisory series |
| `p2_fig_time.py`, `p2_fig_year.py` | 2 | Figs. 5 and 2 |
| `figures_from_tables.py` | both | Paper 1 Figs. 3 to 6, Paper 2 Figs. 3, 4 and 6 |
| `flowcharts/` | both | Fig. 1 of each paper (needs Chrome and `npm install flat-color-icons`) |

## The encoder

`p1_encoder.py` and `p1_encoder_tune.py` need a second environment (`requirements-encoder.txt`, Python 3.12) and take about 50 minutes on two CPU cores. `sh run_all.sh` skips them unless `ENCODER=1` is set; the scripts after them run when `out/roberta_mean.npy` exists.

## Checked

On 23 December 2026 the scripts were run again from an empty folder, in the order of `run_all.sh`. `build.py` gave tables identical to ours, a fresh download from openFDA returned the same 2,580 reports, and every result file and table of both papers came out identical to the one we used. The two encoder scripts were not run a second time; the scripts that depend on them used the saved encoder output. `figures_from_tables.py` and `p1_swap_product_code.py` were added later the same day; the figures were redrawn from the folder and are identical.
