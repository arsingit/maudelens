#!/bin/sh
# Reruns the analyses of both papers. Run inside this folder after the steps in README.md (data/ filled, csaf/ cloned).
# Steps marked "network" read live sources (openFDA), so later runs can differ as the database changes.
set -e
mkdir -p out
# ---- Paper 1
python3 p1_codes.py > out/p1_codes.log          # main table, intervals, masking, time split (about 5 min)
python3 p1_codes_extra.py                        # product lookup, exact repeats
python3 p1_checks_a.py > out/p1_checks_a.log     # folds, ranking, weighting, categories
python3 p1_checks_b.py > out/p1_checks_b.log     # near repeats, masking check, code variants
python3 p1_fixed_test.py > out/p1_fixed_test.log # fixed test, ten draws (about 6 min)
python3 p1_refit_bootstrap.py 0 110 & python3 p1_refit_bootstrap.py 1 110; wait; python3 p1_refit_summary.py
python3 p1_followup_dates.py                     # network
python3 p1_time_split.py > out/p1_time_split.log
if [ "$ENCODER" = "1" ]; then                    # needs the second environment, see README.md (about 50 min on two CPU cores)
  python3 p1_encoder.py; python3 p1_encoder_tune.py
fi
if [ -f out/roberta_mean.npy ]; then
  python3 p1_encoder_ci.py; python3 p1_budget_alarms.py > out/p1_budget_alarms.log; python3 p1_alarm_counts.py > out/p1_alarm_counts.log; python3 p1_swap_alarm_details.py; python3 p1_fig_f1.py
fi
# ---- Paper 2
python3 p2_followup.py > out/p2_followup.log
python3 p2_csaf_products.py; python3 p2_product_screen.py > out/p2_product_screen.log; python3 p2_levels.py > out/p2_levels.log
python3 p2_security_control.py > out/p2_security_control.log   # network
python3 p2_audit_fetch.py > out/p2_audit_fetch.log             # network
python3 p2_audits.py > out/p2_audits.log                       # network
python3 p2_checks.py > out/p2_checks.log
python3 p2_fig_time.py; python3 p2_fig_year.py
python3 p1_swap_product_code.py > out/p1_swap_product_code.log   # about 6 min
[ -f out/roberta_mean.npy ] && python3 figures_from_tables.py > out/figures.log
# ---- added 23 Dec: wider cohort (Paper 1) and matched cohort without AI (Paper 2); both need the network
python3 p1_wider_fetch.py > out/p1_wider_fetch.log; python3 p1_wider_cohort.py > out/p1_wider_cohort.log   # about 15 min
python3 p2_nonai_cohort.py > out/p2_nonai_cohort.log; python3 p2_nonai_paired.py > out/p2_nonai_paired.log
