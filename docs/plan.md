# Research plan: failures of FDA-listed AI-enabled devices in public US records

Written 21 Dec 2026, before any label was assigned and before any model was trained.

## Sources

- FDA list of AI-enabled medical devices: 1,709 entries, last decision 30 Sep 2026. 4 PMA supplement entries cannot be matched by number and are set aside.
- FDA MAUDE through openFDA (data updated 9 Dec 2026): 2,580 reports whose PMA/PMN number is on the list, downloaded 21 Dec 2026.
- CISA ICS medical advisories (ICSMA) as packaged in OICSAD v0.1.0 (Zenodo, doi 10.5281/zenodo.22985480, md5 of the zip checked): 188 advisories, 9 Jul 2016 to 10 Sep 2026. CISA is the primary source; OICSAD is the prepared copy.

## What was already seen during profiling (descriptive, not hypotheses)

- 116 of 1,705 queried devices have at least one report; the six largest devices hold 1,649 of 2,580 reports.
- Event types: 2,166 malfunction, 391 injury, 16 death, 7 other.
- A keyword search for security terms matched 2 reports and both were false matches.
- Keyword cues: 523 reports match an algorithm cue, 350 more a software cue.
- 15 company groups appear in both the FDA list and the medical advisories, covering 332 listed devices; a title-token match gives 11 device-advisory candidate pairs (6 advisories).
- Report totals by download chunk suggested older devices have more reports.

## Paper 1: which reports describe a failure of the analytic function?

Gold labels: 300 reports (200 random with at most 25 per device; 100 from reports with a software or algorithm cue), six categories, one annotator for all and a second for 60. Target class: ALGORITHM.

- H1. FDA problem codes that name software or algorithms catch fewer than half of the reports labelled ALGORITHM (recall below 0.50, random stratum).
- H2. A TF-IDF logistic regression beats the keyword rule on F1 for ALGORITHM by at least 0.05, with 5-fold cross-validation grouped by device.
- H3. The same model scores at least 0.10 F1 higher under a random split than under the device-grouped split.
- Agreement is reported as Cohen's kappa on the 60 double-labelled reports. Below 0.60 the label guide is revised and the change is logged.

## Paper 2: how visible are AI-device problems in the two federal records?

- H4. The share of devices with at least one report is at least three times higher for devices cleared before 2022 than for devices cleared in 2024 to 2026.
- H5. Weighted to all 2,580 reports, fewer than 20% describe an ALGORITHM failure.
- H6 (two-sided, exploratory). The share of injury or death reports differs between ALGORITHM reports and the rest.
- Descriptive: concentration of reports across devices, absence of security events in MAUDE, and product-level overlap between the FDA list and CISA medical advisories after manual review of the candidate pairs.

## Limits fixed in advance

A device without a report is a device without a filed report. MAUDE is passive, under-reported and written mostly by manufacturers. Matching by submission number misses reports filed under another number or none. Advisory matching uses titles only.
