# Supplement to the two papers, version of 23 December 2026

No result here depends on hand labels or on labels made by a language model.

Paper 1
- `p1_results.json`, `p1_extra.json`: all scores, intervals, checks, the lookup baseline and the run without repeated texts
- `p1_reports.csv`: submission number, year received (yy), target and software-code target for 2,487 reports
- `p1_devices.csv`: manufacturer group and number of reports for each device; the weight of a report is min(1, 25 / reports)
- `p1_votes.csv`: twelve digits per report, each 0 to 5: how many of the five seeds flag it. Order: lr_random, lr_device, lr_vendor, svm_random, svm_device, svm_vendor, cnb_random, cnb_device, cnb_vendor, vec_random, vec_device, vec_vendor (vendor = manufacturer folds)
- `p1_folds_random.csv`, `p1_folds_device.csv`, `p1_folds_manufacturer.csv`: five digits per report, the fold in seeds 0 to 4
- `p1_checks.json`: fold make-up, ranking and review budget, weighting, fixed test, near repeats, masking check, code variants, time split, encoder scores and intervals, alarms by company (vendor = manufacturer)
- `p1_encoder_predictions.csv`: RoBERTa encoder; for the frozen variant how many of five seeds flag the report, for the tuned variant 0 or 1 (first seed)

Codes that make a report positive:
- Incorrect, Inadequate or Imprecise Result or Readings
- High Readings
- Low Readings
- False Negative Result
- False Positive Result
- Incorrect Or Inadequate Test Results
- High Test Results
- Low Test Results
- Incorrect Measurement
- Missing Test Results
- Unable to Obtain Readings
- Inaccurate Information
- Application Program Problem: Parameter Calculation Error
- Application Program Problem: Dose Calculation Error
- False Reading From Device Non-Compliance

Software codes (second target): any code containing Software, Algorithm or Program.

Paper 2
- `p2_results.json`: follow-up analysis, audits, advisory levels
- `maude_nonmatch_audit_raw.csv`, `maude_nonmatch_audit_found.csv`: the 150 audited devices and the ten hits
- `security_control_set.csv`: the 798 MAUDE reports with a security problem code, and whether the fixed list matched
- `csaf_products.csv`: affected products in 197 CISA medical advisories
- `cisa_pairs_same_vendor.csv`, `cisa_pairs_other_vendor.csv`: every name pair; `cisa_links_judged.csv`: links with level and the rule that set it
- `p2_checks.json`: projected share with interval, the same devices with and without a fixed window, radiology alone, devices under observation, stated scope by first release date

Both papers
- the scripts that produced these files are in `../analysis/`
- `input_manifest.csv`: size and SHA-256 checksum of every input file

Rules for the levels
- family, GE: Vivid, LOGIQ, Voluson, Venue, Versana (ICSMA-20-049-02; EchoPAC and Vscan are excluded by the advisory); SIGNA, Revolution, Discovery MI, Definium, Xeleris (ICSMA-20-343-01)
- family, Philips: EPIQ, Affiniti, Sparq (ICSMA-20-177-01); INFINITT PACS (ICSMA-25-100-01); Dario (ICSMA-25-058-01)
- stated scope: the advisory names the family or product with all versions, and the device was decided no later than the last revision of the advisory

Security terms: `cyber|hack|malware|ransomware|unauthori[sz]ed access|vulnerabilit|security (patch|breach|incident|update|flaw)|data breach|phishing|\bvirus\b|intrusion|\bcve-|exploit`
