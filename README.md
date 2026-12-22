# MAUDElens

The FDA lists 1,709 AI-enabled medical devices. MAUDElens shows what two public US records say about their failures, and how much they leave out.

https://github.com/user-attachments/assets/2d719f9f-e3cf-42fb-8af6-600a4292ad04

The classifier scores in the video are from an earlier version and have been replaced by the ones below.

It links three public sources: the FDA list of AI-enabled devices, FDA adverse event reports (MAUDE, through openFDA) and CISA medical advisories. For every device it counts reports, flags the ones that concern the software's analytic output, and checks whether the vendor has a security advisory. It works offline on files you download yourself.

An interactive copy of the recorded results is in [`demo/index.html`](demo/index.html). Open it in a browser, or serve the repository with GitHub Pages.

## What it found (data to 9 Dec 2026)

- 116 of 1,705 devices (6.8%) have any MAUDE report. Six devices hold 64% of the 2,580 reports.
- 451 reports describe an algorithm problem in their text but carry no software or algorithm problem code from FDA's own coding.
- No report describes a security event. The one keyword match was the product name CyberKnife.
- CISA's affected-product sections name the product family of 86 listed devices, including four of the six with the most MAUDE reports. No affected version could be confirmed for a listed submission.
- Older devices have a report more often so far. Within the same 12 months of follow-up the comparison is too imprecise to show a difference.
- Text classifiers that find wrong-result reports score F1 0.94 with random folds, 0.52 on new devices and 0.38 on new manufacturers. A lookup that never reads the text scores 0.91 with random folds.

The analysis files behind these numbers are in [`supplement/`](supplement/), and the scripts that produced them are in [`analysis/`](analysis/).

The target is the problem code filed with each report; no hand or AI labels are used. See [`docs/deviation_log.md`](docs/deviation_log.md).

![F1 by validation setting](images/p1_f1_by_split.svg)

## Using it

```
maudelens demo
maudelens run   --devices fda_list.csv --reports reports_folder --advisories advisories.csv
maudelens train --labels my_labels.csv
```

`run` writes `devices.csv`, `reports_flagged.csv`, `summary.json` and an HTML report. `train` fits a text model on your own labelled reports and tests it twice, once on a random split and once with every device kept out of its own training fold, so you can see the gap. A rendered sample report is in [`examples/sample_report.html`](examples/sample_report.html).

## Who it is for

Researchers and students who study postmarket safety of medical AI, and regulatory or quality teams at device makers who want to see how their products appear in public records.

## Reading the numbers

A device without a report is a device without a filed report. MAUDE is a passive system; FDA states that its data cannot be used to estimate or compare event rates. Reports are matched by submission number, so a report filed under another number is missed. Flags are keyword and code matches and do not confirm a cause.

## Getting the tool

The source of the tool is kept in a private repository. For research access, open an issue or contact the author. The analysis code of the two papers is public in [`analysis/`](analysis/).

## Data

FDA list of AI-enabled medical devices (fda.gov), MAUDE through the openFDA device event API, and CISA ICS medical advisories as packaged in OICSAD v0.1.0 (doi:10.5281/zenodo.22985480). All three are public. MAUDElens does not redistribute the full data.
