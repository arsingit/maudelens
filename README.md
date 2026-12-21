# MAUDElens

The FDA lists 1,709 AI-enabled medical devices. MAUDElens shows what two public US records say about their failures, and how much they leave out.

https://github.com/user-attachments/assets/2d719f9f-e3cf-42fb-8af6-600a4292ad04

It links three public sources: the FDA list of AI-enabled devices, FDA adverse event reports (MAUDE, through openFDA) and CISA medical advisories. For every device it counts reports, flags the ones that concern the software's analytic output, and checks whether the vendor has a security advisory. It works offline on files you download yourself.

![MAUDElens demo page](images/app.png)

An interactive copy of the recorded results is in [`demo/index.html`](demo/index.html). Open it in a browser, or serve the repository with GitHub Pages.

## What it found (data to 9 Dec 2026)

- 116 of 1,705 devices (6.8%) have any MAUDE report. Six devices hold 64% of the 2,580 reports.
- 451 reports describe an algorithm problem in their text but carry no software or algorithm problem code from FDA's own coding.
- No report describes a security event. The one keyword match was the product name CyberKnife.
- 328 listed devices come from 15 vendor groups named in CISA medical advisories; a product-name match finds 11 candidate pairs, most of them a different product of the same family.
- On 300 labelled reports, a text classifier scores F1 0.79 on a random split and 0.45 on devices it has not seen. A plain keyword rule scores 0.71.

The labelled results are provisional: the labels were drafted with an AI assistant and are still being checked by hand. See [`docs/deviation_log.md`](docs/deviation_log.md).

![F1 by method](images/p1_f1_by_method.png)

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

The source is kept in a private repository. For research access, open an issue or contact the author.

## Data

FDA list of AI-enabled medical devices (fda.gov), MAUDE through the openFDA device event API, and CISA ICS medical advisories as packaged in OICSAD v0.1.0 (doi:10.5281/zenodo.22985480). All three are public. MAUDElens does not redistribute the full data.
