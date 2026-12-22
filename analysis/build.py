"""Build the analysis tables from the three public sources.
usage: python build.py <dataset_folder> <oicsad_processed_folder> <out_folder>
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import load_fda_list, load_reports, flatten, vendor_root

data, oics, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
fda = load_fda_list(os.path.join(data, "aiml-devices-csv.csv"))
rep = flatten(load_reports(data))
rep = rep[rep.submission.isin(set(fda.submission))].drop_duplicates("mdr_report_key").reset_index(drop=True)

# ---- per-device table
g = rep.groupby("submission")
dev = fda.merge(g.size().rename("n_reports"), left_on="submission", right_index=True, how="left")
dev["n_reports"] = dev["n_reports"].fillna(0).astype(int)
for et in ["Malfunction", "Injury", "Death"]:
    dev["n_" + et.lower()] = dev.submission.map(rep[rep.event_type == et].groupby("submission").size()).fillna(0).astype(int)
dev["first_report"] = dev.submission.map(g.date_received.min())
dev["last_report"] = dev.submission.map(g.date_received.max())

# ---- CISA medical advisories
adv = pd.read_csv(os.path.join(oics, "advisories.csv"))
med = adv[adv.advisory_type == "ICSMA"].copy()
med["vendor_root"] = med.vendor.map(vendor_root)
FALSE_VENDOR = {"oxford"}  # same first word, different companies
shared = (set(med.vendor_root) & set(fda.vendor_root)) - {""} - FALSE_VENDOR
dev["vendor_has_advisory"] = dev.vendor_root.isin(shared)
dev["n_vendor_advisories"] = dev.vendor_root.map(med[med.vendor_root.isin(shared)].groupby("vendor_root").size()).fillna(0).astype(int)

GENERIC = set("""system systems software application applications version update suite platform solution solutions series
analysis medical device devices imaging image images with from that this and for pro plus view viewer mobile digital
automatic automated assist assisted detection diagnostic diagnosis ultrasound scanner monitor monitoring patient
cardiac heart lung brain breast chest spine dental workstation station module option options family portable
vulnerability vulnerabilities multiple products product enterprise information management server client portal
health care clinical edition premium advanced intelligent smart model models mode node unit units kit pack
general electric healthcare philips siemens medtronic abbott fujifilm stryker carestream roche change infinitt
alivecor boston scientific becton dickinson johnson biosense webster depuy covidien""".split())
def toks(s):
    return {t for t in re.split(r"[^a-z0-9]+", str(s).lower()) if len(t) >= 4 and t not in GENERIC and not t.isdigit()}
cand = []
for vr in sorted(shared):
    A = med[med.vendor_root == vr]
    F = fda[fda.vendor_root == vr]
    for _, a in A.iterrows():
        ta = toks(a.title)
        for _, f in F.iterrows():
            common = ta & toks(f.device)
            if common:
                cand.append({"vendor_root": vr, "advisory_id": a.advisory_id, "advisory_title": a.title,
                             "advisory_date": a.initial_release, "max_cvss": a.max_cvss_base,
                             "submission": f.submission, "fda_device": f.device, "decision_date": f.decision_date.date(),
                             "shared_tokens": " ".join(sorted(common)), "same_product": ""})
cand = pd.DataFrame(cand)

rep.to_csv(os.path.join(out, "reports.csv"), index=False)
dev.to_csv(os.path.join(out, "devices.csv"), index=False)
med.to_csv(os.path.join(out, "cisa_medical_advisories.csv"), index=False)
cand.to_csv(os.path.join(out, "cisa_product_candidates.csv"), index=False)
summary = {
    "fda_devices": int(len(fda)), "fda_supplement_entries_not_queried": int(fda.is_supplement.sum()),
    "fda_list_last_decision": str(fda.decision_date.max().date()), "reports": int(len(rep)),
    "devices_with_reports": int((dev.n_reports > 0).sum()),
    "cisa_medical_advisories": int(len(med)), "cisa_advisory_span": [str(med.initial_release.min()), str(med.initial_release.max())],
    "shared_vendor_roots": sorted(shared), "fda_devices_from_advised_vendors": int(dev.vendor_has_advisory.sum()),
    "product_candidates": int(len(cand)), "candidate_devices": int(cand.submission.nunique()) if len(cand) else 0,
    "candidate_advisories": int(cand.advisory_id.nunique()) if len(cand) else 0,
}
json.dump(summary, open(os.path.join(out, "build_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
