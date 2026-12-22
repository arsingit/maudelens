"""Shared loaders and name normalisation for the AI-device surveillance project."""
import json, re, glob, os
import pandas as pd

STOP = set("""inc incorporated ltd limited llc corp corporation co company gmbh ag sa sas srl bv nv ab as kk plc pte pty lp
medical systems system healthcare health solutions solution usa us america americas international global technologies technology
tech devices device diagnostics diagnostic imaging group holdings the of and for labs laboratories laboratory sciences science
software digital ai research products product north europe japan china korea israel france germany shanghai beijing shenzhen
hangzhou suzhou wuhan nanjing chengdu guangzhou tokyo seoul intelligence intelligent innovation innovations operations
manufacturing mfg services service care clinical electronics electric instruments instrument equipment""".split())
ALIAS = {"general": "ge", "ge": "ge", "becton": "bd", "bd": "bd", "koninklijke": "philips", "philips": "philips",
         "siemens": "siemens", "johnson": "jnj", "biosense": "jnj", "depuy": "jnj", "ethicon": "jnj", "animas": "jnj",
         "st": "abbott", "abbott": "abbott", "hillrom": "baxter", "hill": "baxter", "baxter": "baxter", "welch": "baxter",
         "smiths": "icu", "icu": "icu", "carefusion": "bd", "covidien": "medtronic", "medtronic": "medtronic",
         "draeger": "drager", "dräger": "drager", "drager": "drager", "braun": "bbraun",
         "spacelabs": "spacelabs", "fujifilm": "fujifilm", "fuji": "fujifilm", "canon": "canon", "toshiba": "canon",
         "united": "unitedimaging", "uih": "unitedimaging", "zoll": "zoll", "roche": "roche", "ventana": "roche",
         "boston": "bostonscientific", "stryker": "stryker", "carestream": "carestream", "insulet": "insulet",
         "natus": "natus", "hologic": "hologic", "varian": "siemens", "biomerieux": "biomerieux", "bioMerieux": "biomerieux"}

def vendor_root(name):
    """Coarse company key: first informative token, with a small alias table for groups."""
    if not isinstance(name, str):
        return ""
    s = name.lower().replace("&", " ").replace("é", "e")
    toks = [t for t in re.split(r"[^a-z0-9äöü]+", s) if t]
    for t in toks:
        if t in ALIAS:
            return ALIAS[t]
    toks = [t for t in toks if t not in STOP and len(t) > 1]
    return toks[0] if toks else ""

def load_fda_list(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = ["decision_date", "submission", "device", "company", "panel", "product_code"]
    df["submission"] = df["submission"].str.strip()
    df["decision_date"] = pd.to_datetime(df["decision_date"], format="%m/%d/%Y")
    df["decision_year"] = df["decision_date"].dt.year
    df["is_supplement"] = df["submission"].str.contains("/")
    df["vendor_root"] = df["company"].map(vendor_root)
    return df

def load_reports(folder):
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, "maude_ai_reports_part*.json"))):
        with open(p, encoding="utf-8") as f:
            rows += json.load(f)["results"]
    return rows

def narrative(r, kinds=None):
    parts = []
    for m in r.get("mdr_text") or []:
        if kinds is None or m.get("text_type_code") in kinds:
            t = (m.get("text") or "").strip()
            if t:
                parts.append(t)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()

def flatten(rows):
    out = []
    for r in rows:
        d = (r.get("device") or [{}])[0]
        pp = r.get("product_problems") or []
        pat = sorted({x for p in (r.get("patient") or []) for x in (p.get("patient_problems") or []) if x})
        out.append({
            "mdr_report_key": r.get("mdr_report_key"), "report_number": r.get("report_number"),
            "submission": (r.get("pma_pmn_number") or "").split(" ")[0], "date_received": r.get("date_received"),
            "year": int(r["date_received"][:4]), "event_type": r.get("event_type"),
            "brand_name": d.get("brand_name"), "generic_name": d.get("generic_name"),
            "manufacturer": d.get("manufacturer_d_name") or r.get("manufacturer_name"),
            "report_product_code": d.get("device_report_product_code"),
            "specialty": (d.get("openfda") or {}).get("medical_specialty_description"),
            "device_class": (d.get("openfda") or {}).get("device_class"),
            "product_problems": "; ".join(dict.fromkeys(x for x in pp if x)),
            "patient_problems": "; ".join(pat),
            "source_type": "; ".join(r.get("source_type") or []) if isinstance(r.get("source_type"), list) else r.get("source_type"),
            "event_text": narrative(r, {"Description of Event or Problem"}),
            "mfr_text": narrative(r, {"Additional Manufacturer Narrative"}),
            "text": narrative(r),
        })
    return pd.DataFrame(out)
