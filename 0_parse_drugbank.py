
"""
Program 0 — Parse DrugBank XML into flat CSVs
=============================================
Reconstructed Step-0 of the KG-builder pipeline.

This script reads the full DrugBank database (XML, distributed as a .zip) and
flattens the three slices the rest of the pipeline needs into plain CSV files:

    drugbank.xml.zip
          │
          ▼  (this script)
    ├── drugbank_drugs.csv     one row per drug        (identity table)
    ├── drugbank_ddi.csv       one row per DDI edge     (drug ↔ drug)
    └── drugbank_targets.csv   one row per drug-protein (drug ↔ gene, the BKG)

Usage:
    python3 0_parse_drugbank.py                         # reads ./drugbank.xml.zip
    python3 0_parse_drugbank.py --xml drugbank.xml      # or an unzipped file
    python3 0_parse_drugbank.py --xml new_release.zip   # a newer DrugBank release

Why a streaming parser?
    The full DrugBank XML is ~1.4 GB unzipped.  Loading it into a DOM would use
    many GB of RAM.  We use xml.etree.ElementTree.iterparse, which walks the file
    as a stream and lets us free each <drug> element the moment we are done with
    it — constant memory, works on a laptop.

Output schemas (must stay byte-compatible with the existing pipeline):
    drugbank_drugs.csv   : drugbank_id,name,type,cas_number,groups,synonyms
    drugbank_ddi.csv     : drug_id,drug_name,partner_id,partner_name,description
    drugbank_targets.csv : drug_id,drug_name,category,gene_name,hgnc_id,
                           genatlas,polypeptide_name,uniprot_id
"""

import csv
import sys
import zipfile
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).parent

DEFAULT_XML  = ROOT / "drugbank.xml.zip"
OUT_DRUGS    = ROOT / "drugbank_drugs.csv"
OUT_DDI      = ROOT / "drugbank_ddi.csv"
OUT_TARGETS  = ROOT / "drugbank_targets.csv"

# DrugBank XML lives in a default namespace; every tag is "{ns}tag".
NS = "{http://www.drugbank.ca}"

# The four protein-relationship categories DrugBank records for each drug.
# All four are flattened into drugbank_targets.csv with the `category` column
# recording which one it was — the BKG builder (2_pull_edges.py) treats all of
# them as "Compound binds Gene" (CbG) edges.
TARGET_CATEGORIES = ["targets", "enzymes", "transporters", "carriers"]


def tag(elem) -> str:
    """Strip the namespace from an element tag: '{ns}name' -> 'name'."""
    return elem.tag[len(NS):] if elem.tag.startswith(NS) else elem.tag


def find(elem, path: str):
    """Namespace-aware find: find(drug, 'name') -> <name> child element."""
    return elem.find(NS + path)


def findall(elem, path: str):
    return elem.findall(NS + path)


def text(elem, path: str, default: str = "") -> str:
    """Return the stripped text of a child element, or default if missing/empty."""
    child = find(elem, path)
    if child is not None and child.text:
        return child.text.strip()
    return default


def primary_id(drug) -> str:
    """The primary DrugBank ID (e.g. DB00001).  Each drug has several IDs;
    exactly one carries primary="true"."""
    for did in findall(drug, "drugbank-id"):
        if did.get("primary") == "true" and did.text:
            return did.text.strip()
    # fallback: first id
    first = find(drug, "drugbank-id")
    return first.text.strip() if first is not None and first.text else ""


def open_xml_stream(xml_path: Path):
    """
    Return a file-like object streaming the DrugBank XML, whether the input is a
    raw .xml or a .zip containing exactly one .xml member.
    """
    if xml_path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(xml_path)
        inner = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if not inner:
            sys.exit(f"No .xml file found inside {xml_path}")
        return zf.open(inner[0])
    return open(xml_path, "rb")


# ── row extractors ─────────────────────────────────────────────────────────────

def drug_row(drug, db_id, name):
    """One identity row → drugbank_drugs.csv"""
    dtype = drug.get("type", "")                       # attribute: biotech / small molecule
    cas   = text(drug, "cas-number")
    groups = "|".join(
        g.text.strip() for g in findall(find(drug, "groups") or ET.Element("x"), "group")
        if g.text
    ) if find(drug, "groups") is not None else ""
    syns_el = find(drug, "synonyms")
    synonyms = "|".join(
        s.text.strip() for s in (findall(syns_el, "synonym") if syns_el is not None else [])
        if s.text and s.text.strip()
    )
    return [db_id, name, dtype, cas, groups, synonyms]


def ddi_rows(drug, db_id, name):
    """One row per drug-drug interaction → drugbank_ddi.csv"""
    out = []
    di_el = find(drug, "drug-interactions")
    if di_el is None:
        return out
    for di in findall(di_el, "drug-interaction"):
        partner_id   = text(di, "drugbank-id")
        partner_name = text(di, "name")
        desc         = text(di, "description")
        out.append([db_id, name, partner_id, partner_name, desc])
    return out


def _external_id(polypeptide, resource_name: str) -> str:
    """Pull one external identifier (e.g. HGNC, GenAtlas, UniProt) from a polypeptide."""
    ext = find(polypeptide, "external-identifiers")
    if ext is None:
        return ""
    for e in findall(ext, "external-identifier"):
        res = text(e, "resource")
        if res == resource_name:
            return text(e, "identifier")
    return ""


def target_rows(drug, db_id, name):
    """
    One row per drug-protein relationship → drugbank_targets.csv
    Flattens targets + enzymes + transporters + carriers, recording which
    category each came from.  Only entries with a resolvable gene name are kept
    (matches the existing CSV, which has a gene_name on every row).
    """
    out = []
    for cat_plural in TARGET_CATEGORIES:
        container = find(drug, cat_plural)
        if container is None:
            continue
        category = cat_plural[:-1]                       # 'targets' -> 'target'
        # each container holds <target>/<enzyme>/<transporter>/<carrier> children
        for entry in list(container):
            poly = find(entry, "polypeptide")
            if poly is None:
                continue
            gene_name = text(poly, "gene-name")
            if not gene_name:
                continue                                  # skip rows with no gene
            hgnc     = _external_id(poly, "HUGO Gene Nomenclature Committee (HGNC)")
            genatlas = _external_id(poly, "GenAtlas")
            uniprot  = poly.get("id", "")                 # polypeptide id attr = UniProt
            out.append([db_id, name, category, gene_name, hgnc, genatlas, "", uniprot])
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Parse DrugBank XML into flat CSVs.")
    ap.add_argument("--xml", default=str(DEFAULT_XML),
                    help="Path to drugbank.xml or drugbank.xml.zip (default: ./drugbank.xml.zip)")
    args = ap.parse_args()

    xml_path = Path(args.xml)
    if not xml_path.exists():
        sys.exit(f"Input not found: {xml_path}")

    print(f"Reading {xml_path} …")
    stream = open_xml_stream(xml_path)

    f_drugs = open(OUT_DRUGS, "w", newline="", encoding="utf-8")
    f_ddi   = open(OUT_DDI,   "w", newline="", encoding="utf-8")
    f_tgt   = open(OUT_TARGETS, "w", newline="", encoding="utf-8")
    w_drugs = csv.writer(f_drugs)
    w_ddi   = csv.writer(f_ddi)
    w_tgt   = csv.writer(f_tgt)
    w_drugs.writerow(["drugbank_id", "name", "type", "cas_number", "groups", "synonyms"])
    w_ddi.writerow(["drug_id", "drug_name", "partner_id", "partner_name", "description"])
    w_tgt.writerow(["drug_id", "drug_name", "category", "gene_name",
                    "hgnc_id", "genatlas", "polypeptide_name", "uniprot_id"])

    n_drugs = n_ddi = n_tgt = 0

    # iterparse fires an 'end' event when each element is fully read.
    # We act only on top-level <drug> elements (depth matters: <drug> also appears
    # nested inside <mixtures>/<products>, so we guard on having a primary id).
    context = ET.iterparse(stream, events=("end",))
    for event, elem in context:
        if tag(elem) != "drug":
            continue
        # Real top-level drug records carry a type= attribute (biotech / small
        # molecule).  <drug> also appears nested inside <pathways> and elsewhere
        # as a bare reference with no type — those must be skipped.
        if not elem.get("type"):
            continue
        db_id = primary_id(elem)
        if not db_id:                      # defensive: no primary id — skip
            continue
        name = text(elem, "name")

        w_drugs.writerow(drug_row(elem, db_id, name));  n_drugs += 1
        for row in ddi_rows(elem, db_id, name):
            w_ddi.writerow(row);          n_ddi += 1
        for row in target_rows(elem, db_id, name):
            w_tgt.writerow(row);          n_tgt += 1

        if n_drugs % 1000 == 0:
            print(f"  … {n_drugs} drugs parsed")

        elem.clear()                       # free memory — critical for the big file

    for fh in (f_drugs, f_ddi, f_tgt):
        fh.close()

    print("\nDone.")
    print(f"  {OUT_DRUGS.name:24s} {n_drugs:>8,} rows")
    print(f"  {OUT_DDI.name:24s} {n_ddi:>8,} rows")
    print(f"  {OUT_TARGETS.name:24s} {n_tgt:>8,} rows")


if __name__ == "__main__":
    main()
