"""Refresh data/sources/ecfr_14cfr.json from the official eCFR API (14 CFR Parts 89 and 107).

    python scripts/fetch_sources.py              # latest issue date
    python scripts/fetch_sources.py --date 2026-12-09

49 U.S.C. 44809 (data/sources/usc_49_44809.json) changes rarely and is kept as a static file.
"""
import argparse
import gzip
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "https://www.ecfr.gov/api/versioner/v1"
OUT = Path(__file__).resolve().parent.parent / "data" / "sources" / "ecfr_14cfr.json"
# The /full endpoint answers 406 unless the client accepts a compressed response.
UA = {"User-Agent": "droneops-fetch/0.1", "Accept-Encoding": "gzip"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        body = r.read()
        return gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body


def text_of(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_part(xml: bytes, part: str) -> list[dict]:
    root = ET.fromstring(xml)
    out = []
    for div6 in root.iter("DIV6"):
        sub = text_of(div6.find("HEAD")) if div6.find("HEAD") is not None else ""
        for s in div6.iter("DIV8"):
            paras = [text_of(e) for e in s if e.tag in ("P", "FP", "GPOTABLE", "NOTE")]
            paras = [p for p in paras if p]
            if not paras:
                continue  # [Reserved]
            head = text_of(s.find("HEAD")).replace("§ ", "", 1)
            out.append({"part": part, "section": s.get("N"), "heading": head, "subpart": sub,
                        "text": "\n".join(paras)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="eCFR issue date (YYYY-MM-DD); default: latest for title 14")
    args = ap.parse_args()
    date = args.date
    if not date:
        titles = json.loads(get(f"{API}/titles.json"))["titles"]
        date = next(t for t in titles if t["number"] == 14)["up_to_date_as_of"]
    sections = []
    for part in ("89", "107"):
        xml = get(f"{API}/full/{date}/title-14.xml?part={part}")
        got = parse_part(xml, part)
        print(f"Part {part}: {len(got)} sections")
        sections += got
    OUT.write_text(json.dumps({
        "source": "Electronic Code of Federal Regulations, Title 14 Parts 89 and 107",
        "url": "https://www.ecfr.gov/current/title-14", "as_of": date,
        "note": "US federal regulations: public domain. Refresh with scripts/fetch_sources.py.",
        "sections": sections}, indent=1, ensure_ascii=False))
    print(f"Wrote {OUT} (as of {date}). Rebuild the index: droneops index")


if __name__ == "__main__":
    main()
