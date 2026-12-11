import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("fetch_sources", Path(__file__).parent.parent / "scripts" / "fetch_sources.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

XML = b"""<?xml version="1.0"?><DIV5 N="107"><HEAD>PART 107</HEAD><DIV6 N="B">
<HEAD>Subpart B&#x2014;Operating Rules</HEAD>
<DIV8 N="107.51"><HEAD>&#xA7; 107.51 Operating limitations.</HEAD>
<P>(a) The groundspeed may not exceed <I>87 knots</I>.</P><CITA>[x]</CITA></DIV8>
<DIV8 N="107.5"><HEAD>&#xA7; 107.5 [Reserved]</HEAD></DIV8></DIV6></DIV5>"""


def test_parse_part_matches_shipped_format():
    got = fetch.parse_part(XML, "107")
    assert got == [{"part": "107", "section": "107.51", "heading": "107.51 Operating limitations.",
                    "subpart": "Subpart B—Operating Rules", "text": "(a) The groundspeed may not exceed 87 knots."}]
