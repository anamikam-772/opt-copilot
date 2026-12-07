"""Parsing tests on small SYNTHETIC fixtures (not real regulation text): they check
structure handling only. Real documents are fetched by opt_copilot.ingest.run."""

from datetime import date

from opt_copilot.ingest.chunk import (
    ParagraphTracker,
    chunk_ecfr_xml,
    chunk_federal_register,
    chunk_html,
    fr_status,
)

ECFR_FIXTURE = """<?xml version="1.0"?>
<DIV8 N="214.2" TYPE="SECTION"><HEAD>&#167; 214.2 Special requirements (TEST FIXTURE)</HEAD>
<P>(e) <I>Other class.</I> Synthetic text not about students.</P>
<P>(f) <I>Students.</I>&#8212;(1) <I>Admission.</I> Synthetic admission text.</P>
<P>(i) Synthetic roman one.</P>
<P>(ii) Synthetic roman two.</P>
<P>(2) <I>Second.</I> Synthetic second paragraph.</P>
<P>(i) Synthetic.</P>
<P>(A) Synthetic capital A.</P>
<P>(<I>1</I>) Synthetic italic one.</P>
<P>(<I>2</I>) Synthetic italic two about unemployment days.</P>
<P>(B) Synthetic capital B.</P>
<P>(ii) Synthetic roman two under (2).</P>
<P>(g) <I>Next class.</I> Synthetic text.</P>
</DIV8>"""


def test_tracker_paths():
    t = ParagraphTracker()
    seq = ["f", "1", "i", "ii", "2", "i", "A", "1", "2", "B", "ii", "3", "g"]
    labels = []
    for m in seq:
        t.push(m)
        labels.append(t.label())
    assert labels == ["(f)", "(f)(1)", "(f)(1)(i)", "(f)(1)(ii)", "(f)(2)", "(f)(2)(i)", "(f)(2)(i)(A)",
                      "(f)(2)(i)(A)(1)", "(f)(2)(i)(A)(2)", "(f)(2)(i)(B)", "(f)(2)(ii)", "(f)(3)", "(g)"]


# Paragraph markers of 8 CFR 214.2(f), in order, as of the 2026-12-04 eCFR version.
# One token per paragraph; commas join markers in the same paragraph; "~" = after an
# em dash; "-" = no marker. Markers only, no regulation text.
REAL_214_2_F = (
    "f - 1,~i A B C D ii A B C iii 2 3 4 i ii 5,~i A B C D E ii B C D E iii iv v vi vii 1 2 3 B C D "
    "viii 6,~i A B C 1 2 D E F G H ii iii A B C D E iv 7,~i A B C 1 2 i ii iii ii iii,~A B iv v vi "
    "vii viii 8,~i A B 1 2 3 C D E F G H ii iii iv 9,~i ii,~A B C D 1 2 3 4 E F,~1 2 iii 10 i ii,~A "
    "1 2 3 B C 1 2 i ii iii 3 4 5 6 7 ii iii iv 8 9 ii iii 10 i ii iii 11 D E 11,~i A B,~1 2 C D ii A "
    "B C iii A B C 12,~i ii A B 13 ii 14 15 i ii,~A,~1 2 B C 16,~i A B C D E F 1 2 ii 17 18,~i A B ii "
    "iii iv 19 20"
)


def test_tracker_on_real_214_2_f_sequence():
    t = ParagraphTracker()
    labels = []
    for para in REAL_214_2_F.split():
        if para != "-":
            for m in para.split(","):
                t.push(m.lstrip("~"))
        labels.append(t.label())
    assert all(lbl.startswith("(f)") for lbl in labels), [lbl for lbl in labels if not lbl.startswith("(f)")]
    for must in ["(f)(5)(vii)(B)", "(f)(10)(ii)(C)(7)(ii)", "(f)(10)(ii)(C)(11)", "(f)(10)(ii)(D)",
                 "(f)(10)(ii)(E)", "(f)(11)(i)(B)(2)", "(f)(11)(iii)(C)", "(f)(12)(ii)(B)",
                 "(f)(15)(ii)(A)(2)", "(f)(18)(ii)", "(f)(20)"]:
        assert must in labels, must
    assert labels[-1] == "(f)(20)"


def test_markers_after_heading_with_parentheses():
    from opt_copilot.ingest.chunk import _markers
    text = "(7) Training Plan for STEM OPT Students, Form I-983 (or successor form)—(i) The student must"
    assert _markers(text) == ["7", "i"]
    assert _markers("(11) OPT application—(i) Student application—(A) Applications for") == ["11", "i", "A"]


def test_blocked_page_is_rejected():
    import pytest

    from opt_copilot.ingest.fetch import BlockedPage, check_not_blocked
    wall = "Federal Register :: Request Access. Due to aggressive automated scraping of FederalRegister.gov"
    with pytest.raises(BlockedPage):
        check_not_blocked(wall, "https://example.test")
    assert check_not_blocked("[[Page 1]] real text", "u") == "[[Page 1]] real text"


def test_tracker_letter_i_after_h():
    t = ParagraphTracker()
    for m in ["h", "i"]:
        t.push(m)
    assert t.label() == "(i)"


def test_ecfr_keeps_only_f_and_cites_paragraphs():
    chunks = chunk_ecfr_xml(ECFR_FIXTURE, doc_id="ecfr", section="214.2", title_num=8, keep_paragraphs=["f"])
    text = "\n".join(c.text for c in chunks)
    assert "not about students" not in text and "Next class" not in text
    sections = [c.section for c in chunks]
    assert sections[0] == "8 CFR 214.2(f)(1)"
    assert any(s.startswith("8 CFR 214.2(f)(2)(i)(A)") for s in sections)
    assert all(c.status == "in_effect" for c in chunks)
    assert chunks[0].url.endswith("#p-214.2(f)(1)")


FR_RAW = """[[Page 64566]]
DEPARTMENT OF HOMELAND SECURITY (SYNTHETIC FIXTURE)
I. Background
""" + ("Synthetic background words. " * 80) + """
[[Page 64567]]
II. Proposed Fee
""" + ("Synthetic proposed fee description. " * 80)

FR_META = {"title": "Synthetic Fee Rule", "type": "Proposed Rule", "citation": "91 FR 64566",
           "start_page": 64566, "publication_date": "2026-10-08", "effective_on": None,
           "html_url": "https://example.test/fr", "document_number": "TEST-1"}


def test_fr_status_values():
    assert fr_status("Proposed Rule", None) == "proposed"
    assert fr_status("Rule", "2026-09-15", today=date(2026, 12, 6)) == "in_effect"
    assert fr_status("Rule", "2027-03-01", today=date(2026, 12, 6)) == "final_not_yet_effective"
    assert fr_status("Notice", None) == "guidance"


def test_fr_chunks_are_labeled_proposed_and_paged():
    chunks = chunk_federal_register(FR_RAW, FR_META, doc_id="fr-test")
    assert all(c.status == "proposed" for c in chunks)
    assert all(c.text.startswith("PROPOSED RULE (not in effect)") for c in chunks)
    assert chunks[0].section == "91 FR 64566"
    assert any(c.section == "91 FR 64567" and "II. Proposed Fee" in c.text for c in chunks)


def test_html_sections():
    html = """<html><head><title>Synthetic Guidance</title></head><body>
      <nav>menu junk</nav><main><h2>Reporting</h2><p>Synthetic reporting text.</p>
      <h2>Unemployment</h2><ul><li>Synthetic bullet one.</li><li>Synthetic bullet two.</li></ul>
      </main><footer>footer junk</footer></body></html>"""
    chunks = chunk_html(html, doc_id="g", url="https://example.test", authority="agency_guidance")
    assert [c.section for c in chunks] == ["Reporting", "Unemployment"]
    assert "junk" not in " ".join(c.text for c in chunks)
    assert all(c.status == "guidance" for c in chunks)
