"""Decline identity, banking and similar official documents.

GlyphEdit is for clippings, posters and other non-sensitive pages. This is a simple check of
the recognised words, not a guarantee. Two independent signs are needed, so a news story that
mentions a passport stays editable.
"""
import re

KINDS = {
    "an identity document": [
        r"\bpassport\b", r"\b(identity|identification) card\b", r"\bdriv(er'?s?|ing) licen[cs]e\b",
        r"\bdate of (birth|issue|expiry)\b", r"\bnationality\b", r"\bplace of birth\b",
        r"\baadhaar\b", r"\bpermanent account number\b", r"\bsocial security\b",
        r"\bsurname\b", r"\bgiven names?\b", r"\bdate of expiry\b|\bexpiry date\b"],
    "a bank or payment document": [
        r"\baccount (number|no)\b", r"\bsort code\b", r"\bifsc\b", r"\biban\b", r"\bswift\b",
        r"\b(opening|closing|available) balance\b", r"\bstatement (of account|period)\b",
        r"\bpay to the order of\b", r"\brouting number\b"],
    "a certificate or official record": [
        r"\bcertificate of (birth|death|marriage)\b", r"\b(birth|death|marriage) certificate\b",
        r"\bregistrar\b", r"\bregistration (number|no)\b", r"\bthis is to certify\b",
        r"\bstatement of marks\b", r"\bacademic transcript\b", r"\bmedical (record|report)\b",
        r"\bprescription\b", r"\bpatient (name|id)\b"],
}
MACHINE_ZONE = re.compile(r"^[A-Z0-9<]{25,}$")


def check(texts):
    """Return why a page should not be edited, or None."""
    lines = [t.strip() for t in texts]
    if any(MACHINE_ZONE.match(t.replace(" ", "")) and t.count("<") >= 4 for t in lines):
        return _reason("an identity document")
    # Forms use short labels; long lines are ordinary prose.
    labels = " \n ".join(t.lower() for t in lines if len(t) <= 48)
    dense = sum(len(t) for t in lines) < 2500
    for kind, signs in KINDS.items():
        if dense and sum(bool(re.search(sign, labels)) for sign in signs) >= 3:
            return _reason(kind)
    return None


def _reason(kind):
    return (f"This looks like {kind}. GlyphEdit is for clippings, posters and other "
            "non-sensitive pages, so editing is turned off for this file.")
