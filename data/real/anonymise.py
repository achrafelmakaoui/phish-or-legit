"""Mask phone numbers in the real SMS dataset before publishing it (Lab 04, section 6: "remove phone numbers
and names from any real data").

Every run of 7+ digits (spaces, dashes and dots allowed inside) has each digit replaced by 0, so
"Call 09050090033" -> "Call 00000000000".  The model replaces every number with the token 'numtok',
so the results are unchanged.  Runs in place; safe to run twice.

    python data/real/anonymise.py
"""
import re
from pathlib import Path

import pandas as pd

PATH = Path(__file__).with_name("Dataset_5971.csv")
PHONE = re.compile(r"\+?\d(?:[\s.\-]?\d){6,}")


def mask(text: str) -> str:
    return PHONE.sub(lambda m: re.sub(r"\d", "0", m.group()), text)


df = pd.read_csv(PATH, encoding="utf-8", dtype=str, keep_default_na=False)
before = df["TEXT"].copy()
df["TEXT"] = df["TEXT"].map(mask)
changed = (before != df["TEXT"]).sum()
df.to_csv(PATH, index=False, encoding="utf-8")
print(f"{changed} messages had phone numbers masked -> {PATH}")
