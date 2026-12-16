"""Minimal reader for FHX2 fire-history exchange files (the NOAA/IMPD format).

FHX2 layout: free-text header, a line 'FHX2 FORMAT', a line '<first_year> <n_series> <name_len>',
`name_len` lines spelling the series names vertically, then one line per year containing one
character per series followed by the year.

Codes (Grissino-Mayer's FHX2 conventions, as used by burnr / FHAES):
    [ pith            { inner ring (no pith)
    ] bark            } outer ring (no bark)
    | recorder year   . null (non-recording) year
    D E M L A U       FIRE SCAR (dormant, early/mid/late earlywood, latewood, unknown position)
    d e m l a u       fire INJURY (not a scar)
Upper-case scar codes imply the tree was recording that year.
"""
import pandas as pd

SCAR = set("DEMLAU")
INJURY = set("demlau")
RECORDING = set("|") | SCAR          # standard convention: scars count as recording years
INNER, OUTER = set("[{"), set("]}")


def read_fhx(path):
    """Return a long DataFrame (series, year, code) with blank cells removed."""
    lines = open(path, encoding="latin-1").read().splitlines()
    k = next(i for i, l in enumerate(lines) if l.strip().upper().startswith("FHX2 FORMAT"))
    first, nser, namelen = (int(x) for x in lines[k + 1].split()[:3])
    name_rows = [l.ljust(nser) for l in lines[k + 2:k + 2 + namelen]]
    names = ["".join(r[j] for r in name_rows).strip() for j in range(nser)]
    body = lines[k + 2 + namelen:]
    while body and not body[0].strip():
        body = body[1:]
    rows = []
    for l in body:
        if not l.strip():
            continue
        codes = l[:nser].ljust(nser)
        try:
            year = int(l[nser:].split()[0])
        except (IndexError, ValueError):
            continue
        for name, c in zip(names, codes):
            if c != " ":
                rows.append((name, year, c))
    return pd.DataFrame(rows, columns=["series", "year", "code"])
