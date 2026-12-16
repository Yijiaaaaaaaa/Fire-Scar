"""Download and clean the Boulder Mountain (Utah) fire-scar record.

Source: International Multiproxy Paleofire Database (IMPD) via NOAA NCEI, site USBOM001,
"Heyerdahl fire data from Boulder Mountain".  Heyerdahl EK, Brown PM, Kitchen SG, Weber MH (2011)
Multicentury fire and forest histories at 19 sites in Utah and eastern Nevada. USDA Forest Service
Gen. Tech. Rep. RMRS-GTR-261; Brown et al. (2008) Climate effects on historical fires (1630-1900)
in Utah, Int. J. Wildland Fire 17:28-39.  NOAA paleo data are freely redistributable with citation.

Sampling design (from the metadata): plots on a systematic grid across the whole mountain slope
(pinyon-juniper to spruce-fir); within each plot, fire-scarred trees were sampled.  So plot locations
are systematic, but trees within plots are TARGETED (only trees with visible scars are collected).

Outputs (data/):
  bom_trees.csv       one row per tree: id, plot, species, status, x/y (UTM m), plot elevation and
                      1860 forest type, first/last ring year.
  bom_tree_years.csv  one row per tree-year inside the tree's ring record, with
                        recording : the FHX code is a recorder year or a scar
                        at_risk   : recording this year AND the previous year.  Only at-risk years
                                    are modelled; this removes the "initiating" scar that by
                                    convention starts each recording interval.
                        scar      : a fire scar (upper-case FHX position code)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fhx import RECORDING, SCAR, read_fhx

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
BASE = "https://www.ncei.noaa.gov/pub/data/paleo/firehistory/firescar/northamerica/"
FILES = {
    "usbom001.fhx": BASE + "usbom001.fhx",
    "usbom001-noaa.txt": BASE + "usbom001-noaa.txt",
    "usbom001-BOM_fire-scarred_trees.csv": BASE + "supplemental/usbom001-BOM_fire-scarred_trees.csv",
    "usbom001-BOM_plot.csv": BASE + "supplemental/usbom001-BOM_plot.csv",
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (RAW / name).exists():
            print("downloading", url)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            (RAW / name).write_bytes(r.content)


def main():
    download()
    long = read_fhx(RAW / "usbom001.fhx")
    trees = pd.read_csv(RAW / "usbom001-BOM_fire-scarred_trees.csv")
    plots = pd.read_csv(RAW / "usbom001-BOM_plot.csv")
    trees.columns = ["site", "plot", "tree", "species", "status", "x", "y", "cut_height",
                     "crossdated", "comments"]
    trees["id"] = trees["site"] + trees["plot"] + trees["tree"].map("{:02d}".format)
    plots = plots.rename(columns={"elevation (m)": "elevation", "forest type in 1860": "forest_1860",
                                  "plot size (ha)": "plot_ha"})[["plot", "elevation", "forest_1860", "plot_ha"]]
    trees = trees.merge(plots, on="plot", how="left")

    ids = sorted(long.series.unique())
    missing = set(ids) - set(trees.id)
    print(f"{len(ids)} FHX series; {len(missing)} without location metadata: {sorted(missing)}")
    span = long.groupby("series").year.agg(first="min", last="max")
    trees = trees.merge(span, left_on="id", right_index=True, how="inner")
    trees = trees[["id", "plot", "species", "status", "x", "y", "elevation", "forest_1860",
                   "first", "last"]].sort_values(["elevation", "id"]).reset_index(drop=True)

    long = long[long.series.isin(trees.id)].sort_values(["series", "year"])
    long["recording"] = long.code.isin(RECORDING)
    long["scar"] = long.code.isin(SCAR)
    prev = long.groupby("series").recording.shift(1, fill_value=False)
    prev_year_ok = long.groupby("series").year.diff().eq(1)
    long["at_risk"] = long.recording & prev & prev_year_ok
    ty = long.rename(columns={"series": "id"})[["id", "year", "code", "recording", "at_risk", "scar"]]

    trees.to_csv(HERE / "data" / "bom_trees.csv", index=False)
    ty.to_csv(HERE / "data" / "bom_tree_years.csv", index=False)
    print(f"wrote {len(trees)} trees, {len(ty)} tree-years; "
          f"{ty.scar.sum()} scars, of which {(ty.scar & ty.at_risk).sum()} in at-risk years")


if __name__ == "__main__":
    main()
