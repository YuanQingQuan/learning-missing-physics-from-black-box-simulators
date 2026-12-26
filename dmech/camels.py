"""Fetch CAMELS-US basin 01031500 (forcing + observed streamflow) from the
official NCAR archive mirrored on Zenodo, using HTTP range requests so only the
two needed text files are transferred out of the 3.4 GB archive.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dmech.remotezip import RemoteZip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://zenodo.org/records/15529996/files/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1"
BASIN = "01031500"
FORCE = f"basin_dataset_public_v1p2/basin_mean_forcing/daymet/01/{BASIN}_lump_cida_forcing_leap.txt"
FLOW = f"basin_dataset_public_v1p2/usgs_streamflow/01/{BASIN}_streamflow_qc.txt"


def fetch(basin=BASIN):
    out_f = os.path.join(ROOT, "data", f"{basin}_daymet_forcing.txt")
    out_q = os.path.join(ROOT, "data", f"{basin}_streamflow.txt")
    force = f"basin_dataset_public_v1p2/basin_mean_forcing/daymet/01/{basin}_lump_cida_forcing_leap.txt"
    flow = f"basin_dataset_public_v1p2/usgs_streamflow/01/{basin}_streamflow_qc.txt"
    if not (os.path.exists(out_f) and os.path.exists(out_q)):
        z = RemoteZip(URL)
        names = list(z.entries)
        flow = flow if flow in z.entries else next(n for n in names if basin in n and "streamflow" in n)
        for name, out in ((force, out_f), (flow, out_q)):
            data = z.read(name)
            with open(out, "wb") as fh:
                fh.write(data)
            print("fetched", name, len(data), flush=True)
    return out_f, out_q


def load(basin=BASIN):
    f, q = fetch(basin)
    # forcing: 3 header lines, then Y M D Hr dayl prcp srad swe tmax tmin vp
    lines = open(f).read().splitlines()
    # Daymet lumped-forcing header: line 1 latitude, line 2 mean elevation (m),
    # line 3 catchment area in m^2.  Cross-checked against USGS: basin 01031500
    # (Piscataquis R. near Dover-Foxcroft, ME) has a drainage area of 298 mi^2
    # = 771.8 km^2, matching 771486538 m^2 in the header.
    area = float(lines[2].strip()) / 1e6
    nskip = 3
    for i, ln in enumerate(lines[:6]):
        if ln.strip().startswith("Year") or ln.strip().startswith("Yr"):
            nskip = i + 1
            break
    df = pd.read_csv(f, sep=r"\s+", skiprows=nskip, header=None,
                     names=["Y", "M", "D", "Hr", "dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"])
    df["date"] = pd.to_datetime(dict(year=df.Y, month=df.M, day=df.D))
    df["tmean"] = (df.tmax + df.tmin) / 2
    qd = pd.read_csv(q, sep=r"\s+", header=None, names=["basin", "Y", "M", "D", "q", "qc"])
    qd["date"] = pd.to_datetime(dict(year=qd.Y, month=qd.M, day=qd.D))
    qd["q"] = qd["q"].replace(-999.0, np.nan)
    m = df.merge(qd[["date", "q"]], on="date", how="inner").sort_values("date").reset_index(drop=True)
    # USGS cfs -> mm/day over the catchment area (km^2)
    m["q_mm"] = m["q"] * 0.0283168466 * 86400 / (area * 1e6) * 1000
    return m, area


if __name__ == "__main__":
    m, area = load()
    print("area km2", area, "rows", len(m), m.date.min(), m.date.max())
    print(m[["date", "prcp", "tmean", "q_mm"]].head())
    print("missing q", int(m.q_mm.isna().sum()))
