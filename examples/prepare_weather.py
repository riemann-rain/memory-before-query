"""Convert the public development packets from the weather study to binary rows.

Usage: python examples/prepare_weather.py INPUTS WEATHER.json

INPUTS must contain PUBLIC.json and the original eight S-mode NPZ training
packets. Source observations come from NOAA ISD-Lite, distributed through
https://registry.opendata.aws/noaa-isd/. Each binary column indicates an
increase over the previous day in one of four measurements in one of eight
UTC windows. Anonymous slots have a shared order, without physical labels.
These transformations are research choices, with no implied NOAA endorsement.

Each year has eight fully observed stations. Select them using the first
batch alone. Preserve packet row order within each station for reproducibility.
Days are shuffled within batches. "test" is the later, already available
training batch reused for this development demonstration. It is neither a
secret evaluation set nor an ordered forecasting series. This converter
does not use the original study's evaluation material.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


MANIFEST_SHA256 = "d2a51dfde65fd7bf1d6cc44f7c70c8a0629a4e6e47adb79889ecd3dfe5637e1c"
COLUMNS = STATIONS = 32


def by_station(x, y, days):
    """Restore shared anonymous slot order, independent of per-row shuffling."""
    shape = (days * STATIONS, COLUMNS)
    if x.shape != shape or y.shape != shape or x.dtype != np.int16 or y.dtype != np.int16:
        raise ValueError("Unexpected packet shape or type")
    if np.any((y < -1) | (y > 1)):
        raise ValueError("Expected signed observations with zero for missing values")
    order = np.argsort(x, axis=1)
    slots = np.take_along_axis(x, order, axis=1)
    station = slots[:, 0] // COLUMNS
    if np.any((station < 0) | (station >= STATIONS)):
        raise ValueError("Invalid station block")
    if not np.all(slots == station[:, None] * COLUMNS + np.arange(COLUMNS)):
        raise ValueError("Expected exactly one of each shared slot per station-day")
    if not np.all(np.bincount(station, minlength=STATIONS) == days):
        raise ValueError("Unequal sample counts across stations")
    values = np.take_along_axis(y, order, axis=1)
    return [values[station == i] for i in range(STATIONS)]


def convert(inputs):
    manifest = (inputs / "PUBLIC.json").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Expected the study's original public packet manifest")
    packets = json.loads(manifest)["packets"]
    result = {}
    for year in range(2009, 2024, 2):
        name = f"{year}_S.npz"
        data = (inputs / name).read_bytes()
        if sha256(data).hexdigest() != packets[name]["sha256"]:
            raise ValueError(f"Unexpected packet checksum for {name}")
        with np.load(BytesIO(data), allow_pickle=False) as packet:
            if set(packet.files) != {"X", "Y", "X2", "Y2"}:
                raise ValueError(f"Unexpected fields in {name}")
            early = by_station(packet["X"], packet["Y"], 144)
            donors = [i for i, rows in enumerate(early) if np.all(rows != 0)]
            if len(donors) != 8:
                raise ValueError(f"Expected eight complete training stations in {name}")
            late = by_station(packet["X2"], packet["Y2"], 22)
        if any(np.any(late[i] == 0) for i in donors):
            raise ValueError(f"Missing updates for a selected station in {name}")
        result[str(year)] = [
            {"train": (early[i] > 0).astype(int).tolist(),
             "test": (late[i] > 0).astype(int).tolist()}
            for i in donors
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, help="New JSON file, never overwritten")
    args = parser.parse_args()
    rows = convert(args.inputs)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, separators=(",", ":"))
        f.write("\n")
    print("8 years / 8 complete stations each / 144 + 22 days / 32 anonymous slots")
