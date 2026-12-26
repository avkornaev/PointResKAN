"""Read the paired GA-PINN SUP export without passing target fields to the encoders."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
import numpy as np


class PairedData:
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "manifest.json").read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw.decode("utf-8-sig"))
        if manifest.get("partial", True):
            raise ValueError("Incomplete manifest")
        self.publication_ready = manifest.get("publication_ready", False)
        self.rows = manifest["records"]
        if Counter(r["split"] for r in self.rows) != {"train": 200, "val": 20, "test": 22}:
            raise ValueError("Expected 100/10/11 pairs")
        pairs, sources, names, ids = defaultdict(set), {}, set(), set()
        for r in self.rows:
            group, geom, direction = r["split"], r["geometry"], r["direction"]
            source = geom.split("/")[0]
            if source not in manifest["split"][group] or sources.setdefault(source, group) != group:
                raise ValueError("Source model leakage or inconsistent assignment")
            path = (self.root / r["file"]).resolve()
            if (not re.fullmatch(r"[a-zA-Z0-9_-]+", r["id"])
                    or not path.is_relative_to(self.root.resolve()) or path in names
                    or r["id"] in ids or not path.is_file()):
                raise ValueError("Unsafe, missing or duplicate case: " + r["id"])
            names.add(path)
            ids.add(r["id"])
            pairs[geom].add(direction)
        if len(pairs) != 121 or any(s != {"forward", "reverse"} for s in pairs.values()):
            raise ValueError("Missing or repeated direction")
        self.verified = set()

    def split(self, name):
        return [r for r in self.rows if r["split"] == name]

    def read(self, row, boundary=False):
        path = self.root / row["file"]
        if row["id"] not in self.verified:
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Case hash mismatch: " + row["id"])
            self.verified.add(row["id"])
        keys = ["x", "length_m", "inlet_x", "inlet_v", "v", "p"]
        if boundary:
            keys += ["wall_x", "wall_normal", "wall_area", "inlet_area",
                     "inlet_normal", "vin", "area_m2"]
        with np.load(path, allow_pickle=False) as z:
            c = {k: z[k] for k in keys}
        n, m = len(c["x"]), len(c["inlet_x"])
        if (n != row["cells"] or not m or not n or float(c["length_m"]) <= 0
                or any(c[k].shape != shape for k, shape in
                       [("x", (n, 3)), ("v", (n, 3)), ("p", (n, 1)),
                        ("inlet_x", (m, 3)), ("inlet_v", (m, 3))])
                or any(not np.isfinite(a).all() for a in c.values())):
            raise ValueError("Invalid case: " + row["id"])
        return c


def targets(case):
    return np.concatenate([case["p"], case["v"]], axis=1)


@dataclass
class Scale:
    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def fit(cls, data):
        # IV.1 specifies train-only min/max. Independent scalers for p,u,v,w
        # (rather than a shared velocity range) are our interpretation.
        lo, hi = np.full(4, np.inf), np.full(4, -np.inf)
        for row in data.split("train"):
            y = targets(data.read(row))
            lo = np.minimum(lo, y.min(0))
            hi = np.maximum(hi, y.max(0))
        if not (hi > lo).all():
            raise ValueError("Degenerate train scale")
        return cls(lo.astype("f"), hi.astype("f"))

    def normalize(self, y):
        return (y - self.lo) * 2 / (self.hi - self.lo) - 1

    def physical(self, y):
        return (y + 1) * (self.hi - self.lo) / 2 + self.lo

    def as_dict(self):
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def restore(cls, stats):
        return cls(*(np.asarray(stats[k], dtype="f") for k in ("lo", "hi")))


def coordinates(case, key):
    # Undo the SUP length normalization, retain centering, then apply the
    # reported factor 50 to coordinates in metres. No extra augmentation.
    return case[key] * (50.0 * float(case["length_m"]))


def inputs(case, scale, rng=None, nodes=5000, inlet_nodes=300):
    def choose(n, k):
        return slice(None) if rng is None else rng.choice(n, k, replace=n < k)
    ix = choose(len(case["x"]), nodes)
    ii = choose(len(case["inlet_x"]), inlet_nodes)
    x = coordinates(case, "x")[ix]
    xi = coordinates(case, "inlet_x")[ii]
    # Our assumption: prescribed inlet velocities share the train field scales.
    # No clipping is applied, even when a value falls outside the train range.
    vi = (case["inlet_v"][ii] - scale.lo[1:]) * 2 / (scale.hi[1:] - scale.lo[1:]) - 1
    # v1 II.1 lists p_in without explaining its provenance. Our boundary
    # problem prescribes velocity, not inlet pressure. Channel 4 is a constant
    # zero feature, NOT a pressure BC. Never fill it from CFD or cases.csv.
    inlet = np.concatenate([xi, np.zeros_like(vi[:, :1]), vi], axis=1)
    return x, inlet, ix
