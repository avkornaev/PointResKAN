"""CPU wiring check, one disposable update. Never export weights or performance estimates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from dataset import PairedData, Scale, inputs
from engine import evaluate_case, references, train_epoch
from model import PointResKAN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cases-csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    data = PairedData(args.data)
    scale = Scale.fit(data)
    if len(data.verified) != 200:
        raise RuntimeError("Training set coverage")
    flux_errors = []
    for row in data.rows:
        case = data.read(row, boundary=True)
        normal = np.einsum("ij,ij->i", case["inlet_v"], case["inlet_normal"])
        q = float(case["vin"]) * float(case["area_m2"])
        ratio = np.dot(-normal.astype("d"), case["inlet_area"].reshape(-1)) / q
        if not abs(ratio - 1) < 0.02:
            raise ValueError("Check prescribed flux and orientation: " + row["id"])
        flux_errors.append(abs(ratio - 1))
    ref = references(args.cases_csv, data.split("train")+data.split("test")) if args.cases_csv else {}
    first = data.split("train")[0]
    c = data.read(first, boundary=True)

    class Single:
        @staticmethod
        def split(group):
            if group != "train":
                raise ValueError(group)
            return [first]

        read = data.read

    model = PointResKAN()
    opt = torch.optim.Adam(model.parameters(), lr=4e-4, weight_decay=.05)
    cfg = dict(micro=1, nodes=5000, inlet_nodes=300)
    old = model.decoder[-1].weight.detach().clone()
    train_epoch(model, opt, Single(), scale, np.random.default_rng(42), "cpu", cfg, 1)
    if torch.equal(model.decoder[-1].weight, old):
        raise RuntimeError("Did not update")
    x, z, _ = inputs(c, scale, np.random.default_rng(1))
    with torch.no_grad():
        batch = [torch.from_numpy(a)[None] for a in (x,z)]
        actual = model.forward_chunked(*batch, chunk_size=227)
        expected = model(*batch)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=3e-6)
    metrics, fields = evaluate_case(model, c, scale, "cpu", 4096, ref.get(first["id"]), True)
    if fields.shape != (first["cells"], 4) or not np.isfinite(fields).all():
        raise RuntimeError("Field layout")
    print(json.dumps(dict(kind="CPU smoke only", manifest=data.digest,
                          verified_cases=len(data.verified), reference_keys=len(ref),
                          inlet_checks=len(flux_errors), max_prescribed_flux_relative_error=max(flux_errors),
                          torch=str(torch.__version__), numpy=np.__version__,
                          params=sum(p.numel() for p in model.parameters()),
                          train_case=first["id"], train_scale=scale.as_dict(),
                          shapes=[list(a.shape) for a in batch], full=list(fields.shape),
                          checked_keys=list(metrics),
                          max_delta=float((expected-actual).abs().max())), indent=2))


if __name__ == "__main__":
    main()
