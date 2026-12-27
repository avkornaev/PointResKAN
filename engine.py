"""Steady supervised baseline. No CFD target or inlet pressure is passed as input."""
from collections import defaultdict
import csv
import json
import numpy as np
import torch
from dataset import Scale, coordinates, inputs, targets
from model import PointResKAN


INITIAL_LR = 4e-4
REDUCED_LR = 1e-4


def relative(pred, truth):
    return (pred - truth).norm(dim=-2) / truth.norm(dim=-2).clamp_min(1e-8)


def train_epoch(model, optimizer, data, scale, rng, device, cfg, epoch):
    model.train()
    if cfg.get("lr_schedule") != "plateau":
        # IV.1 gives a transition at 2500. We count from 1, switching at 2501.
        drop_after = cfg.get("lr_drop_after", 2500)
        lr = INITIAL_LR if epoch <= drop_after else REDUCED_LR
        for group in optimizer.param_groups:
            group["lr"] = lr
    rows = data.split("train")
    rng.shuffle(rows)
    total = 0.
    # One shuffled pass over 200 directed cases = 25 Adam updates per epoch.
    # IV.1 reports B=8 for training. IV.3 reports B=16 for cost measurements.
    # --micro splits the batch in memory without changing the update count.
    for i in range(0, len(rows), 8):
        batch = rows[i:i+8]
        optimizer.zero_grad(set_to_none=True)
        for j in range(0, len(batch), cfg["micro"]):
            samples = []
            for row in batch[j:j+cfg["micro"]]:
                c = data.read(row)
                x, z, idx = inputs(c, scale, rng, cfg["nodes"], cfg["inlet_nodes"])
                samples.append((x, z, scale.normalize(targets(c)[idx])))
            x, z, y = [torch.as_tensor(np.stack(a), device=device) for a in zip(*samples)]
            # IV.1: relative L2 x 100. Our reduction: over points for each
            # case/channel separately, sum p,u,v,w, average directed cases.
            loss = 100 * relative(model(x, z), y).sum() / len(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            total += loss.item() * len(batch)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    return total / len(rows)


def references(csv_path, rows):
    """Only for post hoc evaluation. Retain the two denominators, not FT predictions."""
    by_key = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["model"] != "FT":
                continue
            key = (r["split"], r["case"], r["direction"])
            if key in by_key:
                raise ValueError(f"Duplicated normalization: {key}")
            by_key[key] = (int(r["n"]), float(r["vin_max"]), abs(float(r["pin"])))
    result = {}
    for row in rows:
        key = (row["split"], row["geometry"].removesuffix(".stl"), row["direction"])
        if key not in by_key:
            raise ValueError(f"Missing normalization: {key}")
        n, vmax, pin = by_key[key]
        if n != row["cells"] or min(vmax, pin) <= 0 or not np.isfinite([vmax, pin]).all():
            raise ValueError(f"Inconsistent normalization: {key}")
        result[row["id"]] = (vmax, pin)
    return result


@torch.no_grad()
def evaluate_case(model, c, scale, device, chunk, denom=None, boundary=False):
    model.eval()
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32).unsqueeze(0)
    x, z, _ = inputs(c, scale)
    x, z = tensor(x), tensor(z)
    context = model.encode_context(x, z, chunk)

    def decode(points):
        return torch.cat([model.decode_queries(b, context) for b in points.split(chunk, 1)], 1)[0].cpu()

    pred = decode(x)
    truth = targets(c)
    err = relative(pred.double(), torch.from_numpy(scale.normalize(truth)).double())
    metrics = dict(zip(("rel_p", "rel_u", "rel_v", "rel_w"), err.tolist()))
    metrics["score"] = float(100 * err.sum())
    fields = scale.physical(pred.numpy())
    speed = lambda y: np.linalg.norm(y[:, 1:], axis=1)
    metrics["v_mae_m_s"] = float(np.mean(abs(speed(fields)-speed(truth)), dtype=np.float64))
    metrics["p_mae_pa"] = float(np.mean(abs(fields[:, 0]-truth[:, 0]), dtype=np.float64))
    if denom is not None:
        metrics["v_pct"] = 100 * metrics["v_mae_m_s"] / denom[0]
        metrics["p_pct"] = 100 * metrics["p_mae_pa"] / denom[1]
    if boundary:
        q = float(c["vin"]) * float(c["area_m2"])
        if q <= 0:
            raise ValueError("Invalid target flow")
        for part in ("inlet", "wall"):
            xyz = coordinates(c, part + "_x")
            vel = scale.physical(decode(tensor(xyz)).numpy())[:, 1:]
            vn = np.einsum("ij,ij->i", vel, c[part + "_normal"])
            area = c[part + "_area"].reshape(-1)
            if area.shape != vn.shape or (area < 0).any():
                raise ValueError("Invalid quadrature")
            if part == "inlet":
                metrics["qin_ratio"] = float(np.dot(-vn.astype("d"), area) / q)
            else:
                metrics["wall_exchange_ratio"] = float(np.dot(abs(vn.astype("d")), area) / q)
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("Nonfinite evaluation")
    return metrics, fields


def evaluate(model, data, scale, split, device, chunk, refs=None, export=None):
    records, pairs = [], defaultdict(list)
    for row in data.split(split):
        case = data.read(row, boundary=split != "val")
        metrics, fields = evaluate_case(model, case, scale, device, chunk,
                                        None if refs is None else refs[row["id"]], split != "val")
        pairs[row["geometry"]].append(metrics)
        records.append({**{k: row[k] for k in ("geometry", "direction", "id", "cells")}, **metrics})
        if export is not None:
            np.savez(export / (row["id"] + ".npz"), p_pa=fields[:, 0], v_m_s=fields[:, 1:])
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Only complete pairs may be aggregated")
    mean = {k: float(np.mean([np.mean([m[k] for m in pair]) for pair in pairs.values()]))
            for k in metrics}
    return {"split": split, "mean": mean, "records": records}


def snapshot(file, state):
    tmp = file.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(file)


def restore(file, data):
    state = torch.load(file, map_location="cpu", weights_only=True)
    if state["manifest"] != data.digest:
        raise ValueError("Different input manifest")
    model = PointResKAN(residual=state["cfg"]["residual"])
    model.load_state_dict(state["model"])
    return model, Scale.restore(state["scale"]), state


def train(data, out, cfg, epochs, device, chunk, resume=False):
    schedule = cfg.get("lr_schedule", "baseline")
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if resume:
        model, scale, state = restore(out / "last.pt", data)
        if cfg != state["cfg"] or epochs <= state["epoch"]:
            raise ValueError("Resume requires identical configuration and a later end epoch")
        if not (out / "best.pt").is_file():
            raise FileNotFoundError("Missing best.pt")
    else:
        out.mkdir(parents=True, exist_ok=False)
        model = PointResKAN(residual=cfg["residual"])
        scale = Scale.fit(data)
        state = dict(epoch=0, best=float("inf"), history=[], manifest=data.digest,
                     cfg=cfg, scale=scale.as_dict(), publication_ready=data.publication_ready)
    model.to(device)
    # IV.1 specifies Adam and weight decay 0.05. Our choices: all parameters
    # including biases, PyTorch defaults betas=(0.9, 0.999), eps=1e-8.
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR, weight_decay=.05)
    scheduler = None
    if schedule == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=REDUCED_LR / INITIAL_LR, patience=5,
            threshold=0, threshold_mode="abs", min_lr=REDUCED_LR,
        )
    if resume:
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            if "scheduler" not in state:
                raise ValueError("Plateau resume requires scheduler state in last.pt")
            scheduler.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["rng"]
    for epoch in range(state["epoch"]+1, epochs+1):
        loss = train_epoch(model, optimizer, data, scale, rng, device, cfg, epoch)
        record = {"epoch": epoch, "train": loss, "lr": optimizer.param_groups[0]["lr"],
                  "lr_schedule": schedule}
        state["history"].append(record)
        # Our checkpoint rule: minimum validation score, ties retain earlier
        # weights. No test cases enter selection. The paper does not pin this.
        scheduled_validation = epoch % cfg["val_every"] == 0
        if scheduled_validation or epoch == epochs:
            score = evaluate(model, data, scale, "val", device, chunk)["mean"]["score"]
            record["val"] = score
            # An extra end-of-run check can select best.pt without shifting the
            # plateau cadence when a run is resumed to a later end epoch.
            if scheduler is not None:
                if scheduled_validation:
                    scheduler.step(score)
                state["scheduler"] = scheduler.state_dict()
            state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=rng.bit_generator.state)
            if score < state["best"]:
                state.update(best=score, best_epoch=epoch)
                snapshot(out / "best.pt", state)
            snapshot(out / "last.pt", state)
            (out / "history.jsonl").write_text(
                "".join(json.dumps(item, allow_nan=False)+"\n" for item in state["history"]),
                encoding="utf-8")
        print(json.dumps(record), flush=True)
    return state["history"]
