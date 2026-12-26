"""Count Adam updates for the SUP port. No PyTorch, training or CFD files needed."""
import argparse
import json


def budget(epochs=5000, cases=200):
    """Local loader semantics. A final short batch, if present, still updates Adam."""
    if epochs <= 0 or cases <= 0:
        raise ValueError("Both epochs and cases must be positive")
    batch = 8
    steps = (cases + batch - 1) // batch
    return dict(train_cases=cases, effective_batch=batch, epochs=epochs,
                updates_per_epoch=steps, total_updates=steps * epochs,
                updates_lr_4e_4=steps * min(epochs, 2500),
                updates_lr_1e_4=steps * max(0, epochs - 2500))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5000, help="Local end epoch, as in run.py train")
    args = parser.parse_args()
    # 400 training geometries x 8 flow rates in IV.1. The source does not
    # specify whether all pairs are consumed exactly once per epoch.
    print(json.dumps({
        "SUP_local_plan": budget(args.epochs),
        "Aneumo_v1_estimate_if_one_full_pass_per_epoch": budget(5000, 400 * 8),
        "warning": "The Aneumo update count is conditional, not a reported measurement."
    }, indent=2))
