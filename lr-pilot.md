# Single-seed learning-rate pilot

The [interrupted ResKAN baseline](interrupted-results.md) reached a minimum validation score of 124.643 at epoch 240 and scored 151.859 at epoch 650. It used `0.0004` throughout that window. The validation increase motivates testing earlier LR reductions. Both schedules still need validation measurements.

Run three fresh ResKAN arms with seed 42, the same prepared manifest and split, Adam with weight decay `0.05`, micro-batch 2, effective batch 8, and the same hardware and software. Cap all arms at 500 epochs and validate every 10 epochs. This covers the historical best and leaves 300 epochs after the proposed fixed drop. Use the residual model in all arms so that the comparison varies only the LR policy.

| Arm | Rule |
|---|---|
| Baseline | `0.0004` through epoch 2500, then `0.0001`. The pilot ends before the drop. |
| Fixed | `0.0004` through epoch 200, then `0.0001` from epoch 201. Epoch 200 is a pilot choice shortly before the historical ResKAN minimum. |
| Plateau | Start at `0.0004`. After six consecutive scheduled validation checks without a strict improvement over the scheduler's best score, multiply LR by `0.25` with a floor of `0.0001`. The lower LR applies starting the next epoch. This uses `ReduceLROnPlateau` with patience 5, absolute threshold 0, and cooldown 0. |

## Proposed PowerShell commands

Set `$data` to the authorized prepared export and use an existing Python environment. Use fresh output directories outside the export. Keep `--device` and `--chunk` the same for all arms.

```powershell
$python = 'python'
$data = 'C:\path\to\authorized\prepared'
$common = @('--data', $data, '--epochs', '500', '--val-every', '10', '--seed', '42', '--micro', '2', '--device', 'cuda', '--chunk', '4096')

& $python -B run.py train @common --out out/lr-pilot/baseline
& $python -B run.py train @common --out out/lr-pilot/fixed --lr-schedule fixed --lr-drop-after 200
& $python -B run.py train @common --out out/lr-pilot/plateau --lr-schedule plateau
```

On interruption, rerun the same arm's command with `--resume` if the end epoch is still ahead of `last.pt`. Resume starts at the following epoch with the saved optimizer and sampling RNG. Opt-in schedules require the same schedule arguments on resume. Plateau saves its counters and best score with the optimizer LR after each validation. A forced final validation between regular checks can select `best.pt` but does not step the scheduler. If deliberately pausing at a shorter end epoch and later extending it, use a multiple of 10 to keep the same checkpoint-selection opportunities across arms.

## Validation comparison

Compare the minimum validation score and its epoch as the primary outcome. Ties retain the earlier checkpoint within each arm. Report the common epoch-500 score, its difference from the minimum, and the first epoch trained at the reduced LR. The score is 100 times the sum of the four normalized-channel relative L2 values. Record the manifest digest, code revision, Python, NumPy and PyTorch versions, and device for the comparison. Each `history.jsonl` record logs the schedule name and the LR used for that epoch.

```powershell
foreach ($arm in 'baseline', 'fixed', 'plateau') {
    $history = Get-Content "out/lr-pilot/$arm/history.jsonl" | ForEach-Object { ConvertFrom-Json -InputObject $_ }
    $validation = $history | Where-Object { $null -ne $_.val }
    $best = $validation | Sort-Object -Property val, epoch | Select-Object -First 1
    $last = $validation | Select-Object -Last 1
    if ($last.epoch -ne 500) { throw "Incomplete validation history for $arm" }
    $drop = $history | Where-Object { $_.lr -lt 0.0004 } | Select-Object -First 1
    [pscustomobject]@{
        Schedule = $arm
        BestEpoch = $best.epoch
        BestScore = $best.val
        Epoch500Score = $last.val
        Epoch500MinusBest = $last.val - $best.val
        FirstReducedLREpoch = $drop.epoch
    }
}
```

This pilot uses validation for both schedule comparison and checkpoint selection. The previously viewed test set is exploratory. One seed gives no estimate of between-seed variability, and the pilot choices were informed by earlier validation results for this split.
