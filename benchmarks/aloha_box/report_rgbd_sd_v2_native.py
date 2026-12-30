"""Summarize the matched released-trainer RGB-D-SD-v2 experiment."""

import json
from pathlib import Path
import statistics
import sys

from episode_reconstruction import require_slurm
from train import write_json


def main(run):
    require_slurm()
    import matplotlib.pyplot as plt

    splits = json.loads((run / 'splits.json').read_text())
    backends = ('dense', 'sparse')
    history = {name: json.loads((run / name / 'epochs.json').read_text()) for name in backends}
    results = {name: json.loads((run / name / 'test_metrics.json').read_text()) for name in backends}
    perf = {}
    for name in backends:
        config = json.loads((run / name / 'config.json').read_text())
        rows = history[name]
        if [row['epoch'] for row in rows] != list(range(1, config['num_epochs'] + 1)):
            raise ValueError(f'Incomplete {name} run')
        devices = [json.loads(path.read_text()) for path in (run / name).glob('hardware_*.json')]
        perf[name] = dict(train_seconds=sum(row['train_seconds'] for row in rows),
                          median_epoch_seconds=statistics.median(row['train_seconds'] for row in rows[1:]),
                          peak_gib=max(row['peak_allocated_mib'] for row in rows) / 1024,
                          gpu=sorted({device['name'] for device in devices}),
                          gpu_uuids=sorted({device['uuid'] for device in devices}))

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for name in backends:
        for axis, key in zip(axes, ('masked_color_psnr', 'occ_iou')):
            rows = history[name]
            axis.plot([row['epoch'] for row in rows], [row['validation'][key] for row in rows], label=name.capitalize())
    for axis in axes:
        axis.axvline(15, color='0.7', linewidth=.8)
        axis.set_xlabel('Epoch')
    axes[0].set_ylabel('Validation masked PSNR (dB)')
    axes[1].set_ylabel('Validation occupancy IoU')
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(run / 'validation_curves.png', dpi=160)
    plt.close(figure)

    lines = ['# RGB-D-SD-v2 released training comparison', '',
             'Both encoders used the released trainer and file-level dataset split. The split holds out individual '
             'rearrangements. Source scans may recur across splits.', '',
             f'{len(splits["train"]):,} training, {len(splits["val"]):,} validation, and '
             f'{len(splits["test"]):,} test examples. Batch size {config["batch_size"]}.', '',
             '| Model | Checkpoint | Epoch | Test masked PSNR (dB) | Test occupancy IoU |',
             '| --- | --- | ---: | ---: | ---: |']
    for model in backends:
        for label, kind in (('Epoch 15', 'paper_epoch_15'), ('Best validation', 'best_validation')):
            metrics = results[model][kind]
            lines.append(f'| {model.capitalize()} | {label} | {metrics["epoch"]} | '
                         f'{metrics["masked_color_psnr"]:.3f} | {metrics["occ_iou"]:.3f} |')
    lines.extend(['', 'Paper Table 1 reports 21.57 ± 0.78 dB and 0.731 ± 0.04 IoU. This experiment uses '
                  'locally generated arrangements and the released loader protocol.', '',
                  '| Model | Median training epoch (s) | Total training time (min) | Peak allocated (GiB) | GPU |',
                  '| --- | ---: | ---: | ---: | --- |'])
    for name in backends:
        row = perf[name]
        lines.append(f'| {name.capitalize()} | {row["median_epoch_seconds"]:.1f} | {row["train_seconds"] / 60:.1f} | '
                     f'{row["peak_gib"]:.2f} | {", ".join(row["gpu"])} |')
    if len({uuid for row in perf.values() for uuid in row['gpu_uuids']}) != 1:
        lines.extend(['', 'Slurm assigned more than one physical GPU across the recorded allocations.'])
    lines.extend(['', '![Validation masked PSNR and occupancy IoU](validation_curves.png)', '', '## Matched reconstructions', ''])
    for name in backends:
        gallery = json.loads((run / name / 'best_validation_reconstructions.json').read_text())
        lines.extend(f'- [{name.capitalize()} {sample}]({name}/{row["image"]})' for sample, row in gallery.items())
    write_json(run / 'comparison.json', dict(metrics=results, performance=perf))
    pending = run / 'report.tmp'
    pending.write_text('\n'.join(lines) + '\n')
    pending.replace(run / 'report.md')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
