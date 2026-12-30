"""Print saved attribution summaries side by side. Reads small JSON files only."""
import json
import sys
from pathlib import Path
base = Path(__file__).resolve().parents[2]/'runs/particle_opacity4k/attribution'
names = sys.argv[2:] or sorted(p.parent.name for p in base.glob('*/summary.json'))
data = {n: json.loads((base/n/'summary.json').read_text()) for n in names if (base/n/'summary.json').exists()}
keys = ['frames', 'near_proposals', 'near_kept', 'near_refined', 'near_active', 'input_visible', 'fg_visible', 'fg_visible_from_near_active', 'fg_visible_from_active',
        'fg_visible_from_own_box', 'fg_visible_below50', 'fg_visible_below05', 'opaque50', 'fg_recall_of_visible_input', 'rec_recall_of_visible_input',
        'drop_off_fg_visible', 'opacity_weighted_fg_visible', 'mae', 'mse_error', 'mse_drop_off_sq_error', 'drop_off_mse_error', 'brightness_share', 'mean_input', 'mean_rec', 'mean_fg', 'mean_bg', 'share_off', 'share_far', 'share_out']
for region in sys.argv[1].split(','):
    print('\n##', region)
    cols = {n: dict(d['regions'][region]) for n, d in data.items() if region in d['regions']}
    for c in cols.values():
        for part, tag in (('off', '_off_'), ('far', '_far_'), ('out', '_out')):
            c['share_'+part] = sum(v for k, v in c.items() if k.startswith('share_') and k.count('_') == 3 and tag in k)
    print('| |'+'|'.join(cols)+'|')
    for k in keys:
        if any(k in c for c in cols.values()):
            print(f'|{k}|'+'|'.join(f'{c[k]:.4g}' if k in c else '-' for c in cols.values())+'|')
print('\n## whole grid')
for n, d in data.items():
    for t, s in d['scenes'].items():
        print(n, t, {k: round(v, 3) for k, v in s.items()})
