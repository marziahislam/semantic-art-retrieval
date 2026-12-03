"""Verify four controlled H1 runs and export metadata-effect tables (no GPU)."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from h1_text import MODES
from prepare_splits import sha256

METRICS = ('recall@1', 'recall@5', 'recall@10', 'mrr')


def read_json(root, name):
    return json.loads((root / name).read_text())


def verify_rankings(root, filename, expected, ids):
    with (root / filename).open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(ids) or len({r['query_id'] for r in rows}) != len(ids) or {r['query_id'] for r in rows} != set(ids):
        raise ValueError(f'Ranking membership mismatch: {root / filename}')
    if not ids:
        raise ValueError('Empty validation gallery.')
    if any(not math.isfinite(expected[k]) or not 0 <= expected[k] <= 1 for k in METRICS):
        raise ValueError('Non-finite or out-of-range summary metric.')
    ranks = [int(r['correct_rank']) for r in rows]
    if any(not 1 <= r <= len(ids) for r in ranks):
        raise ValueError('Invalid retrieval rank.')
    actual = {f'recall@{k}': sum(r <= k for r in ranks)/len(ranks) for k in (1, 5, 10)}
    actual['mrr'] = sum(1/r for r in ranks)/len(ranks)
    if expected['num_queries'] != len(ids) or expected['gallery_size'] != len(ids) or any(abs(actual[k]-expected[k]) > 1e-6 for k in METRICS):
        raise ValueError(f'Metrics differ from saved rankings: {root / filename}')


def load_run(path):
    root = Path(path)
    s = read_json(root, 'summary.json')
    c = s['config']
    if c != read_json(root, 'config.json'):
        raise ValueError('Run configuration and summary differ.')
    if c.get('experiment') != 'h1_metadata' or c.get('text_mode') not in MODES or c['smoke_test'] or c['adaptation'] != 'projection_only':
        raise ValueError('Select complete H1 projection-only runs, not old controls or smoke tests.')
    if c['split_protocol'] not in ('official', 'artist_disjoint') or not s['checkpoint_reproduced']:
        raise ValueError('Invalid protocol or unverified checkpoint.')
    if sha256(root / 'text_policy.json') != c['text_policy_sha256'] or read_json(root, 'text_policy.json') != c['text_policy']:
        raise ValueError('Run text policy differs from its recorded identity.')
    m = read_json(root, 'split_manifest.json')
    ids = m['val_ids']
    if len(set(m['train_ids'])) != len(m['train_ids']) or len(set(ids)) != len(ids) or set(m['train_ids']) & set(ids):
        raise ValueError('Invalid train/validation IDs.')
    if c['split_protocol'] == 'artist_disjoint' and m.get('partition_manifest_sha256') != c['text_policy']['calibration']['artist_disjoint_manifest_sha256']:
        raise ValueError('Run partition differs from policy calibration.')
    for filename, key in [('baseline_rankings.csv', 'baseline_metrics'), ('best_rankings.csv', 'best_metrics')]:
        verify_rankings(root, filename, s[key], ids)
    history = read_json(root, 'history.json')
    if [h['epoch'] for h in history] != list(range(c['epochs'] + 1)):
        raise ValueError('Incomplete or reordered training history.')
    if any(not math.isfinite(h[k]) or not 0 <= h[k] <= 1 for h in history for k in METRICS):
        raise ValueError('Non-finite or out-of-range history metric.')
    selected = max(history, key=lambda h: h['mrr'])
    if selected['epoch'] != s['best_epoch'] or any(abs(selected[k]-s['best_metrics'][k]) > 1e-6 for k in METRICS):
        raise ValueError('Checkpoint selection does not match history.')
    if any(abs(history[0][k]-s['baseline_metrics'][k]) > 1e-6 for k in METRICS):
        raise ValueError('Frozen baseline differs from history.')
    audit = read_json(root, 'text_audit.json')
    for split, count in [('train', len(m['train_ids'])), ('val', len(ids))]:
        if audit[split]['pairs'] != count or audit[split]['text_mode'] != c['text_mode']:
            raise ValueError('Text audit does not match run.')
    return dict(root=root, summary=s, config=c, manifest=m, audit=audit,
                provenance=read_json(root, 'provenance.json'))


def compare(paths):
    runs = {}
    for p in paths:
        run = load_run(p)
        key = (run['config']['split_protocol'], run['config']['text_mode'])
        if key in runs:
            raise ValueError(f'Duplicate H1 condition: {key}')
        runs[key] = run
    expected = {(s, mode) for s in ('official', 'artist_disjoint') for mode in MODES}
    if set(runs) != expected:
        raise ValueError('Supply exactly one run for each of the four H1 conditions.')
    configs = []
    provenance = []
    for run in runs.values():
        configs.append({k: v for k, v in run['config'].items() if k not in ('split_protocol', 'text_mode', 'query_fields')})
        p = run['provenance']
        provenance.append({'packages': p['packages'], 'clip_direct_url': p['clip_direct_url'],
                           'image_preprocess': re.sub(r' at 0x[0-9a-fA-F]+', '', p['image_preprocess']),
                           'hardware': p.get('hardware')})
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError('H1 configurations/policies differ beyond split and text condition.')
    if any({k:v for k,v in p.items() if k != 'hardware'} != {k:v for k,v in provenance[0].items() if k != 'hardware'} for p in provenance[1:]):
        raise ValueError('H1 libraries, CLIP revision, or preprocessing differ; use matched environments.')
    rows, effects = [], []
    for split in ('official', 'artist_disjoint'):
        control, treatment = [runs[(split, mode)] for mode in MODES]
        if control['manifest'] != treatment['manifest']:
            raise ValueError(f'Paired split membership differs: {split}')
        for partition in ('train', 'val'):
            if control['audit'][partition]['comment_prefixes_sha256'] != treatment['audit'][partition]['comment_prefixes_sha256']:
                raise ValueError(f'Comment tokens differ between conditions: {split}/{partition}')
        for mode in MODES:
            run = runs[(split, mode)]
            for stage, key in [('frozen', 'baseline_metrics'), ('adapted', 'best_metrics')]:
                metrics = run['summary'][key]
                rows.append({'split': split, 'text_mode': mode, 'stage': stage,
                             'queries': metrics['num_queries'], 'gallery_size': metrics['gallery_size'],
                             'selected_epoch': run['summary']['best_epoch'] if stage == 'adapted' else 0,
                             **{k: metrics[k] for k in METRICS}, 'run': str(run['root'])})
        for stage, key in [('frozen', 'baseline_metrics'), ('adapted', 'best_metrics')]:
            before, after = control['summary'][key], treatment['summary'][key]
            effects.append({'split': split, 'stage': stage,
                            'mrr_absolute_gain': after['mrr']-before['mrr'],
                            'mrr_relative_gain_percent': (100*(after['mrr']/before['mrr']-1) if before['mrr'] else None),
                            **{f'{k}_gain_percentage_points': 100*(after[k]-before[k]) for k in METRICS[:3]}})
    gains = {r['split']: r['mrr_relative_gain_percent'] for r in effects if r['stage']=='adapted'}
    difference = None if None in gains.values() else gains['official']-gains['artist_disjoint']
    interpretation = ('inconclusive (zero control MRR)' if difference is None else
                      'matches H1 predicted direction' if difference > 0 else
                      'equal gains; H1 predicted difference not observed' if difference == 0 else
                      'opposes H1 predicted direction')
    conclusion = {'adapted_metadata_relative_gain_difference_percentage_points': difference,
                  'single_seed_direction': interpretation,
                  'hardware_by_condition': {f'{key[0]}/{key[1]}': run['provenance'].get('hardware') for key, run in runs.items()},
                  'limitations': 'Validation-selected single-seed descriptive comparison, not statistical confirmation. Splits differ in training/gallery size and composition; artist overlap is not isolated.'}
    return rows, effects, conclusion


def plot_effects(effects, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    adapted = [e for e in effects if e['stage'] == 'adapted']
    values = [e['mrr_relative_gain_percent'] for e in adapted]
    if any(v is None for v in values):
        raise ValueError('Cannot plot relative gain with zero control MRR.')
    bars = ax.bar(['Official', 'Artist-disjoint'], values, color=['#64748b', '#087f8c'])
    ax.bar_label(bars, fmt='%.2f%%', padding=4)
    ax.axhline(0, color='black', linewidth=.7)
    ax.margins(y=.2)
    ax.set(ylabel='Metadata gain in MRR (%)', title='H1: metadata versus matched comment-only input')
    fig.savefig(output / 'metadata_mrr_gain.png', dpi=200)
    fig.savefig(output / 'metadata_mrr_gain.svg')
    plt.close(fig)


def export(paths, output, plot=False):
    rows, effects, conclusion = compare(paths)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, records in [('metrics', rows), ('metadata_effects', effects)]:
        with (output / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    (output / 'conclusion.json').write_text(json.dumps(conclusion, indent=2)+'\n')
    md = '# H1 metadata comparison\n\nRecall values below are percentages. MRR is a fraction.\n\n'
    md += '| Split | Text | Stage | R@1 | R@5 | R@10 | MRR |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n'
    for r in rows:
        md += f'| {r["split"]} | {r["text_mode"]} | {r["stage"]} | {100*r["recall@1"]:.2f} | {100*r["recall@5"]:.2f} | {100*r["recall@10"]:.2f} | {r["mrr"]:.4f} |\n'
    md += '\n'+conclusion['single_seed_direction']+'. '+conclusion['limitations']+'\n'
    (output / 'README.md').write_text(md)
    if plot:
        plot_effects(effects, output)
    return conclusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs=4, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='Also create PNG/SVG MRR-gain plots; requires matplotlib.')
    args = parser.parse_args()
    print(json.dumps(export(args.runs, args.output, args.plot), indent=2))


if __name__ == '__main__':
    main()
