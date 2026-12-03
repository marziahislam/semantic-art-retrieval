"""Validate and summarize H2/H3 encoder-ablation evidence, without model weights."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

METRICS = ('recall@1', 'recall@5', 'recall@10', 'mrr')


def read_json(root, name):
    return json.loads((root/name).read_text())


def verify_rankings(root, name, metrics, ids):
    with (root/name).open() as stream:
        rows = list(csv.DictReader(stream))
    if not ids or len(rows) != len(ids) or len({r['query_id'] for r in rows}) != len(ids) or {r['query_id'] for r in rows} != set(ids):
        raise ValueError(f'Ranking membership differs: {root/name}')
    ranks = [int(r['correct_rank']) for r in rows]
    if any(not 1 <= r <= len(ids) for r in ranks):
        raise ValueError('Invalid correct-image rank.')
    actual = {f'recall@{k}': sum(r <= k for r in ranks)/len(ranks) for k in (1,5,10)}
    actual['mrr'] = sum(1/r for r in ranks)/len(ranks)
    if metrics['num_queries'] != len(ids) or metrics['gallery_size'] != len(ids) or any(not math.isfinite(metrics[k]) or abs(actual[k]-metrics[k]) > 1e-6 for k in METRICS):
        raise ValueError('Saved metrics disagree with rankings.')


def load_run(path):
    root = Path(path)
    summary = read_json(root,'summary.json')
    config = summary['config']
    if config != read_json(root,'config.json'):
        raise ValueError('Summary/config mismatch.')
    if config.get('experiment') != 'encoder_ablations' or config.get('checkpoint_schema') != 2 or config['smoke_test']:
        raise ValueError('Select complete encoder-ablation runs, not H1/projection-only/smoke results.')
    if config['adaptation'] != 'partial_encoder' or config['checkpoint'] != 'ViT-B/32' or config['encoder_mode'] not in ('both','image_only') or config['unfreeze_blocks'] not in (2,4):
        raise ValueError('Unexpected encoder-ablation configuration.')
    if config['split_protocol'] not in ('official','artist_disjoint') or config['query_fields'] != ['DESCRIPTION'] or config['text_mode'] != 'legacy_comment' or config['input_policy'] != 'clip_tokenize_description_truncate_77' or not config['truncate']:
        raise ValueError('Wrong split or comment-input policy.')
    if not summary['checkpoint_reproduced']:
        raise ValueError('Selected checkpoint was not verified.')
    spec = read_json(root,'adaptation_spec.json')
    if summary['adaptation_spec'] != spec or spec['mode'] != config['encoder_mode'] or spec['blocks'] != config['unfreeze_blocks']:
        raise ValueError('Trainable parameter specification differs from config/summary.')
    depth = config['unfreeze_blocks']
    if spec['visual_block_indices'] != list(range(12-depth,12)) or spec['text_block_indices'] != (list(range(12-depth,12)) if config['encoder_mode']=='both' else []):
        raise ValueError('Expected the final selected ViT-B/32 encoder blocks.')
    names = set(spec['trainable_names'])
    shapes = spec['trainable_shapes']
    if len(names) != len(spec['trainable_names']) or set(shapes) != names or sum(math.prod(shape) for shape in shapes.values()) != spec['trainable_parameters']:
        raise ValueError('Parameter counts/shapes are inconsistent.')
    expected_groups = {'visual.proj'} | {f'visual.transformer.resblocks.{i}' for i in range(12-depth,12)}
    if config['encoder_mode']=='both':
        expected_groups |= {'text_projection'} | {f'transformer.resblocks.{i}' for i in range(12-depth,12)}
    from encoder_adaptation import group_name
    if {group_name(n) for n in names} != expected_groups:
        raise ValueError('Unexpected or missing trainable parameter group.')
    if any(not spec[key] for key in ('logit_scale_frozen','outside_block_layer_norms_frozen','embeddings_and_visual_stem_frozen')):
        raise ValueError('Frozen-parameter contract changed.')
    update = summary['update_checks']
    if not update['all_frozen_parameters_unchanged'] or set(update['group_max_abs_changes']) != expected_groups or any(not math.isfinite(v) or v <= 0 for v in update['group_max_abs_changes'].values()):
        raise ValueError('Missing/failed first-step parameter update audit.')
    if update != read_json(root,'update_checks.json'):
        raise ValueError('Update-audit evidence differs from summary.')
    manifest = read_json(root,'split_manifest.json')
    train_ids, ids = manifest['train_ids'], manifest['val_ids']
    if len(set(train_ids)) != len(train_ids) or len(set(ids)) != len(ids) or set(train_ids) & set(ids):
        raise ValueError('Invalid train/validation artwork membership.')
    if config['split_protocol']=='artist_disjoint' and not manifest.get('partition_manifest_sha256'):
        raise ValueError('Missing artist-disjoint partition identity.')
    for name,key in [('baseline_rankings.csv','baseline_metrics'),('best_rankings.csv','best_metrics')]:
        verify_rankings(root,name,summary[key],ids)
    history = read_json(root,'history.json')
    if [h['epoch'] for h in history] != list(range(config['epochs']+1)):
        raise ValueError('Incomplete training history.')
    if any(not math.isfinite(h[k]) or not 0 <= h[k] <= 1 for h in history for k in METRICS):
        raise ValueError('Invalid training-history metric.')
    best = max(history,key=lambda h:h['mrr'])
    if best['epoch'] != summary['best_epoch'] or any(abs(best[k]-summary['best_metrics'][k]) > 1e-6 or abs(history[0][k]-summary['baseline_metrics'][k]) > 1e-6 for k in METRICS):
        raise ValueError('Checkpoint selection/history mismatch.')
    return {'root':root,'summary':summary,'config':config,'spec':spec,'manifest':manifest,
            'history':history,'provenance':read_json(root,'provenance.json')}


def compare(paths, hypothesis):
    if hypothesis not in ('h2','h3'):
        raise ValueError('Choose h2 or h3.')
    runs = {}
    for path in paths:
        run = load_run(path)
        c = run['config']
        key = (c['split_protocol'],c['encoder_mode'],c['unfreeze_blocks'])
        if key in runs:
            raise ValueError(f'Duplicate condition: {key}')
        runs[key] = run
    expected = ({(split,'both',depth) for split in ('official','artist_disjoint') for depth in (2,4)} if hypothesis=='h2' else
                {('artist_disjoint',mode,2) for mode in ('both','image_only')})
    if set(runs) != expected:
        raise ValueError(f'{hypothesis.upper()} requires exactly these conditions: {sorted(expected)}')
    configs, environments = [], []
    for run in runs.values():
        configs.append({k:v for k,v in run['config'].items() if k not in ('split_protocol','encoder_mode','unfreeze_blocks')})
        p = run['provenance']
        environments.append({'packages':p['packages'],'clip_direct_url':p['clip_direct_url'],
                             'image_preprocess':re.sub(r' at 0x[0-9a-fA-F]+','',p['image_preprocess'])})
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError('Optimization settings/input policies differ between compared runs.')
    if any(e != environments[0] for e in environments[1:]):
        raise ValueError('Libraries, CLIP revision, or preprocessing differ between runs.')
    comparisons = []
    rows = []
    all_directions = []
    for split in (('official','artist_disjoint') if hypothesis=='h2' else ('artist_disjoint',)):
        keys = [(split,'both',2),(split,'both',4)] if hypothesis=='h2' else [(split,'both',2),(split,'image_only',2)]
        reference, treatment = [runs[k] for k in keys]
        if reference['manifest'] != treatment['manifest']:
            raise ValueError(f'Train/validation membership or metadata hashes differ within {split}.')
        if hypothesis=='h3':
            image_specs = [{n:shape for n,shape in run['spec']['trainable_shapes'].items() if n.startswith('visual.')} for run in (reference,treatment)]
            if image_specs[0] != image_specs[1]:
                raise ValueError('H3 image-side trainable parameters differ.')
        for run in (reference,treatment):
            c, summary = run['config'],run['summary']
            epochs = [h for h in run['history'] if h['epoch']>0]
            for stage,metric_key in [('frozen','baseline_metrics'),('adapted','best_metrics')]:
                m = summary[metric_key]
                rows.append({'split':split,'mode':c['encoder_mode'],'blocks':c['unfreeze_blocks'],'stage':stage,
                             'trainable_parameters':run['spec']['trainable_parameters'] if stage=='adapted' else 0,
                             'gallery_size':m['gallery_size'],'selected_epoch':summary['best_epoch'] if stage=='adapted' else 0,
                             **{k:m[k] for k in METRICS},'run':str(run['root'])})
            comparisons.append({'split':split,'condition':f'{c["encoder_mode"]}_{c["unfreeze_blocks"]}blocks',
                                'logged_training_validation_seconds':sum(h.get('training_seconds',0)+h.get('validation_seconds',0) for h in epochs),
                                'peak_gpu_allocated_bytes':max((h.get('peak_gpu_allocated_bytes',0) for h in epochs),default=0),
                                'mrr_gain_over_own_frozen':summary['best_metrics']['mrr']-summary['baseline_metrics']['mrr']})
        before, after = reference['summary']['best_metrics'],treatment['summary']['best_metrics']
        effect = {'split':split,'reference':f'{keys[0][1]}_{keys[0][2]}blocks','treatment':f'{keys[1][1]}_{keys[1][2]}blocks',
                  'mrr_difference':after['mrr']-before['mrr'],
                  **{f'{k}_difference_percentage_points':100*(after[k]-before[k]) for k in METRICS[:3]}}
        sign = -1 if hypothesis=='h2' and split=='artist_disjoint' else 1
        observed = [effect[f'{k}_difference_percentage_points']*sign for k in METRICS[:3]]
        all_directions.extend(observed)
        effect['all_recall_directions_match_prediction'] = all(v>0 for v in observed)
        comparisons.append(effect)
    direction = ('all predicted recall directions observed' if all(v>0 for v in all_directions) else
                 'no predicted recall direction observed (ties possible)' if all(v<=0 for v in all_directions) else
                 'mixed recall directions; full hypothesis not supported by this run')
    conclusion = {'hypothesis':hypothesis.upper(),'single_seed_direction':direction,
                  'hardware_by_condition':{f'{s}/{mode}/{depth}':run['provenance'].get('hardware') for (s,mode,depth),run in runs.items()},
                  'limitations':'Descriptive single-seed validation comparison after MRR checkpoint selection; no statistical confirmation. Compare within each split/gallery. Test sets remain reserved.'}
    return rows,comparisons,conclusion


def plot_results(rows, hypothesis, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = ('official','artist_disjoint') if hypothesis=='h2' else ('artist_disjoint',)
    fig, axes = plt.subplots(1,len(splits),figsize=(6*len(splits),4),squeeze=False,layout='constrained')
    for ax,split in zip(axes[0],splits):
        subset = [r for r in rows if r['split']==split and r['stage']=='adapted']
        for j,r in enumerate(subset):
            ax.bar([x+(j-.5)*.35 for x in range(3)],[100*r[k] for k in METRICS[:3]],width=.35,
                   label=f'{r["mode"]}, final {r["blocks"]}',color=('#64748b','#087f8c')[j])
        ax.set(xticks=range(3),xticklabels=['Recall@1','Recall@5','Recall@10'],ylabel='Recall (%)',title=split,ylim=(0,100))
        ax.legend(frameon=False)
    fig.suptitle(f'{hypothesis.upper()}: matched encoder-adaptation comparisons')
    fig.savefig(output/'recall_comparison.png',dpi=200)
    fig.savefig(output/'recall_comparison.svg')
    plt.close(fig)


def export(paths,hypothesis,output,plot=False):
    rows,effects,conclusion=compare(paths,hypothesis)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    (output/'comparisons.json').write_text(json.dumps(effects,indent=2)+'\n')
    (output/'conclusion.json').write_text(json.dumps(conclusion,indent=2)+'\n')
    md=f'# {hypothesis.upper()} encoder comparison\n\nRecall is a percentage; MRR is a fraction.\n\n'
    md+='| Split | Mode | Blocks | Stage | R@1 | R@5 | R@10 | MRR |\n| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |\n'
    for r in rows:
        md+=f'| {r["split"]} | {r["mode"]} | {r["blocks"]} | {r["stage"]} | {100*r["recall@1"]:.2f} | {100*r["recall@5"]:.2f} | {100*r["recall@10"]:.2f} | {r["mrr"]:.4f} |\n'
    md+='\n'+conclusion['single_seed_direction']+'. '+conclusion['limitations']+'\n'
    (output/'README.md').write_text(md)
    if plot:plot_results(rows,hypothesis,output)
    return conclusion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hypothesis',choices=['h2','h3'],required=True)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export(args.runs,args.hypothesis,args.output,args.plot),indent=2))


if __name__=='__main__':
    main()
