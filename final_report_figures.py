"""Generate final-report figures from verified saved evidence; no GPU or images download."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

from compare_h1 import compare as compare_h1
from compare_encoder_ablations import compare as compare_encoders

ROOT = Path(__file__).resolve().parent
COLORS = {'frozen':'#64748b','both_2blocks':'#087f8c','both_4blocks':'#7c4db5','image_only_2blocks':'#c57820'}
LABELS = {'frozen':'Frozen CLIP','both_2blocks':'Both: final 2','both_4blocks':'Both: final 4','image_only_2blocks':'Image only: final 2'}
SOURCE_FILES = set()


def read_json(path):
    SOURCE_FILES.add(Path(path))
    return json.loads(Path(path).read_text())


def read_csv(path):
    SOURCE_FILES.add(Path(path))
    with Path(path).open() as f:return list(csv.DictReader(f))


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out/f'{name}.svg', bbox_inches='tight', facecolor='white')
    # Keep generated vector paths free of insignificant trailing whitespace.
    path=out/f'{name}.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                         'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
                         'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','savefig.pad_inches':.06})


def load_verified():
    h1_paths=sorted((ROOT/'results').glob('h1_*/source_evidence'))
    h1,effects,h1_conclusion=compare_h1(h1_paths)
    encoder_paths=sorted((ROOT/'results').glob('encoder_*/source_evidence'))
    runs=[]
    for p in encoder_paths:
        s=read_json(p/'summary.json')
        runs.append((p,s))
    h2_paths=[p for p,s in runs if s['config']['encoder_mode']=='both']
    h3_paths=[p for p,s in runs if s['config']['split_protocol']=='artist_disjoint' and s['config']['unfreeze_blocks']==2]
    h2,h2_effects,_=compare_encoders(h2_paths,'h2')
    h3,h3_effects,_=compare_encoders(h3_paths,'h3')
    for p in h1_paths+encoder_paths:
        SOURCE_FILES.update(p.glob('*.json'))
        SOURCE_FILES.update(p.glob('*rankings.csv'))
    test=read_csv(ROOT/'results/test_seed42/test_metrics.csv')
    for row in test:
        for k in ('recall@1','recall@5','recall@10','mrr'):row[k]=float(row[k])
        row['gallery_size']=int(row['gallery_size'])
        ranks=read_csv(ROOT/f'results/test_seed42/rankings/{row["split"]}_{row["method"]}.csv')
        assert len(ranks)==len({r['query_id'] for r in ranks})==row['gallery_size']
        values=[int(r['correct_rank']) for r in ranks]
        assert all(1<=r<=len(values) for r in values)
        actual={f'recall@{k}':sum(r<=k for r in values)/len(values) for k in (1,5,10)}
        actual['mrr']=sum(1/r for r in values)/len(values)
        assert all(abs(actual[k]-row[k])<1e-6 for k in actual)
        if row['method']!='frozen':
            row['val_mrr']=float(row['val_mrr'])
            match=next(s for p,s in runs if p.parent.name==row['run'])
            assert abs(row['val_mrr']-match['best_metrics']['mrr'])<1e-9
    for split in ('official','artist_disjoint'):
        adapted=[r for r in test if r['split']==split and r['method']!='frozen']
        selected=max(adapted,key=lambda r:r['val_mrr'])
        assert all((r['validation_selected']=='True')==(r is selected) for r in adapted)
    return h1,effects,h2,h3,runs,test


def architecture(out):
    fig=plt.figure(figsize=(7.3,5.3))
    ax=fig.add_axes([.025,.08,.94,.86])
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,color='#eef2f6',fontsize=10):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',
                                   facecolor=color,edgecolor='#94a3b8',linewidth=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,linespacing=1.35)
    def arrow(start,end,dashed=False):
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#475569',lw=1,
                    linestyle='--' if dashed else '-'),zorder=0)
    ax.text(.0,.99,'Text-to-painting retrieval and adaptation settings',weight='bold',fontsize=14,va='top')
    box(.01,.80,.16,.11,'Painting\nRGB, 224 x 224',fontsize=9)
    box(.01,.61,.16,.11,'Artistic comment\n77-position input',fontsize=9)
    box(.23,.80,.22,.11,'CLIP image encoder\n12 transformer blocks')
    box(.23,.61,.22,.11,'CLIP text encoder\n12 transformer blocks')
    box(.51,.80,.14,.11,'Projection\n+ normalize')
    box(.51,.61,.14,.11,'Projection\n+ normalize')
    for y in (.855,.665):
        arrow((.17,y),(.222,y));arrow((.45,y),(.502,y))
    box(.71,.735,.12,.11,'Cosine\nscores')
    arrow((.65,.855),(.702,.80));arrow((.65,.665),(.702,.77))
    box(.88,.735,.11,.11,'Rank full\ngallery','#d8eeed')
    arrow((.83,.79),(.872,.79))
    box(.72,.57,.26,.08,'Training batches:\nbidirectional CE','#fff2dc')
    arrow((.77,.735),(.85,.658),True)
    ax.text(.51,.56,'512-D unit vectors',fontsize=9,color='#475569',ha='center')
    ax.axhline(.49,color='#cbd5e1',lw=.8)
    ax.text(.01,.46,'Trainable components',weight='bold',fontsize=10)
    ax.text(.35,.415,'Image blocks 0-11',ha='center',fontsize=9.5)
    ax.text(.50,.415,'Proj.',ha='center',fontsize=9.5)
    ax.text(.675,.415,'Text blocks 0-11',ha='center',fontsize=9.5)
    ax.text(.82,.415,'Proj.',ha='center',fontsize=9.5)
    ax.text(.95,.415,'Parameters',ha='center',fontsize=9.5)
    settings=[('Frozen',0,0,False,False,'0'),('Projection only',0,0,True,True,'0.66M'),
              ('Both: final 2',2,2,True,True,'21.14M'),('Both: final 4',4,4,True,True,'41.62M'),
              ('Image only: final 2',2,0,True,False,'14.57M')]
    frozen='#e2e8f0';trained=COLORS['both_2blocks']
    for row,(label,vi,ti,vp,tp,count) in enumerate(settings):
        y=.35-row*.061
        ax.text(.01,y+.012,label,va='center',fontsize=9.5)
        for start,depth in [(.25,vi),(.575,ti)]:
            for j in range(12):
                ax.add_patch(Rectangle((start+j*.017,y),.0135,.025,facecolor=trained if j>=12-depth else frozen,
                                       edgecolor='white',linewidth=.25))
        for x,active in [(.485,vp),(.805,tp)]:
            ax.add_patch(Rectangle((x,y),.029,.025,facecolor=trained if active else frozen,edgecolor='white',linewidth=.25))
        ax.text(.95,y+.012,count,ha='center',va='center',fontsize=9.5)
    ax.add_patch(Rectangle((.25,.025),.018,.018,facecolor=trained))
    ax.text(.28,.034,'Trainable',va='center',fontsize=9)
    ax.add_patch(Rectangle((.43,.025),.018,.018,facecolor=frozen))
    ax.text(.46,.034,'Frozen',va='center',fontsize=9)
    ax.text(.01,-.035,'Logit scale and components outside the selected blocks/projections stay frozen.',fontsize=9.5,color='#475569')
    save(fig,out,'method_overview')


def hypothesis_summary(out,effects,h2,h3):
    fig,axes=plt.subplots(1,3,figsize=(7.5,3.5))
    fig.subplots_adjust(left=.075,right=.985,bottom=.26,top=.79,wspace=.64)
    ax=axes[0]
    values=[next(e['mrr_relative_gain_percent'] for e in effects if e['stage']=='adapted' and e['split']==s) for s in ('official','artist_disjoint')]
    bars=ax.bar([0,1],values,color=['#64748b','#087f8c'],width=.6)
    ax.bar_label(bars,labels=[f'+{v:.2f}%' for v in values],fontsize=9.5,padding=4)
    ax.set(xticks=[0,1],xticklabels=['Official','Disjoint'],ylim=(0,34),ylabel='Relative MRR gain (%)',title='H1: metadata')
    ax.text(.5,-.43,'Opposite direction',transform=ax.transAxes,ha='center',fontsize=9)
    ax=axes[1]
    x=np.arange(3)
    for i,split in enumerate(('official','artist_disjoint')):
        before=next(r for r in h2 if r['stage']=='adapted' and r['split']==split and r['blocks']==2)
        after=next(r for r in h2 if r['stage']=='adapted' and r['split']==split and r['blocks']==4)
        delta=[100*(after[f'recall@{k}']-before[f'recall@{k}']) for k in (1,5,10)]
        bars=ax.bar(x+(i-.5)*.36,delta,width=.36,label='Official' if i==0 else 'Disjoint',color=['#64748b','#087f8c'][i])
        for bar,v in zip(bars,delta):
            ax.text(bar.get_x()+bar.get_width()/2,v+(.07 if v>=0 else -.07),'tie' if abs(v)<1e-8 else f'{v:+.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
    ax.axhline(0,color='#475569',lw=.7)
    ax.set(xticks=x,xticklabels=['R@1','R@5','R@10'],ylim=(-.85,2.4),ylabel='Recall change (pp)',title='H2: four vs. two blocks')
    ax.legend(frameon=False,fontsize=9,loc='upper left')
    ax.text(.5,-.43,'Partial; R@1 ties',transform=ax.transAxes,ha='center',fontsize=9)
    ax=axes[2]
    before=next(r for r in h3 if r['stage']=='adapted' and r['mode']=='both')
    after=next(r for r in h3 if r['stage']=='adapted' and r['mode']=='image_only')
    delta=[100*(after[f'recall@{k}']-before[f'recall@{k}']) for k in (1,5,10)]
    bars=ax.bar(x,delta,width=.58,color=COLORS['image_only_2blocks'])
    ax.bar_label(bars,labels=[f'{v:+.2f}' for v in delta],padding=4,fontsize=9.5)
    ax.axhline(0,color='#475569',lw=.7)
    ax.set(xticks=x,xticklabels=['R@1','R@5','R@10'],ylim=(-1.9,.15),ylabel='Recall change (pp)',title='H3: image vs. both')
    ax.text(.5,-.43,'Opposite direction',transform=ax.transAxes,ha='center',fontsize=9)
    fig.suptitle('Hypothesis outcomes on validation data',fontsize=14,weight='bold',y=.99)
    save(fig,out,'hypothesis_summary')


def spread(values,gap):
    order=sorted(range(len(values)),key=lambda i:values[i]);positions=list(values)
    for left,right in zip(order,order[1:]):positions[right]=max(positions[right],positions[left]+gap)
    shift=(sum(positions)-sum(values))/len(values)
    return [p-shift for p in positions]


def validation_test(out,h2,h3,test):
    fig,axes=plt.subplots(1,2,figsize=(7.3,4.0))
    fig.subplots_adjust(left=.085,right=.975,bottom=.29,top=.81,wspace=.38)
    selected={r['split']:r['method'] for r in test if r['validation_selected']=='True'}
    for ax,split in zip(axes,('official','artist_disjoint')):
        subset=[r for r in test if r['split']==split]
        vals=[float(r['val_mrr']) if r['method']!='frozen' else next(v['mrr'] for v in h2 if v['split']==split and v['stage']=='frozen') for r in subset]
        tests=[r['mrr'] for r in subset]
        gap=.012 if split=='official' else .006
        for side,ys in [(0,vals),(1,tests)]:
            labels=spread(ys,gap)
            for row,y,label_y in zip(subset,ys,labels):
                color=COLORS[row['method']]
                xtext=-.06 if side==0 else 1.06
                ax.plot([side,xtext],[y,label_y],color=color,lw=.65)
                ax.text(xtext,label_y,f'{y:.4f}',ha='right' if side==0 else 'left',va='center',fontsize=9.5,color=color)
        for row,v,t in zip(subset,vals,tests):
            method=row['method'];color=COLORS[method]
            ax.plot([0,1],[v,t],'-o',color=color,lw=1.6,markersize=4,label=LABELS[method])
            if method==selected[split]:ax.scatter([0],[v],marker='*',s=100,color=color,edgecolor='white',linewidth=.45,zorder=5)
        n=subset[0]['gallery_size']
        ax.set(xticks=[0,1],xticklabels=['Validation','Test'],xlim=(-.5,1.5),ylabel='MRR',
               title=f'{"Official" if split=="official" else "Artist-disjoint"} ({n:,} paintings)')
        ax.set_ylim((.25,.41) if split=='official' else (.165,.247))
        ax.grid(axis='y',color='#e2e8f0',lw=.6)
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False,fontsize=9.5)
    fig.text(.5,.015,'Star: configuration selected by validation MRR. Compare methods within each split.',ha='center',fontsize=9.5,color='#475569')
    fig.suptitle('Validation-to-test ordering and generalization',fontsize=14,weight='bold',y=.99)
    save(fig,out,'validation_to_test')


def training_progress(out,runs):
    fig,axes=plt.subplots(2,2,figsize=(7.3,4.9),sharex=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.14,top=.87,wspace=.30,hspace=.35)
    for col,split in enumerate(('official','artist_disjoint')):
        for p,s in runs:
            c=s['config']
            if c['split_protocol']!=split:continue
            history=read_json(p/'history.json')
            method=f'{c["encoder_mode"]}_{c["unfreeze_blocks"]}blocks'
            color=COLORS[method]
            epochs=[h for h in history if h['train_loss'] is not None]
            axes[0,col].plot([h['epoch'] for h in epochs],[h['train_loss'] for h in epochs],'-o',ms=3,color=color,label=LABELS[method])
            axes[1,col].plot([h['epoch'] for h in history],[h['mrr'] for h in history],'-o',ms=3,color=color)
            best=s['best_epoch'];value=next(h['mrr'] for h in history if h['epoch']==best)
            axes[1,col].scatter([best],[value],marker='*',s=100,color=color,edgecolor='white',linewidth=.5,zorder=5)
        axes[0,col].set(title='Official' if split=='official' else 'Artist-disjoint',ylabel='Training loss')
        axes[1,col].set(xlabel='Epoch',ylabel='Validation MRR',xticks=[0,1,2,3])
        axes[1,col].grid(axis='y',color='#e2e8f0',lw=.6)
    handles,labels=axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.0),ncol=3,frameon=False,fontsize=9.5)
    fig.suptitle('Encoder adaptation: optimization and checkpoint selection',fontsize=14,weight='bold',y=.99)
    save(fig,out,'encoder_training_progress')


def embedded_image(svg,axes_number):
    SOURCE_FILES.add(svg)
    tree=ET.parse(svg).getroot()
    group=next(g for g in tree.iter() if g.attrib.get('id')==f'axes_{axes_number}')
    image=next(g for g in group.iter() if g.tag.endswith('image'))
    href=image.attrib['{http://www.w3.org/1999/xlink}href']
    assert href.startswith('data:image/png;base64,')
    raster=Image.open(io.BytesIO(base64.b64decode(href.split(',',1)[1]))).convert('RGB')
    # Matplotlib stores an inverted raster and restores it with this SVG transform.
    if 'scale(1 -1)' in image.attrib.get('transform',''):
        raster=raster.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return raster


def qualitative(out):
    root=ROOT/'results/projection_90b55b2d'
    selected=read_json(root/'selected_examples.json')['queries']
    rows={r['query_id']:r for r in read_csv(root/'per_query_comparison.csv')}
    fig=plt.figure(figsize=(7.3,6.1))
    fig.suptitle('Illustrative retrieval success and persistent failure',fontsize=14,weight='bold',y=.995)
    fig.text(.5,.945,'Original projection-only experiment | official validation | 1,069-image gallery',ha='center',fontsize=10,color='#475569')
    records=[]
    for row_index,category in enumerate(('improved','unchanged_failure')):
        row=rows[selected[category]]
        name='teaser' if category=='improved' else 'qualitative_unchanged_failure'
        svg=root/f'{name}.svg'
        ids=[row['query_id'],json.loads(row['top5_image_ids_baseline'])[0],json.loads(row['top5_image_ids_adapted'])[0]]
        rank_before=int(row['correct_rank_baseline']);rank_after=int(row['correct_rank_adapted'])
        title=('Success' if category=='improved' else 'Persistent top-1 miss')+f' | paired rank {rank_before} -> {rank_after}'
        y=.88 if row_index==0 else .455
        fig.text(.055,y,title,weight='bold',fontsize=11.5)
        snippet=textwrap.shorten(' '.join(row['DESCRIPTION'].split()),width=120,placeholder=' ...')
        fig.text(.055,y-.04,textwrap.fill(snippet,width=88),fontsize=9.5,va='top',linespacing=1.25)
        for col,(axis_index,label,filename) in enumerate(zip((1,2,5),('Paired painting','Frozen: top 1','Adapted: top 1'),ids)):
            x=.055+col*.322
            image_y=.495 if row_index==0 else .07
            ax=fig.add_axes([x,image_y,.28,.24])
            ax.imshow(embedded_image(svg,axis_index));ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True);spine.set_color('#15803d' if filename==row['query_id'] else '#94a3b8');spine.set_linewidth(2 if filename==row['query_id'] else .7)
            fig.text(x+.14,image_y+.26,label,fontsize=10,ha='center',va='bottom')
        records.append({'category':category,'query_id':row['query_id'],'correct_rank_baseline':rank_before,
                        'correct_rank_adapted':rank_after,'displayed_image_ids':ids,'source_svg':str(svg.relative_to(ROOT))})
    fig.text(.055,.015,'Green: paired painting. Excerpts are display-only; ranks use the full gallery.',fontsize=9.5,color='#475569')
    save(fig,out,'qualitative_success_failure')
    (out/'qualitative_examples.json').write_text(json.dumps(records,indent=2)+'\n')


def documentation(out):
    captions='''# Final-report figure captions and placement

These figures use saved experiment evidence; no new model training or test tuning
was performed. PNGs are 300 dpi; SVGs preserve vector labels/plots.

## method_overview (Methods; recommended)
Dual-encoder text-to-painting retrieval and the evaluated adaptation settings.
Normalized 512-dimensional image/text embeddings are ranked by cosine similarity;
training averages image-to-text and text-to-image contrastive cross-entropy. Filled
cells identify trainable transformer blocks/projections; other parameters and the
logit scale are frozen. H1 uses projection-only adaptation with matched 35-token
comment prefixes and optional separately budgeted metadata. H2/H3 use full comments
with CLIP's standard 77-position truncation. Parameter totals are rounded in the
figure: projection-only 655,360; both-final-2 21,135,872; both-final-4 41,616,384;
image-only-final-2 14,568,960. Transformer blocks are numbered 0-11.

## hypothesis_summary (Experiments; recommended)
Validation outcomes for the three prespecified hypotheses, using one seed. H1:
metadata yields relative adapted-MRR gains of 20.86% (official) and 27.30%
(artist-disjoint), opposite the predicted ordering. H2: four-minus-two-block Recall
changes improve official R@5/10 with R@1 tied, while all three disjoint Recall changes
are negative; this is partial agreement rather than full confirmation. H3: image-only
minus both-encoder changes are negative at all three disjoint Recall cutoffs,
opposing the prediction. H1's vertical units are relative percent MRR gain; H2/H3's
units are Recall percentage points. Checkpoints are selected by validation MRR.
H1 inputs differ from H2/H3 inputs, and no cross-panel raw-score comparison is implied.

## validation_to_test (Results/discussion; recommended)
Validation and held-out test MRR for the encoder configurations and matching frozen
baselines, shown separately for official and artist-disjoint protocols. Stars mark
the configurations selected by validation MRR, not by test outcomes. Two-block
adaptation is the disjoint validation choice, although four blocks have the higher
test MRR, showing that the validation ordering did not persist. The official gallery
contains 1,069 paintings and the disjoint gallery 2,089 at each evaluation stage;
validation and test contain different paintings. Panel y-axis ranges differ. Compare
methods within each split; no significance or unseen-CLIP-pretraining claim is made.

## encoder_training_progress (Supporting results; optional)
Training contrastive loss and validation MRR over three epochs for partial-encoder
adaptation. Epoch 0 is frozen CLIP and has no training loss. Stars mark the selected
validation checkpoint for each condition. Loss decreases throughout, but disjoint
MRR peaks at epoch 2 for both-encoder adaptation and epoch 1 for image-only adaptation.
Official MRR continues improving through epoch 3. These curves motivate validation
checkpoint selection; lower training loss does not imply better held-out retrieval.

## qualitative_success_failure (Introduction/qualitative analysis; optional)
Two illustrative queries from the original official-validation projection-only run,
not the H2/H3 test experiment. The success moves the paired painting from rank 3 to
rank 1; the persistent failure stays at rank 2 even after adaptation. Columns show
the paired painting and each model's top-ranked result; green borders mark the paired
painting. Excerpts are shortened for display; model input used ordinary CLIP
truncation and all ranks refer to the complete 1,069-image gallery. Cases retain the
original deterministic median-gain selection, not a random estimate of performance.
Images are recovered from the original figures' embedded painting rasters; no artwork
was generated or substituted. See qualitative_examples.json for exact source IDs.
'''
    (out/'captions.md').write_text(captions)
    insertion_guidance(out)
    (out/'README.md').write_text('''# Final-report figures

Regenerate from the project root with `python final_report_figures.py` (matplotlib,
NumPy and Pillow required; no GPU, model weights or original SemArt download needed).
The script verifies saved H1/H2/H3 comparisons and independently recalculates test
metrics from ranks before plotting.

Use the large-text PNGs at full report width. See `placement.md` for exact placement
and `insert_figures.tex` for ready-to-copy figure blocks and concise captions.

Recommended main-text combination: `method_overview.png`, `hypothesis_summary.png`,
plus a held-out test-results table. Use
`validation_to_test.png` to discuss the validation/test ordering reversal. Add
`encoder_training_progress.png` and `qualitative_success_failure.png` if useful for
space and analysis; the latter can replace the draft's success-only teaser.
See captions.md for precise captions and limitations. Every PNG has an SVG counterpart.

The draft is still largely milestone-era: revise planned-experiment language, include
completed H1-H3/test evidence, add the Data and Conclusion sections, remove the duplicate
Team Contribution heading, and ensure 6-8 pages of main text (contributions/references
excluded). An artist-name frequency audit is not a masking experiment.
''')


def insertion_guidance(out):
    (out/'placement.md').write_text('''# Figure placement guide

Use full text width to preserve the large labels. The PNG files are 300 dpi and
have matching vector SVG files. Copy selected figure blocks from insert_figures.tex;
do not input the entire file unless you intend to include all five figures.

| Priority | Figure | Where it belongs | Why |
| --- | --- | --- | --- |
| 1 | method_overview.png | Method/Approach, after introducing CLIP and before the loss/training details | Shows the retrieval architecture and exactly what is trained |
| 2 | hypothesis_summary.png | Experiments and Results, after the H1-H3 comparison protocols | Shows each hypothesis outcome in one labeled figure |
| 3 | validation_to_test.png | Results or Discussion, immediately after the held-out test table | Shows validation-based selection and the artist-disjoint ordering reversal |
| Optional | qualitative_success_failure.png | Introduction replacing the old success-only teaser, OR qualitative-results subsection | Adds a persistent failure using actual stored painting images |
| Optional | encoder_training_progress.png | Optimization/checkpoint-selection paragraph, OR supporting figure | Shows decreasing loss alongside validation peaks; can replace the old training plot |

## Using the images

Upload selected PNGs beside the main report .tex file, add the graphicx package to
the preamble, and copy the corresponding blocks from insert_figures.tex. The snippets
use the full line width. For a two-column layout, use figure* and textwidth instead.
Keep full-size labels; avoid shrinking three-panel figures into a narrow column.
SVG files are available for vector editing, but PNGs work directly in standard LaTeX.
Most labels are 9-11 pt in the source figures, with 14 pt titles. Choose the first
three figures for main text; the other two are optional, not additional requirements.

## Interpretation boundaries

- H1's y-axis is relative MRR gain in percent. H2/H3 use Recall percentage points.
  H2 plots four minus two blocks; H3 plots image-only minus both encoders with
  the same final-two image blocks. These quantities must not be conflated.
- The qualitative panel is from the original projection-only official-validation
  experiment. Do not relabel those paintings as H2/H3 test examples.
- The validation/test panels have different y-axis ranges. Compare configurations
  within a split. Stars identify validation-selected configurations, even when
  another configuration has a higher test score.
- These are single-seed comparisons, without significance or causal conclusions.
  Artist-disjoint controls SemArt fine-tuning exposure, not CLIP pretraining exposure.
- Avoid a chart and table that duplicate the exact same values. The test table and
  validation/test ordering figure provide complementary evidence.
- Keep key conclusions in main-text prose even if an optional figure is supplementary.
  Preserve the rubric's 6-8 pages of main text, excluding contributions/references.
''')
    captions = [
        ('Methods: after architecture introduction, before loss details', 'method_overview', 'fig:method-overview',
         r'Dual-encoder retrieval and adaptation settings for CLIP ViT-B/32. Image and text projections produce normalized 512-dimensional embeddings, ranked by cosine similarity. Filled cells identify trained blocks/projections; other parameters and the logit scale remain frozen. H1 uses budgeted comments with optional metadata; H2/H3 use ordinary comment truncation.'),
        ('Results: after explaining the H1-H3 comparison protocols', 'hypothesis_summary', 'fig:hypothesis-summary',
         r'Validation outcomes for H1--H3, using one seed. H1: metadata MRR gains are 20.86\% on official data and 27.30\% on artist-disjoint data, opposite the prediction. H2: four-minus-two-block Recall differences partially match the prediction; official R@1 ties. H3: image-only minus both-encoder differences oppose the prediction. H1 uses relative percent MRR gain; H2/H3 use Recall percentage points.'),
        ('Results/Discussion: immediately after the held-out test table', 'validation_to_test', 'fig:validation-test',
         r'Validation and held-out test MRR for encoder adaptation and matching frozen baselines. Stars mark configurations selected by validation MRR. The artist-disjoint ordering reverses: two blocks lead on validation, but four lead on test. Gallery sizes are 1,069 official and 2,089 artist-disjoint paintings; panel y-axis ranges differ. Compare methods within each split.'),
        ('Optional: replace the old teaser OR use in qualitative analysis', 'qualitative_success_failure', 'fig:qualitative-cases',
         r'Success and persistent failure from the original projection-only official-validation experiment. Paired-image rank changes from 3 to 1 in the success and remains 2 in the failure. Columns show the paired painting and the top result of each model; green marks the paired painting. Excerpts are display-only and ranks use the full 1,069-image gallery. These are illustrative original-run cases, not H2/H3 test examples.'),
        ('Optional: optimization/checkpoint-selection discussion', 'encoder_training_progress', 'fig:encoder-training',
         r'Training contrastive loss and validation MRR during three epochs of encoder adaptation. Epoch 0 is frozen CLIP and has no training loss. Stars mark the selected checkpoint for each configuration. Loss continues decreasing while artist-disjoint MRR peaks earlier, illustrating why lower training loss does not guarantee better retrieval.'),
    ]
    lines = [r'% Add \usepackage{graphicx} to the preamble.',
             '% Upload selected PNGs beside the main report .tex file.',
             '% Copy only desired blocks; the final two are optional.', '']
    for placement, name, label, caption in captions:
        lines += ['% '+placement, r'\begin{figure}[t]', r'\centering',
                  r'\includegraphics[width=\linewidth]{'+name+'.png}',
                  r'\caption{'+caption+'}', r'\label{'+label+'}', r'\end{figure}', '']
    (out/'insert_figures.tex').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/final_report_figures')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    setup()
    h1,effects,h2,h3,runs,test=load_verified()
    architecture(args.output)
    hypothesis_summary(args.output,effects,h2,h3)
    validation_test(args.output,h2,h3,test)
    training_progress(args.output,runs)
    qualitative(args.output)
    documentation(args.output)
    manifest={'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE_FILES)},
              'outputs':[p.name for p in sorted(args.output.glob('*.png'))],
              'checks':'Saved H1/H2/H3 comparison validators; independent test-rank arithmetic; validation-based selection flags; actual embedded artwork images.'}
    (args.output/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Generated {len(manifest["outputs"])} figures as PNG/SVG in {args.output}')


if __name__=='__main__':main()
