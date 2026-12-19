"""Render the original split mitigation and HITL layouts from caller-supplied data."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

OUT = None
LEVELS = ['conservative', 'central', 'ambitious']
DIMS = ['technical_validity', 'functional_equivalence', 'boundary_consistency', 'parameter_credibility', 'practical_feasibility']
RATINGS = ['PASS', 'CONDITIONAL', 'FAIL', 'INSUFFICIENT_EVIDENCE']
BLUE, BLACK, ORANGE = '#0072B2', '#222222', '#D55E00'
COLORS = {'System-only':'#717C86', 'expert_A':BLUE, 'expert_B':ORANGE}
plt.rcParams.update({'font.family':'Arial', 'font.size':8.5, 'axes.labelsize':8.5,
    'xtick.labelsize':8, 'ytick.labelsize':8, 'axes.linewidth':.8,
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none', 'savefig.facecolor':'white'})

def clean(axis, grid):
    axis.grid(axis=grid, color='#DDE2E6', lw=.55, zorder=0)
    for spine in ['top', 'right']:
        axis.spines[spine].set_visible(False)

qa = {}
def save(fig, stem, size):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            box = t.get_window_extent(renderer)
            if box.width and box.height and (not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1)):
                outside.append(t.get_text())
    assert not outside, outside
    for fmt in ['png', 'pdf', 'svg', 'tiff']:
        options = {'pil_kwargs':{'compression':'tiff_lzw'}} if fmt=='tiff' else {}
        fig.savefig(OUT/f'{stem}.{fmt}', dpi=600, **options)
    fig.savefig(OUT/f'{stem}_preview.png', dpi=180)
    qa[stem] = {'canvas_mm':size, 'no_text_outside_canvas':True, 'raster_dpi':600}
    plt.close(fig)


def render(payload, output_dir):
    global OUT, qa
    OUT = output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    qa = {}
    historical = payload['panel_a_historical_data']
    counts = payload['panel_b_counts']
    rows = payload['panel_c_portfolios']
    if not historical:
        raise ValueError('historical scenario table is empty')
    totals = [sum(counts[d][rating] for rating in RATINGS) for d in DIMS]
    if len(set(totals)) != 1 or totals[0] <= 0:
        raise ValueError('rating dimensions must have equal positive evaluation totals')
    review_count = totals[0]
    # Figure 4 is a standalone figure: no obsolete panel letter or inset.
    fig = plt.figure(figsize=(180/25.4, 136/25.4))
    ax = fig.add_axes([.22, .14, .75, .83])
    for y, row in enumerate(historical):
        if (y//2)%2 == 0:
            ax.axhspan(y-.48, y+.48, color='#F3F5F7', lw=0, zorder=0)
        values = [float(row[f'{level}_plot']) for level in LEVELS]
        ax.plot([min(values),max(values)], [y,y], color='#84929C', lw=1.8, zorder=3, solid_capstyle='round')
        for v,c,m,s in zip(values,[BLUE,BLACK,ORANGE],['|','o','|'],[9,5,9]):
            ax.plot(v,y,marker=m,ms=s,mew=1.8 if m=='|' else .5,
                    mec=c if m=='|' else 'white',color=c,ls='',zorder=4)
    ax.set(yticks=range(len(historical)), yticklabels=[r['case_short'] for r in historical],
           ylim=(len(historical)-.2,-.8), xlim=(0,100), xticks=range(0,101,20))
    ax.set_xlabel('GWP100 reduction relative to reference case (%)',labelpad=6)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.spines['left'].set_visible(False)
    clean(ax,'x')
    handles = [Line2D([],[],ls='',marker='|',ms=9,mew=1.8,color=BLUE,label='Conservative'),
               Line2D([],[],ls='',marker='o',ms=5,color=BLACK,label='Central'),
               Line2D([],[],ls='',marker='|',ms=9,mew=1.8,color=ORANGE,label='Aggressive'),
               Line2D([],[],lw=1.8,color='#84929C',label='Scenario range')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.012),ncol=4,
               frameon=False,fontsize=8,handletextpad=.5,columnspacing=1.2,handlelength=1.5)
    save(fig,'Figure4_automated_mitigation',[180,136])

    # Figure 5: review above two case-specific portfolio axes; legends below each panel.
    fig = plt.figure(figsize=(180/25.4,140/25.4))
    fig.text(.025,.975,'(a)',fontsize=11,weight='bold',va='top')
    fig.text(.085,.975,'Five-dimensional expert review',fontsize=9.5,va='top')
    ax = fig.add_axes([.245,.68,.72,.235])
    rating_colors = ['#007F78','#E9B949','#C43C39','#AFB5BD']
    left = np.zeros(5)
    for rating,color in zip(RATINGS,rating_colors):
        values = np.array([counts[d][rating] for d in DIMS])
        ax.barh(range(5),values,left=left,height=.62,color=color,edgecolor='white',lw=.7,zorder=3)
        for y,v in enumerate(values):
            if v:
                ax.text(left[y]+v/2,y,str(v),ha='center',va='center',fontsize=8,
                        color='white' if rating in ['PASS','FAIL'] else BLACK,weight='bold')
        left += values
    ax.set(yticks=range(5),yticklabels=['Technical validity','Functional equivalence','Boundary consistency','Parameter credibility','Practical feasibility'],
           xlim=(0,review_count),xticks=np.linspace(0,review_count,6),ylim=(4.6,-.6))
    ax.set_xlabel('Number of evaluations',labelpad=5)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.spines['left'].set_visible(False)
    clean(ax,'x')
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(rating_colors,['Pass','Conditional','Fail','Insufficient evidence'])],
               loc='center',bbox_to_anchor=(.56,.575),ncol=4,frameon=False,fontsize=8,
               handlelength=1.2,handletextpad=.5,columnspacing=1.4)
    fig.text(.025,.515,'(b)',fontsize=11,weight='bold',va='top')
    fig.text(.085,.515,'Expert-informed portfolios',fontsize=9.5,va='top')
    for i,case in enumerate(['PP_Virgin','PET_Virgin']):
        axis = fig.add_axes([.12+i*.455,.135,.385,.305])
        for k,expert in enumerate(COLORS):
            row = next(r for r in rows if r['case']==case and r['expert']==expert)
            x = np.arange(3)+(k-1)*.25
            values = np.array([row['values'][l] for l in LEVELS])
            axis.bar(x,values,width=.215,color=COLORS[expert],edgecolor='white',lw=.4,zorder=3)
            if case=='PET_Virgin' and expert=='expert_B':
                low=np.array([row['sensitivity_min'][l] for l in LEVELS])
                high=np.array([row['sensitivity_max'][l] for l in LEVELS])
                axis.errorbar(x,values,yerr=[np.maximum(0,values-low),np.maximum(0,high-values)],
                              fmt='none',ecolor=BLACK,elinewidth=1,capsize=2.5,capthick=1,zorder=4)
        axis.set(xlim=(-.55,2.55),ylim=(0,100),xticks=range(3),
                 xticklabels=['Conservative','Central','Aggressive'],yticks=[0,25,50,75,100])
        axis.set_title(case.replace('_','-').replace('Virgin','virgin'),fontsize=9,pad=7)
        axis.tick_params(axis='x',length=0,pad=6, labelsize=8)
        axis.tick_params(axis='y',length=3,labelleft=i==0)
        if i==0:
            axis.set_ylabel('GWP100 reduction (%)',labelpad=6)
        clean(axis,'y')
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS.values(),['System-only','Expert A','Expert B'])],
               loc='lower center',bbox_to_anchor=(.55,.025),ncol=3,frameon=False,fontsize=8.5,
               handlelength=1.3,handletextpad=.6,columnspacing=2)
    save(fig,'Figure5_HITL_review_and_portfolios',[180,140])


    (OUT/'layout_checks.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description='Plot mitigation scenarios and HITL review/portfolios without reading local experiment archives')
    parser.add_argument('--source-json', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.source_json.read_text(encoding='utf-8-sig'))
    render(payload, args.output_dir)

if __name__ == '__main__':
    main()
