"""Render the two README figures from published aggregate results, without ECG data."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
GREEN='#17745B'
GREY='#A8B3BA'
INK='#16332B'


def rows(name):
    with (ROOT/'docs/results'/name).open(newline='') as stream:return list(csv.DictReader(stream))


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':INK,
        'text.color':INK,'axes.edgecolor':'#D4DEDA','xtick.color':'#62736C','ytick.color':INK,
        'figure.facecolor':'white','axes.facecolor':'white','svg.hashsalt':'ecg-project1',
        'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})


def save(fig,folder,name):
    target=folder/name
    fig.savefig(target,bbox_inches='tight',facecolor='white',metadata={'Date':None,'Creator':'ECG project demo renderer'})
    target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
    plt.close(fig)


def detection(folder):
    source=rows('detection_summary.csv');fig,axes=plt.subplots(1,3,figsize=(12.6,3.6))
    labels=[('heart_rate_mae_bpm','Heart-rate error','MIMIC: 20,000-record cohort','bpm'),
        ('double_heart_rate_percent','Double-rate detection','MIMIC: detected/reference in [1.7, 2.3]','%'),
        ('truncated_records_percent','Token-limit overflow','CSN: 23,026 records; limit = 256','%')]
    for ax,(key,title,subtitle,unit) in zip(axes,labels):
        values=[float(next(r['value'] for r in source if r['metric']==key and r['variant']==v)) for v in ['A0','v2']]
        ax.barh([1,0],values,color=[GREY,GREEN],height=.43,zorder=3)
        ax.set_yticks([1,0],['Original','Improved']);ax.set_ylim(-.55,1.62)
        ax.set_xlim(0,max(values)*1.43);ax.set_xlabel(unit,loc='right')
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=30)
        ax.text(0,1.02,subtitle,transform=ax.transAxes,fontsize=8,color='#62736C')
        ax.xaxis.grid(True,color='#EAF0ED',zorder=0);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        for y,v in zip([1,0],values):ax.text(v+max(values)*.045,y,f'{v:.2f} {unit}',va='center',fontsize=11,fontweight='bold')
    fig.subplots_adjust(left=.085,right=.99,bottom=.22,top=.73,wspace=.62)
    valid={r['variant']:int(r['denominator']) for r in source if r['metric']=='heart_rate_mae_bpm'}
    fig.text(.02,.035,f"Descriptive cohort results. HR-valid denominators: original n={valid['A0']:,}; improved n={valid['v2']:,}. Machine HR is the reference.",fontsize=8,color='#62736C')
    save(fig,folder,'detection-improvement.svg')


def accessibility(folder):
    data={r['model']:r for r in rows('clinical_accessibility.csv')};fig,ax=plt.subplots(figsize=(8.8,4.8))
    x=np.array([0.,1.]);width=.29
    for offset,keys,label,color in [(-width/2,['heartlang_random_a0','heartlang_random_v2own'],'Random weights',GREY),
            (width/2,['heartlang_a0','heartlang_v2own'],'Pretrained',GREEN)]:
        values=np.array([float(data[k]['auc']) for k in keys]);low=np.array([float(data[k]['ci_low']) for k in keys]);high=np.array([float(data[k]['ci_high']) for k in keys])
        ax.bar(x+offset,values,width,color=color,label=label,yerr=np.stack([values-low,high-values]),capsize=3,error_kw={'elinewidth':1.15,'ecolor':INK},zorder=3)
        for pos,v,hi in zip(x+offset,values,high):ax.text(pos,hi+.012,f'{v:.3f}',ha='center',fontsize=12,fontweight='bold')
    ax.set_xticks(x,['Original segmentation','Improved segmentation']);ax.set_ylim(0,.51)
    ax.set_ylabel('Clinical accessibility (correlation AUC)');ax.yaxis.grid(True,color='#EAF0ED',zorder=0)
    ax.legend(frameon=False,loc='upper left',ncols=2);ax.set_title('Clinical information is accessible before pretraining',loc='left',fontsize=14,fontweight='bold',pad=18)
    fig.subplots_adjust(left=.11,right=.98,bottom=.18,top=.84)
    fig.text(.11,.035,'49 concepts; 5 layers x 5 SAE widths x 3 seeds per model. Error bars: patient bootstrap 95% CIs (2,000 draws).',fontsize=8,color='#62736C')
    save(fig,folder,'clinical-accessibility.svg')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=ROOT/'docs/assets');args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True);style();detection(args.output_dir);accessibility(args.output_dir)
    print('두 집계 그림을 생성했습니다. 데이터 다운로드, 모델 학습, 추론은 실행하지 않았습니다.')


if __name__=='__main__':main()
