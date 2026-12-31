from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
raw=pd.read_csv(root/'1. pom.csv')
d=raw[raw['size_fraction'].isin(['Meso','Nano+Pico'])].copy()
d['Week']=pd.cut(d['day'],bins=[0,7,14,21,28],labels=[1,2,3,4])
colors={'Meso':'#0072B2','Nano+Pico':'#E69F00'}
treatments=[('0 μM','Control (0 µM)'),('0.518 μM','0.518 µM'),('1.037 μM','1.037 µM'),('2.074 μM','2.074 µM')]
ratios=['C:N','C:P','N:P']

# Paired log-log regression, based on unfiltered positive values.
paired=raw[raw.size_fraction.isin(colors)].pivot_table(index=['tank','date','treatment'],columns='size_fraction',values=ratios,aggfunc='first')
records=[]
for ratio in ratios:
    for treatment,_ in treatments:
        x=paired[(ratio,'Nano+Pico')]
        y=paired[(ratio,'Meso')]
        match=(paired.index.get_level_values('treatment')==treatment)&x.notna()&y.notna()&(x>0)&(y>0)
        lx=np.log10(x[match].to_numpy(float));ly=np.log10(y[match].to_numpy(float))
        tanks=paired.index.get_level_values('tank')[match].nunique()
        slope=float(np.polyfit(lx,ly,1)[0]) if len(lx)>=3 and np.std(lx)>1e-10 else np.nan
        records.append({'ratio':ratio,'treatment':treatment,'n_pairs':len(lx),'n_tanks':tanks,'slope_1_over_H':slope})
results=pd.DataFrame(records)
results.to_csv(root/'POM_treatment_specific_homeostasis_slopes.csv',index=False)

# Previous figure's 3xIQR exclusions affect the boxplots only, not regressions.
removed=[]
for ratio in ratios:
    for group in colors:
        vals=d.loc[d.size_fraction==group,ratio].dropna()
        q1,q3=vals.quantile([.25,.75]);iqr=q3-q1
        lo,hi=q1-3*iqr,q3+3*iqr
        mask=(d.size_fraction==group)&((d[ratio]<lo)|(d[ratio]>hi))
        for idx in d.index[mask]:
            removed.append({'row_index':int(idx),'ratio':ratio,'fraction':group,'value':d.loc[idx,ratio],'treatment':d.loc[idx,'treatment'],'day':d.loc[idx,'day']})
        d.loc[mask,ratio]=np.nan
pd.DataFrame(removed).to_csv(root/'POM_12panel_excluded_outliers.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,axs=plt.subplots(3,4,figsize=(18,12.5),sharex=True,sharey='row')
for i,ratio in enumerate(ratios):
    for j,(t,title) in enumerate(treatments):
        ax=axs[i,j];sub=d[d.treatment==t]
        for group,offset in [('Meso',-.19),('Nano+Pico',.19)]:
            values=[sub.loc[(sub.Week==w)&(sub.size_fraction==group),ratio].dropna().to_numpy(float) for w in range(1,5)]
            bp=ax.boxplot(values,positions=np.arange(1,5)+offset,widths=.32,patch_artist=True,showfliers=False,manage_ticks=False,medianprops={'color':'#222222','linewidth':1.5},boxprops={'edgecolor':'#333333','linewidth':1},whiskerprops={'color':'#333333'},capprops={'color':'#333333'})
            for b in bp['boxes']:
                b.set_facecolor(colors[group]);b.set_alpha(.85)
        for group in colors:
            mean_value=sub.loc[sub.size_fraction==group,ratio].mean()
            if pd.notna(mean_value):
                ax.axhline(mean_value,color=colors[group],linestyle='--',linewidth=1.8,alpha=.95,zorder=4)
        if i==0:
            ax.set_title(f'{chr(65+j)}   {title}',fontsize=14,fontweight='bold',loc='left',pad=12)
        row=results[(results.ratio==ratio)&(results.treatment==t)].iloc[0]
        slope=row.slope_1_over_H
        label=f'1/H = {slope:.2f}' if np.isfinite(slope) else '1/H = NA'
        ax.text(.97,.95,label,transform=ax.transAxes,ha='right',va='top',fontsize=11,fontweight='bold',bbox={'boxstyle':'round,pad=0.25','facecolor':'white','edgecolor':'#bbbbbb','alpha':.92},zorder=8)
        ax.set_xticks([1,2,3,4]);ax.set_xlim(.55,4.45)
        ax.tick_params(axis='x',bottom=(i==2),labelbottom=(i==2),labelsize=11)
        ax.tick_params(axis='y',labelsize=11)
        ax.spines[['top','right']].set_visible(False)
    axs[i,0].set_ylabel(f'Molar {ratio}',fontsize=16,fontweight='bold')
fig.legend(handles=[Patch(facecolor=c,edgecolor='#333333',label={'Meso':'MeZP','Nano+Pico':'Seston'}[g]) for g,c in colors.items()]+[Line2D([0],[0],color='#444444',ls='--',lw=1.8,label='Mean')],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.993),fontsize=14)
fig.subplots_adjust(left=.07,right=.985,bottom=.095,top=.91,wspace=.20,hspace=.48)
fig.supxlabel('Week',fontsize=16,fontweight='bold',y=.025)
base=root/'POM_12panel_with_homeostasis_coefficients'
fig.savefig(str(base)+'.png',dpi=400,bbox_inches='tight')
fig.savefig(str(base)+'.pdf',bbox_inches='tight')
plt.close(fig)
print(results.to_string(index=False))
