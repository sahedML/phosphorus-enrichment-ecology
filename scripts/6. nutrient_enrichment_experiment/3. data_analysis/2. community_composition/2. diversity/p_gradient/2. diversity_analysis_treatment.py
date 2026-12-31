#!/usr/bin/env python3
"""MeZP diversity by phosphorus treatment (not MeZP addition).
Run in the directory containing '1. mezp.csv' and this script.
Outputs daily/tank CSV, exploratory trend statistics CSV and three-panel PNG.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
INPUT = HERE / '1. mezp.csv'
P_MAP = {'control': 0., '16:1': 0.518, '32:1': 1.037, '64:1': 2.074}
ORDER = ['Control', '16:1', '32:1', '64:1']
METRICS = [('Shannon_H', "Shannon diversity (H′)"), ('Richness', 'Taxonomic richness (S)'), ('Pielou_J', "Pielou evenness (J′)")]
COLORS = ['#0072B2', '#009E73', '#E69F00', '#D55E00']
raw = pd.read_csv(INPUT)
required = {'tank','nutrient_ratio','category','day','abundance (ind/L)'}
if not required.issubset(raw.columns):
    raise ValueError(f'Missing required columns: {sorted(required-set(raw.columns))}')
for col in ['tank','nutrient_ratio','category']:
    raw[col] = raw[col].astype('string').str.strip()
raw['treatment_group'] = raw['nutrient_ratio'].str.lower().replace({'control':'Control'})
raw['P_added_uM'] = raw['nutrient_ratio'].str.lower().map(P_MAP)
raw['day'] = pd.to_numeric(raw['day'],errors='coerce')
raw['abundance'] = pd.to_numeric(raw['abundance (ind/L)'],errors='coerce')
if raw[['tank','treatment_group','P_added_uM','category','day','abundance']].isna().any().any():
    raise ValueError('Missing/invalid experimental data.')
if (raw.abundance < 0).any():
    raise ValueError('Negative abundances detected.')
if (raw.groupby('tank')['treatment_group'].nunique() != 1).any():
    raise ValueError('More than one phosphorus group assigned to a tank.')
if 'treatment' in raw.columns:
    parsed = pd.to_numeric(raw['treatment'].astype(str).str.replace('μM','',regex=False).str.replace('µM','',regex=False).str.strip(),errors='coerce')
    mismatched = raw.loc[parsed.notna() & ~np.isclose(parsed.fillna(-1),raw['P_added_uM'],atol=0.001)]
    if len(mismatched):
        print(f'WARNING: {len(mismatched)} row(s) disagree between treatment and nutrient_ratio; using nutrient_ratio. Tanks: {sorted(mismatched.tank.unique())}')

long = raw.groupby(['tank','treatment_group','P_added_uM','day','category'],as_index=False)['abundance'].sum()
daily_rows = []
for (tank,group,p,day),g in long.groupby(['tank','treatment_group','P_added_uM','day']):
    a = g['abundance'].to_numpy(float)
    a = a[a>0]
    if len(a)==0:
        raise ValueError(f'No positive abundance for {tank}, day {day}')
    q = a/a.sum()
    h = float(-(q*np.log(q)).sum())
    s = len(a)
    daily_rows.append(dict(tank=tank,treatment=group,P_added_uM=p,day=day,Shannon_H=h,Richness=s,Pielou_J=h/np.log(s) if s>1 else 0.))
daily = pd.DataFrame(daily_rows).sort_values(['tank','day'])
tank_rows=[]
for (id_,group,p),g in daily.groupby(['tank','treatment','P_added_uM']):
    g=g.sort_values('day')
    x=g.day.to_numpy(float)
    if len(x)<2 or np.any(np.diff(x)<=0):
        raise ValueError(f'Invalid days for tank {id_}')
    r=dict(tank=id_,treatment=group,P_added_uM=p,n_days=len(x),first_day=x[0],last_day=x[-1])
    for metric,_ in METRICS:
        r[metric+'_TWM']=float(np.trapezoid(g[metric].to_numpy(float),x)/(x[-1]-x[0]))
    tank_rows.append(r)
tank=pd.DataFrame(tank_rows).sort_values(['P_added_uM','tank'])
if tank[['first_day','last_day']].drop_duplicates().shape[0]!=1:
    raise ValueError('Tank sampling windows differ.')
counts=tank.groupby('treatment').size().to_dict()
if counts!={k:2 for k in ORDER}:
    raise ValueError(f'Expected two tanks per phosphorus treatment: {counts}')

# Exploratory two-sided exact permutation p for Spearman correlation with 8 tanks.
# Enumerate all distinct assignments of the observed responses to the fixed phosphorus doses.
from itertools import permutations
x=tank.P_added_uM.to_numpy(float)
rx=stats.rankdata(x)
rx=rx-rx.mean()
rx=rx/np.linalg.norm(rx)
stat_rows=[]
for metric,_ in METRICS:
    y=tank[metric+'_TWM'].to_numpy(float)
    ry=stats.rankdata(y)
    ry=ry-ry.mean()
    ry=ry/np.linalg.norm(ry)
    rho=float(np.dot(rx,ry))
    perms=np.array(list(permutations(range(len(y)))),dtype=np.int16)
    null=ry[perms]@rx
    p=float(np.mean(np.abs(null)>=abs(rho)-1e-12))
    stat_rows.append(dict(metric=metric,n_tanks=len(y),spearman_rho=rho,permutation_p_two_sided=p,test='Exploratory exact permutation Spearman trend',note='P treatment pooled across Z status; no Z adjustment'))
stat_df=pd.DataFrame(stat_rows)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'axes.linewidth':1.1})
fig,axes=plt.subplots(1,3,figsize=(16.5,5.7))
for idx,(ax,(metric,ylabel)) in enumerate(zip(axes,METRICS)):
    vals=[tank.loc[tank.treatment==group,metric+'_TWM'].to_numpy(float) for group in ORDER]
    bp=ax.boxplot(vals,positions=range(1,5),widths=.52,patch_artist=True,showfliers=False,medianprops={'color':'black','linewidth':1.8})
    for patch,color in zip(bp['boxes'],COLORS):
        patch.set(facecolor=color,edgecolor=color,alpha=.28,linewidth=1.5)
    for pos,(v,color) in enumerate(zip(vals,COLORS),1):
        ax.scatter(pos+np.array([-.09,.09]),v,s=75,color=color,edgecolor='white',linewidth=.8,zorder=5)
    row=stat_df.loc[stat_df.metric==metric].iloc[0]
    ax.text(.5,1.03,f"Spearman ρ = {row.spearman_rho:.2f}\nPermutation p = {row.permutation_p_two_sided:.3f}",transform=ax.transAxes,ha='center',va='bottom',fontsize=11)
    ax.set_xticks(range(1,5),ORDER)
    ax.set_xlim(.5,4.5)
    ax.set_ylabel('Time-weighted '+ylabel[0].lower()+ylabel[1:])
    allv=np.concatenate(vals)
    span=max(float(np.ptp(allv)),.1)
    ax.set_ylim(float(allv.min())-.12*span,float(allv.max())+.2*span)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=5,width=1.1)
    ax.text(-.10,1.04,'ABC'[idx],transform=ax.transAxes,fontsize=18,fontweight='bold',va='top')
fig.tight_layout(w_pad=2.5,rect=[0,0,1,.87])
outputs=[('3. MeZP_daily_diversity_treatment.csv',daily),('5. MeZP_tank_diversity_TWM_treatment.csv',tank),('6. MeZP_diversity_treatment_trend_results.csv',stat_df)]
for name,df in outputs:
    df.to_csv(HERE/name,index=False)
fig.savefig(HERE/'7. MeZP_diversity_treatment_three_panel.png',dpi=400,bbox_inches='tight')
plt.close(fig)
print('\nTank-level data:\n',tank.to_string(index=False))
print('\nExploratory statistics:\n',stat_df.to_string(index=False))
print('\nSaved outputs in',HERE)
print('Pielou J set to 0 for richness 1. Treatment groups have 2 tanks each; inference is exploratory.')
