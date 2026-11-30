# Paper 1 — audited EXP05 class-wise source-transfer visualization
# Run in Kaggle. Reads archived original CSVs, does not train or tune models.
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working/Paper1_Classwise_Verified')
OUT.mkdir(parents=True, exist_ok=True)
SHOTS = 5
SEEDS = {42,43,44}
EPISODES = set(range(2001,2021))

def resolve(name, prefer):
    matches = [p for p in ROOT.rglob(name) if p.is_file()]
    preferred = [p for p in matches if prefer.lower() in str(p).lower()]
    if preferred:
        matches = preferred
    if not matches:
        raise FileNotFoundError(f'Missing {name}. Inspect Kaggle Inputs; no synthetic fallback allowed.')
    # Multiple attachments with the same name must be byte-identical.
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in matches}
    if len(hashes) > 1:
        raise ValueError(f'Ambiguous non-identical copies of {name}: {matches}')
    return sorted(matches, key=str)[0]

csv_path = resolve('classwise_transfer.csv', 'Paper1_EXP05_full_Results')
map_path = resolve('EXP05_class_mapping.csv', 'audited_splits')
print('EXP05 classwise evidence:', csv_path)
print('Audited class mapping:', map_path)
df = pd.read_csv(csv_path)
mapping = pd.read_csv(map_path)
required = {'split_seed','episode_seed','shots','classifier','class_id','n_query','beneficial_count','harmful_count','target_class_f1','joint_class_f1','delta_class_f1'}
if not required.issubset(df.columns):
    raise ValueError(f'EXP05 classwise CSV columns missing: {required-set(df.columns)}')
if not {'class_id','class_name'}.issubset(mapping.columns):
    raise ValueError('Mapping lacks class_id/class_name')
if mapping.class_id.duplicated().any():
    raise ValueError('Duplicate mapping class IDs')

focus = df[(df['classifier']=='logreg') & (df['shots']==SHOTS)].copy()
expected_count = 3*20*27
assert len(focus)==expected_count, (len(focus),expected_count)
assert set(focus.split_seed)==SEEDS and set(focus.episode_seed)==EPISODES
assert focus.class_id.nunique()==27
assert not focus[['split_seed','episode_seed','shots','classifier','class_id']].duplicated().any()
assert (focus.n_query>0).all()
assert (focus.beneficial_count.ge(0)&focus.harmful_count.ge(0)).all()
assert ((focus.beneficial_count+focus.harmful_count) <= focus.n_query).all()
assert np.allclose(focus.joint_class_f1-focus.target_class_f1, focus.delta_class_f1, atol=1e-8)
# Must have same class/query count for each matched episode only if records indicate so; check family-level counts by split.
assert focus.groupby(['split_seed','episode_seed']).class_id.nunique().eq(27).all()

agg = (focus.groupby('class_id',as_index=False).agg(
    n_episodes=('episode_seed','size'),
    mean_delta_f1=('delta_class_f1','mean'),
    mean_target_f1=('target_class_f1','mean'),
    mean_joint_f1=('joint_class_f1','mean'),
    total_queries=('n_query','sum'),
    total_benefit=('beneficial_count','sum'),
    total_harm=('harmful_count','sum')
).merge(mapping[['class_id','class_name']],on='class_id',how='left',validate='one_to_one'))
assert agg.class_name.notna().all()
assert agg.n_episodes.eq(60).all()
agg['benefit_pct'] = 100*agg.total_benefit/agg.total_queries
agg['harm_pct'] = 100*agg.total_harm/agg.total_queries
agg['net_accuracy_pp'] = agg.benefit_pct-agg.harm_pct
agg['label'] = agg.class_name.str.replace('_',' ',regex=False).str.replace('Soyabean','Soybean',regex=False)
agg = agg.sort_values('mean_delta_f1',ascending=True).reset_index(drop=True)
agg.to_csv(OUT/'Figure_Classwise_verified_values.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42})
fig,(ax1,ax2) = plt.subplots(1,2,figsize=(13,9),sharey=True,gridspec_kw={'width_ratios':[1.05,1.25]})
y=np.arange(len(agg))
bar_colors = np.where(agg.mean_delta_f1>=0,'#24689A','#B54D42')
ax1.barh(y,agg.mean_delta_f1, color=bar_colors,height=.72)
ax1.axvline(0,color='black',linewidth=.9)
ax1.set_yticks(y,labels=agg.label)
ax1.set_xlabel('Mean class-F1 change (source-on − source-off)')
ax1.set_title('(a) Classwise macro-F1 contribution',loc='left',fontweight='bold')
ax1.grid(axis='x',alpha=.16)
ax1.set_axisbelow(True)
ax2.barh(y-.18,agg.benefit_pct,height=.35,color='#24689A',label='Corrected errors')
ax2.barh(y+.18,-agg.harm_pct,height=.35,color='#B54D42',label='New errors')
ax2.axvline(0,color='black',linewidth=.9)
ax2.set_xlabel('Query correctness transitions (%; harm displayed negative)')
ax2.set_title('(b) Prediction-level source effect',loc='left',fontweight='bold')
ax2.legend(loc='lower right',frameon=False)
ax2.grid(axis='x',alpha=.16)
ax2.set_axisbelow(True)
for ax in (ax1,ax2):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.subplots_adjust(left=.27,right=.985,top=.93,bottom=.08,wspace=.12)
for ext in ('pdf','png','svg'):
    fig.savefig(OUT/f'Figure_Classwise_5Shot_VERIFIED.{ext}',dpi=300)
plt.show()
plt.close(fig)

provenance = {'figure':'Classwise 5-shot source-transfer audit','source_data':str(csv_path),'class_mapping':str(map_path),
 'csv_sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest(), 'mapping_sha256':hashlib.sha256(map_path.read_bytes()).hexdigest(),
 'shots':SHOTS,'classifier':'logreg','configurations':60,'classes':27,'rows':len(focus),
 'comparison':'Joint logistic vs matched target-only logistic regression',
 'metric_definition':'Mean within-episode class-F1 differences; benefit and harm counts summed across episodes and divided by summed query counts per class',
 'limitation':'Repeated development queries and overlapping partitions are not independent external samples; descriptive statistics only.'}
(OUT/'Figure_Classwise_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
zip_path=Path('/kaggle/working/Paper1_Classwise_Figure_VERIFIED.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        if p.is_file(): z.write(p,p.name)
print('\n[PASS] Classwise figure generated:',zip_path)
print('Top positive classes:\n',agg.nlargest(5,'mean_delta_f1')[['class_name','mean_delta_f1','benefit_pct','harm_pct']].to_string(index=False))
print('Top negative classes:\n',agg.nsmallest(5,'mean_delta_f1')[['class_name','mean_delta_f1','benefit_pct','harm_pct']].to_string(index=False))
from IPython.display import display, FileLink
display(FileLink(str(zip_path)))
