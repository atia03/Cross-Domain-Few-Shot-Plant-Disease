"""Reproduce BlockSys Paper 1 mechanism comparison from original EXP05–EXP08 CSVs.

Kaggle: upload the four ORIGINAL episode_metrics CSVs (renamed by experiment if needed),
run in a notebook with `%run /kaggle/working/generate_figure4.py`, or copy script in a cell.
Does not train or change experimental results.
"""
from pathlib import Path
import json, hashlib, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_ROOTS = [Path('/kaggle/input'), Path('/kaggle/working'), Path('/mnt/data')]
OUT = Path('/kaggle/working/Paper1_Figure4_Verified') if Path('/kaggle/working').exists() else Path('/mnt/data/Paper1_Kaggle_Figure4/local_check')
OUT.mkdir(parents=True, exist_ok=True)

# Prefer upload as individual files with these explicit, unambiguous names.
EXPECTED = {
    'EXP05': ['EXP05_episode_metrics.csv', 'episode_metrics(1).csv'],
    'EXP06': ['EXP06_episode_metrics.csv', 'episode_metrics(3).csv'],
    'EXP07': ['EXP07_episode_metrics.csv', 'episode_metrics(4).csv'],
    'EXP08': ['EXP08_episode_metrics.csv', 'episode_metrics(5).csv'],
}
KEYS = ['split_seed', 'episode_seed', 'shots']
SPLITS, SEEDS, SHOTS = {42,43,44}, set(range(2001,2021)), [1,3,5,10]
MODELS = {
 'EXP05': ['joint_logreg','target_logreg','fixed_fusion'],
 'EXP06': ['joint_logreg_original','CMAR_joint_logreg','joint_logreg_interpolated'],
 'EXP07': ['joint_logreg_original','SBCTR','raw_margin_weighting'],
 'EXP08': ['joint_logreg','target_logreg','PNSI','logit_average','joint_minus_null','target_minus_null','permuted_source_ensemble']
}

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def locate(exp):
    for name in EXPECTED[exp]:
        matches=[]
        for root in INPUT_ROOTS:
            if root.exists():
                matches.extend(p for p in root.rglob(name) if p.is_file() and OUT not in p.parents)
        if len(matches)==1:
            return matches[0]
        if len(matches)>1:
            raise RuntimeError(f'Multiple copies of {name}: {matches}. Remove ambiguity before proceeding.')
    raise FileNotFoundError(f'{exp} original episode metrics not found. Need one of {EXPECTED[exp]} in Kaggle Inputs.')

def load(exp):
    p=locate(exp)
    d=pd.read_csv(p)
    required=set(KEYS+['model','macro_f1','accuracy'])
    assert required.issubset(d.columns), f'{exp} missing columns {required-set(d.columns)}'
    assert not d[KEYS+['model']].duplicated().any(),f'{exp} duplicate records'
    assert set(d.split_seed)==SPLITS and set(d.episode_seed)==SEEDS and set(d.shots)==set(SHOTS),f'{exp} unexpected split/seed/budget'
    assert d[['macro_f1','accuracy']].notna().all().all(),f'{exp} missing metrics'
    assert d[['macro_f1','accuracy']].ge(0).all().all() and d[['macro_f1','accuracy']].le(1).all().all(), f'{exp} metrics out of range'
    expected=set(MODELS[exp]); assert expected.issubset(set(d.model)),f'{exp} missing model {expected-set(d.model)}'
    for model in expected:
        z=d[d.model==model]
        assert len(z)==240, (exp,model,len(z))
        assert z[KEYS].drop_duplicates().shape[0]==240
        assert z.groupby('shots').size().to_dict()=={k:60 for k in SHOTS}
    print(f'{exp}: {len(d)} records, passed | {p}')
    return d,p

D={}; paths={}
for exp in EXPECTED:
    D[exp],paths[exp]=load(exp)

# Strict episode-level baseline reproduction.
ref=D['EXP05'].query('model == "joint_logreg"').set_index(KEYS).sort_index()
for exp, model in [('EXP06','joint_logreg_original'),('EXP07','joint_logreg_original'),('EXP08','joint_logreg')]:
    cmp=D[exp][D[exp].model==model].set_index(KEYS).sort_index()
    assert cmp.index.equals(ref.index),f'{exp} baseline experiment keys differ'
    for metric in ['macro_f1','accuracy']:
        diff=np.max(np.abs(cmp[metric].to_numpy()-ref[metric].to_numpy()))
        assert diff < 1e-10, f'{exp} {metric} baseline mismatch {diff}'
    print(f'{exp} reproduces EXP05 joint logistic: exact to < 1e-10')
ref_t=D['EXP05'].query('model == "target_logreg"').set_index(KEYS).sort_index()
cmp_t=D['EXP08'].query('model == "target_logreg"').set_index(KEYS).sort_index()
assert cmp_t.index.equals(ref_t.index)
for metric in ['macro_f1','accuracy']:
    assert np.max(np.abs(cmp_t[metric].to_numpy()-ref_t[metric].to_numpy())) < 1e-10
print('EXP08 reproduces EXP05 target logistic: exact to < 1e-10')

# Compute paired differences by EXACT matched configurations, not differences of unrelated runs.
name_map={
 'CMAR': ('EXP06','CMAR_joint_logreg'),
 'SBCTR': ('EXP07','SBCTR'),
 'PNSI': ('EXP08','PNSI'),
 'Interpolation control': ('EXP06','joint_logreg_interpolated'),
 'Raw-margin control': ('EXP07','raw_margin_weighting'),
 'Logit-average control': ('EXP08','logit_average'),
}
rows=[]
for label,(exp,model) in name_map.items():
    cand=D[exp][D[exp].model==model].set_index(KEYS).sort_index()
    assert cand.index.equals(ref.index)
    delta=cand.macro_f1-ref.macro_f1
    for shot in SHOTS:
        vals=delta[delta.index.get_level_values('shots')==shot].to_numpy()
        rows.append({'method':label,'shots':shot,'mean_macro_f1':float(cand[cand.index.get_level_values('shots')==shot].macro_f1.mean()),
                     'joint_baseline_mean_macro_f1':float(ref[ref.index.get_level_values('shots')==shot].macro_f1.mean()),
                     'paired_delta_macro_f1':float(vals.mean()),
                     'descriptive_sd_across_60_configs':float(vals.std(ddof=1)),
                     'n_matched_configurations':len(vals)})
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'Figure4_verified_values.csv',index=False,float_format='%.12g')
print('\nPrimary mechanism differences versus joint logistic:')
print(summary[summary.method.isin(['CMAR','SBCTR','PNSI'])].pivot(index='method',columns='shots',values='paired_delta_macro_f1').round(5))

# Manuscript-level rounded-number sanity checks; fail rather than silently accepting inconsistent data.
expected={'CMAR':[-.0191,-.0072,-.0044,-.0012],
          'SBCTR':[.0010,.0008,.0032,-.0010],
          'PNSI':[-.0213,-.0118,-.0138,-.0124]}
for name,vals in expected.items():
    actual=summary[summary.method==name].sort_values('shots').paired_delta_macro_f1.to_numpy()
    assert np.allclose(actual,vals,atol=0.00011),f'WARNING {name} does not match manuscript: {actual}'

# Camera-ready monochrome-safe vector plot. No unearned significance markers/CI.
fig,ax=plt.subplots(figsize=(7.15,3.65))
styles=[('CMAR','o-','#1f4e79'),('SBCTR','s--','#b45309'),('PNSI','^-.','#28734b')]
for name,style,color in styles:
    sub=summary[summary.method==name].sort_values('shots')
    ax.plot(sub.shots,sub.paired_delta_macro_f1,style,color=color,linewidth=1.8,markersize=5.6,label=name)
ax.axhline(0,color='black',linewidth=.95,alpha=.8)
ax.set_xticks(SHOTS)
ax.set_xlabel('Labeled target examples per class (shots)')
ax.set_ylabel('Paired Macro-F1 difference vs. joint logistic')
ax.set_title('Source-processing mechanisms versus matched reference',fontsize=10.6)
ax.legend(ncol=3,loc='lower right',frameon=False)
ax.grid(axis='y',alpha=.18)
ax.set_ylim(-.026,.007)
fig.tight_layout()
for ext in ('pdf','png','svg'):
    fig.savefig(OUT/f'Figure4_Mechanism_Deltas_VERIFIED.{ext}',dpi=320,bbox_inches='tight')
plt.close(fig)

report={'protocol':'audited exploratory development; NOT independent test','configuration_count_per_method':240,
        'reference':'EXP05 joint_logreg','sources':{exp:{'path':str(p),'sha256':sha256(p)} for exp,p in paths.items()},
        'verified_models':list(name_map),'expected_rounding_checked':True,
        'independence_note':'60 configurations per shot reuse the same underlying development collection; do not use naive independent-sample confidence intervals'}
(OUT/'Figure4_provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
zip_path=OUT.parent/'Paper1_Figure4_Kaggle_Verified.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.is_file():z.write(p,arcname=p.name)
assert zipfile.ZipFile(zip_path).testzip() is None
print('\nSaved:',OUT,'\nZIP:',zip_path)
