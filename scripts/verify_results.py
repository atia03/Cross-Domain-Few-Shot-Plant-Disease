from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
KEYS=['split_seed','episode_seed','shots']
E={s:pd.read_csv(ROOT/f'experiments/{s}/episode_metrics.csv') for s in ['EXP05','EXP06','EXP07','EXP08']}
assert {s:len(d) for s,d in E.items()}=={'EXP05':2160,'EXP06':720,'EXP07':720,'EXP08':1680}
for s,df in E.items():
    assert set(KEYS+['model','macro_f1','accuracy']).issubset(df.columns)
    assert not df.duplicated(KEYS+['model']).any(), s
    assert df[['macro_f1','accuracy']].notna().all().all()
    assert (df[['macro_f1','accuracy']].ge(0)&df[['macro_f1','accuracy']].le(1)).all().all()

def get(exp,model):
    df=E[exp].loc[E[exp].model==model].sort_values(KEYS).reset_index(drop=True)
    assert len(df)==240,(exp,model,len(df))
    expected=pd.MultiIndex.from_product(([42,43,44],range(2001,2021),[1,3,5,10]), names=KEYS)
    assert set(pd.MultiIndex.from_frame(df[KEYS]))==set(expected)
    return df
base=get('EXP05','joint_logreg')
for exp,model in [('EXP06','joint_logreg_original'),('EXP07','joint_logreg_original'),('EXP08','joint_logreg')]:
    curr=get(exp,model)
    assert curr[KEYS].equals(base[KEYS])
    assert np.allclose(curr[['macro_f1','accuracy']],base[['macro_f1','accuracy']],atol=1e-8,rtol=0),(exp,model)
    print('[PASS]',exp,'reproduces baseline')
for exp,model in [('EXP06','CMAR_joint_logreg'),('EXP07','SBCTR'),('EXP08','PNSI')]:
    curr=get(exp,model)
    diff=curr.macro_f1.to_numpy()-base.macro_f1.to_numpy()
    out=pd.DataFrame({'shots':curr.shots,'difference':diff}).groupby('shots').difference.mean()
    print(exp,model,', '.join(f'{s}-shot: {v:+.5f}' for s,v in out.items()))
print('All checks passed. Not an independent external-test certification.')
