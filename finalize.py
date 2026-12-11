import json,shutil
from pathlib import Path
import numpy as np,pandas as pd,joblib,shap
from sklearn.metrics import roc_auc_score,brier_score_loss,confusion_matrix,precision_score,recall_score
from sklearn.inspection import permutation_importance
from train import read
from features import make_features

def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def psi(a,b):
    edges=np.unique(np.nanquantile(a,np.linspace(0,1,11))); edges[0]=-np.inf;edges[-1]=np.inf
    x=np.r_[np.histogram(a.dropna(),edges)[0],a.isna().sum()]+0.5;y=np.r_[np.histogram(b.dropna(),edges)[0],b.isna().sum()]+0.5;x=x/x.sum();y=y/y.sum();return float(((y-x)*np.log(y/x)).sum())
def main():
    if Path('results/holdout.json').exists(): raise SystemExit('Holdout already evaluated; use saved results.')
    runs=[json.loads(p.read_text()) for p in Path('results').glob('0*.json')]; w=max(runs,key=lambda x:x['mean_auc']); name=w['config']; c=json.loads(Path('configs',name+'.json').read_text()); fs=c['features']; save('models/metadata.json',dict(model_version='a4-v1',config=name,training_date_range=['2025-01-01','2025-06-30'],pluto_version='24v2',features=fs,threshold=.5,cv_auc=w['mean_auc'])); shutil.copyfile(Path('models',name+'.joblib'),'models/final.joblib'); p=joblib.load('models/final.joblib'); d=read(); a=d[d.date<'2025-07-01']; b=d[d.date>='2025-07-01']; X=b[fs]; y=b.target; prob=p.predict_proba(X)[:,1]; pred=prob>=.5
    r=dict(config=name,auc=roc_auc_score(y,prob),brier=brier_score_loss(y,prob),confusion=confusion_matrix(y,pred).tolist(),precision=precision_score(y,pred),recall=recall_score(y,pred),psi={k:psi(a[k],b[k]) for k in ['lotarea','bldgarea','age']}); save('results/holdout.json',r)
    pre=p.named_steps['pre']; model=p.named_steps['model']; sample=a[fs].sample(100,random_state=42); vals=shap.TreeExplainer(model)(pre.transform(sample)).values[:,:,1]; names=pre.get_feature_names_out(); grouped={}
    for k in fs:
        idx=[i for i,n in enumerate(names) if n.split('__',1)[1]==k or n.split('__',1)[1].startswith(k+'_') or n.split('__',1)[1]=='missingindicator_'+k]; grouped[k]=float(np.abs(vals[:,idx].sum(axis=1)).mean())
    save('results/shap.json',dict(sample='100 development rows',mean_abs_grouped=grouped)); imp=permutation_importance(p,X,y,scoring='roc_auc',n_repeats=3,random_state=42); save('results/permutation.json',dict(zip(fs,map(float,imp.importances_mean))))
    raw=json.loads(Path('data/processed/raw_example.json').read_text()); f=make_features(raw,raw['date']); pr=float(p.predict_proba(pd.DataFrame([f])[fs])[0,1]); save('models/example.json',dict(raw=raw,features={k:None if isinstance(v,float) and np.isnan(v) else v for k,v in f.items()},probability=pr,predicted_class=int(pr>=.5))); print(r,grouped,pr)
if __name__=='__main__': main()
