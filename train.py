import json,sys
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV,cross_val_score
from features import FEATURES,CATEGORICAL

def read(): return pd.read_csv('data/processed/labeled.csv',dtype={k:str for k in CATEGORICAL})
def folds(d): return [(np.flatnonzero(d.date<'2025-%02d-01'%m),np.flatnonzero(d.date.str.startswith('2025-%02d'%m))) for m in (4,5,6)]
def pipeline(c):
    fs=c['features']; cat=[x for x in fs if x in CATEGORICAL]; num=[x for x in fs if x not in cat]; areas=[x for x in num if x in ['lotarea','bldgarea','area_per_unit'] and c['log']]; rest=[x for x in num if x not in areas]; trans=[]
    for name,cols in [('num',rest),('area',areas)]:
        if not cols: continue
        steps=[]
        if name=='area': steps.append(('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one')))
        steps.append(('impute',SimpleImputer(strategy='median',add_indicator=True)))
        if c['model']=='logistic': steps.append(('scale',StandardScaler()))
        trans.append((name,Pipeline(steps),cols))
    trans.append(('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat))
    model={'dummy':DummyClassifier(strategy='prior'),'logistic':LogisticRegression(max_iter=2000,random_state=42),'forest':RandomForestClassifier(random_state=42,n_jobs=1)}[c['model']]
    return Pipeline([('pre',ColumnTransformer(trans)),('model',model)])
def run(path):
    c=json.loads(path.read_text()); d=read(); d=d[d.date<'2025-07-01'].reset_index(drop=True); X=d[c['features']]; y=d.target; cv=folds(d); p=pipeline(c)
    if c['model']=='dummy': scores=cross_val_score(p,X,y,cv=cv,scoring='roc_auc'); p.fit(X,y); params={}
    else:
        grid={'model__C':np.logspace(-3,2,30)} if c['model']=='logistic' else {'model__n_estimators':[30,50,70],'model__max_depth':[5,10,15],'model__min_samples_leaf':[1,3,5,10],'model__max_features':['sqrt',0.2]}
        s=RandomizedSearchCV(p,grid,n_iter=12,cv=cv,scoring='roc_auc',random_state=42,n_jobs=2,error_score='raise'); s.fit(X,y); p=s.best_estimator_; params=s.best_params_; scores=[s.cv_results_[f'split{i}_test_score'][s.best_index_] for i in range(3)]
    r={'config':path.stem,'expectation':c['expectation'],'mean_auc':float(np.mean(scores)),'fold_auc':list(map(float,scores)),'params':params}; Path('results',path.stem+'.json').write_text(json.dumps(r,indent=2)); joblib.dump(p,Path('models',path.stem+'.joblib'),compress=3); print(r,flush=True)
if __name__=='__main__': run(Path(sys.argv[1]))
