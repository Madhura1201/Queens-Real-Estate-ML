import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from features import make_features, FEATURES

def label(price, history):
    return int(price>np.median(history)) if len(history)>=20 else None

def history_for(group,d):
    return group.loc[(group.date>=d-pd.DateOffset(months=12)) & (group.date<d),'price'].to_numpy()

def build(raw,out):
    cols=['borocode','block','lot','zipcode','address','bldgclass','lotarea','bldgarea','unitsres','numfloors','yearbuilt','resarea','version']
    p=pd.read_csv(raw/'pluto_24v2.csv',usecols=cols,low_memory=False); p=p[p.borocode==4].rename(columns={'borocode':'borough'}); keys=['borough','block','lot']; assert not p.duplicated(keys).any(); assert set(p.version.dropna())=={'24v2'}
    counts={}; frames=[]
    for y in (2024,2025):
        s=pd.read_excel(raw/f'{y}_queens.xlsx',header=6).dropna(subset=['BOROUGH']); n=len(s); s=s[s['BUILDING CLASS CATEGORY'].astype(str).str[:2].isin(['01','02','03']) & (pd.to_numeric(s['SALE PRICE'],errors='coerce')>=10000)].drop_duplicates(); filtered=len(s)
        s=s[['BOROUGH','BLOCK','LOT','SALE PRICE','SALE DATE']].rename(columns=dict(zip(['BOROUGH','BLOCK','LOT','SALE PRICE','SALE DATE'],keys+['price','date']))); s.date=pd.to_datetime(s.date).dt.normalize(); s=s.merge(p,on=keys,validate='many_to_one'); matched=len(s); s=s[s.zipcode.between(10000,99999) & (s.zipcode%1==0)]; counts[str(y)]=[n,filtered,matched,len(s)]; frames.append(s)
    allsales=pd.concat(frames,ignore_index=True); rows=[]; examples=[]
    for z,g in allsales.groupby('zipcode'):
        for r in g[g.date.dt.year==2025].to_dict('records'):
            h=history_for(g,r['date']); target=label(r['price'],h)
            if target is None: continue
            f=make_features(r,r['date']); rows.append(dict(date=str(r['date'].date()),target=target,**f)); examples.append(r)
    df=pd.DataFrame(rows).sort_values('date',kind='stable'); out.mkdir(exist_ok=True,parents=True); df.to_csv(out/'labeled.csv',index=False)
    dev=df[df.date<'2025-07-01']; hold=df[df.date>='2025-07-01']; counts.update(labeled=len(df),development=[len(dev),int(dev.target.sum())],holdout=[len(hold),int(hold.target.sum())]); print(counts); assert counts['2025'][2:]==[7908,7908] and len(df)==7894 and counts['development']==[3750,2030] and counts['holdout']==[4144,2200]
    (out/'counts.json').write_text(json.dumps(counts,indent=2)); r=examples[0]; (out/'raw_example.json').write_text(json.dumps({k:r[k] for k in cols if k in r}|{'date':str(r['date'].date()),'borough':4},default=str,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--raw',type=Path,default=Path('data')); a.add_argument('--out',type=Path,default=Path('data/processed')); x=a.parse_args(); build(x.raw,x.out)
