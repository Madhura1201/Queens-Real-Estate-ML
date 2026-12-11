import math
from datetime import date
FEATURES = ['zipcode','bldgclass','lotarea','bldgarea','unitsres','numfloors','age','area_per_unit','month']
CATEGORICAL = ['zipcode','bldgclass','month']
def positive(v):
    try:
        x=float(v)
        return x if math.isfinite(x) and x>0 else float('nan')
    except (TypeError,ValueError): return float('nan')
def make_features(lot, sale_date):
    d=date.fromisoformat(str(sale_date)[:10]); year=positive(lot.get('yearbuilt')); units=positive(lot.get('unitsres'))
    z=positive(lot.get('zipcode')); c=lot.get('bldgclass')
    return dict(zip(FEATURES,[str(int(z)).zfill(5) if math.isfinite(z) else 'missing',str(c) if c is not None and str(c)!='nan' else 'missing',positive(lot.get('lotarea')),positive(lot.get('bldgarea')),units,positive(lot.get('numfloors')),d.year-year if year<=d.year else float('nan'),positive(lot.get('resarea'))/units,str(d.month)]))
