import unittest,json,joblib
import pandas as pd,numpy as np
from build import label,history_for
from features import make_features,FEATURES
class Checks(unittest.TestCase):
    def test_boundary(self):
        self.assertIsNone(label(101,[100]*19)); self.assertEqual(label(100,[100]*20),0); self.assertEqual(label(101,[100]*20),1)
    def test_dates(self):
        g=pd.DataFrame({'date':pd.to_datetime(['2024-06-14','2024-06-15','2025-06-14','2025-06-15','2025-06-16']),'price':[1,2,3,4,5]}); self.assertEqual(history_for(g,pd.Timestamp('2025-06-15')).tolist(),[2,3])
    def test_features(self):
        f=make_features({'yearbuilt':0,'unitsres':0},'2025-06-15'); self.assertTrue(np.isnan(f['age']));self.assertTrue(np.isnan(f['area_per_unit']));self.assertEqual(list(f),FEATURES)
    def test_counts(self):
        c=json.load(open('data/processed/counts.json'));self.assertEqual(c['development'],[3750,2030]);self.assertEqual(c['holdout'],[4144,2200]);self.assertEqual(c['labeled'],7894)
    def test_reload(self):
        m=json.load(open('models/metadata.json')); e=json.load(open('models/example.json')); f=make_features(e['raw'],e['raw']['date']); p=joblib.load('models/final.joblib');self.assertAlmostEqual(p.predict_proba(pd.DataFrame([f])[m['features']])[0,1],e['probability'])
if __name__=='__main__': unittest.main()
