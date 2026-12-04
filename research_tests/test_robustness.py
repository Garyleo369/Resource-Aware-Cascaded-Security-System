import unittest
import numpy as np
from research_tests.metrics import metrics
from cascaded_auth.cv_check import cosine_distance
from cascaded_auth.ksd import extract_features,WINDOW
class Tests(unittest.TestCase):
    def test_metrics(self):
        m=metrics([0,0,1,1],[False,False,True,False])
        self.assertEqual(m["FAR"],.5);self.assertEqual(m["FRR"],0)
    def test_cosine(self):
        a=np.ones(512)
        self.assertAlmostEqual(cosine_distance(a,a),0)
        self.assertAlmostEqual(cosine_distance(a,-a),2)
    def test_features(self):
        v=extract_features([("",.1,.2)]*WINDOW)
        self.assertEqual(v.shape,(12,));self.assertTrue(np.isfinite(v).all())
if __name__=="__main__":unittest.main()
