"""Small deterministic regression tests for corrected RWR and sample allocation."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy.sparse import csr_matrix
from graph import transition, propagate, diffusion
from data import load
from main import quotas,correction,splits,N,SEED
import unittest

class Verification(unittest.TestCase):
    def test_star_and_isolate(self):
        W=np.array([[0,1,1,0],[1,0,0,0],[1,0,0,0],[0,0,0,0]],dtype=np.float32)
        P=transition(csr_matrix(W));src=np.eye(4,dtype=np.float32)
        np.testing.assert_allclose(P.toarray(),[[0,.5,.5,0],[1,0,0,0],[1,0,0,0],[0,0,0,1]])
        x,e=propagate(P,src,steps=1,restart=.3)
        np.testing.assert_allclose(x[:,0],[.3,.35,.35,0],atol=1e-7)
        np.testing.assert_allclose(x[:,3],[0,0,0,1],atol=1e-7)
        x,e=propagate(P,src,steps=20);dense=src.copy()
        for _ in range(20):dense=.7*P.toarray().T@dense+.3*src
        np.testing.assert_allclose(x,dense,atol=1e-6);self.assertLess(e,1e-5)
    def test_quota(self):
        sizes=np.array([10,20,40]);q=quotas(sizes,np.array([.2,.3,.5]),18)
        self.assertEqual(q.sum(),18);self.assertTrue(np.all(q>=1));self.assertTrue(np.all(q<=sizes))
        w=np.repeat((sizes/sizes.sum())/(q/q.sum()),q)
        np.testing.assert_allclose(correction(w,0),1);np.testing.assert_allclose(correction(w,1),w)
    def test_data_and_partitions(self):
        a,b,k,u,*_=load(ROOT/'data')
        self.assertEqual(len(k),6541);self.assertEqual(len(k)+len(u),N)
        self.assertEqual(len(np.intersect1d(k,u)),0)
        for rep in range(1,6):
            p,v=splits(k,u,rep,'TRRUST')
            np.testing.assert_array_equal(np.sort(np.concatenate(p)),k)
            np.testing.assert_array_equal(np.sort(np.concatenate(v)),u)
        with np.load(ROOT/'data/second_catalogue.npz') as f:
            pk=f['positive'];ex=f['excluded'];pu=np.setdiff1d(np.arange(N),np.union1d(pk,np.union1d(ex,k)))
        p,v=splits(pk,pu,1,'CollecTRI')
        np.testing.assert_array_equal(np.sort(np.concatenate(p)),np.sort(pk));np.testing.assert_array_equal(np.sort(np.concatenate(v)),pu)
    def test_real_graph(self):
        a,b,k,u,*_=load(ROOT/'data');p,_=splits(k,u,1,'TRRUST');train=np.concatenate(p[1:]);audit=[]
        r=diffusion(a,b,train,audit,'test_real_graph')
        self.assertEqual(len(r),N);self.assertTrue(np.isfinite(r).all());self.assertTrue(np.all(r>=0));self.assertLess(audit[0]['max_step_mass_error'],2e-5)
        print('Real graph audit:',audit[0])
if __name__=='__main__':unittest.main(verbosity=2)
