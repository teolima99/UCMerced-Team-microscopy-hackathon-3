import unittest,sys,os,tempfile
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from reconstruct import EnergyBasis,Posterior,Acquisition,EV_A2_TO_N_M
from benchmark import synthetic_truth,create_fixture
B={'x':(0.,20.),'y':(0.,20.),'z':(0.,30.)}

class PhysicsTests(unittest.TestCase):
    def test_finite_amplitude(self):
        for convention in ['center','closest']:
            basis=EnergyBasis(B,28520.,40.,1800.,3,zref=convention)
            p=np.array([[8.,9.,1.5]])
            rng=np.random.default_rng(5);c=rng.normal(size=basis.n)
            A=basis.A;zc=p[0,2]+(A if convention=='closest' else 0)
            # Direct finite-amplitude force integral, not the Bessel expression.
            def integrand(theta):
                z=zc+A*np.cos(theta); U=basis.energy([[8.,9.,z]])[0]
                force=(U*basis.lam)@c*EV_A2_TO_N_M # eV/A times conversion, then Angstrom convention
                return force*np.cos(theta)
            expected=-basis.f0/(basis.k*A*np.pi)*quad(integrand,0,np.pi,epsabs=1e-9)[0]
            np.testing.assert_allclose(basis.frequency(p)@c,expected,rtol=2e-10)
    def test_sum_and_force(self):
        basis=EnergyBasis(B,28520.,40.,1800.,3)
        p=np.array([[8.,9.,1.5]])
        np.testing.assert_allclose(basis.energy(p,'apex')+basis.energy(p,'bulk'),basis.energy(p))
        eps=1e-5
        dp=np.array([[0,0,eps]])
        np.testing.assert_allclose(-(basis.energy(p+dp)-basis.energy(p-dp))/(2*eps)*1.602176634,basis.force(p),rtol=2e-8)
    def test_scale_with_k(self):
        a=EnergyBasis(B,28520,40,1800);b=EnergyBasis(B,28520,40,2080)
        p=np.array([[8,9,1.5]])
        np.testing.assert_allclose(a.frequency(p),b.frequency(p))
        np.testing.assert_allclose(a.energy(p)*(2080/1800),b.energy(p))
    def test_sequential_matches_batch(self):
        rng=np.random.default_rng(12);H=rng.normal(size=(30,10));y=rng.normal(size=30);sigma=.21
        p=Posterior(10)
        for h,v in zip(H,y):p.update(h,v,sigma)
        C=np.linalg.inv(np.eye(10)+H.T@H/sigma**2)
        np.testing.assert_allclose(p.C,C,atol=1e-13)
        np.testing.assert_allclose(p.mu,C@H.T@y/sigma**2,atol=1e-12)
    def test_truth_not_basis(self):
        p=np.array([[8.,9.,1.5],[7.,11.,2.3]])
        tr=synthetic_truth(p)
        np.testing.assert_allclose(tr['apex']+tr['bulk'],tr['total'])
    def test_live_api_dynamics_correction(self):
        sys.path.insert(0,os.environ['TIPVOXEL_DIR'])
        from TipVoxel_API import Simulator
        with tempfile.TemporaryDirectory() as d:
            file=create_fixture(Path(d)/'sample.h5')
            with Simulator(file) as sim:
                basis=EnergyBasis(sim.get_bounds(),28520,40,1800,3)
                a=Acquisition(sim,basis,noise_f=0,noise_phase=0,noise_amp=0,noise_log_i=0)
                a.start([10,10,8])
                err=[];raw=[]
                for q in [[10,10,.1],[6,9,.3],[13,12,2.],[5,6,.2]]:
                    o=a.target(np.array(q))
                    self.assertTrue(o['valid'])
                    t=synthetic_truth(o['locations'])['df']
                    err.append(o['corrected_df_hz']-np.dot([1/6,4/6,1/6],t))
                    raw.append(o['naive_df_hz']-t[-1])
                self.assertLess(np.linalg.norm(err),np.linalg.norm(raw))

if __name__=='__main__': unittest.main(verbosity=2)
