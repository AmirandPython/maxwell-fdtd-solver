import numpy as np
from fdtd import Cavity,peak_frequency

def test_pec_and_stability():
    s=Cavity(nx=31,ny=21);s.initialize_mode();_,v=s.run(2000)
    assert np.max(np.abs(v))<1.01
    assert np.all(s.ez[[0,-1],:]==0) and np.all(s.ez[:,[0,-1]]==0)

def test_mode_frequency():
    s=Cavity(nx=31,ny=21);s.initialize_mode();_,v=s.run(4096)
    assert abs(peak_frequency(v,s.dt)/s.analytical_frequency()-1)<0.003

def test_grid_convergence():
    coarse=Cavity(nx=21,ny=15); fine=Cavity(nx=41,ny=29)
    e=lambda s:abs(s.discrete_frequency()/s.analytical_frequency()-1)
    assert e(fine)<e(coarse)/3
