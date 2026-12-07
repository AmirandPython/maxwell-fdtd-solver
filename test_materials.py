import numpy as np
from materials import MaterialCavity,graded_loss
from fdtd import peak_frequency

def test_uniform_dielectric():
    s=MaterialCavity(nx=31,ny=21,eps_r=4); f,m=s.eigenmodes(2)
    assert abs(f[0]/(s.analytical_frequency()/2)-1)<.002
    s.ez[:]=m[0]; _,trace=s.run(8192)
    assert abs(peak_frequency(trace,s.dt)/f[0]-1)<.002

def test_heterogeneous_modes():
    er=np.ones((31,21));er[10:20,5:15]=4
    s=MaterialCavity(nx=31,ny=21,eps_r=er);f,m=s.eigenmodes(2)
    assert f[0]<s.analytical_frequency(); s.ez[:]=m[0];_,trace=s.run(8192)
    assert abs(peak_frequency(trace,s.dt)/f[0]-1)<.002

def test_loss():
    s=MaterialCavity(nx=31,ny=21,sigma=.01);s.initialize_mode();_,v=s.run(1000)
    assert max(abs(v[-100:]))<.01
    a=graded_loss((31,21));assert a[0,10]>0 and a[15,10]==0
