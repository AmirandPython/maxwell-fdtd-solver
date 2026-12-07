"""2-D TMz Yee-grid solver for a vacuum PEC cavity (SI units)."""
import numpy as np
from scipy.constants import c, epsilon_0, mu_0

class Cavity:
    def __init__(self, lx=0.30, ly=0.20, nx=61, ny=41, courant=0.95):
        if min(nx, ny)<3 or min(lx,ly)<=0 or not 0<courant<=1:
            raise ValueError('Invalid grid or Courant factor')
        self.lx,self.ly=lx,ly
        self.dx,self.dy=lx/(nx-1),ly/(ny-1)
        self.dt=courant/(c*np.hypot(1/self.dx,1/self.dy))
        self.x,self.y=np.linspace(0,lx,nx),np.linspace(0,ly,ny)
        self.ez=np.zeros((nx,ny)); self.hx=np.zeros((nx,ny-1)); self.hy=np.zeros((nx-1,ny))

    def initialize_mode(self,m=1,n=1):
        self.ez[:]=np.sin(m*np.pi*self.x[:,None]/self.lx)*np.sin(n*np.pi*self.y[None,:]/self.ly)
        self.ez[[0,-1],:]=0; self.ez[:,[0,-1]]=0
        self.hx.fill(0); self.hy.fill(0)

    def step(self):
        self.hx-=self.dt/mu_0*np.diff(self.ez,axis=1)/self.dy
        self.hy+=self.dt/mu_0*np.diff(self.ez,axis=0)/self.dx
        curl=np.diff(self.hy[:,1:-1],axis=0)/self.dx-np.diff(self.hx[1:-1,:],axis=1)/self.dy
        self.ez[1:-1,1:-1]+=self.dt/epsilon_0*curl

    def run(self,steps,probe=None):
        probe=probe or tuple(s//2 for s in self.ez.shape)
        trace=np.empty(steps)
        for i in range(steps):
            trace[i]=self.ez[probe]; self.step()
        return np.arange(steps)*self.dt,trace

    def analytical_frequency(self,m=1,n=1):
        return c/2*np.hypot(m/self.lx,n/self.ly)

    def discrete_frequency(self,m=1,n=1):
        q=np.hypot(np.sin(m*np.pi*self.dx/(2*self.lx))/self.dx,np.sin(n*np.pi*self.dy/(2*self.ly))/self.dy)
        return np.arcsin(c*self.dt*q)/(np.pi*self.dt)

def peak_frequency(trace,dt):
    y=np.asarray(trace); mag=np.abs(np.fft.rfft((y-y.mean())*np.hanning(len(y))))
    k=np.argmax(mag[1:])+1
    # Quadratic interpolation in log magnitude reduces FFT bin error.
    delta=0.
    if 0<k<len(mag)-1:
        a,b,d=np.log(np.maximum(mag[k-1:k+2],1e-300)); denom=a-2*b+d
        if denom!=0: delta=0.5*(a-d)/denom
    return (k+delta)/(len(y)*dt)
