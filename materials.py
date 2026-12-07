"""Heterogeneous TMz Maxwell solver and sparse cavity eigenanalysis (SI units)."""
import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh
from fdtd import Cavity

class MaterialCavity(Cavity):
    def __init__(self, *args, eps_r=1., sigma=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.er=np.broadcast_to(eps_r,self.ez.shape).astype(float).copy()
        self.sigma=np.broadcast_to(sigma,self.ez.shape).astype(float).copy()
        if not np.all(np.isfinite(self.er)) or np.any(self.er<1) or not np.all(np.isfinite(self.sigma)) or np.any(self.sigma<0):
            raise ValueError('Requires finite eps_r >= 1 and sigma >= 0')
        ep=epsilon_0*self.er
        q=self.dt*self.sigma/(2*ep)
        self.a=(1-q)/(1+q); self.b=self.dt/(ep*(1+q))
    def step(self, current=None):
        self.hx-=self.dt/mu_0*np.diff(self.ez,axis=1)/self.dy
        self.hy+=self.dt/mu_0*np.diff(self.ez,axis=0)/self.dx
        curl=np.diff(self.hy[:,1:-1],axis=0)/self.dx-np.diff(self.hx[1:-1,:],axis=1)/self.dy
        if current is not None: curl-=np.broadcast_to(current,self.ez.shape)[1:-1,1:-1]
        self.ez[1:-1,1:-1]=self.a[1:-1,1:-1]*self.ez[1:-1,1:-1]+self.b[1:-1,1:-1]*curl
    def eigenmodes(self,k=3):
        """Lossless generalized eigenproblem -Laplacian u = (omega/c)^2 eps_r u."""
        if np.any(self.sigma): raise ValueError('Eigenanalysis requires lossless material')
        nx,ny=np.array(self.ez.shape)-2
        def lap(n,h): return diags([-np.ones(n-1),2*np.ones(n),-np.ones(n-1)],[-1,0,1])/h**2
        A=kron(lap(nx,self.dx),eye(ny))+kron(eye(nx),lap(ny,self.dy))
        M=diags(self.er[1:-1,1:-1].ravel())
        vals,vec=eigsh(A.tocsc(),k=k,M=M.tocsc(),sigma=0.,which='LM')
        order=np.argsort(vals); modes=np.zeros((k,*self.ez.shape))
        modes[:,1:-1,1:-1]=vec[:,order].T.reshape(k,nx,ny)
        modes/=np.max(abs(modes),axis=(1,2))[:,None,None]
        return c*np.sqrt(vals[order])/(2*np.pi),modes

def graded_loss(shape, cells=8, sigma_max=.05, power=3):
    """Electric conductivity sponge; not a perfectly matched layer."""
    if cells<1 or cells*2>=min(shape) or sigma_max<0 or power<=0: raise ValueError('Invalid sponge')
    x,y=np.indices(shape); d=np.minimum(np.minimum(x,shape[0]-1-x),np.minimum(y,shape[1]-1-y))
    return sigma_max*np.maximum(0,1-d/cells)**power
