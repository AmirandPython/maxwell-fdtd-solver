from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from materials import MaterialCavity
from fdtd import peak_frequency
p=Path('results');p.mkdir(exist_ok=True)
er=np.ones((61,41));er[20:41,12:29]=4
s=MaterialCavity(nx=61,ny=41,eps_r=er); f,m=s.eigenmodes(4);s.ez[:]=m[0];t,v=s.run(16384)
freq=peak_frequency(v,s.dt); error=abs(freq/f[0]-1)*100
fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for a,z,title in zip(ax[:2],[er,m[0]],['Relative permittivity','Fundamental eigenmode']):
    im=a.imshow(z.T,origin='lower',extent=[0,s.lx,0,s.ly],aspect='equal');a.set(xlabel='x (m)',ylabel='y (m)',title=title);fig.colorbar(im,ax=a,shrink=.75)
a=ax[2];fs=np.fft.rfftfreq(len(v),s.dt)/1e6;mag=abs(np.fft.rfft(v*np.hanning(len(v))));a.plot(fs,mag/mag.max());a.axvline(f[0]/1e6,ls='--',label='Sparse eigenmode');a.set(xlim=(0,1600),xlabel='Frequency (MHz)',ylabel='Normalized amplitude',title='Time-domain spectrum');a.legend();fig.savefig(p/'dielectric_validation.png',dpi=150)
msg=f'Eigenfrequencies (MHz): {f/1e6}\nFDTD peak (MHz): {freq/1e6:.6f}\nRelative difference (%): {error:.6f}\n';(p/'dielectric_validation.txt').write_text(msg);print(msg)
