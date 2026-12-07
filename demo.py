from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fdtd import Cavity,peak_frequency
out=Path('results');out.mkdir(exist_ok=True)
s=Cavity();s.initialize_mode();initial=s.ez.copy();t,v=s.run(8192)
f=peak_frequency(v,s.dt);exact=s.analytical_frequency();err=abs(f/exact-1)*100
print(f'FFT: {f/1e6:.3f} MHz; analytical: {exact/1e6:.3f} MHz; error: {err:.4f}%')
fig,ax=plt.subplots(1,2,figsize=(10,4)); im=ax[0].pcolormesh(s.x,s.y,initial.T,cmap='RdBu_r',shading='auto');fig.colorbar(im,ax=ax[0],label='Ez (V/m)');ax[0].set(xlabel='x (m)',ylabel='y (m)',title='TM11 cavity mode',aspect='equal')
mag=np.abs(np.fft.rfft((v-v.mean())*np.hanning(len(v))));freq=np.fft.rfftfreq(len(v),s.dt)/1e9
ax[1].plot(freq,mag/mag.max());ax[1].axvline(exact/1e9,ls='--',color='black',label='Analytical');ax[1].set(xlim=(0,2),xlabel='Frequency (GHz)',ylabel='Normalized magnitude',title='Probe spectrum');ax[1].legend();fig.tight_layout();fig.savefig(out/'cavity.png',dpi=160)
(out/'validation.txt').write_text(f'FFT frequency: {f:.3f} Hz\nAnalytical frequency: {exact:.3f} Hz\nRelative error: {err:.5f}%\n')
