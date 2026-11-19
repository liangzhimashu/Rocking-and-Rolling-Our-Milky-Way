import os, sys
_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p
import numpy as np, re, time
from scipy.special import lpmv
MSUN = 232500.0

class MultipoleTable:
    def __init__(self, fname):
        txt=open(fname,encoding='utf-8',errors='ignore').read()
        lines=txt.split('\n')
        self.lmax=int(re.search(r'lmax\s*=\s*(\d+)',txt).group(1))
        m=re.search(r'symmetry\s*=\s*(\w+)',txt); self.symmetry=m.group(1) if m else 'None'
        def block(marker):
            i0=next(i for i,l in enumerate(lines) if l.strip().startswith(marker))
            hdr=lines[i0+1].lstrip('#').split()
            lm=[]
            for h in hdr[1:]:
                mm=re.match(r'l=(\d+),m=(-?\d+)',h)
                if mm: lm.append((int(mm.group(1)),int(mm.group(2))))
            rows=[]
            for ln in lines[i0+2:]:
                s=ln.strip()
                if not s: continue
                if s.startswith('#'): break
                v=[float(x) for x in s.split()]
                if len(v)!=len(hdr): break
                rows.append(v)
            A=np.array(rows); return A[:,0], A[:,1:], lm
        self.R,  self.Phi, self.lm  = block('#Phi')
        self.R2, self.dP,  self.lm2 = block('#dPhi/dr')
        assert np.allclose(self.R,self.R2) and self.lm==self.lm2
        self.idx={k:j for j,k in enumerate(self.lm)}
    def _ang(self,l,m,ct,phi):
        am=abs(m); P=lpmv(am,l,ct)
        if m==0: return P
        return P*np.cos(am*phi) if m>0 else P*np.sin(am*phi)
    def _ang_dtheta(self,l,m,ct,st,phi):
        am=abs(m)
        if l==0: return np.zeros_like(ct)
        Pp=lpmv(am,l-1,ct)
        dP=(l*ct*lpmv(am,l,ct)-(l+am)*Pp)/np.maximum(st,1e-12)
        if m==0: return dP
        return dP*np.cos(am*phi) if m>0 else dP*np.sin(am*phi)
    def _ang_dphi(self,l,m,ct,phi):
        if m==0: return np.zeros_like(ct)
        am=abs(m); P=lpmv(am,l,ct)
        return -am*P*np.sin(am*phi) if m>0 else am*P*np.cos(am*phi)
    def force(self,x,y,z):
        x=np.atleast_1d(np.asarray(x,float)); y=np.atleast_1d(np.asarray(y,float))
        z=np.atleast_1d(np.asarray(z,float))
        r=np.sqrt(x*x+y*y+z*z); phi=np.arctan2(y,x)
        ct=np.where(r>0,z/np.maximum(r,1e-30),1.0); st=np.sqrt(np.maximum(1-ct*ct,0))
        Fr=np.zeros_like(r); Ft=np.zeros_like(r); Fp=np.zeros_like(r)
        for (l,m) in self.lm:
            j=self.idx[(l,m)]
            if not np.any(self.Phi[:,j]!=0.0): continue
            C=np.interp(r,self.R,self.Phi[:,j])
            dC=np.interp(r,self.R,self.dP[:,j])
            Y=self._ang(l,m,ct,phi)
            Fr -= dC*Y
            Ft -= C*self._ang_dtheta(l,m,ct,st,phi)/r
            Fp -= C*self._ang_dphi(l,m,ct,phi)/(r*np.maximum(st,1e-30))
        cph=np.cos(phi); sph=np.sin(phi)
        ux,uy,uz=st*cph,st*sph,ct
        tx,ty,tz=ct*cph,ct*sph,-st
        px,py=-sph,cph
        return np.array([Fr*ux+Ft*tx+Fp*px, Fr*uy+Ft*ty+Fp*py, Fr*uz+Ft*tz])

BULGE_M, BULGE_C, BULGE_CUT, BULGE_G, BULGE_B = 51600.0, 0.2, 1.8, 0.0, 1.8
DISK_SD0, DISK_RD, DISK_H = 3803.5, 3.0, 0.4

def bulge_force(x,y,z):
    x=np.atleast_1d(np.asarray(x,float)); y=np.atleast_1d(np.asarray(y,float))
    z=np.atleast_1d(np.asarray(z,float))
    r=np.sqrt(x*x+y*y+z*z)
    a=BULGE_C
    if not hasattr(bulge_force,'tab'):
        rr=np.logspace(-4,1.6,4000)
        rho=(rr/a)**(-BULGE_G)*(1+rr/a)**(BULGE_G-BULGE_B)*np.exp(-(rr/BULGE_CUT)**2)
        M=np.concatenate([[0.0], np.cumsum(0.5*(rho[1:]*rr[1:]**2+rho[:-1]*rr[:-1]**2)*np.diff(rr))])*4*np.pi
        M*= BULGE_M/M[-1]
        bulge_force.tab=(rr,M)
    rr,M=bulge_force.tab
    enc=np.interp(r,rr,M)
    f=enc/np.maximum(r,1e-12)**3
    return np.array([-f*x,-f*y,-f*z])

def disk_force(x,y,z):
    x=np.atleast_1d(np.asarray(x,float)); y=np.atleast_1d(np.asarray(y,float))
    z=np.atleast_1d(np.asarray(z,float))
    M = 2*np.pi*DISK_SD0*DISK_RD**2
    a = DISK_RD
    b = 2*DISK_H
    R2=x*x+y*y; Z2=z*z+b*b; sq=np.sqrt(Z2)
    den=(R2+(a+sq)**2)**1.5
    return np.array([-M*x/den, -M*y/den, -M*z*(a+sq)/(sq*den)])

def mw_force(x,y,z):
    fh=MultipoleTable.__call__ if False else None
    return None

if __name__=='__main__':
    t0=time.time()
    halo=MultipoleTable(p('sgr_lmc/scripts/mw_model_axisym_halo.ini'))
    print('halo: nrad=%d  R=%.3f..%.1f kpc  lmax=%d  symmetry=%s'
          %(len(halo.R),halo.R[0],halo.R[-1],halo.lmax,halo.symmetry))
    print('  (l,m) present:', [k for k in halo.lm if np.any(halo.Phi[:,halo.idx[k]]!=0)])
    print()
    print('='*104)
    print('VALIDATION: Vc(R) from halo+bulge+disk')
    print('='*104)
    print('  %-8s %14s %14s %14s %12s %14s' %
          ('R [kpc]','F_halo','F_bulge','F_disk','Vc [km/s]','Menc [Msun]'))
    for R in [0.5,1,2,3,5,8.178,10,15,20,30,50,80,100,150,200]:
        fh=-halo.force(0,0,R)[2][0]
        fb=-bulge_force(0,0,R)[2][0]
        fd=-disk_force(0,0,R)[2][0]
        Fr=fh+fb+fd
        vc2=max(R*Fr,0)
        print('  %-8.1f %14.1f %14.1f %14.3e %12.2f %14.3e'
              % (R, fh, fb, fd, np.sqrt(vc2), vc2*R))
    print()
    print('  paper: M(<100 kpc) = (5.6 +- 0.4)e11 Msun, Mvir = (9.0 +- 1.3)e11')
    print('  %.1fs' % (time.time()-t0))
