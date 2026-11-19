import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D); sys.path.insert(0, os.path.dirname(_D))
from config import p
from mw_lmc_potential import MultipoleTable, bulge_force, disk_force, MSUN

D = p('sgr_lmc/potentials_triax/')
halo = MultipoleTable(p('sgr_lmc/scripts/mw_model_axisym_halo.ini'))
T = np.loadtxt(D + 'trajlmc.txt')
A = np.loadtxt(D + 'accel.txt')
assert np.all(np.diff(T[:, 0]) > 0) and np.all(np.diff(A[:, 0]) > 0)

M_LMC = 1.5e11
A_H = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
NF = os.path.join(os.path.dirname(_D), 'outputs',
                  'lmc_tidal_ah%05.2f.npz' % A_H)
os.makedirs(os.path.dirname(NF), exist_ok=True)

T0, T1 = -1.5, 0.0
N_OUT = 31

def mw_force(x, y, z):
    f1 = halo.force(x, y, z).ravel()
    f2 = bulge_force(x, y, z).ravel()
    f3 = disk_force(x, y, z).ravel()
    return np.array([f1[0] + f2[0] + f3[0],
                     f1[1] + f2[1] + f3[1],
                     f1[2] + f2[2] + f3[2]])

def lmc_pos(t):
    return np.array([np.interp(t, T[:, 0], T[:, 1 + k]) for k in range(3)])

def mw_accel(t):
    return np.array([np.interp(t, A[:, 0], A[:, 1 + k]) for k in range(3)])

def lmc_force(x, y, z, t):
    q = lmc_pos(t)
    d = np.array([x, y, z]) - q
    r = float(np.sqrt((d * d).sum()))
    M = M_LMC / MSUN
    return -M * d / ((r + A_H) ** 2 * max(r, 1e-9))

def rhs(t, y, use_lmc):
    pos, vel = y[:3], y[3:]
    a = mw_force(*pos)
    if use_lmc:
        a = a + lmc_force(pos[0], pos[1], pos[2], t) + mw_accel(t)
    return np.concatenate([vel, a])

NR, NL = 20, 72
Rg = np.linspace(7.0, 20.0, NR)
lg = np.linspace(0.0, 360.0, NL, endpoint=False)

_vc = []
for R in Rg:
    aa = []
    for pp in np.arange(0, 360, 45.0):
        f = mw_force(R * np.cos(np.radians(pp)), R * np.sin(np.radians(pp)), 0.0)
        aa.append(-f[0] * np.cos(np.radians(pp)) - f[1] * np.sin(np.radians(pp)))
    _vc.append(np.sqrt(max(R * np.mean(aa), 0.0)))
vc = np.array(_vc)
print('LMC tidal forcing (reflex in the perturbed run only)')
print('M_LMC = %.2e Msun, Hernquist a = %.2f kpc, %d x %d particles'
      % (M_LMC, A_H, NR, NL))
print('grid %d x %d, window %.2f..%.2f Gyr, %d epochs'
      % (NR, NL, T0, T1, N_OUT))

TOUT = np.linspace(T0, T1, N_OUT)

def one(args):
    i, j = args
    R, l = Rg[i], lg[j]
    lr = np.radians(l)
    y0 = np.array([R * np.cos(lr), R * np.sin(lr), 0.0,
                   +vc[i] * np.sin(lr), -vc[i] * np.cos(lr), 0.0])
    out = {}
    for tag, use in (('L', True), ('N', False)):
        sol = solve_ivp(rhs, [T0, T1], y0, args=(use,), method='DOP853',
                        rtol=1e-7, atol=1e-5, max_step=0.01, t_eval=TOUT)
        out[tag] = sol.y
    return i, j, out['L'], out['N']

if __name__ == '__main__':
    t_start = time.time()
    tasks = [(i, j) for i in range(NR) for j in range(NL)]
    YL = np.zeros((NR, NL, 6, N_OUT))
    YN = np.zeros((NR, NL, 6, N_OUT))
    t1 = time.time()
    for n, (i, j) in enumerate(tasks):
        _, _, yl, yn = one((i, j))
        YL[i, j] = yl
        YN[i, j] = yn
        if (n + 1) % 40 == 0:
            el = time.time() - t1
            print('  %4d/%4d  (%.0fs, ETA %.0fs)'
                  % (n + 1, len(tasks), el, el / (n + 1) * len(tasks) - el),
                  flush=True)
    print('integration done in %.0f s' % (time.time() - t1))

    np.savez_compressed(NF, Rg=Rg, lg=lg, t=TOUT, YL=YL, YN=YN,
                        M_LMC=M_LMC, A_H=A_H)
    print('saved ' + NF)

    dZ = 1000.0 * (YL[:, :, 2, -1] - YN[:, :, 2, -1])
    dV = YL[:, :, 5, -1] - YN[:, :, 5, -1]
    lam = np.degrees(np.arctan2(YN[:, :, 1, -1], YN[:, :, 0, -1]))
    RR = np.hypot(YN[:, :, 0, -1], YN[:, :, 1, -1]).mean(axis=1)
    print()
    print('%7s %10s %10s %10s %10s' %
          ('R', 'm0 dz', 'm1 dz', 'm0 dVz', 'm1 dVz'))
    for i in range(NR):
        Lr = np.radians(lam[i])
        X = np.column_stack([np.ones(NL), np.cos(Lr), np.sin(Lr)])
        bz = np.linalg.lstsq(X, dZ[i], rcond=None)[0]
        bv = np.linalg.lstsq(X, dV[i], rcond=None)[0]
        print('%7.2f %10.0f %10.0f %10.2f %10.2f'
              % (RR[i], bz[0], abs(bz[1] + 1j * bz[2]),
                 bv[0], abs(bv[1] + 1j * bv[2])))
    print()
    print('total %.0f s' % (time.time() - t_start))
