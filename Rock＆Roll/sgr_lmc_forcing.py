import os, sys
_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p
import numpy as np, time, sys
sys.path.insert(0, '.')
from scipy.integrate import solve_ivp
from mw_lmc_potential import MultipoleTable, bulge_force, disk_force, MSUN

D = p('sgr_lmc/potentials_triax/')
G = 4.302e-6
t_start = time.time()

halo = MultipoleTable(p('sgr_lmc/scripts/mw_model_axisym_halo.ini'))
T = np.loadtxt(D + 'trajlmc.txt')
A = np.loadtxt(D + 'accel.txt')
TS = np.loadtxt(p('sgr_lmc/Sgr_snapshot/trajectory.txt'))
assert np.all(np.diff(T[:, 0]) > 0) and np.all(np.diff(TS[:, 0]) > 0)
print('LMC traj %d rows   Sgr traj %d rows (t = %.2f .. %.2f)'
      % (len(T), len(TS), TS[0, 0], TS[-1, 0]))

M_LMC, A_H = 1.5e11, 3.0
M_SGR_MAX = TS[:, 7].max()
print('Sgr: M(<5 kpc) = %.3e (t=%.2f) .. %.3e Msun (t=%.2f)'
      % (TS[0, 7], TS[0, 0], TS[-1, 7], TS[-1, 0]))

T0, T1, N_OUT = -1.5, 0.0, 31
TOUT = np.linspace(T0, T1, N_OUT)

def mw_force(x, y, z):
    f1 = halo.force(x, y, z).ravel()
    f2 = bulge_force(x, y, z).ravel()
    f3 = disk_force(x, y, z).ravel()
    return np.array([f1[0] + f2[0] + f3[0], f1[1] + f2[1] + f3[1], f1[2] + f2[2] + f3[2]])

def lmc_pos(t):
    return np.array([np.interp(t, T[:, 0], T[:, 1 + k]) for k in range(3)])

def mw_accel(t):
    return np.array([np.interp(t, A[:, 0], A[:, 1 + k]) for k in range(3)])

def lmc_force(x, y, z, t):
    p = lmc_pos(t)
    d = np.array([x, y, z]) - p
    r = float(np.sqrt((d * d).sum()))
    return -(M_LMC / MSUN) * d / ((r + A_H) ** 2 * max(r, 1e-9))

def sgr_pos(t):
    tt = np.clip(t, TS[0, 0], TS[-1, 0])
    return np.array([np.interp(tt, TS[:, 0], TS[:, 1 + k]) for k in range(3)])

def sgr_Ma(t):
    tt = np.clip(t, TS[0, 0], TS[-1, 0])
    M5 = float(np.interp(tt, TS[:, 0], TS[:, 7]))
    ph = float(np.interp(tt, TS[:, 0], TS[:, 11]))
    a = G * M5 / max(abs(ph), 1.0)
    return M5, a

def sgr_force(x, y, z, t):
    M5, a = sgr_Ma(t)
    p = sgr_pos(t)
    d = np.array([x, y, z]) - p
    r = float(np.sqrt((d * d).sum()))
    return -(M5 / MSUN) * d / ((r + a) ** 2 * max(r, 1e-9))

def rhs(t, y, use_lmc, use_sgr):
    pos, vel = y[:3], y[3:]
    acc = mw_force(*pos) + mw_accel(t)
    if use_lmc:
        acc = acc + lmc_force(pos[0], pos[1], pos[2], t)
    if use_sgr:
        acc = acc + sgr_force(pos[0], pos[1], pos[2], t)
    return np.concatenate([vel, acc])

NR, NL = 20, 72
Rg = np.linspace(7.0, 20.0, NR)
lg = np.linspace(0.0, 360.0, NL, endpoint=False)
_vc = []
for R in Rg:
    aa = []
    for p in np.arange(0, 360, 45.0):
        c, s = np.cos(np.radians(p)), np.sin(np.radians(p))
        f = mw_force(R * c, R * s, 0.0)
        aa.append(-(f[0] * c + f[1] * s))
    _vc.append(np.sqrt(max(R * np.mean(aa), 0.0)))
vc = np.array(_vc)

print()
print('  Sgr force amplitude in the disc plane:')
for t in [-1.2, -0.6, -0.1]:
    M5, a = sgr_Ma(t)
    p = sgr_pos(t)
    F = []
    for lam in range(0, 360, 30):
        lr = np.radians(lam)
        F.append(sgr_force(12 * np.cos(lr), 12 * np.sin(lr), 0.0, t))
    F = np.array(F)
    rp = np.linalg.norm(p)
    print('    t=%+5.2f  M=%.2e  a=%.2f kpc  |r|=%.1f kpc  max|F_R|=%6.3f  max|F_z|=%6.3f'
          '  (km/s)^2/kpc' % (t, M5, a, rp, np.abs(F[:, 0]).max(), np.abs(F[:, 2]).max()))

YLS = np.zeros((NR, NL, 6, N_OUT))
t1 = time.time()
n = 0
for i in range(NR):
    for j in range(NL):
        lr = np.radians(lg[j])
        y0 = np.array([Rg[i] * np.cos(lr), Rg[i] * np.sin(lr), 0.0,
                       +vc[i] * np.sin(lr), -vc[i] * np.cos(lr), 0.0])
        sol = solve_ivp(rhs, [T0, T1], y0, args=(True, True), method='DOP853',
                        rtol=1e-7, atol=1e-5, max_step=0.005, t_eval=TOUT)
        YLS[i, j] = sol.y
        n += 1
        if n % 40 == 0:
            el = time.time() - t1
            print('  %4d/%4d  (%.0fs, ETA %.0fs)' % (n, NR * NL, el,
                                                     el / n * NR * NL - el), flush=True)
print('done in %.0f s' % (time.time() - t1))
np.savez_compressed(p('sgr_lmc_forcing.npz'), Rg=Rg, lg=lg, t=TOUT, YLS=YLS,
                    M_LMC=M_LMC, A_H=A_H)
dZ = None
print('saved sgr_lmc_forcing.npz')
print('total %.0f s' % (time.time() - t_start))
