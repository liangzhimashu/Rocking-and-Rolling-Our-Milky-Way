import os, sys
_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p
import numpy as np, time, sys, os
sys.path.insert(0, '.')
from scipy.integrate import solve_ivp
from mw_lmc_potential import MultipoleTable, bulge_force, disk_force, MSUN
from triaxial_halo import TriaxialNFW
from triaxial_halo_gala import TiltedNFWPotentialFlattened

T_START = float(sys.argv[1]) if len(sys.argv) > 1 else -1.5
SHAPE = (sys.argv[2] if len(sys.argv) > 2 else os.environ.get('TILT_SHAPE',
                                                              'homeoid')).lower()
MSCALE = float(os.environ.get('TILT_MSCALE', '1.0'))
TILT_AZ = 0.0
TILT_DEG = 25.0
M_TRIAX = 0.30 * 8.0e11 * MSCALE
R_S = 30.0
AXES = (1.0, 0.81, 0.73)
SUF = '' if SHAPE == 'homeoid' else '_' + SHAPE
if MSCALE != 1.0:
    SUF += '_m%02d' % int(round(MSCALE * 10))
NF = 'tilted_halo_warp%s_t%03d.npz' % (SUF, int(round(-T_START * 10)))

t0 = time.time()
halo = MultipoleTable(p('sgr_lmc/scripts/mw_model_axisym_halo.ini'))
_KLS = TriaxialNFW if SHAPE == 'homeoid' else TiltedNFWPotentialFlattened
TH = _KLS(M_TRIAX / MSUN, R_S, axis_ratios=AXES, tilt_deg=TILT_DEG,
          tilt_azimuth_deg=TILT_AZ, subtract_monopole=True)
print('tilted triaxial halo: M = %.3e Msun (AGAMA %.4e), r_s = %.1f kpc,'
      % (M_TRIAX, M_TRIAX / MSUN, R_S))
print('                      axes = %s, tilt = %.1f deg toward azimuth %.1f deg'
      % (str(AXES), TILT_DEG, TILT_AZ))
print('                      shape convention = %s  (%s)' % (SHAPE, _KLS.__name__))
print('                      monopole removed; window t = %.2f .. 0 Gyr' % T_START)

def mw_force(x, y, z):
    f1 = halo.force(x, y, z).ravel()
    f2 = bulge_force(x, y, z).ravel()
    f3 = disk_force(x, y, z).ravel()
    return np.array([f1[0] + f2[0] + f3[0], f1[1] + f2[1] + f3[1], f1[2] + f2[2] + f3[2]])

def rhs(t, y):
    pos, vel = y[:3], y[3:]
    a = mw_force(*pos) + TH.force(pos[0], pos[1], pos[2])[:, 0]
    return np.concatenate([vel, a])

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
print('grid %d x %d;  v_c(IC) = %.0f .. %.0f km/s' % (NR, NL, vc[0], vc[-1]))

_f = TH.force(12.0, 0.0, 0.0)[:, 0]
print('|F_tilted| at (12,0,0) = %.3f (km/s)^2/kpc   vs MW %.1f  -> %.2f%%'
      % (np.linalg.norm(_f), np.linalg.norm(mw_force(12, 0, 0)), 100 * np.linalg.norm(_f) / np.linalg.norm(mw_force(12, 0, 0))))

N_OUT = 31
TOUT = np.linspace(T_START, 0.0, N_OUT)
Y = np.zeros((NR, NL, 6, N_OUT))
t1 = time.time()
n = 0

def _save(tag):
    np.savez_compressed(tag, Rg=Rg, lg=lg, t=TOUT, Y=Y, tilt_deg=TILT_DEG,
                        tilt_az=TILT_AZ, m_triax=M_TRIAX, r_s=R_S, axes=AXES,
                        t_start=T_START, shape=SHAPE)

for i in range(NR):
    for j in range(NL):
        lr = np.radians(lg[j])
        y0 = np.array([Rg[i] * np.cos(lr), Rg[i] * np.sin(lr), 0.0,
                       +vc[i] * np.sin(lr), -vc[i] * np.cos(lr), 0.0])
        sol = solve_ivp(rhs, [T_START, 0.0], y0, method='DOP853',
                        rtol=1e-7, atol=1e-5, max_step=0.01, t_eval=TOUT)
        Y[i, j] = sol.y
        n += 1
        if n % 40 == 0:
            el = time.time() - t1
            print('  %4d/%4d  (%.0fs, ETA %.0fs)' % (n, NR * NL, el, el / n * NR * NL - el), flush=True)
        if n % 240 == 0:
            _save(NF.replace('.npz', '_part%04d.npz' % n))
print('integration done in %.0f s' % (time.time() - t1))

Z = Y[:, :, 2, :]
VZ = Y[:, :, 5, :]
print()
print('  |Z| max at t=0 : %.1f pc      |Vz| max : %.2f km/s'
      % (1000 * np.abs(Z[:, :, -1]).max(), np.abs(VZ[:, :, -1]).max()))
print('  growth of max|Z| [pc]: ' + ' '.join(
    '%.0f' % (1000 * np.abs(Z[:, :, k]).max()) for k in range(0, N_OUT, 5)))

np.savez_compressed(NF, Rg=Rg, lg=lg, t=TOUT, Y=Y, tilt_deg=TILT_DEG,
                    tilt_az=TILT_AZ, m_triax=M_TRIAX, r_s=R_S, axes=AXES,
                    t_start=T_START, shape=SHAPE)
print('saved ' + NF)
print('total %.0f s' % (time.time() - t0))
