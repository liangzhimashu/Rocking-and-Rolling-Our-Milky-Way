import numpy as np
import sys
import os

_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p

KINDS = ("tilt", "LMC", "Sgr")

def field(Y, KA, Y2=None, KB=None):
    z = 1000.0 * Y[KA][:, :, 2, -1].copy()
    v = Y[KA][:, :, 5, -1].copy()
    if Y2 is not None:
        z -= 1000.0 * Y2[KB][:, :, 2, -1]
        v -= Y2[KB][:, :, 5, -1]
    x = Y[KA][:, :, 0, -1]
    y = Y[KA][:, :, 1, -1]
    return z, v, np.degrees(np.arctan2(y, x)), np.hypot(x, y).mean(axis=1)

def harm(lam, y):
    lr = np.radians(np.asarray(lam, float))
    X = np.column_stack([np.ones(len(lr)), np.cos(lr), np.sin(lr),
                         np.cos(2 * lr), np.sin(2 * lr)])
    b = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]
    return b[0], b[1] - 1j * b[2], b[3] - 1j * b[4]

T = np.load(p(os.environ.get("TILT_RUN", "tilted_halo_warp_gala_t060.npz")),
            allow_pickle=True)
L = np.load(p("lmc_tidal_ah10.84.npz"), allow_pickle=True)
S = np.load(p("sgr_lmc_forcing.npz"), allow_pickle=True)

FIELD = {"tilt": field(T, "Y"),
         "LMC": field(L, "YL", L, "YN"),
         "Sgr": field(S, "YLS", L, "YL")}

out = {}
for kind in KINDS:
    z, v, lam, R = FIELD[kind]
    m0z = np.zeros(len(R)); m1z = np.zeros(len(R), complex)
    m2z = np.zeros(len(R), complex)
    m0v = np.zeros(len(R)); m1v = np.zeros(len(R), complex)
    m2v = np.zeros(len(R), complex)
    for i in range(len(R)):
        a0, c1, c2 = harm(lam[i], z[i])
        b0, d1, d2 = harm(lam[i], v[i])
        m0z[i], m1z[i], m2z[i] = a0, c1, c2
        m0v[i], m1v[i], m2v[i] = b0, d1, d2
    out[kind + "_R"] = R
    out[kind + "_m0_z"] = m0z
    out[kind + "_m1_z"] = m1z
    out[kind + "_m2_z"] = m2z
    out[kind + "_m0_v"] = m0v
    out[kind + "_m1_v"] = m1v
    out[kind + "_m2_v"] = m2v
    print("%-5s  R = %5.1f .. %5.1f kpc   |m1_z| max = %6.1f pc   "
          "|m1_v| max = %5.2f km/s" % (kind, R.min(), R.max(),
                                       np.abs(m1z).max(), np.abs(m1v).max()))

np.savez_compressed(p("modes_m012.npz"), **out)
print("saved modes_m012.npz")
