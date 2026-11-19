import os, sys
_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p
import numpy as np
from scipy.spatial.transform import Rotation

_G = 4.300917270e-6

class TiltedNFWPotentialFlattened:

    def __init__(self, m_tot, r_s, axis_ratios=(1.0, 0.81, 0.73),
                 tilt_deg=0.0, tilt_azimuth_deg=0.0, subtract_monopole=True,
                 n_r=400, r_max=400.0):
        self.m_tot = float(m_tot)
        self.r_s = float(r_s)
        A = np.asarray(axis_ratios, float)
        self.A = A / A[0]
        pa = np.radians(tilt_azimuth_deg)
        axis = np.array([-np.sin(pa), np.cos(pa), 0.0])
        self.tilt = np.radians(tilt_deg)
        self.rot = Rotation.from_rotvec(axis * self.tilt)
        self.Rinv = self.rot.inv()
        self.subtract_monopole = subtract_monopole
        if subtract_monopole:
            self._build_monopole(n_r, r_max)

    def _f_own(self, x, y, z):
        A1, A2, A3 = self.A
        rs = self.r_s
        q2 = (x / A1) ** 2 + (y / A2) ** 2 + (z / A3) ** 2
        u = np.sqrt(np.maximum(q2, 1e-300)) / rs
        lu = np.log1p(u)
        H = (lu - u / (1.0 + u)) / u ** 2
        pref = self.m_tot / rs ** 3 * H / u
        return np.array([-pref * x / A1 ** 2, -pref * y / A2 ** 2,
                         -pref * z / A3 ** 2])

    def _build_monopole(self, n_r, r_max):
        r = np.concatenate([[0.0], np.logspace(-3, np.log10(r_max), n_r)])
        nq = 64
        ct, wt = np.polynomial.legendre.leggauss(nq)
        nphi = 96
        ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        st = np.sqrt(1 - ct ** 2)
        Fbar = np.empty_like(r)
        Fbar[0] = 0.0
        for i, rr in enumerate(r[1:], start=1):
            X = rr * np.outer(st, np.cos(ph))
            Y = rr * np.outer(st, np.sin(ph))
            Z = rr * np.outer(ct, np.ones(nphi))
            F = self._f_own(X, Y, Z)
            Fr = (F[0] * X + F[1] * Y + F[2] * Z) / rr
            w = (wt[:, None] * np.ones((1, nphi))) * (2 * np.pi / nphi)
            Fbar[i] = -np.sum(w * Fr) / (4 * np.pi)
        from scipy.interpolate import InterpolatedUnivariateSpline
        self._Fspl = InterpolatedUnivariateSpline(r, Fbar, k=3, ext=3)
        self._r_grid = r

    def M_monopole(self, r):
        r = np.atleast_1d(np.abs(np.asarray(r, float)))
        return self._Fspl(r) * r ** 2

    def force(self, x, y, z):
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        z = np.atleast_1d(np.asarray(z, float))
        pts = np.column_stack([x, y, z])
        ph = self.Rinv.apply(pts)
        F = self._f_own(ph[:, 0], ph[:, 1], ph[:, 2]).T
        F = self.rot.apply(F)
        if self.subtract_monopole:
            F = np.asarray(F)
            r = np.maximum(np.sqrt(x ** 2 + y ** 2 + z ** 2), 1e-12)
            mono = self._Fspl(r)
            F[:, 0] += mono * x / r
            F[:, 1] += mono * y / r
            F[:, 2] += mono * z / r
        return F.T

if __name__ == '__main__':
    from mw_lmc_potential import MSUN
    from triaxial_halo import TriaxialNFW
    lam = np.arange(0.0, 360.0, 5.0)

    def f1(obj, R):
        x, y = R * np.cos(np.radians(lam)), R * np.sin(np.radians(lam))
        z = np.zeros_like(x)
        fz = np.asarray(obj.force(x, y, z))[2]
        X = np.column_stack([np.cos(np.radians(lam)), np.sin(np.radians(lam))])
        b = np.linalg.lstsq(X, fz, rcond=None)[0]
        return float(np.hypot(*b))

    GE = TiltedNFWPotentialFlattened(0.30 * 8.0e11 / MSUN, 30.0,
                                    axis_ratios=(1.0, 0.81, 0.73), tilt_deg=25.0)
    HO = TriaxialNFW(0.30 * 8.0e11 / MSUN, 30.0, axis_ratios=(1.0, 0.81, 0.73),
                     tilt_deg=25.0, subtract_monopole=True)
    print('m=1 vertical force at the disc midplane, tilt 25 deg, M = 2.4e11 Msun')
    print('   R [kpc]   gala-form (potential-flat)   homeoid (density-flat)   ratio')
    for R in (10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
        a, b = f1(GE, R), f1(HO, R)
        print('   %6.1f   %24.2f   %22.2f   %6.2f' % (R, a, b, a / b))
