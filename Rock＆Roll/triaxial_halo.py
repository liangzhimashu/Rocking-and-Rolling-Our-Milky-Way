import os, sys
_D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _D)
sys.path.insert(0, os.path.dirname(_D))
from config import p
import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.spatial.transform import Rotation

_GLX, _GLW = np.polynomial.legendre.leggauss(160)
_TAU0 = 1.0

class TriaxialNFW:

    def __init__(self, m_tot, r_s, axis_ratios=(1.0, 0.81, 0.73),
                 tilt_deg=0.0, tilt_azimuth_deg=0.0, subtract_monopole=True,
                 n_r=600, r_max=500.0):
        self.m_tot = float(m_tot)
        self.r_s = float(r_s)
        A = np.asarray(axis_ratios, float)
        self.A = A / A[0]
        pa = np.radians(tilt_azimuth_deg)
        axis = np.array([-np.sin(pa), np.cos(pa), 0.0])
        self.tilt = np.radians(tilt_deg)
        self.axis = axis
        self.rot = Rotation.from_rotvec(axis * self.tilt)
        self.Rinv = self.rot.inv()
        self.subtract_monopole = subtract_monopole
        if subtract_monopole:
            self._build_monopole(n_r, r_max)

    def _rho(self, m):
        rs = self.r_s
        return self.m_tot / (4 * np.pi * rs ** 2 * m * (1.0 + m / rs) ** 2)

    def _build_monopole(self, n_r, r_max):
        A1, A2, A3 = self.A
        mu, wmu = np.polynomial.legendre.leggauss(64)
        nphi = 128
        phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        ct = mu[:, None]
        st = np.sqrt(1 - ct ** 2)
        cp = np.cos(phi)[None, :]
        sp = np.sin(phi)[None, :]
        g2 = (st ** 2 * cp ** 2 / A1 ** 2 + st ** 2 * sp ** 2 / A2 ** 2
              + ct ** 2 / A3 ** 2)
        g = np.sqrt(g2)
        w2 = (wmu[:, None] * np.ones((1, nphi))) * (2 * np.pi / nphi)
        r = np.concatenate([[0.0], np.logspace(-3, np.log10(r_max), n_r)])
        rho_bar = np.array([np.sum(w2 * self._rho(np.maximum(rr * gg, 1e-12)))
                            for rr, gg in [(rr, g) for rr in r]]) / (4 * np.pi)
        integ = 4 * np.pi * rho_bar * r ** 2
        M = np.concatenate([[0.0], np.cumsum(
            0.5 * (integ[1:] + integ[:-1]) * np.diff(r))])
        self._Mspl = InterpolatedUnivariateSpline(r, M, k=3, ext=3)
        self._r_grid = r

    def M_monopole(self, r):
        return self._Mspl(np.atleast_1d(np.abs(r)))

    def force_own_frame(self, x, y, z):
        A1, A2, A3 = self.A
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        z = np.atleast_1d(np.asarray(z, float))
        out = np.empty((3, x.size))
        for k in range(x.size):
            xx, yy, zz = x[k], y[k], z[k]
            tau = _TAU0 * (1 + _GLX) / (1 - _GLX)
            w = _GLW * (2 * _TAU0 / (1 - _GLX) ** 2)
            a1t, a2t, a3t = A1 ** 2 + tau, A2 ** 2 + tau, A3 ** 2 + tau
            mt2 = xx ** 2 / a1t + yy ** 2 / a2t + zz ** 2 / a3t
            mt = np.sqrt(np.maximum(mt2, 1e-30))
            rho = self._rho(mt)
            Delta = np.sqrt(a1t * a2t * a3t)
            pref = -2 * np.pi * A1 * A2 * A3
            I1 = np.sum(w * rho / (a1t * Delta))
            I2 = np.sum(w * rho / (a2t * Delta))
            I3 = np.sum(w * rho / (a3t * Delta))
            out[0, k] = pref * xx * I1
            out[1, k] = pref * yy * I2
            out[2, k] = pref * zz * I3
        if self.subtract_monopole:
            r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
            r = np.maximum(r, 1e-12)
            mono = self.M_monopole(r) / r ** 2
            out[0] += mono * x / r
            out[1] += mono * y / r
            out[2] += mono * z / r
        return out

    def force(self, x, y, z):
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        z = np.atleast_1d(np.asarray(z, float))
        pts = np.column_stack([x, y, z])
        pts_h = self.Rinv.apply(pts)
        F = self.force_own_frame(pts_h[:, 0], pts_h[:, 1], pts_h[:, 2]).T
        F = self.rot.apply(F)
        return F.T

    def potential_own_frame(self, x, y, z):
        A1, A2, A3 = self.A
        x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
        z = np.atleast_1d(np.asarray(z, float))
        out = np.empty(x.size)
        rs = self.r_s
        Psi_inf = 2 * (self.m_tot / (4 * np.pi * rs ** 3)) * rs ** 2
        for k in range(x.size):
            tau = _TAU0 * (1 + _GLX) / (1 - _GLX)
            w = _GLW * (2 * _TAU0 / (1 - _GLX) ** 2)
            a1t, a2t, a3t = A1 ** 2 + tau, A2 ** 2 + tau, A3 ** 2 + tau
            mt2 = x[k] ** 2 / a1t + y[k] ** 2 / a2t + z[k] ** 2 / a3t
            mt = np.sqrt(np.maximum(mt2, 1e-30))
            rho0 = self.m_tot / (4 * np.pi * rs ** 3)
            Psi = 2 * rho0 * rs ** 2 * mt / (rs + mt)
            Delta = np.sqrt(a1t * a2t * a3t)
            out[k] = -np.pi * A1 * A2 * A3 * np.sum(w * (Psi_inf - Psi) / Delta)
        return out
