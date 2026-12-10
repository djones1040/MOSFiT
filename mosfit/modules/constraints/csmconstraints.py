"""Definitions for the `CSMConstraints` class."""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from mosfit.constants import KM_CGS, LIKELIHOOD_FLOOR, M_SUN_CGS
from mosfit.modules.constraints.constraint import Constraint


# Important: Only define one ``Module`` class per file.


class CSMConstraints(Constraint):
    """CSM constraints.

    1. R0 <= Rph <= Rcsm. The photospheric radius is within the CSM
    2. td < ts. The diffusion time is less than the shock crossing time.
    3. Rcsm >= 1.01 R0. The CSM mass is consistent with R0 and rho.
    4. (disabled) rho <= 1.25e5 / R0. Maximum CSM density.
    5. (disabled) R0 <= v_ej |t_exp|. The ejecta reach the CSM before the
       first data point.

    The self-similar constants (beta_F, A) are interpolated in (n, s) from the
    same table the `CSM` engine uses, so the constraint is consistent with the
    engine for any 0 <= s <= 2 (previously s = 2 values were used for all
    s != 0).

    The `csm` and `csmni` models enforce these constraints by pointing their
    `likelihood` at this module (``"inputs": ["diagonal",
    "csmconstraints"]``) rather than at the generic `constraint` module,
    whose zero score modifier would otherwise overwrite this one. Note that
    in a large SN IIn posterior sample most draws violate condition 2, and
    its diffusion time differs from the one used by `diffusion_csm`.
    """

    def __init__(self, **kwargs):
        """Initialize module."""
        super(CSMConstraints, self).__init__(**kwargs)
        csm_file = os.path.join(os.path.dirname(__file__), '..', '..',
                                'models', 'csm', 'data', 'csm_table.dat')
        ss, ns, Bfs, _, As = np.loadtxt(csm_file, delimiter=',', unpack=True)
        ss, ns = np.unique(ss), np.unique(ns)
        self._Bf_func = RegularGridInterpolator(
            (ns, ss), np.reshape(Bfs, (len(ss), len(ns))).T)
        self._A_func = RegularGridInterpolator(
            (ns, ss), np.reshape(As, (len(ss), len(ns))).T)

    def process(self, **kwargs):
        """Process module. Add constraints below."""
        self._score_modifier = 0.0

        self._n = kwargs[self.key('n')]
        self._delta = kwargs[self.key('delta')]
        self._mejecta = kwargs[self.key('mejecta')] * M_SUN_CGS
        self._vejecta = kwargs[self.key('vejecta')] * KM_CGS
        self._kappa = kwargs[self.key('kappa')]
        self._rho = kwargs[self.key('rho')]
        self._r0 = kwargs[self.key('r0')] * 1.496e13  # AU to cm
        self._s = kwargs[self.key('s')]
        self._mcsm = kwargs[self.key('mcsm')] * M_SUN_CGS
        self._Esn = 3. * self._vejecta ** 2 * self._mejecta / 10.

        beta_f = self._Bf_func([self._n, self._s])[0]
        A = self._A_func([self._n, self._s])[0]

        self._gn = (1.0 / (4.0 * np.pi * (self._n - self._delta)) * (
            2.0 * (5.0 - self._delta) * (self._n - 5.0) * self._Esn) ** (
                (self._n - 3.) / 2.0) / (
                    (3.0 - self._delta) * (self._n - 3.0) * self._mejecta) ** (
                        (self._n - 5.0) / 2.0)
        )  # g ** n is scaling parameter for ejecta density profile
        self._q = self._rho * self._r0 ** self._s
        self._R_csm = ((3. - self._s) / (4. * np.pi * self._q) *
                       self._mcsm + self._r0 ** (3. - self._s)) ** (
                           1. / (3. - self._s))
        self._R_ph = (self._R_csm ** (1. - self._s) - 2. * (1. - self._s) /
                      (3. * self._kappa * self._q)) ** (1. / (1. - self._s))
        # mass of the optically thick CSM (tau > 2/3)
        self._Mcsm_th = 4.0 * np.pi * self._q / (3.0 - self._s) * (
            self._R_ph ** (3.0 - self._s) - self._r0 ** (3.0 - self._s))
        self._ts = (
            (self._R_csm - self._r0) / beta_f / (A * self._gn / self._q) ** (
                1. / (self._n - self._s))) ** ((self._n - self._s) /
                                               (self._n - 3))
        self._td = np.sqrt(2. * self._kappa * self._Mcsm_th /
                           (self._vejecta * 13.7 * 3.e10))
        # Constraint 1: R0<= Rph <= Rcsm
        if (self._R_csm < self._R_ph) | (self._r0 > self._R_ph):
            self._score_modifier += LIKELIHOOD_FLOOR

        # Constraint 2: td < ts
        if (self._ts < self._td):
            self._score_modifier += LIKELIHOOD_FLOOR

        # Constraint 3 (D. Jones): the CSM mass must be consistent with r0
        # and rho, i.e. the CSM must extend at least 1% beyond r0. Written
        # via R_csm so it holds for any s (for s = 2 it is equivalent to
        # mcsm >= 0.04 * pi * rho * r0 ** 3).
        if self._R_csm < 1.01 * self._r0:
            self._score_modifier += LIKELIHOOD_FLOOR

        # Constraint 4 (D. Jones): maximum density depending on r0, to avoid
        # unphysically thick CSM. Disabled for now.
        # if self._rho > 1.25e5 / self._r0:
        #     self._score_modifier += LIKELIHOOD_FLOOR

        # Constraint 5 (D. Jones): the ejecta must reach r0 within the
        # (rest-frame) time between explosion and the first data point,
        # i.e. the first data point must be affected by the CSM. Disabled:
        # the CSM need not affect the first data point (e.g. SNe Ia with
        # early bumps). To re-enable, add "resttimes" to this module's
        # inputs in the model JSON and read
        # self._rest_t_explosion = kwargs[self.key('resttexplosion')]
        # (and import DAY_CGS).
        # if self._r0 > self._vejecta * DAY_CGS * -self._rest_t_explosion:
        #     self._score_modifier += LIKELIHOOD_FLOOR

        return {self.key('score_modifier'): self._score_modifier}
