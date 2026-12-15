"""Wrappers that turn models from other packages into ``inject`` models.

An ``inject`` model is any callable ``model(mjd, band)`` (optionally with a ``vis`` keyword for the visit rows)
returning AB magnitudes. These wrappers build one from:

- sncosmo (``from_sncosmo``), including redback models that return an sncosmo source, through the Argus
  bandpasses (``register_bandpasses``);
- MulensModel (``from_mulens``) for microlensing events; needs ``pip install argus_sim[mulens]``.

::

    from argus_sim.lightcurve.models import from_mulens, from_sncosmo

    lc = run.inject(vis, from_sncosmo(sncosmo.Model("salt2")), rng=rng)
    lc = run.inject(vis, from_mulens(mm.Model({"t_0": ..., "u_0": 0.1, "t_E": 30}), baseline=17.0), rng=rng)
"""

from ._mulens import from_mulens, heliocentric_correction_days
from ._sncosmo import BANDPASS_NAMES, from_sncosmo, register_bandpasses

__all__ = ["BANDPASS_NAMES", "from_mulens", "from_sncosmo", "heliocentric_correction_days", "register_bandpasses"]
