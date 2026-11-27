"""Paired training-only surfaces for a contract-specific comparison."""
from contextlib import ExitStack
import math

import numpy as np
from scipy.optimize import least_squares

from .marginals import surface_prices
from .native import Pricer
from .vanilla_fit import Correction, PairedCore, robust_residual

BASIS = ("profile_grille", "profile_affine", "pilote_grille", "pilote_affine", "somme_variances_affine")
GEOMETRY = ("series", "expiry", "T", "F", "D", "exposure", "K", "cp", "k")


def geometry(row):
    return {k: row[k] for k in GEOMETRY}


def anchored_fit(core, fit, speed, starting):
    """Reprofile the split of each session's instantaneous variance at fixed pilot total."""
    pilot = fit["pilot_unit"]
    total = np.array([core.physical(pilot, speed, j)[0, [0, 5]].sum() for j in range(len(core.sessions))])
    lo = np.maximum(.0002, total - .60)
    hi = np.minimum(.60, total - .0002)
    span = hi - lo

    def pack(unit):
        slow = np.exp((core.lower + unit * (core.upper-core.lower))[3::2])
        return np.r_[unit[:3], (slow-lo)/np.maximum(span, 1e-15)].clip(0, 1)

    def unpack(z):
        z = np.atleast_2d(z)
        v = np.empty((len(z), len(pilot)))
        v[:, :3] = z[:, :3]
        slow = lo + z[:, 3:]*span
        v[:, 3::2] = (np.log(slow)-core.lower[3::2])/(core.upper[3::2]-core.lower[3::2])
        v[:, 4::2] = (np.log(np.maximum(total-slow,.0002))-core.lower[4::2])/(core.upper[4::2]-core.lower[4::2])
        return v

    root = np.sqrt(fit["weights"])
    def residual(z):
        return root*robust_residual((core.prices(unpack(z), speed)[0]-core.mids)/core.scales)
    def jac(z):
        step = np.eye(len(z))*2e-5
        upper = np.minimum(z+step, 1)
        lower = np.maximum(z-step, 0)
        e = (core.prices(unpack(np.vstack((upper,lower))), speed)-core.mids)/core.scales
        values = root*robust_residual(e)
        return ((values[:len(z)]-values[len(z):])/np.diag(upper-lower)[:, None]).T
    sols = [least_squares(residual, pack(u), jac=jac, bounds=(0.,1.), max_nfev=160,
                          ftol=1e-9, xtol=1e-8, gtol=1e-8) for u in (pilot,starting)]
    best = min(sols,key=lambda s:s.cost)
    param = core.physical(unpack(best.x),speed,core.sessions.index("day"))[0]
    return param, {"converged":bool(best.success),"loss":2*float(best.cost),"session_totals":total.tolist()}


def train_bases(native, settings, sessions, speeds):
    with ExitStack() as stack:
        core = PairedCore(native, settings, sessions, stack)
        schemes, _ = core.profiles(speeds, fixed_scheme="informatif")
        fit = schemes["informatif"]
        profile = np.array(fit["physical"])
        pilot = np.tile(fit["pilot"], (2,1))
        pilot[:,7] = speeds
        anchored, records = zip(*(anchored_fit(core,fit,s,u) for s,u in zip(speeds,fit["profile_units"])))
        pricer = stack.enter_context(Pricer(native,settings.backend,settings.threads,sessions["day"],
                                             order=max(32,settings.order),dense=True))
        curve = Correction(native,settings,sessions["day"],fit["pilot"]).fit(pricer.price(profile).mean(axis=0),.35)
        return {"profile":profile.tolist(),"pilot":pilot.tolist(),"anchored":np.array(anchored).tolist(),
                "curve":curve,"diagnostics":{"profile":fit["diagnostics"],"anchored":list(records)}}


def predict_bases(native, settings, rows, model):
    # Only the contract definition is present at this interface.
    if any("bid" in r or "ask" in r or "mid" in r for r in rows):
        raise ValueError("la valorisation accepte seulement la géométrie des contrats")
    parameters = np.vstack([model[k] for k in ("profile","pilot","anchored")])
    with Pricer(native,settings.backend,settings.threads,rows,order=max(32,settings.order),dense=True) as engine:
        raw = engine.price(parameters)
    hybrid = np.array([surface_prices(rows,p,model["curve"]) for p in raw[:4]])
    return np.stack((hybrid[:2].T, raw[:2].T, hybrid[2:].T, raw[2:4].T, raw[4:].T),axis=-1)


def ordered_speeds(values):
    a,b = sorted(values)
    if not (math.isfinite(a) and math.isfinite(b) and 1.4<a<b):
        raise ValueError("deux vitesses finies distinctes supérieures à 1,4/an sont requises")
    return a,b
