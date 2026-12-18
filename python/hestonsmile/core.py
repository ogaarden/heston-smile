"""ctypes bindings to the C++ pricing/calibration library (libhestonsmile).

Build the library first:  cmake -S . -B build && cmake --build build
The loader looks in ./build (and $HESTONSMILE_LIB if set).
"""
from __future__ import annotations

import ctypes as ct
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HESTON, BATES, ROUGH, ROUGH_FV, ROUGH_NS = 0, 1, 2, 3, 4
MODEL_IDS = {"heston": HESTON, "bates": BATES, "rough": ROUGH, "rough_fv": ROUGH_FV, "rough_ns": ROUGH_NS}
MODEL_NAMES = {HESTON: "Heston", BATES: "Bates", ROUGH: "RoughHeston", ROUGH_FV: "RoughHestonFV",
               ROUGH_NS: "RoughHestonNS"}
PARAM_NAMES = {
    HESTON: ["kappa", "theta", "sigma", "rho", "v0"],
    BATES: ["kappa", "theta", "sigma", "rho", "v0", "lambda", "muJ", "sigmaJ"],
    ROUGH: ["kappa", "theta", "sigma", "rho", "v0", "H"],
    ROUGH_FV: ["nu", "rho", "H"],
    ROUGH_NS: ["nu", "rho", "H", "kappa", "b0", "b1", "b2", "tau"],
}

_dbl_p = ct.POINTER(ct.c_double)
_int_p = ct.POINTER(ct.c_int)


def _find_library() -> Path:
    names = ["libhestonsmile.dll", "libhestonsmile.so", "libhestonsmile.dylib"]
    roots = []
    if os.environ.get("HESTONSMILE_LIB"):
        roots.append(Path(os.environ["HESTONSMILE_LIB"]))
    repo = Path(__file__).resolve().parents[2]
    roots += [repo / "build", repo / "build" / "Release", Path.cwd() / "build"]
    for r in roots:
        if r.is_file():
            return r
        for n in names:
            if (r / n).is_file():
                return r / n
    raise FileNotFoundError(
        "libhestonsmile not found - build it with: cmake -S . -B build && cmake --build build"
    )


_lib = ct.CDLL(str(_find_library()))
_lib.hs_last_error.restype = ct.c_char_p
_FV = [ct.c_int, _dbl_p, _dbl_p]  # forward-variance curve (n, t, xi)
_lib.hs_price.argtypes = [ct.c_int, _dbl_p, ct.c_int, ct.c_double, ct.c_double, ct.c_double,
                          _dbl_p, _int_p, ct.c_int, _dbl_p, ct.c_int] + _FV
_lib.hs_cf.argtypes = [ct.c_int, _dbl_p, ct.c_int, ct.c_double, _dbl_p, ct.c_int, _dbl_p, _dbl_p,
                       ct.c_int] + _FV
_lib.hs_implied_vol.argtypes = [_dbl_p] * 5 + [_int_p, ct.c_int, _dbl_p]
_lib.hs_black_price.argtypes = [_dbl_p] * 5 + [_int_p, ct.c_int, _dbl_p]
_lib.hs_calibrate.argtypes = ([ct.c_int, ct.c_int] + [_dbl_p] * 4 + [_int_p] + [_dbl_p] * 5 +
                              [ct.c_int, ct.c_int, ct.c_int, ct.c_uint] + _FV + [_dbl_p] * 5)
_lib.hs_mc_rough.argtypes = [_dbl_p, ct.c_int, ct.c_double, ct.c_double, ct.c_double, _dbl_p, _int_p,
                             ct.c_int, ct.c_int, ct.c_int, ct.c_ulonglong] + _FV + [_dbl_p, _dbl_p]
_lib.hs_mc_paths.argtypes = [_dbl_p, ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.c_ulonglong] + _FV + [_dbl_p]


def _d(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64))


def _i(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.int32))


def _p(a, typ=_dbl_p):
    return a.ctypes.data_as(typ)


def _check(rc: int):
    if rc != 0:
        raise RuntimeError(_lib.hs_last_error().decode())


def model_id(model) -> int:
    return MODEL_IDS[model] if isinstance(model, str) else int(model)


def _fv_args(fv):
    """fv = (t, xi) piecewise-constant forward-variance curve, or None."""
    if fv is None:
        return 0, None, None, None
    t, xi = _d(fv[0]), _d(fv[1])
    return len(t), _p(t), _p(xi), (t, xi)  # keep arrays alive


# ---------------------------------------------------------------------------
def price(model, params, T, F, D, K, is_call, rough_steps: int = 200, fv=None) -> np.ndarray:
    """Discounted European prices at one maturity (COS method)."""
    m = model_id(model)
    p, K, c = _d(params), _d(np.atleast_1d(K)), _i(np.broadcast_to(is_call, np.shape(np.atleast_1d(K))))
    out = np.empty_like(K)
    nfv, ft, fx, _keep = _fv_args(fv)
    _check(_lib.hs_price(m, _p(p), len(p), T, F, D, _p(K), _p(c, _int_p), len(K), _p(out), rough_steps,
                         nfv, ft, fx))
    return out


def surface_iv(model, params, quotes, rough_steps: int = 200, fv=None) -> np.ndarray:
    """Model implied vols for every row of a quotes DataFrame (T,K,F,D,is_call)."""
    out = np.full(len(quotes), np.nan)
    for T, g in quotes.groupby("T"):
        pr = price(model, params, T, g.F.iloc[0], g.D.iloc[0], g.K, g.is_call, rough_steps, fv)
        out[quotes.index.get_indexer(g.index)] = implied_vol(pr, g.F, g.K, T, g.D, g.is_call)
    return out


def char_func(model, params, T, u, rough_steps: int = 200, fv=None) -> np.ndarray:
    m, p, u = model_id(model), _d(params), _d(np.atleast_1d(u))
    re, im = np.empty_like(u), np.empty_like(u)
    nfv, ft, fx, _keep = _fv_args(fv)
    _check(_lib.hs_cf(m, _p(p), len(p), T, _p(u), len(u), _p(re), _p(im), rough_steps, nfv, ft, fx))
    return re + 1j * im


def implied_vol(price_, F, K, T, D, is_call) -> np.ndarray:
    arrs = np.broadcast_arrays(_d(price_), _d(F), _d(K), _d(T), _d(D), _i(is_call))
    pr, F, K, T, D = (_d(a) for a in arrs[:5])
    c = _i(arrs[5])
    out = np.empty_like(pr)
    _lib.hs_implied_vol(_p(pr), _p(F), _p(K), _p(T), _p(D), _p(c, _int_p), len(pr), _p(out))
    return out


def black_price(sigma, F, K, T, D, is_call) -> np.ndarray:
    arrs = np.broadcast_arrays(_d(sigma), _d(F), _d(K), _d(T), _d(D), _i(is_call))
    s, F, K, T, D = (_d(a) for a in arrs[:5])
    c = _i(arrs[5])
    out = np.empty_like(s)
    _lib.hs_black_price(_p(s), _p(F), _p(K), _p(T), _p(D), _p(c, _int_p), len(s), _p(out))
    return out


@dataclass
class Calibration:
    model: int
    params: np.ndarray
    std_err: np.ndarray
    corr: np.ndarray
    model_iv: np.ndarray
    rmse_iv: float
    mae_iv: float
    max_iv: float
    cost: float
    iterations: int
    evaluations: int
    seconds: float
    converged: bool
    names: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(zip(self.names, map(float, self.params)))

    def __repr__(self) -> str:
        ps = ", ".join(f"{n}={v:.4f}" for n, v in zip(self.names, self.params))
        return (f"Calibration({MODEL_NAMES[self.model]}: {ps}; "
                f"RMSE={100 * self.rmse_iv:.3f} vol pts, {self.seconds:.1f}s)")


def calibrate(model, quotes, fixed: dict | None = None, init=None, n_starts: int = 6,
              max_iter: int = 100, rough_steps: int = 160, seed: int = 7, fv=None) -> Calibration:
    """Calibrate to a quotes DataFrame with columns T,K,F,D,is_call,price,iv,weight."""
    m = model_id(model)
    names = PARAM_NAMES[m]
    q = quotes
    T, K, F, D = (_d(q[c]) for c in ("T", "K", "F", "D"))
    c = _i(q["is_call"])
    pr, iv, w = _d(q["price"]), _d(q["iv"]), _d(q["weight"])
    n, npar = len(T), len(names)
    fx = np.full(npar, np.nan)
    for k, v in (fixed or {}).items():
        fx[names.index(k)] = v
    ini = None if init is None else _d(init)
    nfv, ft, fxv, _keep = _fv_args(fv)
    out_p, stats = np.empty(npar), np.empty(8)
    miv, se, corr = np.empty(n), np.empty(npar), np.empty(npar * npar)
    _check(_lib.hs_calibrate(m, n, _p(T), _p(K), _p(F), _p(D), _p(c, _int_p), _p(pr), _p(iv), _p(w),
                             _p(fx), None if ini is None else _p(ini), n_starts, max_iter, rough_steps,
                             seed, nfv, ft, fxv, _p(out_p), _p(stats), _p(miv), _p(se), _p(corr)))
    return Calibration(m, out_p, se, corr.reshape(npar, npar), miv, stats[0], stats[1], stats[2],
                       stats[3], int(stats[4]), int(stats[5]), stats[6], bool(stats[7]), names)


def mc_rough(params, T, F, D, K, is_call, n_steps=200, n_paths=100_000, seed=1, fv=None):
    """Hybrid-scheme Monte Carlo. params: 6 rough-Heston params, or (nu, rho, H) with fv."""
    p, K = _d(params), _d(np.atleast_1d(K))
    c = _i(np.broadcast_to(is_call, K.shape))
    out, se = np.empty_like(K), np.empty_like(K)
    nfv, ft, fx, _keep = _fv_args(fv)
    _check(_lib.hs_mc_rough(_p(p), len(p), T, F, D, _p(K), _p(c, _int_p), len(K), n_steps, n_paths, seed,
                            nfv, ft, fx, _p(out), _p(se)))
    return out, se


def mc_paths(params, T, n_steps, n_paths, seed=1, fv=None) -> np.ndarray:
    """log(F_t/F_0) on a uniform grid, shape (n_paths, n_steps + 1)."""
    p = _d(params)
    out = np.empty(n_paths * (n_steps + 1))
    nfv, ft, fx, _keep = _fv_args(fv)
    _check(_lib.hs_mc_paths(_p(p), len(p), T, n_steps, n_paths, seed, nfv, ft, fx, _p(out)))
    return out.reshape(n_paths, n_steps + 1)
