"""Closed-form physical-chemistry response surfaces for closed-loop design.

Two landscape families are provided, each a deterministic function
``f(x; theta)`` of the experimental factors ``x`` and a small vector of
physical constants ``theta`` that are sampled per scenario and hidden from
the policy:

- :class:`IndicatorAssayLandscape`: maximize the pH sensitivity
  ``|dA/dpH|`` of a sulfonephthalein indicator assay near a target pH while
  keeping the absorbance in the linear range. Uses Beer-Lambert,
  Henderson-Hasselbalch, and a Davies-corrected pKa'.
- :class:`ElectrolyteLandscape`: maximize a composite utility of a salt /
  water / glycerol electrolyte: log conductivity (Casteel-Amis with a VTF
  temperature factor and a Walden viscosity correction), minus viscosity
  (Grunberg-Nissan) with a cap, evaporation loss (Antoine with Raoult's
  law), and reagent cost.

Every point must also be preparable from the scenario's stock solutions with
legal pipette volumes (see :meth:`Landscape.check_stock_compilable`).

All response functions are vectorized over rows of a factor matrix so that
optimizers and baselines can evaluate thousands of points cheaply. The
public model description (``model`` dict) carries everything except
``theta`` and the noise model, so a policy can fit ``theta`` from data with
the correct model family but no access to the hidden values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import physchem as pc
from ..labware import get_labware, get_pipette, split_volume

VOL_TOL_UL = 1e-6
LATTICE_TOL = 1e-6
LN10 = math.log(10.0)


# --------------------------------------------------------------------- factors


@dataclass(frozen=True)
class Factor:
    """One experimental factor: a resolution lattice on ``[lo, hi]`` or a discrete choice set."""

    name: str
    unit: str
    lo: float
    hi: float
    resolution: float | None = None
    choices: tuple[float, ...] | None = None

    @property
    def is_discrete(self) -> bool:
        return self.choices is not None

    @property
    def span(self) -> float:
        return max(self.hi - self.lo, 1e-12)

    def levels(self) -> np.ndarray:
        if self.choices is not None:
            return np.asarray(self.choices, dtype=float)
        n = int(round((self.hi - self.lo) / self.resolution))
        return self.lo + self.resolution * np.arange(n + 1)

    def snap(self, v: np.ndarray | float) -> np.ndarray:
        v = np.clip(np.asarray(v, dtype=float), self.lo, self.hi)
        if self.choices is not None:
            ch = np.asarray(self.choices, dtype=float)
            return ch[np.argmin(np.abs(v[..., None] - ch), axis=-1)]
        k = np.round((v - self.lo) / self.resolution)
        return np.clip(self.lo + k * self.resolution, self.lo, self.hi)

    def on_lattice(self, v: float) -> bool:
        if not math.isfinite(v):
            return False
        if self.choices is not None:
            return any(abs(v - c) <= LATTICE_TOL * max(1.0, abs(c)) for c in self.choices)
        tol = LATTICE_TOL * max(1.0, self.span)
        if v < self.lo - tol or v > self.hi + tol:
            return False
        k = (v - self.lo) / self.resolution
        return abs(k - round(k)) <= 1e-6

    def in_bounds(self, v: float) -> bool:
        tol = LATTICE_TOL * max(1.0, self.span)
        return math.isfinite(v) and self.lo - tol <= v <= self.hi + tol

    def round_value(self, v: float) -> float:
        """Round a lattice value to a clean decimal for JSON output."""
        if self.choices is not None:
            return float(v)
        digits = max(0, -int(math.floor(math.log10(self.resolution))) + 2)
        return float(round(float(v), digits))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "unit": self.unit, "lo": self.lo, "hi": self.hi}
        if self.choices is not None:
            d["choices"] = list(self.choices)
        else:
            d["resolution"] = self.resolution
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Factor:
        choices = d.get("choices")
        return cls(
            name=str(d["name"]),
            unit=str(d["unit"]),
            lo=float(d["lo"]),
            hi=float(d["hi"]),
            resolution=None if choices is not None else float(d["resolution"]),
            choices=None if choices is None else tuple(float(c) for c in choices),
        )


# ----------------------------------------------------------------- utilities


def laplace_covariance(jac: np.ndarray, sigma: np.ndarray, prior_std: np.ndarray) -> np.ndarray:
    """Laplace posterior covariance ``(J^T W J + diag(1/s0^2))^-1`` for Gaussian noise ``sigma``."""
    jw = jac / np.asarray(sigma, dtype=float)[:, None]
    prec = jw.T @ jw + np.diag(1.0 / np.asarray(prior_std, dtype=float) ** 2)
    return np.linalg.pinv(prec, hermitian=True)


def predictive_variance(grad: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Delta-method variance ``g^T Sigma g`` for each row ``g`` of ``grad``."""
    return np.einsum("ij,jk,ik->i", grad, cov, grad)


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def _gauss_bands(bands: Sequence[Sequence[float]], lam: np.ndarray, shift: float = 0.0) -> np.ndarray:
    out = np.zeros_like(lam, dtype=float)
    for lam_max, eps_max, sigma in bands:
        out = out + eps_max * np.exp(-0.5 * ((lam - (lam_max + shift)) / sigma) ** 2)
    return out


def debye_huckel_a_vec(temp_c: np.ndarray) -> np.ndarray:
    """Vectorized :func:`physchem.debye_huckel_a` using the same water correlations."""
    t = np.asarray(temp_c, dtype=float)
    eps_t = pc.water_dielectric(t) * (t + pc.KELVIN)
    return 1.82483e6 * np.sqrt(pc.water_density_g_ml(t)) / eps_t**1.5


def davies_term(ionic_M: np.ndarray) -> np.ndarray:
    """Bracket of the Davies equation, ``sqrt(I)/(1+sqrt(I)) - 0.3 I``."""
    sq = np.sqrt(np.maximum(ionic_M, 0.0))
    return sq / (1.0 + sq) - 0.3 * ionic_M


def volume_is_legal(vol_ul: float, pipettes: Sequence[str]) -> bool:
    """True if ``vol_ul`` is zero or transferable by one of ``pipettes`` in legal strokes."""
    if vol_ul <= VOL_TOL_UL:
        return True
    for name in pipettes:
        spec = get_pipette(name)
        strokes = split_volume(vol_ul, spec.effective_max_ul)
        if all(spec.min_ul - VOL_TOL_UL <= s <= spec.effective_max_ul + VOL_TOL_UL for s in strokes):
            return True
    return False


# ------------------------------------------------------------------ base class


class Landscape:
    """Base class: lattice handling, compilability, noise, and optimization helpers.

    ``model`` is the public description (factors, fixed values, constants,
    stocks, pipettes, plate, and the parameter prior). ``theta`` maps
    parameter names to their hidden true values; it may be omitted when the
    landscape is only used as a model family with externally supplied
    parameter vectors. ``noise`` holds the heteroscedastic noise model.
    """

    kind: str = ""
    FACTOR_POOL: tuple[str, ...] = ()

    def __init__(
        self,
        model: Mapping[str, Any],
        theta: Mapping[str, float] | None = None,
        noise: Mapping[str, float] | None = None,
    ) -> None:
        self.model = model
        self.factors = [Factor.from_dict(f) for f in model["factors"]]
        self.names = [f.name for f in self.factors]
        self.fixed = {k: float(v) for k, v in model.get("fixed", {}).items()}
        self.consts = dict(model["consts"])
        self.stocks = model["stocks"]
        self.pipettes = list(model["pipettes"])
        self.plate = get_labware(model["plate"])
        self.param_names = list(model["param_names"])
        self.prior_mean = np.array([model["prior"]["mean"][k] for k in self.param_names], dtype=float)
        self.prior_std = np.array([model["prior"]["std"][k] for k in self.param_names], dtype=float)
        self.theta = None if theta is None else np.array([theta[k] for k in self.param_names], dtype=float)
        self.noise = dict(noise) if noise is not None else None
        self._min_ul = min(get_pipette(p).min_ul for p in self.pipettes)
        self._lo = np.array([f.lo for f in self.factors])
        self._span = np.array([f.span for f in self.factors])
        self._opt_cache: tuple[dict[str, float], float] | None = None

    # --- conversions ---------------------------------------------------------

    @property
    def dim(self) -> int:
        return len(self.factors)

    def x_to_vec(self, x: Mapping[str, float]) -> np.ndarray:
        return np.array([float(x[n]) for n in self.names], dtype=float)

    def vec_to_x(self, v: np.ndarray) -> dict[str, float]:
        return {f.name: f.round_value(float(val)) for f, val in zip(self.factors, v)}

    def as_matrix(self, X: np.ndarray | Sequence[Mapping[str, float]]) -> np.ndarray:
        if isinstance(X, np.ndarray):
            return np.atleast_2d(X).astype(float)
        return np.array([self.x_to_vec(x) for x in X], dtype=float).reshape(-1, self.dim)

    def normalize(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(X) - self._lo) / self._span

    def snap(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
        for j, f in enumerate(self.factors):
            X[:, j] = f.snap(X[:, j])
        return X

    def columns(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Full factor columns (active factors from ``X`` plus fixed values)."""
        X = np.atleast_2d(X)
        cols = {n: np.full(X.shape[0], v, dtype=float) for n, v in self.fixed.items()}
        for j, n in enumerate(self.names):
            cols[n] = X[:, j]
        return cols

    # --- response ------------------------------------------------------------

    def theta_vec(self, theta: np.ndarray | Mapping[str, float] | None) -> np.ndarray:
        if theta is None:
            if self.theta is None:
                raise ValueError("no parameter vector given and the landscape has no true parameters")
            return self.theta
        if isinstance(theta, Mapping):
            return np.array([float(theta[k]) for k in self.param_names], dtype=float)
        return np.asarray(theta, dtype=float)

    def response(self, X: np.ndarray, theta: np.ndarray | Mapping[str, float] | None = None) -> np.ndarray:
        """Objective ``f(X; theta)`` for each row of ``X`` (active factors only)."""
        th = dict(zip(self.param_names, self.theta_vec(theta)))
        return self._response(self.columns(np.atleast_2d(X)), th)

    def _response(self, cols: dict[str, np.ndarray], th: dict[str, float]) -> np.ndarray:
        raise NotImplementedError

    def evaluate_true(self, x: Mapping[str, float] | np.ndarray) -> float:
        v = x if isinstance(x, np.ndarray) else self.x_to_vec(x)
        return float(self.response(v.reshape(1, -1))[0])

    def jacobian(self, X: np.ndarray, theta: np.ndarray | None = None, rel_step: float = 1e-4) -> np.ndarray:
        """Central finite-difference Jacobian ``df/dtheta`` (n_points x n_params)."""
        th = self.theta_vec(theta)
        X = np.atleast_2d(X)
        jac = np.empty((X.shape[0], th.size))
        for k in range(th.size):
            h = rel_step * max(abs(th[k]), self.prior_std[k], 1e-3)
            tp, tm = th.copy(), th.copy()
            tp[k] += h
            tm[k] -= h
            jac[:, k] = (self.response(X, tp) - self.response(X, tm)) / (2.0 * h)
        return jac

    # --- noise ---------------------------------------------------------------

    def noise_sd(self, f: np.ndarray | float) -> np.ndarray:
        if self.noise is None:
            raise ValueError("landscape has no noise model")
        n = self.noise
        u = np.clip((np.asarray(f, dtype=float) - n["f_ref"]) / max(n["span"], 1e-12), 0.0, 1.0)
        return n["sigma0"] * (1.0 + n["hetero"] * u)

    def observe_noisy(self, x: Mapping[str, float] | np.ndarray, rng: np.random.Generator) -> float:
        f = self.evaluate_true(x)
        return float(f + float(self.noise_sd(f)) * rng.standard_normal())

    # --- feasibility ---------------------------------------------------------

    def stock_volumes(self, cols: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Return ``(stock role -> volume array, final well volume array)`` in uL."""
        raise NotImplementedError

    def compilable_mask(self, X: np.ndarray) -> np.ndarray:
        """Vectorized stock compilability (equivalent to :meth:`check_stock_compilable`)."""
        cols = self.columns(np.atleast_2d(X))
        vols, total = self.stock_volumes(cols)
        ok = (total <= self.plate.max_vol_ul + VOL_TOL_UL) & (total > 0.0)
        used = np.zeros_like(total)
        for v in vols.values():
            ok &= (v <= VOL_TOL_UL) | (v >= self._min_ul - VOL_TOL_UL)
            used = used + v
        water = total - used
        ok &= water >= -VOL_TOL_UL
        ok &= (water <= VOL_TOL_UL) | (water >= self._min_ul - VOL_TOL_UL)
        return ok

    def check_stock_compilable(self, x: Mapping[str, float], stocks: Mapping[str, Any] | None = None) -> bool:
        """True if ``x`` can be prepared from ``stocks`` with legal pipette volumes.

        Each stock and the water make-up volume must be zero or transferable by
        one of the scenario's pipettes in strokes within its ``[min, max]``
        (strokes split as :func:`labware.split_volume` does), the stock volumes
        may not exceed the final volume, and the final volume must fit the plate.
        """
        saved = self.stocks
        if stocks is not None:
            self.stocks = stocks
        try:
            vols, total = self.stock_volumes(self.columns(self.x_to_vec(x).reshape(1, -1)))
        finally:
            self.stocks = saved
        v_total = float(total[0])
        if not (0.0 < v_total <= self.plate.max_vol_ul + VOL_TOL_UL):
            return False
        used = 0.0
        for v in vols.values():
            vol = float(v[0])
            if not math.isfinite(vol) or vol < -VOL_TOL_UL or not volume_is_legal(vol, self.pipettes):
                return False
            used += max(vol, 0.0)
        water = v_total - used
        return water >= -VOL_TOL_UL and volume_is_legal(max(water, 0.0), self.pipettes)

    def point_feasible(self, x: Any) -> tuple[bool, str | None]:
        """Check a proposed point: exact keys, finite numbers, bounds, resolution, compilability."""
        if not isinstance(x, Mapping):
            return False, "point is not an object"
        if set(x.keys()) != set(self.names):
            return False, "point keys do not match the active factors"
        for f in self.factors:
            v = x[f.name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return False, f"{f.name} is not a finite number"
            if not f.in_bounds(float(v)):
                return False, f"{f.name} out of bounds"
            if not f.on_lattice(float(v)):
                return False, f"{f.name} off the resolution grid"
        if not self.check_stock_compilable(x):
            return False, "not compilable from the stocks with legal pipette volumes"
        return True, None

    def sample_feasible(self, rng: np.random.Generator, n: int, max_tries: int = 60) -> np.ndarray:
        """Draw ``n`` uniform random lattice points that are stock-compilable."""
        out: list[np.ndarray] = []
        have = 0
        for _ in range(max_tries):
            m = max(64, 3 * (n - have))
            X = np.empty((m, self.dim))
            for j, f in enumerate(self.factors):
                lv = f.levels()
                X[:, j] = lv[rng.integers(0, lv.size, size=m)]
            X = X[self.compilable_mask(X)]
            out.append(X)
            have += X.shape[0]
            if have >= n:
                break
        allx = np.concatenate(out, axis=0)[:n]
        if allx.shape[0] < n:
            raise RuntimeError(f"could not sample {n} feasible points ({allx.shape[0]} found)")
        return allx

    # --- optimization --------------------------------------------------------

    def lattice_ascent(
        self,
        fn: Any,
        X0: np.ndarray,
        max_sweeps: int = 8,
        max_levels: int = 400,
        pair_radius: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Feasible coordinate ascent on the lattice from each row of ``X0``; returns ``(X, f)``.

        Each sweep line-searches every factor over all its levels. With
        ``pair_radius > 0`` a converged point is also tested against joint
        moves of every factor pair within that many lattice steps, which
        crosses ridges such as the concentration x path-length trade-off.
        """
        levels = []
        for f in self.factors:
            lv = f.levels()
            if lv.size > max_levels:
                lv = lv[np.linspace(0, lv.size - 1, max_levels).round().astype(int)]
            levels.append(lv)
        steps = np.arange(-pair_radius, pair_radius + 1)
        pair_moves = np.array([(a, b) for a in steps for b in steps if a or b])
        Xs, fs = [], []
        for x0 in np.atleast_2d(X0):
            x = x0.copy()
            fx = float(fn(x.reshape(1, -1))[0])
            for _ in range(max_sweeps):
                improved = False
                for j in range(self.dim):
                    cand = np.repeat(x.reshape(1, -1), levels[j].size, axis=0)
                    cand[:, j] = levels[j]
                    mask = self.compilable_mask(cand)
                    if not mask.any():
                        continue
                    vals = np.where(mask, fn(cand), -np.inf)
                    k = int(np.argmax(vals))
                    if vals[k] > fx + 1e-12:
                        x, fx, improved = cand[k].copy(), float(vals[k]), True
                if not improved and pair_radius > 0 and self.dim > 1:
                    cand = self._pair_neighbors(x, pair_moves)
                    if cand.shape[0]:
                        mask = self.compilable_mask(cand)
                        vals = np.where(mask, fn(cand), -np.inf)
                        k = int(np.argmax(vals))
                        if vals[k] > fx + 1e-12:
                            x, fx, improved = cand[k].copy(), float(vals[k]), True
                if not improved:
                    break
            Xs.append(x)
            fs.append(fx)
        return np.array(Xs), np.array(fs)

    def _pair_neighbors(self, x: np.ndarray, moves: np.ndarray) -> np.ndarray:
        """Lattice points reached by moving two factors jointly by ``moves`` (in index steps)."""
        idx, lvls = [], []
        for j, f in enumerate(self.factors):
            lv = f.levels()
            lvls.append(lv)
            idx.append(int(np.argmin(np.abs(lv - x[j]))))
        out = []
        for i in range(self.dim):
            for j in range(i + 1, self.dim):
                ki = idx[i] + moves[:, 0]
                kj = idx[j] + moves[:, 1]
                ok = (ki >= 0) & (ki < lvls[i].size) & (kj >= 0) & (kj < lvls[j].size)
                cand = np.repeat(x.reshape(1, -1), int(ok.sum()), axis=0)
                cand[:, i] = lvls[i][ki[ok]]
                cand[:, j] = lvls[j][kj[ok]]
                out.append(cand)
        return np.concatenate(out, axis=0) if out else np.empty((0, self.dim))

    def maximize(
        self,
        fn: Any,
        rng: np.random.Generator,
        pool: np.ndarray | None = None,
        n_pool: int = 2000,
        n_starts: int = 8,
        max_sweeps: int = 8,
        pair_radius: int = 0,
    ) -> tuple[np.ndarray, float]:
        """Maximize ``fn`` over feasible lattice points: pool screening plus coordinate ascent."""
        if pool is None:
            pool = self.sample_feasible(rng, n_pool)
        vals = fn(pool)
        order = np.argsort(-vals)[:n_starts]
        X, f = self.lattice_ascent(fn, pool[order], max_sweeps=max_sweeps, pair_radius=pair_radius)
        k = int(np.argmax(f))
        return X[k], float(f[k])

    def true_optimum(self) -> tuple[dict[str, float], float]:
        """Return ``(x_star, f_star)``: the best feasible lattice point under the true parameters.

        The search is a deterministic function of the landscape (fixed internal
        seed), so the generator and the verifier always agree on ``f*``.
        """
        if self._opt_cache is None:
            rng = np.random.default_rng(9173)
            fn = lambda X: self.response(X)  # noqa: E731
            x, f = self.maximize(fn, rng, n_pool=6000, n_starts=16, max_sweeps=30, pair_radius=4)
            xd = self.vec_to_x(x)
            self._opt_cache = (xd, self.evaluate_true(xd))
        return dict(self._opt_cache[0]), self._opt_cache[1]

    def near_optimal_set(self, f_star: float, span: float, rng: np.random.Generator, tol: float = 0.02, k: int = 16) -> list[dict[str, float]]:
        """Distinct feasible lattice points within ``tol * span`` of ``f_star`` (for location scoring)."""
        x_star, _ = self.true_optimum()
        xs = self.x_to_vec(x_star)
        pool = self.sample_feasible(rng, 2000)
        Xa, _ = self.lattice_ascent(lambda X: self.response(X), pool[np.argsort(-self.response(pool))[:24]], max_sweeps=6)
        cand = np.concatenate([xs.reshape(1, -1), Xa, pool], axis=0)
        f = self.response(cand)
        keep = cand[f >= f_star - tol * span]
        uniq: list[np.ndarray] = []
        for row in keep:
            if not any(np.allclose(row, u) for u in uniq):
                uniq.append(row)
            if len(uniq) >= k:
                break
        return [self.vec_to_x(u) for u in uniq]

    def random_baseline_median(self, rng: np.random.Generator, n: int = 256) -> float:
        """Median true value of ``n`` uniform random feasible lattice points."""
        return float(np.median(self.response(self.sample_feasible(rng, n))))


# ---------------------------------------------------------------- indicator assay


INDICATOR_POOL = ("indicator_mM", "buffer_pH", "nacl_M", "fill_vol_ul", "wavelength_nm", "temp_c")
WAVELENGTH_CHOICES = (430.0, 450.0, 490.0, 520.0, 560.0, 590.0, 620.0, 650.0)
BUFFER_SWITCH_PH = 0.5 * (pc.BUFFER_PARAMS["acetate"]["pka0"] + pc.BUFFER_PARAMS["phosphate"]["pka0"])


class IndicatorAssayLandscape(Landscape):
    """Indicator absorbance assay: maximize ``|dA/dpH|`` near a target pH within the linear range.

    Well chemistry: indicator at ``indicator_mM`` in a 50 mM acetate (pH below
    ~6) or phosphate buffer at ``buffer_pH``, plus ``nacl_M`` NaCl. The
    indicator pKa' is ``pKa0 + dpKa/dT (T - 25) - 3 A(T) D(I)`` (Davies, charges
    -1/-2). Absorbance ``A = l c (f_a eps_a(lam) + f_b eps_b(lam))`` with path
    ``l = V / well_area``. Sensitivity is ``l c |eps_b - eps_a| ln10 f_a f_b``.
    The objective multiplies the sensitivity by a Gaussian window around the
    target pH and a smooth penalty outside ``A in [0.1, 1.2]``.
    """

    kind = "indicator_assay"
    FACTOR_POOL = INDICATOR_POOL

    def _ionic_and_ph(self, cols: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ph = cols["buffer_pH"]
        nacl = cols["nacl_M"]
        temp = cols["temp_c"]
        btot = self.consts["buffer_total_mM"] * 1e-3
        acetate = ph < BUFFER_SWITCH_PH
        a_dh = debye_huckel_a_vec(temp)
        pka_buf = np.where(acetate, pc.BUFFER_PARAMS["acetate"]["pka0"], pc.BUFFER_PARAMS["phosphate"]["pka0"])
        # Buffer charges: acetate 0/-1 (shift +A D), phosphate -1/-2 (shift -3 A D).
        zfac = np.where(acetate, 1.0, -3.0)
        i_fac_acid = np.where(acetate, 0.0, 1.0)
        i_fac_base = np.where(acetate, 1.0, 3.0)
        # Two fixed-point passes: the buffer's own ionic strength shifts its pKa'.
        ionic = nacl + 0.5 * btot * (i_fac_acid + i_fac_base)
        for _ in range(2):
            pka_app = pka_buf + zfac * a_dh * davies_term(ionic)
            f_base = 1.0 / (1.0 + 10.0 ** (pka_app - ph))
            ionic = nacl + btot * ((1.0 - f_base) * i_fac_acid + f_base * i_fac_base)
        return ionic, f_base, acetate

    def _optics(self, cols: dict[str, np.ndarray], th: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        c = self.consts
        ionic, _, _ = self._ionic_and_ph(cols)
        temp = cols["temp_c"]
        pka = th["pka0"] + th.get("dpka_dT", c.get("dpka_dT_default", 0.0)) * (temp - 25.0)
        pka = pka - 3.0 * debye_huckel_a_vec(temp) * davies_term(ionic)
        ph = cols["buffer_pH"]
        f_b = 1.0 / (1.0 + 10.0 ** (pka - ph))
        f_a = 1.0 - f_b
        lam = cols["wavelength_nm"]
        shift = th.get("band_shift_nm", 0.0)
        eps_a = math.exp(th["log_eps_acid"]) * _gauss_bands(c["acid_bands"], lam, shift)
        eps_b = math.exp(th["log_eps_base"]) * _gauss_bands(c["base_bands"], lam, shift)
        path = cols["fill_vol_ul"] / self.plate.well_area_mm2 / 10.0
        lc = path * cols["indicator_mM"] * 1e-3
        absorb = lc * (f_a * eps_a + f_b * eps_b)
        sens = lc * np.abs(eps_b - eps_a) * LN10 * f_a * f_b
        return absorb, sens

    def absorbance(self, x: Mapping[str, float], theta: Mapping[str, float] | None = None) -> float:
        cols = self.columns(self.x_to_vec(x).reshape(1, -1))
        th = dict(zip(self.param_names, self.theta_vec(theta)))
        return float(self._optics(cols, th)[0][0])

    def _response(self, cols: dict[str, np.ndarray], th: dict[str, float]) -> np.ndarray:
        c = self.consts
        absorb, sens = self._optics(cols, th)
        a_lo, a_hi = c["a_linear"]
        window = np.exp(-0.5 * ((cols["buffer_pH"] - c["target_ph"]) / c["ph_window"]) ** 2)
        pen = np.exp(-((np.maximum(0.0, absorb - a_hi) / 0.10) ** 2) - (np.maximum(0.0, a_lo - absorb) / 0.03) ** 2)
        return sens * window * pen

    def stock_volumes(self, cols: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        s = self.stocks
        v = cols["fill_vol_ul"]
        _, f_base, acetate = self._ionic_and_ph(cols)
        btot = self.consts["buffer_total_mM"]
        acid_c = np.where(acetate, s["acetate_acid"]["conc_mM"], s["phosphate_acid"]["conc_mM"])
        base_c = np.where(acetate, s["acetate_base"]["conc_mM"], s["phosphate_base"]["conc_mM"])
        vols = {
            "indicator": cols["indicator_mM"] * v / s["indicator"]["conc_mM"],
            "buffer_acid": btot * (1.0 - f_base) * v / acid_c,
            "buffer_base": btot * f_base * v / base_c,
            "salt": cols["nacl_M"] * 1e3 * v / s["salt"]["conc_mM"],
        }
        return vols, v


# ------------------------------------------------------------------ electrolyte


ELECTROLYTE_POOL = ("salt_M", "glycerol_frac", "temp_c", "buffer_mM", "fill_vol_ul", "ethanol_frac")


class ElectrolyteLandscape(Landscape):
    """Aqueous electrolyte formulation: composite utility of conductivity, viscosity, evaporation, cost.

    - Conductivity: Casteel-Amis in salt molarity times a VTF temperature
      factor, a Walden correction ``(eta_w / eta_25)^walden`` for the
      glycerol/ethanol co-solvent, plus a small buffer contribution.
    - Viscosity: Grunberg-Nissan in mole fractions (water, glycerol,
      ethanol), scaled to temperature with the same VTF factor.
    - Evaporation: Antoine ``P_sat(T)`` times the water mole fraction
      (Raoult), over the open-well area and hold time, as a fraction of the
      fill volume.
    - Utility: ``ln(kappa/kappa_ref) - w_eta eta/eta_cap - 4 relu(eta/eta_cap - 1)^2
      - w_evap evap_frac - w_cost cost + w_buf (1 - exp(-b/b0)) + w_wet (1 - exp(-phi_e/0.03))``.
    """

    kind = "electrolyte"
    FACTOR_POOL = ELECTROLYTE_POOL

    def _mole_fractions(self, cols: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi_g = cols["glycerol_frac"]
        phi_e = cols["ethanol_frac"]
        c_g = phi_g * pc.GLYCEROL_NEAT_M
        c_e = phi_e * pc.ETHANOL_NEAT_M
        c_w = np.maximum(1.0 - phi_g - phi_e, 0.0) * pc.WATER_MOLARITY_M
        tot = c_g + c_e + c_w
        return c_w / tot, c_g / tot, c_e / tot

    def properties(self, cols: dict[str, np.ndarray], th: dict[str, float]) -> dict[str, np.ndarray]:
        c = self.consts
        x_w, x_g, x_e = self._mole_fractions(cols)
        ln_eta25 = (
            x_w * math.log(c["eta_water"])
            + x_g * math.log(c["eta_glycerol"])
            + x_e * math.log(c["eta_ethanol"])
            + x_w * x_g * th["G12"]
            + x_w * x_e * c["G_we"]
        )
        temp_k = cols["temp_c"] + pc.KELVIN
        t0 = c["vtf_T0_K"]
        vtf = np.exp(-th["B_K"] / (temp_k - t0) + th["B_K"] / (c["vtf_t_ref_K"] - t0))
        eta25 = np.exp(ln_eta25)
        eta = eta25 / vtf
        salt = np.maximum(cols["salt_M"], 1e-9)
        mu, a, b = th["mu"], th["a"], c["ca_b"]
        k_ca = c["ca_k_max"] * math.exp(th["log_kmax_scale"]) * (salt / mu) ** a * np.exp(b * (salt - mu) ** 2 - (a / mu) * (salt - mu))
        k_ca = k_ca + c["buffer_molar_cond"] * cols["buffer_mM"] * 1e-3
        kappa = k_ca * vtf * (c["eta_water"] / eta25) ** c["walden"] * (1.0 - c["ethanol_dielectric_drop"] * cols["ethanol_frac"])
        psat = 10.0 ** (pc.ANTOINE_WATER["A"] - pc.ANTOINE_WATER["B"] / (pc.ANTOINE_WATER["C"] + cols["temp_c"]))
        rel = psat / c["psat_25_mmhg"]
        evap_ul = pc.EVAP_FLUX_UL_PER_MM2_S_25C * self.plate.well_area_mm2 * c["hold_s"] * rel * (x_w + c["ethanol_volatility"] * x_e)
        evap_frac = evap_ul / cols["fill_vol_ul"]
        cost = (
            c["cost_salt_per_M"] * cols["salt_M"]
            + c["cost_glycerol_per_frac"] * cols["glycerol_frac"]
            + c["cost_buffer_per_mM"] * cols["buffer_mM"]
            + c["cost_ethanol_per_frac"] * cols["ethanol_frac"]
        ) * (cols["fill_vol_ul"] / 200.0)
        return {"kappa": kappa, "eta": eta, "evap_frac": evap_frac, "cost": cost}

    def _response(self, cols: dict[str, np.ndarray], th: dict[str, float]) -> np.ndarray:
        c = self.consts
        p = self.properties(cols, th)
        eta_r = p["eta"] / c["eta_cap"]
        util = (
            np.log(p["kappa"] / c["kappa_ref"])
            - c["w_eta"] * eta_r
            - 4.0 * np.maximum(0.0, eta_r - 1.0) ** 2
            - c["w_evap"] * p["evap_frac"]
            - c["w_cost"] * p["cost"]
            + c["w_buf"] * (1.0 - np.exp(-cols["buffer_mM"] / c["buf_b0_mM"]))
            + c["w_wet"] * (1.0 - np.exp(-cols["ethanol_frac"] / 0.03))
        )
        return util

    def stock_volumes(self, cols: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        s = self.stocks
        v = cols["fill_vol_ul"]
        vols = {
            "salt": cols["salt_M"] * 1e3 * v / s["salt"]["conc_mM"],
            "glycerol": cols["glycerol_frac"] * v / s["glycerol"]["vol_frac"],
            "buffer": cols["buffer_mM"] * v / s["buffer"]["conc_mM"],
            "ethanol": cols["ethanol_frac"] * v / s["ethanol"]["vol_frac"],
        }
        return vols, v


LANDSCAPES: dict[str, type[Landscape]] = {
    IndicatorAssayLandscape.kind: IndicatorAssayLandscape,
    ElectrolyteLandscape.kind: ElectrolyteLandscape,
}


def make_landscape(
    model: Mapping[str, Any],
    theta: Mapping[str, float] | None = None,
    noise: Mapping[str, float] | None = None,
) -> Landscape:
    """Instantiate the landscape class named by ``model['kind']``."""
    try:
        cls = LANDSCAPES[model["kind"]]
    except KeyError as exc:
        raise ValueError(f"unknown landscape kind {model.get('kind')!r}") from exc
    return cls(model, theta, noise)


def landscape_from_item(item: Mapping[str, Any], truth: bool = True) -> Landscape:
    """Build the landscape of a Skill 3 item; ``truth=False`` gives the public model family only."""
    model = item["input"]["model"]
    if not truth:
        return make_landscape(model)
    hidden = item["hidden"]
    return make_landscape(model, hidden["theta"], hidden["noise"])
