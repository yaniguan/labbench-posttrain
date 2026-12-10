"""Conservative ensemble surrogate (LCB) and held-out oracle for CALiSol design (#80).

The v2 `calisol_design` reward multiplies an atlas kernel estimate by atlas
support and adds a 0.20 support term, so copying a known record is the best
move: GDPO scores 0.0860, exactly the `nearest_train_record` lookup. This
module gives a design signal that can reward unmeasured formulations without
trusting a single proxy:

  * `vtf_features` : VTF-style features (1/(T - T0), log c, salt and solvent
    composition, unit/basis flags). The target is log conductivity.
  * `GBMRegressor` : a small histogram gradient-boosted tree regressor in
    numpy (no new dependency).
  * `SurrogateEnsemble` : members fit on *train* DOIs only (DOI-level
    bootstrap + seed); `lcb(k) = mean - k * std` in log space (Coste et al.
    2023, conservative ensemble objectives).
  * `fit_oracle` : one GBM fit on *val* DOIs only. The training reward never
    sees it, so it can score final designs.
  * `CALiSolDesignLCB` : `calisol_design` with an extra `reward/lcb` GDPO
    channel. It is not registered in `bioenvs.REGISTRY`, so `make_env` and the
    audit see the same environments as before.
  * novelty helpers: vectorized distance to the nearest train record (same
    formula as `bioenvs.calisol.formulation_distance`) and atlas membership.

Step 1 and step 2 of the issue (no policy, CPU only) live in
`scripts/posttrain/calisol_lcb_oracle.py`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from bioenvs.base import Reward, Sample
from bioenvs.calisol import CALiSolDesign, load_clean_calisol_records, parse_json_answer

VTF_T0 = (120.0, 160.0)   # below the 194 K minimum in CALiSol-23; two pseudo-glass temperatures
UNITS = ("mol/kg", "mol/L")
RATIO_TYPES = ("w", "v", "mol")


# ----------------------------------------------------------------------------- features


@dataclass(frozen=True)
class FeatureSpace:
    salts: tuple[str, ...]
    solvents: tuple[str, ...]

    @classmethod
    def from_records(cls, records: Sequence[dict[str, Any]]) -> "FeatureSpace":
        # Vocabulary only (column names); no labels are read here.
        return cls(
            salts=tuple(sorted({r["salt"] for r in records})),
            solvents=tuple(sorted({s for r in records for s in r["solvents"]})),
        )

    @property
    def names(self) -> list[str]:
        base = ["T_K", "inv_T_1000"]
        base += [f"vtf_inv_T_minus_{int(t0)}" for t0 in VTF_T0]
        base += ["c", "log_c", "c_sq", "c_x_vtf160"]
        base += [f"unit={u}" for u in UNITS] + [f"basis={b}" for b in RATIO_TYPES]
        base += [f"salt={s}" for s in self.salts] + [f"solv={s}" for s in self.solvents]
        return base


def vtf_features(records: Sequence[dict[str, Any]], space: FeatureSpace, *, t_key: str = "T_K") -> np.ndarray:
    """Feature matrix for formulations. Unknown salts/solvents get all-zero indicator columns."""
    salt_ix = {s: i for i, s in enumerate(space.salts)}
    solv_ix = {s: i for i, s in enumerate(space.solvents)}
    n_dense = 2 + len(VTF_T0) + 4 + len(UNITS) + len(RATIO_TYPES)
    X = np.zeros((len(records), n_dense + len(space.salts) + len(space.solvents)), dtype=np.float64)
    for i, r in enumerate(records):
        t = float(r[t_key])
        c = max(float(r["c"]), 1e-3)
        vtf = [1000.0 / max(t - t0, 20.0) for t0 in VTF_T0]
        row = [t, 1000.0 / t, *vtf, c, math.log(c), c * c, c * vtf[-1]]
        row += [float(r.get("c_units") == u) for u in UNITS]
        row += [float(r.get("solvent_ratio_type") == b) for b in RATIO_TYPES]
        X[i, :n_dense] = row
        if r["salt"] in salt_ix:
            X[i, n_dense + salt_ix[r["salt"]]] = 1.0
        for s, w in r["solvents"].items():
            if s in solv_ix:
                X[i, n_dense + len(space.salts) + solv_ix[s]] = float(w)
    return X


def log_k(records: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.log(np.array([float(r["k_mS_cm"]) for r in records], dtype=np.float64))


# ----------------------------------------------------------------------------- GBM


@dataclass
class _Tree:
    feature: list[int] = field(default_factory=list)
    threshold: list[int] = field(default_factory=list)   # go left when bin <= threshold
    left: list[int] = field(default_factory=list)
    right: list[int] = field(default_factory=list)
    value: list[float] = field(default_factory=list)

    def add_leaf(self, value: float) -> int:
        self.feature.append(-1)
        self.threshold.append(0)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(float(value))
        return len(self.value) - 1

    def predict_binned(self, Xb: np.ndarray) -> np.ndarray:
        feat = np.asarray(self.feature)
        thr = np.asarray(self.threshold)
        left = np.asarray(self.left)
        right = np.asarray(self.right)
        node = np.zeros(Xb.shape[0], dtype=np.int64)
        while True:
            f = feat[node]
            active = f >= 0
            if not active.any():
                break
            rows = np.nonzero(active)[0]
            go_left = Xb[rows, f[rows]] <= thr[node[rows]]
            node[rows] = np.where(go_left, left[node[rows]], right[node[rows]])
        return np.asarray(self.value)[node]


class GBMRegressor:
    """Least-squares gradient boosting with depth-limited histogram trees."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_leaf: int = 20,
        subsample: float = 0.8,
        n_bins: int = 32,
        seed: int = 0,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.subsample = float(subsample)
        self.n_bins = int(n_bins)
        self.seed = int(seed)
        self.edges_: list[np.ndarray] = []
        self.trees_: list[_Tree] = []
        self.base_: float = 0.0

    def _bin(self, X: np.ndarray) -> np.ndarray:
        Xb = np.empty(X.shape, dtype=np.int16)
        for j, e in enumerate(self.edges_):
            Xb[:, j] = np.searchsorted(e, X[:, j], side="right")
        return Xb

    def _grow(self, tree: _Tree, Xb: np.ndarray, g: np.ndarray, rows: np.ndarray, depth: int) -> int:
        n = rows.size
        mean = float(g[rows].mean()) if n else 0.0
        if depth >= self.max_depth or n < 2 * self.min_leaf:
            return tree.add_leaf(mean)
        total = float(g[rows].sum())
        best = (0.0, -1, -1)
        base_score = total * total / n
        sub = Xb[rows]
        gr = g[rows]
        for j in range(Xb.shape[1]):
            nb = len(self.edges_[j]) + 1
            if nb < 2:
                continue
            cnt = np.bincount(sub[:, j], minlength=nb)
            sm = np.bincount(sub[:, j], weights=gr, minlength=nb)
            c_cnt = np.cumsum(cnt)[:-1]
            c_sum = np.cumsum(sm)[:-1]
            ok = (c_cnt >= self.min_leaf) & ((n - c_cnt) >= self.min_leaf)
            if not ok.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = c_sum ** 2 / c_cnt + (total - c_sum) ** 2 / (n - c_cnt) - base_score
            gain = np.where(ok, gain, -np.inf)
            b = int(np.argmax(gain))
            if gain[b] > best[0] + 1e-12:
                best = (float(gain[b]), j, b)
        if best[1] < 0:
            return tree.add_leaf(mean)
        _, j, b = best
        node = tree.add_leaf(mean)
        mask = Xb[rows, j] <= b
        left = self._grow(tree, Xb, g, rows[mask], depth + 1)
        right = self._grow(tree, Xb, g, rows[~mask], depth + 1)
        tree.feature[node] = j
        tree.threshold[node] = b
        tree.left[node] = left
        tree.right[node] = right
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBMRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X and y must be non-empty with matching rows")
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = self._bin(X)
        rng = np.random.default_rng(self.seed)
        self.base_ = float(y.mean())
        pred = np.full(y.shape, self.base_)
        self.trees_ = []
        n = y.size
        m = max(1, int(round(self.subsample * n)))
        for _ in range(self.n_estimators):
            resid = y - pred
            rows = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
            tree = _Tree()
            self._grow(tree, Xb, resid, rows, 0)
            pred += self.learning_rate * tree.predict_binned(Xb)
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self._bin(np.asarray(X, dtype=np.float64))
        out = np.full(Xb.shape[0], self.base_)
        for t in self.trees_:
            out += self.learning_rate * t.predict_binned(Xb)
        return out


# ----------------------------------------------------------------------------- ensemble / oracle


def _records(split: str) -> list[dict[str, Any]]:
    return [r for r in load_clean_calisol_records() if r["split"] == split]


class SurrogateEnsemble:
    """Members fit on train DOIs only. Predictions are in log(k / mS cm^-1)."""

    def __init__(self, members: list[GBMRegressor], space: FeatureSpace, fit_dois: frozenset[str]):
        self.members = members
        self.space = space
        self.fit_dois = fit_dois

    def predict_members(self, records: Sequence[dict[str, Any]], *, t_key: str = "T_K") -> np.ndarray:
        X = vtf_features(records, self.space, t_key=t_key)
        return np.stack([m.predict(X) for m in self.members], axis=0)

    def mean_std(self, records: Sequence[dict[str, Any]], *, t_key: str = "T_K") -> tuple[np.ndarray, np.ndarray]:
        P = self.predict_members(records, t_key=t_key)
        return P.mean(axis=0), P.std(axis=0)

    def lcb(self, records: Sequence[dict[str, Any]], k: float, *, t_key: str = "T_K") -> np.ndarray:
        mu, sd = self.mean_std(records, t_key=t_key)
        return mu - float(k) * sd


def fit_ensemble(
    *,
    n_members: int = 5,
    seed: int = 0,
    records: Sequence[dict[str, Any]] | None = None,
    gbm_kwargs: dict[str, Any] | None = None,
) -> SurrogateEnsemble:
    """Fit `n_members` GBMs on DOI-level bootstrap resamples of train records."""
    recs = list(records) if records is not None else _records("train")
    if any(r.get("split", "train") != "train" for r in recs):
        raise ValueError("the surrogate ensemble may only be fit on train-split records")
    space = FeatureSpace.from_records(load_clean_calisol_records())
    by_doi: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_doi.setdefault(r["doi"], []).append(r)
    dois = sorted(by_doi)
    rng = np.random.default_rng(seed)
    members: list[GBMRegressor] = []
    for m in range(n_members):
        pick = rng.choice(len(dois), size=len(dois), replace=True)
        sample = [r for i in pick for r in by_doi[dois[i]]]
        X = vtf_features(sample, space)
        y = log_k(sample)
        members.append(GBMRegressor(seed=seed * 1000 + m, **(gbm_kwargs or {})).fit(X, y))
    return SurrogateEnsemble(members, space, frozenset(dois))


def fit_oracle(
    *,
    seed: int = 0,
    records: Sequence[dict[str, Any]] | None = None,
    gbm_kwargs: dict[str, Any] | None = None,
) -> tuple[GBMRegressor, FeatureSpace, frozenset[str]]:
    """One GBM fit on val DOIs only. It never feeds a training reward."""
    recs = list(records) if records is not None else _records("val")
    if any(r.get("split") != "val" for r in recs):
        raise ValueError("the oracle may only be fit on val-split records")
    space = FeatureSpace.from_records(load_clean_calisol_records())
    model = GBMRegressor(seed=seed, **(gbm_kwargs or {})).fit(vtf_features(recs, space), log_k(recs))
    return model, space, frozenset(r["doi"] for r in recs)


# ----------------------------------------------------------------------------- novelty


class TrainAtlasIndex:
    """Vectorized `formulation_distance` against every train record, plus atlas membership."""

    def __init__(self, train_records: Sequence[dict[str, Any]] | None = None,
                 atlas_records: Sequence[dict[str, Any]] | None = None):
        tr = list(train_records) if train_records is not None else _records("train")
        self.solvents = sorted({s for r in tr for s in r["solvents"]})
        ix = {s: i for i, s in enumerate(self.solvents)}
        self.salt = np.array([r["salt"] for r in tr])
        self.log_c = np.log(np.maximum(np.array([float(r["c"]) for r in tr]), 1e-3))
        self.T = np.array([float(r["T_K"]) for r in tr])
        self.W = np.zeros((len(tr), len(self.solvents)))
        for i, r in enumerate(tr):
            for s, w in r["solvents"].items():
                self.W[i, ix[s]] = w
        self._ix = ix
        atlas = atlas_records if atlas_records is not None else load_clean_calisol_records()
        self.atlas_keys = {composition_key(r) for r in atlas}

    def nearest_distance(self, salt: str, c: float, solvents: dict[str, float], t_k: float) -> float:
        salt_pen = np.where(self.salt == salt, 0.0, 1.25)
        w = np.zeros(len(self.solvents))
        extra = 0.0
        for s, v in solvents.items():
            if s in self._ix:
                w[self._ix[s]] = v
            else:
                extra += abs(v)   # mass on a solvent no train record uses
        tv = 0.5 * (np.abs(self.W - w).sum(axis=1) + extra)
        dc = np.abs(math.log(max(float(c), 1e-3)) - self.log_c) / 0.85
        dt = np.maximum(0.0, np.abs(float(t_k) - self.T) - 5.0) / 25.0
        return float((salt_pen + tv + dc + dt).min())

    def in_atlas(self, formulation: dict[str, Any]) -> bool:
        return composition_key(formulation) in self.atlas_keys


def composition_key(rec: dict[str, Any]) -> str:
    """Same signature as `load_clean_calisol_records` builds (salt, c, units, basis, solvents)."""
    solv = rec["solvents"]
    tot = sum(solv.values()) or 1.0
    norm = {s: round(v / tot, 6) for s, v in sorted(solv.items()) if v > 1e-5}
    return f"{rec['salt']}|{round(float(rec['c']), 3)}|{rec['c_units']}|{rec['solvent_ratio_type']}|" + ",".join(
        f"{s}:{w:.3f}" for s, w in norm.items()
    )


# ----------------------------------------------------------------------------- reward channel


class CALiSolDesignLCB(CALiSolDesign):
    """`calisol_design` plus a `reward/lcb` channel from a train-only surrogate ensemble.

    `reward/lcb = clip(exp(mean - k * std) / k_max, 0, 1)` at the target
    temperature. With `keep_support=False` the atlas support channel is
    dropped from both the channels and the scalar, so copying a record no
    longer earns a bonus by itself.
    """

    name = "calisol_design_lcb"

    def __init__(self, *a, ensemble: SurrogateEnsemble, lcb_k: float = 1.0, keep_support: bool = True,
                 lcb_weight: float = 0.5, **kw):
        self.ensemble = ensemble
        self.lcb_k = float(lcb_k)
        self.keep_support = bool(keep_support)
        self.lcb_weight = float(lcb_weight)
        super().__init__(*a, **kw)

    def score(self, sample: Sample, completion: str) -> Reward:
        base = super().score(sample, completion)
        comps = dict(base.components)
        lcb_val = 0.0
        if comps.get("reward/validity", 0.0) >= 1.0:
            obj = parse_json_answer(completion) or {}
            solv = {str(k).strip(): float(v) for k, v in (obj.get("solvents") or {}).items() if float(v) > 1e-6}
            tot = sum(solv.values()) or 1.0
            rec = {
                "salt": str(obj.get("salt")).strip(),
                "c": float(obj.get("c")),
                "c_units": sample.info["c_units"],
                "solvent_ratio_type": sample.info["solvent_ratio_type"],
                "solvents": {s: w / tot for s, w in solv.items()},
                "T_K": float(sample.info["target_T_K"]),
            }
            lcb_log = float(self.ensemble.lcb([rec], self.lcb_k)[0])
            lcb_val = float(min(1.0, max(0.0, math.exp(lcb_log) / max(float(sample.info["k_max"]), 1e-3))))
        comps["reward/lcb"] = lcb_val
        if not self.keep_support:
            comps.pop("reward/support", None)
            scalar = (1.0 - self.lcb_weight) * comps.get("reward/conductivity", 0.0) + self.lcb_weight * lcb_val
        else:
            scalar = (1.0 - self.lcb_weight) * float(base.value) + self.lcb_weight * lcb_val
        return Reward(float(min(1.0, max(0.0, scalar))), base.parsed, comps)


def design_answer(formulation: dict[str, Any]) -> str:
    return f"[ANSWER_START]{json.dumps(formulation)}[ANSWER_END]"
