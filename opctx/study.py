"""Study configuration and data loading.

The test units are never read while the method is developed: the development
steps (``obsfit``, ``robfit``) use only the training units, and the test steps
(``obseval``, ``robeval``) apply the fitted models to the test units with the
acceptance criteria of ``configs/study.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List

import numpy as np
import yaml

from .data import cmapss, controlled, ncmapss
from .data.observations import Unit, build_units


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Paths:
    root: str = "."
    data_source: str = "data_source"
    cmapss: str = "data_source/cmapss"
    processed: str = "data_processed"
    results: str = "results"


@dataclass
class NcmapssCfg:
    subsets: List[str] = field(default_factory=lambda: [
        "DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"])
    sampling: str = "power"            # "power": groups by throttle level; "time": airborne segments
    n_obs: int = 10                    # observations per flight
    airborne_frac: float = 0.1         # "time" sampling: altitude >= 10% of the flight maximum
    op_vars: List[str] = field(default_factory=lambda: ["alt", "Mach", "TRA", "T2"])
    signals: List[str] = field(default_factory=lambda: [
        "T24", "T30", "T48", "T50", "Ps30", "Nf", "Nc", "Wf"])
    n_train: int = 6
    baseline_cycles: int = 10          # cycles that define each unit's baseline
    half_life: float = 5.0             # smoothing half-life (cycles)


@dataclass
class CmapssCfg:
    subsets: List[str] = field(default_factory=lambda: ["FD001", "FD002", "FD003", "FD004"])
    op_vars: List[str] = field(default_factory=lambda: ["op1", "op2", "op3"])
    signals: List[str] = field(default_factory=lambda: [
        "T24", "T30", "T50", "P30", "Ps30", "Nf", "Nc", "phi"])
    n_train: int = 30
    max_test: int = 60
    rul_cap: float = 125.0
    baseline_cycles: int = 30
    half_life: float = 10.0


@dataclass
class ControlledCfg:
    """Controlled experiments: real operating histories, synthetic signals."""
    base: List[str] = field(default_factory=list)      # empty = not run
    betas: List[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0])
    snr_end: List[float] = field(default_factory=lambda: [0.5, 2.0])  # per observation
    n_channels: int = 4

    def names(self) -> List[str]:
        return [f"{b}~b{beta:g}~s{snr:g}" for snr in self.snr_end for b in self.base
                for beta in self.betas]


@dataclass
class ModelCfg:
    folds: int = 6                     # cross-validation folds by units
    healthy_cycles: int = 10           # cycles used by the healthy-engine model


@dataclass
class ObservabilityCfg:
    """Observability map (per-signal latent classes and post-hoc rules) and the
    acceptance criteria, fixed from the development report."""
    depth: int = 2               # depth of the encoder tree
    d_min: float = 0.1           # degraded periods used by the latent classes
    n_perm: int = 999            # permutations of the validation test
    gate_alpha: float = 0.05     # a rule is used only if it passes a cross-fitted test on training
    gate_perm: int = 199         # permutations of that training-time test
    alpha: float = 0.05          # level of each permutation test
    q: float = 0.05              # Benjamini-Hochberg rate over the public-benchmark pairs
    snr: float = 0.5             # controlled experiment used for the power criterion (E2)
    power_min: float = 0.5       # E2: minimum rejection rate with beta = 3
    delta: float = 1.0           # P1: non-inferiority margin (cycles)
    cmapss_subsets: List[str] = field(default_factory=lambda: ["FD002", "FD004"])


@dataclass
class RobustnessCfg:
    """Robustness analyses: real-noise experiments and acceptance criteria."""
    betas: List[float] = field(default_factory=lambda: [0.0, 3.0])
    n_channels: int = 4          # real signals whose residuals give the noise
    snr: float = 0.5             # R2 uses c = snr
    power_min: float = 0.5       # R2: minimum rejection rate with beta = 3 (provisional)


@dataclass
class CalibrationCfg:
    """Null simulation of the external test (scripts/calibration.sh).

    The two-stage rules of the first seed are kept fixed and the test engines
    keep their order of periods. Every signal is replaced by slope * D plus
    noise, with the same slope in both groups, so every rejection is false."""
    replicates: int = 500        # simulated test fleets per noise scenario
    slope: float = 0.5           # common slope in both groups
    rho: float = 0.6             # lag-one correlation of the flight multiplier
    seed: int = 803751           # base seed of the noise and of the permutations


@dataclass
class StudyConfig:
    name: str = "study"
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    bootstrap: int = 1000
    paths: Paths = field(default_factory=Paths)
    ncmapss: NcmapssCfg = field(default_factory=NcmapssCfg)
    cmapss: CmapssCfg = field(default_factory=CmapssCfg)
    controlled: ControlledCfg = field(default_factory=ControlledCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    observability: ObservabilityCfg = field(default_factory=ObservabilityCfg)
    robustness: RobustnessCfg = field(default_factory=RobustnessCfg)
    calibration: CalibrationCfg = field(default_factory=CalibrationCfg)

    @classmethod
    def load(cls, path) -> "StudyConfig":
        raw = yaml.safe_load(open(path, encoding="utf-8")) or {}
        return _build(cls, raw)

    def dir(self, key: str) -> Path:
        p = Path(self.paths.root).expanduser().resolve() / getattr(self.paths, key)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def all_subsets(self) -> List[str]:
        return (list(self.ncmapss.subsets) + list(self.cmapss.subsets)
                + self.controlled.names())


def _build(cls, data):
    kw = {}
    types = {f.name: f.type for f in fields(cls)}
    for k, v in data.items():
        if k not in types:
            raise KeyError(f"unknown config key '{k}' for {cls.__name__}")
        sub = {"Paths": Paths, "NcmapssCfg": NcmapssCfg, "CmapssCfg": CmapssCfg,
               "ControlledCfg": ControlledCfg, "ModelCfg": ModelCfg,
               "ObservabilityCfg": ObservabilityCfg, "RobustnessCfg": RobustnessCfg,
               "CalibrationCfg": CalibrationCfg}.get(str(types[k]))
        kw[k] = _build(sub, v) if sub is not None and isinstance(v, dict) else v
    return cls(**kw)


def is_cmapss(name: str) -> bool:
    """C-MAPSS subset, or controlled experiment on C-MAPSS histories."""
    return name.upper().startswith("FD")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def ncmapss_csv(cfg: StudyConfig, name: str) -> Path:
    n = cfg.ncmapss
    tag = "multi" if n.sampling == "time" else n.sampling
    return cfg.dir("processed") / f"N-CMAPSS_{name}_{tag}{n.n_obs}.csv"


def prepare(cfg: StudyConfig) -> List[str]:
    """Derive the observation tables; returns the list of problems (empty = ok)."""
    problems = []
    src = cfg.dir("data_source")
    for name in cfg.ncmapss.subsets:
        csv = ncmapss_csv(cfg, name)
        if csv.exists():
            continue
        h5 = sorted(src.glob(f"N-CMAPSS_{name}*.h5"))
        if not h5:
            problems.append(f"{name}: no N-CMAPSS_{name}*.h5 in {src}")
            continue
        print(f"[data] {h5[0].name} -> {csv.name}", flush=True)
        ncmapss.preprocess_h5(h5[0], csv, mode="multi", n_obs=cfg.ncmapss.n_obs,
                              airborne_frac=cfg.ncmapss.airborne_frac,
                              order_by="TRA" if cfg.ncmapss.sampling == "power" else "time")
    cdir = cfg.dir("cmapss")
    for name in cfg.cmapss.subsets:
        if not (cdir / f"train_{name}.txt").exists():
            problems.append(f"{name}: no train_{name}.txt in {cdir}")
    return problems


def load_units(cfg: StudyConfig, name: str) -> List[Unit]:
    import pandas as pd
    if controlled.is_controlled(name):
        import zlib
        base, beta, snr = controlled.parse(name)
        c = cfg.controlled
        units = load_units(cfg, base)
        b = bench(cfg, base)
        return controlled.synthesize(units, b.op_vars, beta, snr, c.n_channels,
                                     seed=zlib.crc32(name.encode()),
                                     sens_var="op1" if is_cmapss(base) else "TRA")
    if is_cmapss(name):
        c = cfg.cmapss
        df = cmapss.load_subset(cfg.dir("cmapss"), name, rul_max=c.rul_cap, seed=0)
        return build_units(df, c.op_vars, c.signals, known_col="Fc")
    n = cfg.ncmapss
    df = pd.read_csv(ncmapss_csv(cfg, name))
    return build_units(df, n.op_vars, n.signals)


def split(cfg: StudyConfig, name: str, units: List[Unit]):
    """Training and test units, by unit order (fixed before any experiment)."""
    if is_cmapss(name):
        tr, rest = units[:cfg.cmapss.n_train], units[cfg.cmapss.n_train:]
        if len(rest) > cfg.cmapss.max_test:
            idx = np.unique(np.linspace(0, len(rest) - 1, cfg.cmapss.max_test).round().astype(int))
            rest = [rest[i] for i in idx]
        return tr, rest
    return units[:cfg.ncmapss.n_train], units[cfg.ncmapss.n_train:]


def bench(cfg: StudyConfig, name: str):
    return cfg.cmapss if is_cmapss(name) else cfg.ncmapss
