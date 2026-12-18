"""Command-line interface.

    python -m opctx prepare   --config configs/study.yaml   # observation tables
    python -m opctx tasks     --config configs/study.yaml   # "subset seed" lines
    python -m opctx obsfit    --config configs/study.yaml --subset FD002 --seed 0
    python -m opctx obsdev    --config configs/study.yaml   # results/obs/DEVELOPMENT.md
    python -m opctx obseval   --config configs/study.yaml --subset FD002 --seed 0
    python -m opctx obstest   --config configs/study.yaml   # results/obs/TEST.md
    python -m opctx robtasks  --config configs/study.yaml
    python -m opctx robfit    --config configs/study.yaml --subset FD002 --seed 0
    python -m opctx robdev    --config configs/study.yaml   # results/rob/DEVELOPMENT.md
    python -m opctx robeval   --config configs/study.yaml --subset FD002 --seed 0
    python -m opctx robtest   --config configs/study.yaml   # results/rob/TEST.md
    python -m opctx calfit    --config configs/study.yaml --subset FD002
    python -m opctx caltest   --config configs/study.yaml   # results/calibration/REPORT.md

``obsfit``, ``obsdev``, ``robfit`` and ``robdev`` use only the
training units. ``obseval``, ``obstest``, ``robeval`` and ``robtest`` read the
test units; they are run once the acceptance criteria are fixed. ``calfit`` and
``caltest`` run a null simulation of the external test on the test
histories (``opctx/calibration.py``); they need ``results/obs/fits`` and, for the
comparison with the observed p-values, ``results/obs/test``.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import study as S


def cmd_prepare(a):
    cfg = S.StudyConfig.load(a.config)
    problems = S.prepare(cfg)
    if problems:
        print("[data] missing files:\n  " + "\n  ".join(problems))
        print(f"[data] place the N-CMAPSS .h5 files in {cfg.dir('data_source')} and the "
              f"C-MAPSS train_FD00x.txt files in {cfg.dir('cmapss')}, then run again.")
        sys.exit(1)
    print("[data] preparation complete")


def cmd_tasks(a):
    cfg = S.StudyConfig.load(a.config)
    for seed in cfg.seeds:
        for name in cfg.all_subsets():
            print(f"{name} {seed}")


def cmd_obsfit(a):
    from . import obsstudy as OS
    cfg = S.StudyConfig.load(a.config)
    if a.skip_existing and OS.obs_path(cfg, a.subset, a.seed).exists():
        return
    OS.save_fit(cfg, a.subset, a.seed, OS.obs_fit(cfg, a.subset, a.seed))
    print(f"[obsfit] {a.subset} seed {a.seed}", flush=True)


def cmd_obseval(a):
    from . import obsstudy as OS
    cfg = S.StudyConfig.load(a.config)
    out = OS.obs_evaluate(cfg, a.subset, a.seed, OS.load_fit(cfg, a.subset, a.seed))
    OS.obs_path(cfg, a.subset, a.seed, kind="test", ext="json").write_text(
        json.dumps(out, indent=1, default=float))
    print(f"[obseval] {a.subset} seed {a.seed}", flush=True)


def cmd_obsdev(a):
    from . import obsstudy as OS
    print(OS.dev_report(S.StudyConfig.load(a.config)).read_text(encoding="utf-8"))


def cmd_obstest(a):
    from . import obsstudy as OS
    print(OS.test_report(S.StudyConfig.load(a.config)).read_text(encoding="utf-8"))


def cmd_robtasks(a):
    from . import robstudy as RS
    for n, seed in RS.tasks(S.StudyConfig.load(a.config)):
        print(f"{n} {seed}")


def cmd_robfit(a):
    from . import robstudy as RS
    cfg = S.StudyConfig.load(a.config)
    if a.skip_existing and RS.rob_path(cfg, a.subset, a.seed).exists():
        return
    RS.save_fit(cfg, a.subset, a.seed, RS.rob_fit(cfg, a.subset, a.seed))
    print(f"[robfit] {a.subset} seed {a.seed}", flush=True)


def cmd_robeval(a):
    from . import robstudy as RS
    cfg = S.StudyConfig.load(a.config)
    out = RS.rob_evaluate(cfg, a.subset, a.seed, RS.load_fit(cfg, a.subset, a.seed))
    RS.rob_path(cfg, a.subset, a.seed, kind="test", ext="json").write_text(
        json.dumps(out, indent=1, default=float))
    print(f"[robeval] {a.subset} seed {a.seed}", flush=True)


def cmd_robdev(a):
    from . import robstudy as RS
    print(RS.dev_report(S.StudyConfig.load(a.config)).read_text(encoding="utf-8"))


def cmd_robtest(a):
    from . import robstudy as RS
    print(RS.test_report(S.StudyConfig.load(a.config)).read_text(encoding="utf-8"))


def cmd_calfit(a):
    from . import calibration as CAL
    cfg = S.StudyConfig.load(a.config)
    if a.skip_existing and CAL.cal_path(cfg, a.subset).exists():
        return
    CAL.save(cfg, a.subset, CAL.run(cfg, a.subset))
    print(f"[calfit] {a.subset}", flush=True)


def cmd_caltasks(a):
    from . import robstudy as RS
    for n in RS.real_names(S.StudyConfig.load(a.config)):
        print(n)


def cmd_caltest(a):
    from . import calibration as CAL
    print(CAL.report(S.StudyConfig.load(a.config)).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opctx")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("tasks", cmd_tasks),
                     ("obsdev", cmd_obsdev), ("obstest", cmd_obstest),
                     ("robtasks", cmd_robtasks), ("robdev", cmd_robdev), ("robtest", cmd_robtest),
                     ("caltasks", cmd_caltasks), ("caltest", cmd_caltest)):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/study.yaml")
        p.set_defaults(func=fn)
    for name, fn in (("obsfit", cmd_obsfit), ("obseval", cmd_obseval),
                     ("robfit", cmd_robfit), ("robeval", cmd_robeval)):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/study.yaml")
        p.add_argument("--subset", required=True)
        p.add_argument("--seed", type=int, required=True)
        if name in ("obsfit", "robfit"):
            p.add_argument("--skip-existing", action="store_true")
        p.set_defaults(func=fn)
    p = sub.add_parser("calfit")
    p.add_argument("--config", default="configs/study.yaml")
    p.add_argument("--subset", required=True)
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=cmd_calfit)
    a = ap.parse_args(argv)
    np.seterr(all="ignore")
    a.func(a)


if __name__ == "__main__":
    main()
