r"""Estimate the engagement HMM (perception.hmm) from logged sessions.

    # emissions (means/scales) from LABELLED acted sessions:
    python scripts/fit_hmm.py --supervised "data/scripted/*_ticks.csv"
    # transitions (+ emissions) by EM from NATURAL sessions (pilot / validation / study):
    python scripts/fit_hmm.py "data/validation/*_ticks.csv" "data/study/*_ticks.csv"
    python scripts/fit_hmm.py "data/validation/*_ticks.csv" --fix-emissions
    python scripts/fit_hmm.py --synthetic 6 --supervised          # tooling check only

Each session is replayed with perception.detector = hmm; the evidence logit of every block
second (log(evidence_p / (1 - evidence_p)); missing when there was no face and no away
rule) forms one sequence per block.

Why two modes: in acted sessions the durations are set by the protocol (20-60 s steps),
so they tell nothing about how long real attention lapses last -> use them only for the
emissions (--supervised: what the evidence looks like when engaged / disengaged). The
transition matrix (how sticky the states are) has to come from natural sessions, where
nobody was told what to do; there the labels are unknown, so EM (Baum-Welch with
Student-t emissions, src/analysis/hmm_fit.py) estimates it. --fix-emissions keeps the
config's (or the just-fitted supervised) emissions and learns only the transitions.

Prints the old and new log-likelihood and a YAML block for perception.hmm;
--write-config writes a copy of the config with it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.analysis.detector_eval import labelled  # noqa: E402
from src.analysis.hmm_fit import fit_em, log_likelihood, supervised_emissions  # noqa: E402
from src.analysis.logs import find_logs, load_session  # noqa: E402
from src.analysis.replay import patched, replay  # noqa: E402
from src.perception.hmm import HMMFilter  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_detectors import load_positives  # noqa: E402


def _logit(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--protocol", default=str(ROOT / "protocols" / "acted_v1.yaml"))
    ap.add_argument("--supervised", action="store_true", help="emissions from labelled (--scripted) seconds")
    ap.add_argument("--fix-emissions", action="store_true", help="EM: learn only transitions + initial")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--synthetic", type=int, default=0, metavar="N")
    ap.add_argument("--write-config", default=None, metavar="YAML")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.synthetic:
        from src.analysis.synthetic import write_synthetic_set
        paths = write_synthetic_set(ROOT / "analysis_out" / "synthetic_logs", args.synthetic)
        print("UYARI: SENTETIK veri; parametreler anlamsiz, sadece arac denemesi.")
    else:
        if not args.logs:
            ap.error("log verin (or --synthetic N)")
        paths = find_logs(args.logs, ROOT)
    sessions = [load_session(p) for p in paths]
    c = patched(cfg, {"perception.detector": "hmm"})
    hm = HMMFilter.from_config(c)
    old = {"transition": hm.A.tolist(), "initial": hm.pi.tolist(), "means": hm.mu.tolist(),
           "scales": hm.sigma.tolist(), "df": hm.df}

    seqs, lab_rows = [], []
    for s in sessions:
        r = replay(s, c)
        if r.mode != "full":
            print(f"  {s.pid}: ham sinyal yok, atlandi")
            continue
        by_block: dict = {}
        for x in r.seconds:
            by_block.setdefault(x["block"], []).append(_logit(x.get("evidence_p")))
        seqs.extend(by_block.values())
        lab_rows.extend(r.seconds)
    if not seqs:
        print("Sekans yok.")
        return 1
    print(f"{len(seqs)} blok, {sum(len(q) for q in seqs)} saniye")
    new = dict(old)

    if args.supervised:
        positives = load_positives(Path(args.protocol))
        lab = labelled(lab_rows, positives)
        e = [_logit(x.get("evidence_p")) for x in lab if x["y"] == 0]
        d = [_logit(x.get("evidence_p")) for x in lab if x["y"] == 1]
        if not e or not d:
            print("Etiketli saniye yok (--scripted loglari mi?).")
            return 1
        mu, sd = supervised_emissions(e, d)
        new.update(means=mu, scales=sd)
        print(f"Denetimli emisyonlar: ilgili {mu[0]:+.2f} (sd {sd[0]:.2f}), kopmus {mu[2]:+.2f} (sd {sd[2]:.2f}) "
              f"[{len(e)} / {len(d)} sn]")
        print("Gecis matrisi canlandirma verisinden ogrenilmez (sureler protokolden geliyor).")
    else:
        fit = fit_em(seqs, old["transition"], old["initial"], old["means"], old["scales"], old["df"],
                     n_iter=args.iters, fix_emissions=args.fix_emissions)
        new.update({k: fit[k] for k in ("transition", "initial", "means", "scales")})
        print(f"EM: {len(fit['history'])} iterasyon")

    ll_old = log_likelihood(seqs, old["transition"], old["initial"], old["means"], old["scales"], old["df"])
    ll_new = log_likelihood(seqs, new["transition"], new["initial"], new["means"], new["scales"], new["df"])
    n = sum(1 for q in seqs for x in q if x is not None)
    print(f"Log-olabilirlik / saniye: eski {ll_old / n:.3f} -> yeni {ll_new / n:.3f}")
    A = np.array(new["transition"])
    print("Ortalama kalis suresi (sn): " + ", ".join(
        f"{s} {1 / max(1e-9, 1 - A[i, i]):.0f}" for i, s in enumerate(("ilgili", "kayiyor", "kopmus"))))
    rnd = lambda v: [round(float(x), 4) for x in v]   # noqa: E731
    snippet = {"transition": [rnd(row) for row in new["transition"]], "initial": rnd(new["initial"]),
               "means": rnd(new["means"]), "scales": rnd(new["scales"]), "df": new["df"],
               "forecast_s": hm.forecast_s}
    print("\nconfig/default.yaml -> perception.hmm altina:\n")
    print(yaml.safe_dump(snippet, sort_keys=False, default_flow_style=None))
    if args.write_config:
        out = patched(cfg, {f"perception.hmm.{k}": v for k, v in snippet.items()})
        Path(args.write_config).write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Yazildi: {args.write_config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
