"""Rule-based adaptation policy (proposal Sec. 5.2 and 5.4).

Pure logic: no camera, no pygame, no clock of its own. The caller passes the time
`t` (seconds, any monotonic clock, e.g. the session clock of the logger).

Call update(score, t) once per NEW perception window (1 s of data); never for a
tick without a new window, so a stale score cannot grow the counter:
  * score NaN (no valid face second)  -> the low-run counter neither grows nor resets
  * score <  threshold                -> low_run_s += tick_s
  * score >= threshold                -> counter "leaky" (default): low_run_s -= tick_s (not below 0)
                                         counter "reset" (old):     low_run_s = 0
  * a score below the threshold that brings low_run_s to >= low_duration_s
                                      -> disengaged_flag = True
With the leaky counter one good second in a long low run no longer starts the count
from zero (7 low + 1 high + 2 low = 8 -> flag), while a long high period still brings
it back to 0. The leaky counter is capped at low_duration_s (a bucket of that size), so
a very long low period does not build up a memory that would outlast the recovery.
With the reset counter (old) low_run_s is the current unbroken run.
The counter is NOT reset at segment boundaries: a low run that crosses a boundary
keeps counting.

At each segment boundary call decide_next_strategy(t); it returns the strategy for
the next segment:
  * A (fixed):    always the default strategy (the flag is still kept for the log)
  * B (adaptive): flag set and no adaptation in the last cooldown_s seconds
                  -> next alternative strategy (rotating, so never the same one twice
                  in a row), otherwise the default
  * C (random):   at `random_switches` boundaries chosen at random at the start of
                  the block -> next alternative, otherwise the default
    C (yoked, c_mode "yoked", set_yoked_plan): replays the adaptations of another
                  participant's B block: the same segments get the same strategies
                  (reason "yoked"), whatever this participant's engagement. This is the
                  control for regression to the mean: a low score tends to rise again
                  anyway, so B's after-adaptation rise is compared with C's.
Only an adaptation actually applied in B resets the counter and the flag, so the
next adaptation needs a new low_duration_s run. Otherwise (no adaptation, e.g. the
cooldown blocked it) the flag is carried to the next boundary only if the person is
still below the threshold (the last valid score was below it); if they recovered,
it is cleared (with the reset counter this is the same as low_run_s > 0).
The first segment of a block is always the default strategy (start_block returns it).
"""

from __future__ import annotations

import math
import random

CONDITIONS = ("A", "B", "C")
C_MODES = ("random", "yoked")
COUNTERS = ("leaky", "reset")
STRATEGY_ORDERS = ("rotate", "random")
THRESHOLD_MODES = ("fixed", "personal")


def personal_threshold(e_mean: float | None, e_sd: float | None, pol: dict) -> tuple[float, str]:
    """Threshold for one participant (config policy.threshold_mode).

    fixed (default): policy.threshold.
    personal: mu_E - threshold_k * sigma_E of the calibration seconds' E, clipped to
              [threshold_min, threshold_max]. Falls back to the fixed threshold
              ("fixed_fallback") if the calibration gave no E distribution (e.g. mock).
    Returns (threshold, source) with source fixed / personal / fixed_fallback."""
    mode = pol.get("threshold_mode", "fixed")
    if mode not in THRESHOLD_MODES:
        raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}, got {mode!r}")
    fixed = float(pol["threshold"])
    if mode == "fixed":
        return fixed, "fixed"
    if e_mean is None or e_sd is None or math.isnan(e_mean) or math.isnan(e_sd):
        return fixed, "fixed_fallback"
    thr = e_mean - float(pol.get("threshold_k", 2.0)) * e_sd
    return (min(float(pol.get("threshold_max", 0.55)), max(float(pol.get("threshold_min", 0.30)), thr)),
            "personal")


class AdaptationPolicy:
    def __init__(self, threshold: float, low_duration_s: float, cooldown_s: float,
                 default_strategy: str, alt_strategies: list[str], random_switches: int = 0,
                 tick_s: float = 1.0, rng: random.Random | None = None, counter: str = "reset",
                 strategy_order: str = "rotate"):
        if counter not in COUNTERS:
            raise ValueError(f"counter must be one of {COUNTERS}, got {counter!r}")
        self.counter = counter
        if strategy_order not in STRATEGY_ORDERS:
            raise ValueError(f"strategy_order must be one of {STRATEGY_ORDERS}, got {strategy_order!r}")
        # rotate (old): fixed cycle through alt_strategies. random: uniform among the
        # alternatives except the last one used; the probability of the pick is kept in
        # last_propensity and logged, so the effect of each strategy can later be
        # estimated without bias (inverse propensity weighting, analyze_adaptations.py).
        self.strategy_order = strategy_order
        self.last_propensity = float("nan")
        alts = list(alt_strategies)
        if len(alts) < 2:
            raise ValueError("alt_strategies needs at least 2 entries (no strategy twice in a row)")
        if len(set(alts)) != len(alts):
            raise ValueError(f"alt_strategies has duplicates: {alts}")
        if default_strategy in alts:
            raise ValueError(f"default_strategy {default_strategy!r} must not be in alt_strategies")
        self.threshold = float(threshold)
        self.low_duration_s = float(low_duration_s)
        self.cooldown_s = float(cooldown_s)
        self.default_strategy = default_strategy
        self.alt_strategies = alts
        self.random_switches = int(random_switches)
        self.tick_s = float(tick_s)
        self.rng = rng or random.Random()

        self.condition: str | None = None
        self.low_run_s = 0.0
        self.disengaged_flag = False
        self._last_low = False           # was the last valid score below the threshold?
        self.last_adaptation_t: float | None = None
        self.last_alt: str | None = None
        self.last_reason = ""            # why the last decision was made (for the log)
        self._alt_idx = 0                # rotation position in alt_strategies
        self._segment_idx = 0            # 0-based index of the segment now playing
        self._n_segments = 0
        self._random_at: set[int] = set()
        self.c_mode = "random"
        self.yoked_plan: dict[int, str] = {}   # segment number (1-based) -> strategy

    def set_yoked_plan(self, plan: dict[int, str]) -> None:
        """C replays these adaptations (segment number 1-based -> strategy)."""
        bad = {k: v for k, v in plan.items() if v not in self.alt_strategies or int(k) < 2}
        if bad:
            raise ValueError(f"yoked plan has invalid entries {bad} (alternatives {self.alt_strategies}, segment >= 2)")
        self.yoked_plan = {int(k): v for k, v in plan.items()}
        self.c_mode = "yoked"

    @classmethod
    def from_config(cls, cfg: dict, rng: random.Random | None = None) -> "AdaptationPolicy":
        p = cfg["policy"]
        if rng is None and p.get("random_seed") is not None:
            rng = random.Random(p["random_seed"])
        return cls(p["threshold"], p["low_duration_s"], p["cooldown_s"], p["default_strategy"],
                   p["alt_strategies"], p.get("random_switches", 0), p.get("tick_s", 1.0), rng,
                   counter=p.get("counter", "reset"), strategy_order=p.get("strategy_order", "rotate"))

    # --- block ---------------------------------------------------------------
    def start_block(self, condition: str, n_segments: int) -> str:
        """Begin a block; returns the strategy of its first segment (always the default)."""
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
        self.condition = condition
        self._n_segments = int(n_segments)
        self._segment_idx = 0
        self.last_adaptation_t = None
        self.last_alt = None
        self._reset_counter()
        self.last_reason = "block_start"
        # C: boundaries are numbered by the segment they start (1 .. n_segments-1)
        boundaries = list(range(1, self._n_segments))
        if condition == "C" and self.c_mode == "yoked":
            self._random_at = {s - 1 for s in self.yoked_plan if s - 1 in boundaries}
        else:
            k = min(self.random_switches, len(boundaries)) if condition == "C" else 0
            self._random_at = set(self.rng.sample(boundaries, k))
        return self.default_strategy

    @property
    def random_boundaries(self) -> list[int]:
        """Condition C: indices (0-based) of the segments that will use an alternative."""
        return sorted(self._random_at)

    # --- per tick ------------------------------------------------------------
    def update(self, score: float | None, t: float) -> bool:
        """Feed one tick. Returns True only on the tick where the flag turns on."""
        if score is None or math.isnan(score):
            return False
        self._last_low = score < self.threshold
        if self._last_low:
            self.low_run_s += self.tick_s
            if self.counter == "leaky":
                self.low_run_s = min(self.low_run_s, self.low_duration_s)
        elif self.counter == "leaky":
            self.low_run_s = max(0.0, self.low_run_s - self.tick_s)
        else:
            self.low_run_s = 0.0
        if self._last_low and not self.disengaged_flag and self.low_run_s >= self.low_duration_s - 1e-9:
            self.disengaged_flag = True
            return True
        return False

    def set_threshold(self, threshold: float) -> None:
        """Per-participant threshold (personal_threshold), set after the calibration."""
        self.threshold = float(threshold)

    def cooldown_left_s(self, t: float) -> float:
        if self.last_adaptation_t is None:
            return 0.0
        return max(0.0, self.cooldown_s - (t - self.last_adaptation_t))

    # --- per segment boundary --------------------------------------------------
    def decide_next_strategy(self, t: float) -> str:
        """Strategy for the next segment (see the module docstring for the flag/counter rules)."""
        if self.condition is None:
            raise RuntimeError("call start_block() first")
        self._segment_idx += 1
        strategy, reason = self.default_strategy, "none"

        if self.condition == "A":
            reason = "fixed"
        elif self.condition == "B":
            if self.disengaged_flag:
                if self.cooldown_left_s(t) <= 0.0:
                    strategy, reason = self._next_alt(), "disengaged"
                    self.last_adaptation_t = t
                else:
                    reason = "cooldown"
        else:  # C
            if self._segment_idx in self._random_at:
                if self.c_mode == "yoked":
                    strategy, reason = self.yoked_plan[self._segment_idx + 1], "yoked"
                    self.last_alt = strategy
                    self.last_propensity = 1.0
                else:
                    strategy, reason = self._next_alt(), "random"
                self.last_adaptation_t = t

        self.last_reason = reason
        if reason == "disengaged":
            self._reset_counter()            # the next adaptation needs a new full run
        elif self.disengaged_flag and not self._last_low:
            self.disengaged_flag = False     # recovered before the boundary: do not carry
        return strategy

    # --- helpers -----------------------------------------------------------------
    def _next_alt(self) -> str:
        if self.strategy_order == "random":
            choices = [a for a in self.alt_strategies if a != self.last_alt]
            s = self.rng.choice(choices)
            self.last_propensity = 1.0 / len(choices)
            self.last_alt = s
            return s
        self.last_propensity = 1.0
        s = self.alt_strategies[self._alt_idx % len(self.alt_strategies)]
        if s == self.last_alt:  # cannot happen with >= 2 entries; kept as a guard
            self._alt_idx += 1
            s = self.alt_strategies[self._alt_idx % len(self.alt_strategies)]
        self._alt_idx += 1
        self.last_alt = s
        return s

    def _reset_counter(self) -> None:
        self.low_run_s = 0.0
        self.disengaged_flag = False
        self._last_low = False

    def state(self, t: float) -> dict:
        """Numbers for the tick log."""
        return {
            "low_run_s": self.low_run_s,
            "disengaged_flag": int(self.disengaged_flag),
            "cooldown_left_s": self.cooldown_left_s(t),
        }
