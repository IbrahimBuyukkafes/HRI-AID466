"""Rule-based adaptation policy (proposal Sec. 5.2 and 5.4).

Pure logic: no camera, no pygame, no clock of its own. The caller passes the time
`t` (seconds, any monotonic clock, e.g. the session clock of the logger).

Call update(score, t) once per NEW perception window (1 s of data); never for a
tick without a new window, so a stale score cannot grow the counter:
  * score NaN (no valid face second)  -> the low-run counter neither grows nor resets
  * score <  threshold                -> low_run_s += tick_s
  * score >= threshold                -> low_run_s = 0
  * low_run_s >= low_duration_s       -> disengaged_flag = True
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
Only an adaptation actually applied in B resets the counter and the flag, so the
next adaptation needs a new low_duration_s run. Otherwise (no adaptation, e.g. the
cooldown blocked it) the flag is carried to the next boundary only if the person is
still below the threshold (low_run_s > 0); if they recovered, it is cleared.
The first segment of a block is always the default strategy (start_block returns it).
"""

from __future__ import annotations

import math
import random

CONDITIONS = ("A", "B", "C")


class AdaptationPolicy:
    def __init__(self, threshold: float, low_duration_s: float, cooldown_s: float,
                 default_strategy: str, alt_strategies: list[str], random_switches: int = 0,
                 tick_s: float = 1.0, rng: random.Random | None = None):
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
        self.last_adaptation_t: float | None = None
        self.last_alt: str | None = None
        self.last_reason = ""            # why the last decision was made (for the log)
        self._alt_idx = 0                # rotation position in alt_strategies
        self._segment_idx = 0            # 0-based index of the segment now playing
        self._n_segments = 0
        self._random_at: set[int] = set()

    @classmethod
    def from_config(cls, cfg: dict, rng: random.Random | None = None) -> "AdaptationPolicy":
        p = cfg["policy"]
        if rng is None and p.get("random_seed") is not None:
            rng = random.Random(p["random_seed"])
        return cls(p["threshold"], p["low_duration_s"], p["cooldown_s"], p["default_strategy"],
                   p["alt_strategies"], p.get("random_switches", 0), p.get("tick_s", 1.0), rng)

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
        if score < self.threshold:
            self.low_run_s += self.tick_s
        else:
            self.low_run_s = 0.0
        if not self.disengaged_flag and self.low_run_s >= self.low_duration_s - 1e-9:
            self.disengaged_flag = True
            return True
        return False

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
                strategy, reason = self._next_alt(), "random"
                self.last_adaptation_t = t

        self.last_reason = reason
        if reason == "disengaged":
            self._reset_counter()            # the next adaptation needs a new full run
        elif self.disengaged_flag and self.low_run_s <= 0.0:
            self.disengaged_flag = False     # recovered before the boundary: do not carry
        return strategy

    # --- helpers -----------------------------------------------------------------
    def _next_alt(self) -> str:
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

    def state(self, t: float) -> dict:
        """Numbers for the tick log."""
        return {
            "low_run_s": self.low_run_s,
            "disengaged_flag": int(self.disengaged_flag),
            "cooldown_left_s": self.cooldown_left_s(t),
        }
