r"""Study session: calibration -> block 1 -> questionnaire break -> block 2 -> thanks.

    python scripts/run_session.py --participant P01 --sequence 1 [--mock] [--static]
                                  [--content content/topics_test.json]

Sequences (config session.sequences, proposal Sec. 5.4):
    1: K1-A / K2-B    2: K1-B / K2-A    3: K2-A / K1-B    4: K2-B / K1-A
    A = fixed (always the default strategy), B = adaptive (src/adaptation/policy.py)

Threads:
  * main thread: pygame (window, keyboard, robot audio/animation, segment boundaries;
    when a segment ends, decide_next_strategy() picks the strategy of the next one)
  * perception thread (src/perception/runner.py, or mock.py): camera -> 1 s windows
  * tick thread: waits for each new perception window, feeds it to the policy
    (blocks only) and writes one row to data/<ID>_ticks.csv. If no window arrives
    within session.tick_timeout_s, it writes a stale row (fresh = 0) and does NOT
    feed the policy. Because ticks do not run in the main loop, a frozen main loop
    (e.g. while the window is dragged on Windows) no longer delays or merges ticks.
Events go to data/<ID>_events.csv. The policy and the session state are shared
under one lock.

Options:
  --mock     no camera: hold the DOWN arrow for a low score (0.2), release for high (0.8);
             hold the LEFT arrow for an "away" second (no face: E = 0, away = 1);
             short calibration (config session.mock).
  --static   static robot image (assets/robot_static.png, drawn once) + audio, no animation,
             no expressions, no gaze following (and no expression_start events).
  --content  narration file (default config session.content). A file with "label": "test"
             (content/topics_test.json) is logged as content=test in session_start; its
             "topic_keys" replace config session.topics.
  --quit-after S   for smoke tests: behave as if ESC was pressed after S seconds.
  --config PATH    another config file (default config/default.yaml), e.g. for tests.
  --yoked-from data/<ID>_events.csv
             yoked control (condition C, policy.c_mode yoked): the B blocks of the chosen
             sequence run as C and replay the adaptations of <ID>'s B block (same segment
             numbers, same strategies), regardless of this participant's engagement.
             Logged in session_start (yoked_from) and block_start (yoked=seg:strategy-...).
  --validation     detector validation session (proposal Sec. 5.6, Claim 0): after every
             segment the robot stays silent and the screen asks "Bu bölümde ne kadar
             sıkıldınız? 1 (hiç) - 5 (çok)"; keys 1-5 answer (event boredom_rating with
             segment, value and response time). Meanwhile ticks are logged with
             phase = rating and the policy is not fed; afterwards the smoothing is reset
             and only windows that end after the rating feed the policy. Observer key G
             (during a segment): event observer_bored at the moment of the press; at the
             segment end observer_label value = 0/1 for that segment. Works with any
             sequence (A or B blocks).

Robot (config robot): facial expressions bound to the TEXT (src/robot/markup.py) and
logged as expression_start events (type, segment, strategy, word); the eyes follow the
participant's face (robot.gaze_follow; straight ahead with --mock or without a face).
Both follow the same rules in conditions A and B.

Audio start-up (stutter fix): the perception runner reports `ready` only after
perception.warmup_frames frames went through the model, the intro's lip-sync data is
decoded before the session, and the mixer uses a larger buffer (session.audio_buffer).

--scripted PROTOCOL.yaml (acted sessions for the detector, docs/DETECTOR.md): one block
in condition A (no adaptation, no questionnaires) while timed instructions are shown on
top of the screen ("look at your phone", ...). Every tick gets the step's label
(label, label_transition); events script_step_start / script_end. Logs go to
data/scripted/. The robot keeps narrating (the topic restarts if it ends first).

Robot context (all modes): every frame the main loop derives the robot's context from
the text-bound cues (controller.active_expression): question_window (the pause after a
question and perception.context_tail_s afterwards), post_event (perception.post_event_s
after a curious/surprised cue), speaking, idle. It is logged in every tick and, with
perception.detector hmm, changes the evidence weights (src/perception/evidence.py).

Keys:  ESC = abort safely (logged as aborted)   P = pause / resume (during the blocks)
       SPACE = continue after the questionnaire screen
       --validation only: 1-5 = boredom rating, G = observer "looks bored" mark
       On a calibration warning: R = recalibrate, SPACE = continue anyway.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.adaptation.policy import AdaptationPolicy, personal_threshold  # noqa: E402
from src.datalog.session_logger import (  # noqa: E402
    RAW_SIGNALS, SessionLogger, detail, log_paths, logs_exist,
)

from src import questionnaires as forms

NAN = float("nan")
TEXT_COLOR = (225, 232, 240)
DIM_COLOR = (148, 163, 184)
WARN_COLOR = (250, 204, 21)
READY_TIMEOUT_S = 60.0   # camera + model must come up within this time


# detector internals copied from the perception window into the tick row
DETECTOR_COLS = ("instant_rule", "evidence_p", "p_engaged", "p_drifting", "p_disengaged", "forecast_p")


def load_protocol(path: str | Path) -> dict:
    """Acted protocol: {transition_s, steps: [{dur, label, positive, text}]} with t0/t1 added."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps, t = [], 0.0
    for i, st in enumerate(data.get("steps") or []):
        for k in ("dur", "label", "positive", "text"):
            if k not in st:
                raise SystemExit(f"{path.name}: step {i + 1} has no {k!r}")
        steps.append(dict(st, positive=int(st["positive"]), dur=float(st["dur"]), t0=t, t1=t + float(st["dur"])))
        t += float(st["dur"])
    if not steps:
        raise SystemExit(f"{path.name}: no steps")
    return {"name": path.stem, "transition_s": float(data.get("transition_s", 3.0)), "steps": steps}


class Abort(Exception):
    """ESC / window closed / --quit-after."""


DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def config_path(argv: list[str]) -> Path:
    """--config PATH / --config=PATH from the command line (read before the other options,
    which take their defaults from the config)."""
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if a.startswith("--config="):
            return Path(a.split("=", 1)[1])
    return DEFAULT_CONFIG


def load_config(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def yoked_plan(events_path: str | Path) -> tuple[str, str, dict[int, str]]:
    """(source participant, topic, {segment number: strategy}) of the B block in a log."""
    from src.datalog.session_logger import parse_detail
    p = Path(events_path)
    if not p.name.endswith("_events.csv"):
        p = Path(str(p) + "_events.csv") if not str(p).endswith(".csv") else p
    if not p.exists():
        raise SystemExit(f"--yoked-from: dosya yok: {p}")
    import csv
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pid = rows[0]["participant_id"] if rows else p.name.replace("_events.csv", "")
    blocks, cur = [], None
    for r in rows:
        d = parse_detail(r["detail"])
        if r["event"] == "block_start":
            cur = {"cond": d.get("condition"), "topic": d.get("topic", "?"), "plan": {}}
            blocks.append(cur)
        elif r["event"] in ("block_end", "aborted"):
            cur = None
        elif r["event"] == "adaptation_triggered" and cur is not None:
            cur["plan"][int(d["segment"])] = d["strategy"]
    b_blocks = [b for b in blocks if b["cond"] == "B"]
    if len(b_blocks) != 1:
        raise SystemExit(f"--yoked-from: {p.name} icinde tam bir B blogu olmali ({len(b_blocks)} bulundu)")
    return pid, b_blocks[0]["topic"], b_blocks[0]["plan"]


def settings_detail(cfg: dict, static: bool = False) -> str:
    """The algorithm settings of this session, logged as the `settings` event (so the log
    check and replay know which variant ran even if the config changes later)."""
    p, pol = cfg["perception"], cfg["policy"]
    return detail(
        counter=pol.get("counter", "reset"), smoothing=p.get("smoothing", "moving_average"),
        ewma_tau_s=p.get("ewma_tau_s", 4), smoothing_sec=p.get("smoothing_sec", 8),
        face_lost=int(bool(p.get("face_lost_as_disengaged", False))), face_lost_min_s=p.get("face_lost_min_s", 2),
        baseline_stat=p.get("baseline_stat", "mean"), iris_ratio=p.get("iris_ratio", "x_only"),
        fidget_mode=p.get("fidget_mode", "legacy"), gaze_model=p.get("gaze_model", "legacy"),
        k_h=p.get("gaze_k_h", 70), k_v=p.get("gaze_k_v", 60), eyes=p.get("eyes_feature", "perclos"),
        thr_mode=pol.get("threshold_mode", "fixed"),
        expressions=int(bool(cfg.get("robot", {}).get("expressions", True)) and not static),
        mouth="static" if static else cfg.get("robot", {}).get("mouth", "visemes"),
        gaze_follow=int(bool(cfg.get("robot", {}).get("gaze_follow", True)) and not static),
        scored_aus="-".join(cfg.get("scored_aus") or []) if cfg.get("scored_aus") is not None else "all",
        detector=p.get("detector", "rule"), strategy_order=pol.get("strategy_order", "rotate"))


def parse_args(cfg: dict) -> argparse.Namespace:
    seqs = sorted(int(k) for k in cfg["session"]["sequences"])
    ap = argparse.ArgumentParser(description="Run one study session.")
    ap.add_argument("--participant", required=True, help="participant ID, e.g. P01")
    ap.add_argument("--sequence", required=True, type=int, choices=seqs, help="counterbalancing sequence")
    ap.add_argument("--mock", action="store_true", help="no camera; DOWN arrow = low score")
    ap.add_argument("--static", action="store_true", help="static robot image + audio, no animation")
    ap.add_argument("--content", default=cfg["session"]["content"],
                    help="narration content file (default: %(default)s)")
    ap.add_argument("--quit-after", type=float, default=None, metavar="S",
                    help="abort automatically after S seconds (smoke test)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="config file (default: %(default)s)")
    ap.add_argument("--yoked-from", default=None, metavar="EVENTS_CSV",
                    help="yoked control: B blocks run as C, replaying this log's B adaptations")
    ap.add_argument("--validation", action="store_true",
                    help="detector validation: boredom rating 1-5 after every segment, observer key G")
    ap.add_argument("--fullscreen", action="store_true", help="fullscreen participant display")
    ap.add_argument("--dashboard", action="store_true", help="visible monitoring panel: demonstration/internal testing only")
    ap.add_argument("--scripted", default=None, metavar="PROTOCOL_YAML",
                    help="acted session: timed instructions + per-second labels (detector development)")
    return ap.parse_args()


def load_content(path_arg: str, cfg: dict) -> tuple[Path, str, dict]:
    """(path, label, topic_keys). label: the file's "label" (e.g. test) or "main"."""
    path = Path(path_arg)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"content file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return path, data.get("label", "main"), data.get("topic_keys") or cfg["session"]["topics"]


def check_content(cfg: dict, content_path: Path, blocks: list[tuple[str, str, str]]) -> None:
    """Every strategy of the policy must exist (text and audio) for every segment used."""
    from src.robot.narration import NarrationManager, audio_filename
    from src.robot.settings import AUDIO_DIR
    nm = NarrationManager(content_path)
    p = cfg["policy"]
    needed = [p["default_strategy"], *p["alt_strategies"]]
    for s in needed:
        if s not in nm.STRATEGIES:
            raise SystemExit(f"config policy: unknown strategy {s!r} (robot knows {nm.STRATEGIES})")
    for _key, _cond, topic in blocks:
        if topic not in nm.topics:
            raise SystemExit(f"{content_path.name}: unknown topic {topic!r} (has {list(nm.topics)})")
        for seg in nm.topics[topic]["segments"]:
            missing = [s for s in needed if s not in seg["variants"]]
            if missing:
                raise SystemExit(f"topic {topic} segment {seg['id']}: missing variants {missing}")
            for s in needed:
                f = audio_filename(nm.topics[topic], seg, s)
                if not (AUDIO_DIR / f).exists():
                    raise SystemExit(f"topic {topic} segment {seg['id']}: missing audio {f}")


class SessionApp:
    def __init__(self, cfg: dict, args: argparse.Namespace, blocks: list[tuple[str, str, str]],
                 content_path: Path, content_label: str):
        import pygame
        from src.robot.controller import RobotController, gaze_from_face
        from src.robot.settings import BACKGROUND_COLOR, FPS, WINDOW_HEIGHT, WINDOW_TITLE, WINDOW_WIDTH

        self.pg = pygame
        self.cfg = cfg
        self.args = args
        self.blocks = blocks
        self.content_label = content_label
        self.sess = cfg["session"]
        self.pol_cfg = cfg["policy"]
        self.tick_timeout_s = float(self.sess["tick_timeout_s"])
        self.data_dir = ROOT / self.sess["data_dir"] / ("scripted" if getattr(args, "scripted", None) else "mock" if args.mock else "validation" if args.validation else "study")
        self.abort_type = Abort
        self.materials = forms.load_materials(ROOT) if not (args.validation or args.scripted) else None
        self.script = load_protocol(args.scripted) if args.scripted else None
        self.script_step = -1
        self._beep = None
        self.bg = BACKGROUND_COLOR
        self.fps = FPS

        # a larger mixer buffer than pygame's default (512): the audio does not drop out
        # while the perception thread is busy
        pygame.mixer.pre_init(buffer=int(self.sess.get("audio_buffer", 2048)))
        pygame.init()
        pygame.mixer.init()
        flags = pygame.FULLSCREEN if (self.sess.get("fullscreen") or args.fullscreen) else 0
        self.screen = pygame.display.set_mode((0, 0) if flags else (WINDOW_WIDTH, WINDOW_HEIGHT), flags)
        pygame.display.set_caption(WINDOW_TITLE)
        self.dashboard = args.dashboard
        self.dashboard_enabled = args.dashboard
        pygame.mouse.set_visible(self.dashboard)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui,arial,dejavusans", 34)
        self.small = pygame.font.SysFont("segoeui,arial,dejavusans", 20)

        self.monitor_font = pygame.font.SysFont("dejavusans", 17, bold=True)
        self.monitor_small = pygame.font.SysFont("dejavusans", 12)

        # the robot draws on a fixed-size stage that is centred on the screen
        self.stage = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        self._background_cache = {}
        self._show("Hazırlanıyor...")
        rob = cfg.get("robot", {})
        self.expressions = bool(rob.get("expressions", True)) and not args.static
        self.gaze_follow = bool(rob.get("gaze_follow", True)) and not args.static and not args.mock
        self.gaze_mirrored = bool(rob.get("gaze_mirrored", False))
        self.gaze_gain = float(rob.get("gaze_gain", 1.0))
        self._gaze_from_face = gaze_from_face
        self.robot = RobotController(self.stage, content_path, expressions=self.expressions,
                                     mouth=rob.get("mouth", "visemes"))
        self.robot.preload_audio(extra=[self.sess["intro_audio"]])
        self.static_img = self._static_image() if args.static else None

        self.policy = AdaptationPolicy.from_config(cfg)
        self.yoked = getattr(args, "yoked", None)       # (source pid, topic, plan) or None
        if self.yoked is not None:
            self.policy.set_yoked_plan(self.yoked[2])
        if args.mock:
            from src.perception.mock import MockPerception
            self.perception = MockPerception.from_config(cfg)
        else:
            from src.perception.runner import PerceptionRunner
            self.perception = PerceptionRunner(cfg)

        self.logger: SessionLogger | None = None
        # shared with the tick thread (guarded by self.lock)
        self.lock = threading.RLock()
        self.phase = "loading"
        self.block_no: int | None = None
        self.condition: str | None = None
        self.topic: str | None = None
        self.block_start_mono = 0.0
        self.feed_from_mono = 0.0     # only windows that end after this feed the policy
        self.validation = bool(args.validation)
        self.observer_marks = 0       # G presses in the current segment (validation)
        self.paused = False
        self.snap = {"segment": None, "strategy": None, "speaking": False, "context": "idle"}   # robot state, set by main thread
        pc = cfg["perception"]
        self.context_tail_s = float(pc.get("context_tail_s", 3.0))
        self.post_event_s = float(pc.get("post_event_s", 2.0))
        self._q_until = 0.0
        self._ev_until = 0.0
        self._last_cue = None
        self.n_adaptations = 0
        self.last_window_id = 0
        self._tick_thread: threading.Thread | None = None
        self._tick_stop = threading.Event()
        self._tick_error: str | None = None
        self.monitor_history = deque(maxlen=180)
        self.monitor_latest = {}
        self.monitor_adaptations = deque(maxlen=3)
        self.start_mono = time.monotonic()

    # --- main flow -----------------------------------------------------------------
    def run(self) -> int:
        status = "completed"
        try:
            if self.materials is not None:
                self._pre_forms()
            self.perception.start()
            self._wait_ready()
            self.logger = SessionLogger(self.args.participant, self.data_dir)
            self.logger.log_event("session_start", detail(
                sequence=self.args.sequence,
                blocks="/".join(f"{k}-{c}" for k, c, _ in self.blocks),
                topics="/".join(t for _, _, t in self.blocks),
                content=self.content_label, validation=int(self.validation),
                yoked_from=self.yoked[0] if self.yoked else "",
                mode="static" if self.args.static else "animated",
                perception="mock" if self.args.mock else "camera",
                threshold=self.pol_cfg["threshold"], low_duration_s=self.pol_cfg["low_duration_s"],
                cooldown_s=self.pol_cfg["cooldown_s"]))
            self.logger.log_event("settings", settings_detail(self.cfg, static=self.args.static))
            self._start_ticks()
            self._calibration()
            for i, (key, cond, topic) in enumerate(self.blocks, start=1):
                if i > 1:
                    self._questionnaire_break()
                self._block(i, key, cond, topic)
                if self.materials is not None:
                    self._post_forms(i, cond, topic)
            self._set_phase("end")
            self._stop_ticks()
            self.logger.log_event("session_end", "status=completed")
            self.logger.close()
            self._thanks()
        except Abort:
            status = "aborted"
            self._log_abort("esc")
        except Exception as e:
            self._log_abort("error:" + type(e).__name__)
            raise
        finally:
            self._stop_ticks()
            self.robot.stop()
            self.perception.stop()
            if self.logger is not None:
                self.logger.close()
            self.pg.quit()
        if self.logger is not None:
            t, e = log_paths(self.args.participant, self.data_dir)
            print(f"Oturum {status}. Loglar: {t}  {e}")
        else:
            print(f"Oturum {status} (log olusturulmadi).")
        return 0 if status == "completed" else 1

    def _log_abort(self, reason: str) -> None:
        self._stop_ticks()
        self.robot.stop()
        if self.logger is not None and not self.logger.closed:
            self.logger.log_event("aborted", detail(phase=self.phase, block=self.block_no or 0, reason=reason))
            self.logger.log_event("session_end", "status=aborted")

    def _set_phase(self, phase: str, block: int | None = None, condition: str | None = None,
                   topic: str | None = None) -> None:
        with self.lock:
            self.phase, self.block_no, self.condition, self.topic = phase, block, condition, topic

    def _wait_ready(self) -> None:
        t0 = time.monotonic()
        while not self.perception.ready:
            self._pump()
            if time.monotonic() - t0 > READY_TIMEOUT_S:
                raise RuntimeError("kamera / model hazir olmadi (zaman asimi)")
            self._show("Kamera açılıyor...")

    def _calibration(self) -> None:
        self._set_phase("calibration")
        first = True
        while True:
            self.perception.start_calibration()
            self.logger.log_event("calibration_start", detail(intro=int(first)))
            if first:
                self.robot.play_audio_file(self.sess["intro_audio"])
            while True:
                dt, _ = self._pump()
                self.robot.update(dt)
                res = self.perception.calibration_result()
                # a short intro: the robot waits silently until the baseline is done;
                # in mock mode the (short) calibration cuts the intro
                if res is not None and (self.args.mock or not self.robot.is_speaking()):
                    break
                self._draw_robot(footer="Lütfen ekrana bakın", progress=self.perception.calibration_progress())
            if self.args.mock:
                self.robot.stop()
            e_mean, e_sd = res.get("e_mean", NAN), res.get("e_sd", NAN)
            thr, thr_src = personal_threshold(e_mean, e_sd, self.pol_cfg)
            with self.lock:
                self.policy.set_threshold(thr)
            self.logger.log_event("calibration_done", detail(
                ok=int(res["ok"]), valid_s=res["n_valid"], total_s=res["n_seconds"],
                e_mean=float(e_mean), e_sd=float(e_sd), threshold=float(thr), threshold_mode=thr_src,
                reference=res["reference"].replace(";", ",")))
            print(f"Kalibrasyon E: ort {e_mean:.3f}, sd {e_sd:.3f} -> esik {thr:.3f} ({thr_src})")
            print("Kalibrasyon:", res["reference"])
            if res["ok"]:
                return
            self.logger.log_event("calibration_insufficient",
                                  detail(valid_s=res["n_valid"], total_s=res["n_seconds"]))
            print(f"UYARI: kalibrasyon yetersiz ({res['n_valid']}/{res['n_seconds']} gecerli saniye).")
            if self._calibration_warning(res) == "continue":
                return
            first = False

    def _calibration_warning(self, res: dict) -> str:
        msg = [("Kalibrasyon yetersiz (deneyci için)", WARN_COLOR),
               (f"{res['n_valid']}/{res['n_seconds']} saniyede yüz yeterince görüldü.", TEXT_COLOR),
               (res["reference"], DIM_COLOR),
               ("Işığı / oturuşu kontrol edin.", TEXT_COLOR),
               ("R = tekrar kalibrasyon    SPACE = yine de devam    ESC = çık", DIM_COLOR)]
        while True:
            _, keys = self._pump()
            if self.pg.K_r in keys:
                return "retry"
            if self.pg.K_SPACE in keys:
                return "continue"
            self._show_lines(msg)

    def _block(self, i: int, key: str, cond: str, topic: str) -> None:
        with self.lock:
            self.robot.select_topic(topic)
            n_seg = self.robot.get_status()["total_segments"]
            strategy = self.policy.start_block(cond, n_seg)
            # fresh moving average for the new block (the calibration is kept); windows
            # that ended before this moment are logged but not fed to the policy (_tick)
            self.perception.reset_smoothing()
            self.block_start_mono = self.feed_from_mono = time.monotonic()
            self._set_phase("block", i, cond, topic)
            self.n_adaptations = 0
            self.monitor_history.clear()
            self.monitor_adaptations.clear()
            self.monitor_latest = {}
            extra = {"random_at": "-".join(str(s + 1) for s in self.policy.random_boundaries)} if cond == "C" else {}
            if cond == "C" and self.yoked is not None:
                src, src_topic, plan = self.yoked
                extra = {"yoked": "-".join(f"{k}:{v}" for k, v in sorted(plan.items())),
                         "yoked_from": src, "yoked_topic": src_topic}
            self.logger.log_event("block_start", detail(block=i, condition=cond, topic=topic, topic_key=key,
                                                        n_segments=n_seg, **extra))
            self._start_segment(strategy)
        while True:
            dt, _ = self._pump()
            if not self.paused:
                self.robot.update(dt)
                if self.robot.is_segment_completed():
                    with self.lock:
                        st = self.robot.get_status()
                        self.logger.log_event("segment_end", detail(segment=st["segment"], strategy=st["strategy"]))
                        self._log_expressions()
                        if self.validation:
                            self.logger.log_event("observer_label", detail(
                                block=i, segment=st["segment"], strategy=st["strategy"],
                                value=int(self.observer_marks > 0), marks=self.observer_marks))
                            self.observer_marks = 0
                    if self.validation:
                        self._rating(i, cond, topic, st)
                    with self.lock:
                        if not self.robot.next_segment():
                            if self.script is None:
                                break
                            self.robot.select_topic(topic)       # scripted: keep narrating
                            self.policy.start_block(cond, self.robot.get_status()["total_segments"])
                        t = self.logger.t_session()
                        flag, run = self.policy.disengaged_flag, self.policy.low_run_s
                        strategy = self.policy.decide_next_strategy(t)
                        if strategy != self.policy.default_strategy:
                            self.n_adaptations += 1
                            self.monitor_adaptations.append((t, self.robot.get_status()["segment"], strategy))
                            self.logger.log_event("adaptation_triggered", detail(
                                segment=self.robot.get_status()["segment"], strategy=strategy,
                                reason=self.policy.last_reason, low_run_s=run,
                                p=self.policy.last_propensity, order=self.policy.strategy_order))
                        self._start_segment(strategy, flag=flag, low_run_s=run)
                else:
                    self._log_expressions()
            self._snapshot()
            if self.script is not None and self._script_tick():
                self.robot.stop()
                break
            self._draw_robot()
        self.logger.log_event("block_end", detail(block=i, condition=cond, n_adaptations=self.n_adaptations))
        self._set_phase("between")

    def _rating(self, block: int, cond: str, topic: str, st: dict) -> None:
        """Validation mode: boredom rating 1-5 after a segment (robot silent, policy not fed)."""
        self._set_phase("rating", block, cond, topic)
        lines = [("Bu bölümde ne kadar sıkıldınız?", TEXT_COLOR),
                 ("1 (hiç)     2     3     4     5 (çok)", TEXT_COLOR),
                 ("Klavyeden 1-5 arasında bir tuşa basın.", DIM_COLOR)]
        shown = time.monotonic()
        value = None
        while value is None:
            _, keys = self._pump()
            value = rating_key(self.pg, keys)
            self._show_lines(lines)
        rt = time.monotonic() - shown
        with self.lock:
            self.logger.log_event("boredom_rating", detail(block=block, condition=cond, segment=st["segment"],
                                                           strategy=st["strategy"], value=value, rt_s=rt))
            # the rating screen is not narration: start the smoothing afresh and feed the
            # policy only with windows that end after the rating (as at a block start)
            self.perception.reset_smoothing()
            self.feed_from_mono = time.monotonic()
            self._set_phase("block", block, cond, topic)

    def _start_segment(self, strategy: str, flag: bool = False, low_run_s: float = 0.0) -> None:
        if not self.robot.play_segment(strategy):
            raise RuntimeError(f"segment could not start (strategy {strategy})")
        self._snapshot()
        self.logger.log_event("segment_start", detail(segment=self.snap["segment"], strategy=strategy,
                                                      reason=self.policy.last_reason,
                                                      flag=int(flag), low_run_s=low_run_s))

    def _form_rows(self, questions, answers, block=0, cond="", topic=""):
        rows, scores = forms.score_block(questions, answers)
        base = dict(participant_id=self.args.participant, sequence=self.args.sequence,
                    mode="mock" if self.args.mock else "camera", block=block, condition=cond, topic=topic)
        forms.write_rows(self.data_dir / f"{self.args.participant}_answers.csv", [dict(base, **r) for r in rows])
        forms.write_rows(self.data_dir / f"{self.args.participant}_scores.csv", [dict(base, measure=k, value=v) for k,v in scores.items()])

    def _pre_forms(self):
        self._set_phase("pre_forms")
        consent = forms.form(self, [dict(id="consent", title="Oturum öncesi", text="Deneyci bilgilendirme ve imzalı onam işlemini tamamladı mı?" if not self.args.mock else "Bu bir kamerasız yazılım testidir. Devam etmek istiyor musunuz?", choices=[(True,"Evet"),(False,"Hayır")])])
        if not consent[0]: raise Abort()
        qs = forms.pre_questions(self.materials)
        answers = forms.form(self, qs)
        values = dict(zip([q["id"] for q in qs],answers))
        if not self.args.mock and (values["age"] < 18 or any(values["familiarity_"+q["topic_id"]] >= q["exclusion_threshold"] for q in self.materials["pre_post_forms"]["topic_familiarity"])):
            print("Katılımcı yaş/aşinalık kriterini karşılamıyor; oturum başlatılmadı.")
            raise Abort()
        self._form_rows(qs, answers)

    def _post_forms(self, block, cond, topic):
        self._set_phase("questionnaire", block, cond, topic)
        self.logger.log_event("questionnaire_start", detail(block=block, condition=cond))
        qs = forms.block_questions(self.materials, topic)
        answers = forms.form(self, qs)
        self._form_rows(qs, answers, block, cond, topic)
        self.logger.log_event("questionnaire_end", detail(block=block, condition=cond))

    def _questionnaire_break(self) -> None:
        self._set_phase("break")
        self.logger.log_event("break_start")
        duration = 0 if self.validation else 5 if self.args.mock else 90
        start = time.monotonic()
        while True:
            _, keys = self._pump()
            remaining = max(0, math.ceil(duration - (time.monotonic()-start)))
            if not remaining and self.pg.K_SPACE in keys: break
            self._show_lines([("Mola", TEXT_COLOR), (f"Kalan süre: {remaining} saniye" if remaining else "Devam etmek için SPACE", DIM_COLOR)])
        self.logger.log_event("break_end")

    def _thanks(self) -> None:
        pg = self.pg
        lines = [("Teşekkürler!", TEXT_COLOR), ("Oturum tamamlandı.", DIM_COLOR),
                 ("(Deneyci: kapatmak için ESC)", DIM_COLOR)]
        while True:
            for ev in pg.event.get():
                if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                    return
            if self._quit_due():
                return
            self.clock.tick(self.fps)
            self._show_lines(lines)

    # --- main thread, per frame ----------------------------------------------------------
    def _quit_due(self) -> bool:
        qa = self.args.quit_after
        return qa is not None and time.monotonic() - self.start_mono >= qa

    def _pump(self) -> tuple[float, set[int]]:
        """Events, keyboard and health checks. Returns (dt, keys pressed)."""
        pg = self.pg
        dt = self.clock.tick(self.fps) / 1000.0
        keys: set[int] = set()
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                raise Abort()
            if ev.type == pg.KEYDOWN:
                if ev.key == pg.K_ESCAPE:
                    raise Abort()
                if ev.key == pg.K_F2 and self.dashboard_enabled:
                    self.dashboard = not self.dashboard
                    pg.mouse.set_visible(self.dashboard)
                if ev.key == pg.K_p and self.phase == "block":
                    self._toggle_pause()
                if ev.key == pg.K_g and self.validation and self.phase == "block" and not self.paused:
                    self._observer_mark()
                keys.add(ev.key)
        if self._quit_due():
            raise Abort()
        if self.args.mock:
            pressed = pg.key.get_pressed()
            self.perception.set_low(pressed[pg.K_DOWN])
            self.perception.set_away(pressed[pg.K_LEFT])
        if self.perception.error:
            raise RuntimeError("algi modulu hatasi: " + self.perception.error)
        if self._tick_error:
            raise RuntimeError("tick thread hatasi: " + self._tick_error)
        self._update_gaze()
        self._snapshot()
        return dt, keys

    def _log_expressions(self) -> None:
        for ev in self.robot.pop_expression_events():
            self.logger.log_event("expression_start", detail(
                type=ev["type"], segment=ev["segment"], strategy=ev["strategy"], word=ev["word"],
                block=self.block_no))

    def _update_gaze(self) -> None:
        pos = self.perception.face_position() if self.gaze_follow else None
        self.robot.set_gaze_target(*self._gaze_from_face(pos, self.gaze_mirrored, self.gaze_gain))

    def _observer_mark(self) -> None:
        with self.lock:
            self.observer_marks += 1
            self.logger.log_event("observer_bored", detail(block=self.block_no, segment=self.snap["segment"],
                                                           strategy=self.snap["strategy"]))

    def _snapshot(self) -> None:
        st = self.robot.get_status()
        ctx = self._robot_context(st["speaking"])
        self.snap = {"segment": st["segment"], "strategy": st["strategy"], "speaking": st["speaking"],
                     "context": ctx}
        self.perception.set_context(ctx)

    def _robot_context(self, speaking: bool) -> str:
        """question_window / post_event / speaking / idle from the text-bound cues."""
        now = time.monotonic()
        cue = self.robot.active_expression() if self.phase in ("block", "rating") else None
        if cue == "listening":
            self._q_until = now + self.context_tail_s
        if cue in ("curious", "surprised") and cue != self._last_cue:
            self._ev_until = now + self.post_event_s
        self._last_cue = cue
        if cue == "listening" or now < self._q_until:
            return "question_window"
        if now < self._ev_until:
            return "post_event"
        return "speaking" if speaking else "idle"

    def _toggle_pause(self) -> None:
        with self.lock:
            self.paused = not self.paused
            if self.paused:
                self.robot.pause()
                self.logger.log_event("paused", detail(block=self.block_no))
            else:
                self.robot.unpause()
                self.logger.log_event("resumed", detail(block=self.block_no))

    # --- scripted (acted) protocol ----------------------------------------------------------
    def _script_label(self, now: float) -> tuple[str, int, bool]:
        """(label, positive 0/1, in transition) at monotonic time `now` of the block."""
        el = now - self.block_start_mono
        for st in self.script["steps"]:
            if el < st["t1"]:
                return st["label"], st["positive"], el - st["t0"] < self.script["transition_s"]
        return "end", 0, True

    def _script_tick(self) -> bool:
        """Advance the protocol; log step changes and beep. True when it is over."""
        el = time.monotonic() - self.block_start_mono
        steps = self.script["steps"]
        idx = next((i for i, st in enumerate(steps) if el < st["t1"]), len(steps))
        if idx != self.script_step:
            self.script_step = idx
            with self.lock:
                if idx < len(steps):
                    st = steps[idx]
                    self.logger.log_event("script_step_start", detail(step=idx + 1, label=st["label"],
                                                                     positive=st["positive"], dur_s=st["dur"]))
                else:
                    self.logger.log_event("script_end", detail(steps=len(steps)))
            self._play_beep()
        return idx >= len(steps)

    def _play_beep(self) -> None:
        try:
            if self._beep is None:
                import numpy as np
                freq, _size, ch = self.pg.mixer.get_init()
                n = int(freq * 0.18)
                wave = (0.25 * 32767 * np.sin(2 * np.pi * 880 * np.arange(n) / freq)).astype(np.int16)
                arr = np.repeat(wave[:, None], ch, axis=1) if ch > 1 else wave
                self._beep = self.pg.sndarray.make_sound(np.ascontiguousarray(arr))
            self._beep.play()
        except Exception:
            pass   # a missing beep must not stop the session

    def _draw_script_overlay(self) -> None:
        el = time.monotonic() - self.block_start_mono
        steps = self.script["steps"]
        idx = next((i for i, st in enumerate(steps) if el < st["t1"]), None)
        if idx is None:
            return
        st = steps[idx]
        available = self._available_width()
        big = self.pg.font.SysFont("segoeui,arial,dejavusans", 44, bold=True)
        txt = big.render(st["text"], True, WARN_COLOR)
        left = max(0, int(st["t1"] - el + 0.999))
        sub = self.small.render(f"{idx + 1}/{len(steps)}  -  {left} sn", True, TEXT_COLOR)
        box_w = min(available - 20, max(txt.get_width(), sub.get_width()) + 40)
        x = (available - box_w) // 2
        self.pg.draw.rect(self.screen, (15, 23, 42), (x, 8, box_w, txt.get_height() + sub.get_height() + 28),
                          border_radius=12)
        self.screen.blit(txt, ((available - txt.get_width()) // 2, 16))
        self.screen.blit(sub, ((available - sub.get_width()) // 2, 22 + txt.get_height()))

    # --- tick thread -------------------------------------------------------------------
    def _start_ticks(self) -> None:
        self._tick_stop.clear()
        self._tick_thread = threading.Thread(target=self._tick_loop, name="ticks", daemon=True)
        self._tick_thread.start()

    def _stop_ticks(self) -> None:
        self._tick_stop.set()
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=3.0)
            self._tick_thread = None

    def _tick_loop(self) -> None:
        try:
            last = time.monotonic()
            while not self._tick_stop.is_set():
                wait = max(0.0, last + self.tick_timeout_s - time.monotonic())
                wins = self.perception.wait_windows(wait)
                if self._tick_stop.is_set():
                    break
                if wins:
                    for w in wins:
                        self._tick(w)
                    last = time.monotonic()
                elif time.monotonic() >= last + self.tick_timeout_s:
                    self._tick(None)          # no window in time: stale tick
                    last = time.monotonic()
        except Exception as e:  # reported to the main thread
            self._tick_error = f"{type(e).__name__}: {e}"

    def _tick(self, w: dict | None) -> None:
        with self.lock:
            lg = self.logger
            if lg is None or lg.closed:
                return
            t = lg.t_session()
            in_block = self.phase == "block"
            in_segment = in_block or self.phase == "rating"
            fresh = w is not None
            score = float(w["score"]) if fresh else NAN
            newly = False
            # the policy only sees NEW windows, and only those that belong to this block
            if fresh and in_block and not self.paused and w["window_end_mono"] > self.feed_from_mono:
                newly = self.policy.update(score, t)
            if fresh:
                self.last_window_id = w["window_id"]
            snap = self.snap
            row = dict(sequence=self.args.sequence, phase=self.phase, block=self.block_no,
                       condition=self.condition, topic=self.topic, speaking=int(bool(snap["speaking"])),
                       paused=int(self.paused), fresh=int(fresh), window_id=self.last_window_id, score=score)
            if in_segment:
                row.update(segment_idx=snap["segment"], strategy=snap["strategy"], **self.policy.state(t))
            if fresh:
                wt = lg.to_session(w["window_end_mono"])
                row.update(window_t=wt, window_lag_s=t - wt, n_frames=w.get("n_frames"), proc_ms=w.get("proc_ms"),
                           instant=w.get("instant"), valid=w.get("valid"), face_ratio=w.get("face_ratio"),
                           away=w.get("away"))
                raw = w.get("raw") or {}
                row.update({k: raw[k] for k in RAW_SIGNALS if k in raw})
                row.update({f"sub_{k}": v for k, v in (w.get("sub") or {}).items()
                            if f"sub_{k}" in lg.tick_cols})
                row.update({k: w[k] for k in DETECTOR_COLS if k in w})
            row["context"] = snap.get("context", "idle")
            if self.script is not None and in_block:
                label, positive, trans = self._script_label(time.monotonic())
                row.update(label=label, label_transition=int(trans))
            if in_block:
                self.monitor_latest = dict(row)
                self.monitor_history.append((t, score if not self.paused else NAN))
            lg.log_tick(**row)
            if newly:
                lg.log_event("disengaged", detail(block=self.block_no, low_run_s=self.policy.low_run_s,
                                                  segment=row.get("segment_idx")))

    # --- drawing -------------------------------------------------------------------
    def _static_image(self):
        """Draw the robot face once to assets/robot_static.png and reuse it."""
        from src.robot.avatar import RobotAvatar
        path = ROOT / self.sess["static_image"]
        if not path.exists():
            surf = self.pg.Surface(self.stage.get_size())
            surf.fill(self.bg)
            RobotAvatar(surf).draw()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.pg.image.save(surf, str(path))
            print(f"Statik robot gorseli cizildi: {path}")
        return self.pg.image.load(str(path)).convert()

    def _gradient(self, size):
        pg = self.pg
        if size not in self._background_cache:
            w, h = size
            surf = pg.Surface(size).convert()
            top, bottom = (24, 34, 56), (8, 13, 24)
            for y in range(h):
                t = y / max(1, h - 1)
                c = tuple(round(a + (b-a)*t) for a,b in zip(top,bottom))
                pg.draw.line(surf, c, (0,y), (w-1,y))
            self._background_cache[size] = surf
        return self._background_cache[size]

    def _available_width(self):
        sw = self.screen.get_width()
        return sw - min(350, sw // 3) - 24 if self.dashboard else sw

    def _blit_stage(self, surf, footer=False) -> None:
        # Crop unused stage margins, not the robot itself. Same scale in A/B/C.
        sw, sh = self.screen.get_size()
        w, h = surf.get_size()
        crop = self.pg.Rect(max(0, w//2-270), max(0,h//2-195), min(w,540), min(h,440))
        crop = crop.clip(surf.get_rect())
        surf = surf.subsurface(crop)
        w, h = surf.get_size()
        available = self._available_width()
        area_h = sh - 120 if footer else sh - 64
        scale = min((available-32)/w, area_h/h, 1.25)
        size = (max(1, round(w*scale)), max(1, round(h*scale)))
        # Match the gradient across the whole stage by drawing into an alpha surface.
        surf = self.pg.transform.smoothscale(surf.convert_alpha(), size)
        self.screen.blit(surf, ((available-size[0])//2, (area_h-size[1])//2+24))

    def _draw_robot(self, footer: str | None = None, progress: float | None = None) -> None:
        self.screen.blit(self._gradient(self.screen.get_size()), (0,0))
        if self.static_img is not None:
            self._blit_stage(self.static_img, bool(footer))
        else:
            self.stage.fill(self.bg)
            self.robot.draw()
            # The existing avatar uses opaque drawing primitives; use a colorkey
            # on the stage only so the full-screen gradient remains continuous.
            self.stage.set_colorkey(self.bg)
            self._blit_stage(self.stage, bool(footer))
        sw, sh = self.screen.get_size()
        available = self._available_width()
        if footer:
            s = self.small.render(footer, True, DIM_COLOR)
            self.screen.blit(s, ((available - s.get_width()) // 2, sh - 70))
        if progress is not None:
            w = available // 2
            x = (available - w) // 2
            self.pg.draw.rect(self.screen, (40, 50, 65), (x, sh - 35, w, 6), border_radius=3)
            self.pg.draw.rect(self.screen, DIM_COLOR, (x, sh - 35, int(w * max(0,min(1,progress))), 6), border_radius=3)
        if self.script is not None and self.phase == "block":
            self._draw_script_overlay()
        if self.paused:
            s = self.font.render("DURAKLATILDI (P = devam)", True, WARN_COLOR)
            self.screen.blit(s, ((available - s.get_width()) // 2, 30))
        if self.dashboard:
            self._draw_dashboard()
        self.pg.display.flip()

    def _draw_dashboard(self):
        """Read-only view of existing tick data; never feeds the policy."""
        pg = self.pg
        with self.lock:
            history = list(self.monitor_history)
            row = dict(self.monitor_latest)
            threshold = self.policy.threshold
            phase, condition, count = self.phase, self.condition, self.n_adaptations
            state = self.policy.state(self.logger.t_session() if self.logger else 0.0)
            reason = self.policy.last_reason
            events = list(self.monitor_adaptations)
            elapsed = self.logger.t_session() if self.logger else 0.0
            total = self.robot.get_status()["total_segments"]
        sw, sh = self.screen.get_size()
        w = min(350, sw // 3)
        x, y = sw - w - 12, 12
        h = sh - 24
        pg.draw.rect(self.screen, (13, 23, 39), (x, y, w, h), border_radius=16)
        pg.draw.rect(self.screen, (51, 72, 95), (x, y, w, h), width=1, border_radius=16)
        font = self.monitor_font
        tiny = self.monitor_small
        cyan = (103, 232, 249)
        amber = (251, 191, 36)
        def text(value, px, py, color=TEXT_COLOR, f=font):
            self.screen.blit(f.render(str(value), True, color), (px, py))
        def number(value, digits=2):
            try:
                v = float(value)
                return f"{v:.{digits}f}" if math.isfinite(v) else "--"
            except (ValueError, TypeError):
                return "--"
        text("EXPERIMENT MONITOR", x+14, y+13, cyan)
        text("MOCK / TEST" if self.args.mock else "CAMERA / DEMO", x+14, y+38, amber, tiny)
        text(f"{self.args.participant} | {phase} | {condition or '-'}", x+14, y+60, DIM_COLOR, tiny)
        score_text = number(row.get("score"))
        score_color = DIM_COLOR if score_text == "--" else ((251, 191, 36) if float(score_text) < threshold else (74, 222, 128))
        text("Engagement: " + score_text, x+14, y+83, score_color)
        text("Threshold: " + number(threshold), x+14, y+111, DIM_COLOR, tiny)
        gx, gy = x+32, y+146
        gw, gh = w-48, max(65, min(150, h//4))
        for v in (0, .5, 1):
            yy = gy+round((1-v)*gh)
            pg.draw.line(self.screen, (43, 60, 78), (gx,yy),(gx+gw,yy))
            text(f"{v:g}",x+7,yy-7,DIM_COLOR,tiny)
        ty = gy+round((1-max(0,min(1,threshold)))*gh)
        pg.draw.line(self.screen, amber, (gx,ty),(gx+gw,ty))
        if history:
            end = history[-1][0]
            previous = None
            for t, score in history:
                if t < end-60 or not math.isfinite(score):
                    previous = None
                    continue
                pt = (gx+round((t-end+60)/60*gw), gy+round((1-max(0,min(1,score)))*gh))
                if previous is not None and t-previous[0] <= 2.5:
                    pg.draw.line(self.screen,cyan,previous[1],pt,2)
                pg.draw.circle(self.screen,cyan,pt,2)
                previous = (t,pt)
        text("Last 60 s | gaps = missing / paused", x+14, gy+gh+8, DIM_COLOR,tiny)
        ratio = row.get("face_ratio")
        face = number(float(ratio)*100,1)+"%" if ratio is not None and math.isfinite(float(ratio)) else "--"
        rows = [f"Face ratio (last window): {face}",
                f"Fresh: {row.get('fresh','--')} | Away: {row.get('away','--')}",
                f"Segment: {row.get('segment_idx','--')} / {total or '--'}",
                f"Strategy: {row.get('strategy') or '--'}",
                f"Low counter: {number(state['low_run_s'],1)} s",
                f"Disengaged flag: {state['disengaged_flag']}",
                f"Cooldown: {number(state['cooldown_left_s'],1)} s",
                f"Adaptations (block): {count}",
                f"Last decision: {reason or '--'}"]
        yy = gy+gh+30
        step = max(15,min(22,(y+h-115-yy)//len(rows)))
        for line in rows:
            if yy+step > y+h-35: break
            text(line,x+14,yy,TEXT_COLOR,tiny)
            yy += step
        if yy + 45 < y+h-35:
            pg.draw.line(self.screen,(43,60,78),(x+14,yy+3),(x+w-14,yy+3))
            yy += 12
            text(f"Session: {int(elapsed)//60:02d}:{int(elapsed)%60:02d}  |  Recent adaptations",x+14,yy,cyan,tiny)
            yy += 21
            for et, seg, strat in reversed(events):
                if yy+15 >= y+h-30: break
                text(f"{int(et)//60:02d}:{int(et)%60:02d}  S{seg}  {strat.replace('_',' ')}",x+14,yy,TEXT_COLOR,tiny)
                yy += 17
            if not events and yy+15 < y+h-30:
                text("No adaptations in this block",x+14,yy,DIM_COLOR,tiny)
        text("F2: hide panel | P: pause | ESC: exit", x+14,y+h-24,DIM_COLOR,tiny)

    def _show(self, text: str) -> None:
        self._show_lines([(text, TEXT_COLOR)])

    def _show_lines(self, lines: list[tuple[str, tuple]]) -> None:
        self.screen.blit(self._gradient(self.screen.get_size()), (0,0))
        sw, sh = self.screen.get_size()
        y = sh // 2 - len(lines) * 26
        for i, (text, color) in enumerate(lines):
            f = self.font if i == 0 else self.small
            s = f.render(text, True, color)
            self.screen.blit(s, ((sw - s.get_width()) // 2, y))
            y += s.get_height() + 18
        self.pg.display.flip()


def rating_key(pg, keys: set[int]) -> int | None:
    """1-5 from the number row or the keypad, else None."""
    for v in range(1, 6):
        if getattr(pg, f"K_{v}") in keys or getattr(pg, f"K_KP{v}") in keys:
            return v
    return None


def main() -> int:
    cfg = load_config(config_path(sys.argv[1:]))
    args = parse_args(cfg)
    sess = cfg["session"]
    content_path, label, topic_keys = load_content(args.content, cfg)
    seq = sess["sequences"][args.sequence]
    blocks = [(key, cond, topic_keys[key]) for key, cond in seq]
    args.yoked = None
    if args.scripted:
        if args.validation or args.yoked_from:
            print("HATA: --scripted, --validation / --yoked-from ile birlikte kullanilamaz."); return 2
        load_protocol(args.scripted)                       # fail early on a bad file
        k, _c, t = blocks[0]
        blocks = [(k, "A", t)]                             # one block, no adaptation
    if args.yoked_from:
        args.yoked = yoked_plan(args.yoked_from)
        blocks = [(k, "C" if c == "B" else c, t) for k, c, t in blocks]
        src, src_topic, plan = args.yoked
        print(f"Yoked kontrol: {src} B blogu ({src_topic}) uyarlamalari tekrar oynanacak: "
              + (", ".join(f"bolum {k}: {v}" for k, v in sorted(plan.items())) or "uyarlama yok"))
        for _, c, t in blocks:
            if c == "C" and t != src_topic:
                print(f"UYARI: kaynak B konusu {src_topic}, buradaki C konusu {t} (bolum numaralari esleniyor)")
    elif cfg["policy"].get("c_mode", "random") == "yoked" and any(c == "C" for _, c, _ in blocks):
        print("HATA: policy.c_mode yoked ama --yoked-from verilmedi.")
        return 2
    if not (args.validation or args.scripted) and any(t not in forms.load_materials(ROOT)["quizzes"] for _,_,t in blocks):
        print("Bu içerik için quiz bulunamadı; doğrulama modu veya ana içerik kullanın."); return 2
    check_content(cfg, content_path, blocks)

    data_dir = ROOT / sess["data_dir"] / ("scripted" if getattr(args, "scripted", None) else "mock" if args.mock else "validation" if args.validation else "study")
    if not __import__("re").fullmatch(r"[A-Za-z0-9_-]+", args.participant):
        print("Geçersiz katılımcı kodu."); return 2
    if logs_exist(args.participant, data_dir) or (data_dir / f"{args.participant}_answers.csv").exists():
        print(f"HATA: {args.participant} icin log zaten var ({data_dir}). Uzerine yazilmaz; baska bir ID kullanin.")
        return 2
    topics = [t for _, _, t in blocks]
    if len(set(topics)) < len(topics) and label != "test":
        print(f"UYARI: iki blok ayni konuyu kullaniyor ({topics}); config session.topics'i ikinci konu "
              f"eklenince guncelleyin.")
    if args.dashboard:
        print("UYARI: dashboard sadece demo / ekip ici test icin; katilimci deneyinde kullanmayin.")
    print(f"Katilimci {args.participant}, sira {args.sequence}, icerik {content_path.name} ({label}): "
          + " / ".join(f"{k}-{c} ({t})" for k, c, t in blocks)
          + (" [MOCK]" if args.mock else "") + (" [STATIC]" if args.static else "")
          + (" [VALIDATION]" if args.validation else "") + (f" [SCRIPTED {args.scripted}]" if args.scripted else ""))
    return SessionApp(cfg, args, blocks, content_path, label).run()


if __name__ == "__main__":
    sys.exit(main())
