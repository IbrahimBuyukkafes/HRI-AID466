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

Keys:  ESC = abort safely (logged as aborted)   P = pause / resume (during the blocks)
       SPACE = continue after the questionnaire screen
       --validation only: 1-5 = boredom rating, G = observer "looks bored" mark
       On a calibration warning: R = recalibrate, SPACE = continue anyway.
"""

from __future__ import annotations

import argparse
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

NAN = float("nan")
TEXT_COLOR = (225, 232, 240)
DIM_COLOR = (148, 163, 184)
WARN_COLOR = (250, 204, 21)
READY_TIMEOUT_S = 60.0   # camera + model must come up within this time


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
        scored_aus="-".join(cfg.get("scored_aus") or []) if cfg.get("scored_aus") is not None else "all")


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
        self.data_dir = ROOT / self.sess["data_dir"]
        self.bg = BACKGROUND_COLOR
        self.fps = FPS

        # a larger mixer buffer than pygame's default (512): the audio does not drop out
        # while the perception thread is busy
        pygame.mixer.pre_init(buffer=int(self.sess.get("audio_buffer", 2048)))
        pygame.init()
        pygame.mixer.init()
        flags = pygame.FULLSCREEN if self.sess.get("fullscreen") else 0
        self.screen = pygame.display.set_mode((0, 0) if flags else (WINDOW_WIDTH, WINDOW_HEIGHT), flags)
        pygame.display.set_caption(WINDOW_TITLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui,arial,dejavusans", 34)
        self.small = pygame.font.SysFont("segoeui,arial,dejavusans", 20)

        # the robot draws on a fixed-size stage that is centred on the screen
        self.stage = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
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
        self.snap = {"segment": None, "strategy": None, "speaking": False}   # robot state, set by main thread
        self.n_adaptations = 0
        self.last_window_id = 0
        self._tick_thread: threading.Thread | None = None
        self._tick_stop = threading.Event()
        self._tick_error: str | None = None
        self.start_mono = time.monotonic()

    # --- main flow -----------------------------------------------------------------
    def run(self) -> int:
        status = "completed"
        try:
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
                            break
                        t = self.logger.t_session()
                        flag, run = self.policy.disengaged_flag, self.policy.low_run_s
                        strategy = self.policy.decide_next_strategy(t)
                        if strategy != self.policy.default_strategy:
                            self.n_adaptations += 1
                            self.logger.log_event("adaptation_triggered", detail(
                                segment=self.robot.get_status()["segment"], strategy=strategy,
                                reason=self.policy.last_reason, low_run_s=run))
                        self._start_segment(strategy, flag=flag, low_run_s=run)
                else:
                    self._log_expressions()
            self._snapshot()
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

    def _questionnaire_break(self) -> None:
        self._set_phase("break")
        self.logger.log_event("break_start")
        lines = [("Lütfen anketleri doldurun.", TEXT_COLOR),
                 ("Bitirdiğinizde deneyciye haber verin.", DIM_COLOR),
                 ("(Deneyci: devam için SPACE)", DIM_COLOR)]
        while True:
            _, keys = self._pump()
            if self.pg.K_SPACE in keys:
                break
            self._show_lines(lines)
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
        self.snap = {"segment": st["segment"], "strategy": st["strategy"], "speaking": st["speaking"]}

    def _toggle_pause(self) -> None:
        with self.lock:
            self.paused = not self.paused
            if self.paused:
                self.robot.pause()
                self.logger.log_event("paused", detail(block=self.block_no))
            else:
                self.robot.unpause()
                self.logger.log_event("resumed", detail(block=self.block_no))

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

    def _blit_stage(self, surf) -> None:
        sw, sh = self.screen.get_size()
        w, h = surf.get_size()
        self.screen.blit(surf, ((sw - w) // 2, (sh - h) // 2))

    def _draw_robot(self, footer: str | None = None, progress: float | None = None) -> None:
        self.screen.fill(self.bg)
        if self.static_img is not None:
            self._blit_stage(self.static_img)
        else:
            self.stage.fill(self.bg)
            self.robot.draw()
            self._blit_stage(self.stage)
        sw, sh = self.screen.get_size()
        if footer:
            s = self.small.render(footer, True, DIM_COLOR)
            self.screen.blit(s, ((sw - s.get_width()) // 2, sh - 70))
        if progress is not None:
            w = sw // 3
            x = (sw - w) // 2
            self.pg.draw.rect(self.screen, (40, 50, 65), (x, sh - 35, w, 6), border_radius=3)
            self.pg.draw.rect(self.screen, DIM_COLOR, (x, sh - 35, int(w * progress), 6), border_radius=3)
        if self.paused:
            s = self.font.render("DURAKLATILDI (P = devam)", True, WARN_COLOR)
            self.screen.blit(s, ((sw - s.get_width()) // 2, 30))
        self.pg.display.flip()

    def _show(self, text: str) -> None:
        self._show_lines([(text, TEXT_COLOR)])

    def _show_lines(self, lines: list[tuple[str, tuple]]) -> None:
        self.screen.fill(self.bg)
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
    check_content(cfg, content_path, blocks)

    data_dir = ROOT / sess["data_dir"]
    if logs_exist(args.participant, data_dir):
        print(f"HATA: {args.participant} icin log zaten var ({data_dir}). Uzerine yazilmaz; baska bir ID kullanin.")
        return 2
    topics = [t for _, _, t in blocks]
    if len(set(topics)) < len(topics) and label != "test":
        print(f"UYARI: iki blok ayni konuyu kullaniyor ({topics}); config session.topics'i ikinci konu "
              f"eklenince guncelleyin.")
    print(f"Katilimci {args.participant}, sira {args.sequence}, icerik {content_path.name} ({label}): "
          + " / ".join(f"{k}-{c} ({t})" for k, c, t in blocks)
          + (" [MOCK]" if args.mock else "") + (" [STATIC]" if args.static else "")
          + (" [VALIDATION]" if args.validation else ""))
    return SessionApp(cfg, args, blocks, content_path, label).run()


if __name__ == "__main__":
    sys.exit(main())
