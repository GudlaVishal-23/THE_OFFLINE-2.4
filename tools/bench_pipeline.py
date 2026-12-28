"""Reproducible Pi-side pipeline benchmark harness (props-off bench tool).

Measures:
- Camera capture FPS, frame-interval percentiles, sharpness score, active mode/exposure/gain
- Detector latency (mean / p50 / p95 / max ms) & FPS
- Fast live-QR preview latency (mean / p50 / p95 / max ms)
- Concurrent 10 Hz control-loop tick period jitter (p50 / p95 / p99 / max ms)
- Raspberry Pi CPU %, SoC temperature (°C), and `vcgencmd get_throttled` flags

Usage on Raspberry Pi (props OFF, main.py stopped):
  python -m tools.bench_pipeline --seconds 20 --mode camera --json logs/bench_wp1_cam.json
  python -m tools.bench_pipeline --seconds 30 --mode full --json logs/bench_wp1_full.json
  python -m tools.bench_pipeline --seconds 10 --mode detect --no-camera
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config_loader import load_settings  # noqa: E402
from core.runtime_lock import read_active_mission_lock  # noqa: E402
from vision.box_detection import create_box_detector, load_camera_calibration  # noqa: E402
from vision.camera import DownwardCamera  # noqa: E402
from vision.qr_scanner import QRScanner  # noqa: E402

_THROTTLED_HEX_RE = re.compile(r"0x([0-9a-fA-F]+)")
_THROTTLED_BITS: tuple[tuple[int, str], ...] = (
    (0x1, "under_voltage_now"),
    (0x2, "freq_capped_now"),
    (0x4, "throttled_now"),
    (0x8, "soft_temp_limit_now"),
    (0x10000, "under_voltage_occurred"),
    (0x20000, "freq_capped_occurred"),
    (0x40000, "throttled_occurred"),
    (0x80000, "soft_temp_limit_occurred"),
)
DEFAULT_TEMP_WARN_C = 75.0


def decode_vcgencmd_throttled(raw_text: str | None) -> dict[str, Any]:
    """Decode Raspberry Pi ``vcgencmd get_throttled`` bitmask into all 8 status flags."""
    empty_flags = {name: False for _, name in _THROTTLED_BITS}
    if not raw_text:
        return {
            "available": False,
            "throttled_hex": None,
            **empty_flags,
            "active_warnings": [],
            "occurred_warnings": [],
            "power_ok": None,
        }
    match = _THROTTLED_HEX_RE.search(str(raw_text))
    if match is None:
        return {
            "available": False,
            "throttled_hex": None,
            **empty_flags,
            "active_warnings": [],
            "occurred_warnings": [],
            "power_ok": None,
        }
    mask = int(match.group(1), 16)
    flags = {name: bool(mask & bit) for bit, name in _THROTTLED_BITS}
    active = [name for _, name in _THROTTLED_BITS[:4] if flags[name]]
    occurred = [name for _, name in _THROTTLED_BITS[4:] if flags[name]]
    return {
        "available": True,
        "throttled_hex": f"0x{mask:x}",
        **flags,
        "active_warnings": active,
        "occurred_warnings": occurred,
        "power_ok": not (active or occurred),
    }


class PiPowerThermalMonitor:
    """Periodic Raspberry Pi temperature and ``vcgencmd get_throttled`` tracker."""

    def __init__(
        self,
        temp_warn_c: float = DEFAULT_TEMP_WARN_C,
        temp_reader: Callable[[], float | None] | None = None,
        throttled_reader: Callable[[], str | None] | None = None,
    ) -> None:
        self._temp_warn_c = float(temp_warn_c)
        self._temp_reader = _read_pi_temp_c if temp_reader is None else temp_reader
        self._throttled_reader = _read_vcgencmd_throttled if throttled_reader is None else throttled_reader
        self.samples_count = 0
        self.temp_start_c: float | None = None
        self.temp_max_c: float | None = None
        self.temp_end_c: float | None = None
        self.throttled_start_raw: str | None = None
        self.throttled_end_raw: str | None = None
        self.throttled_start: dict[str, Any] = decode_vcgencmd_throttled(None)
        self.throttled_end: dict[str, Any] = decode_vcgencmd_throttled(None)
        self.first_warning_s: dict[str, float] = {}
        self.warning_events: list[dict[str, Any]] = []
        self._active_set: set[str] = set()

    def sample(self, elapsed_s: float, *, at_start: bool = False) -> None:
        """Read temperature and throttled state and log any newly observed warnings."""
        t_s = round(max(0.0, float(elapsed_s)), 2)
        temp_c = self._temp_reader()
        raw_thr = self._throttled_reader()
        thr = decode_vcgencmd_throttled(raw_thr)

        self.samples_count += 1
        if temp_c is not None:
            if self.temp_start_c is None:
                self.temp_start_c = temp_c
            self.temp_max_c = temp_c if self.temp_max_c is None else max(self.temp_max_c, temp_c)
            self.temp_end_c = temp_c
        if at_start:
            self.throttled_start_raw = raw_thr
            self.throttled_start = thr
        self.throttled_end_raw = raw_thr
        self.throttled_end = thr

        current_warnings: list[str] = []
        if thr["available"]:
            current_warnings.extend(thr["active_warnings"])
            current_warnings.extend(thr["occurred_warnings"])
        if temp_c is not None and temp_c >= self._temp_warn_c:
            current_warnings.append("high_temp")

        curr_set = set(current_warnings)
        for key in current_warnings:
            if key not in self.first_warning_s:
                self.first_warning_s[key] = t_s
            if key not in self._active_set:
                self.warning_events.append(
                    {
                        "t_s": t_s,
                        "warning": key,
                        "active": True,
                        "at_start": at_start,
                        "throttled_hex": thr["throttled_hex"],
                        "temp_c": temp_c,
                    }
                )
        for key in sorted(self._active_set - curr_set):
            self.warning_events.append(
                {
                    "t_s": t_s,
                    "warning": key,
                    "active": False,
                    "at_start": False,
                    "throttled_hex": thr["throttled_hex"],
                    "temp_c": temp_c,
                }
            )
        self._active_set = curr_set

    def summary(self) -> dict[str, Any]:
        """Return structured thermal/power telemetry and warning timestamps."""
        thr_avail = bool(self.throttled_end.get("available"))
        temp_ok = None if self.temp_max_c is None else (self.temp_max_c < self._temp_warn_c)
        if not thr_avail:
            power_and_thermal_ok: bool | None = None
        else:
            power_and_thermal_ok = bool(self.throttled_end.get("power_ok")) and (temp_ok is not False)
        return {
            "temp_warn_threshold_c": self._temp_warn_c,
            "pi_temp_start_c": self.temp_start_c,
            "pi_temp_max_c": self.temp_max_c,
            "pi_temp_end_c": self.temp_end_c,
            "vcgencmd_throttled": self.throttled_end_raw,
            "throttled_available": thr_avail,
            "throttled_start": self.throttled_start,
            "throttled_end": self.throttled_end,
            "samples_count": self.samples_count,
            "first_warning_s": dict(self.first_warning_s),
            "warning_events": list(self.warning_events),
            "power_and_thermal_ok": power_and_thermal_ok,
        }


def _read_proc_cpu_ticks() -> tuple[int, int] | None:
    stat = Path("/proc/stat")
    if not stat.is_file():
        return None
    first = stat.read_text(encoding="utf-8", errors="ignore").splitlines()[0].split()
    if len(first) < 5 or first[0] != "cpu":
        return None
    vals = [int(x) for x in first[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return idle, sum(vals)


def _read_pi_temp_c() -> float | None:
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    if not p.is_file():
        return None
    try:
        return round(float(p.read_text(encoding="utf-8").strip()) / 1000.0, 1)
    except Exception:
        return None


def _read_vcgencmd_throttled() -> str | None:
    exe = shutil.which("vcgencmd")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "get_throttled"], text=True, timeout=2.0).strip()
        return out or None
    except Exception:
        return None


def summarize_ms(samples_ms: Sequence[float]) -> dict[str, float | int]:
    """Return count, mean, p50, p95, p99, max, and derived FPS for millisecond timings."""
    n = len(samples_ms)
    if n == 0:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "fps": 0.0}
    ordered = sorted(float(x) for x in samples_ms)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return round(ordered[idx], 2)

    mean_v = sum(ordered) / float(n)
    return {
        "count": n,
        "mean_ms": round(mean_v, 2),
        "p50_ms": _pct(50.0),
        "p95_ms": _pct(95.0),
        "p99_ms": _pct(99.0),
        "max_ms": round(ordered[-1], 2),
        "fps": round(1000.0 / max(1e-6, mean_v), 2),
    }


def _create_camera_from_settings(settings: Any) -> Any:
    """Create configured camera backend (FastCamera if available & selected, else DownwardCamera)."""
    backend = getattr(settings.camera, "backend", "legacy")
    if str(backend).strip().lower() == "fast":
        from vision.fast_camera import FastCamera

        return FastCamera(settings.camera)
    return DownwardCamera(settings.camera)


def run_benchmark(
    settings_path: Path = REPO_ROOT / "config" / "settings.json",
    seconds: float = 15.0,
    mode: str = "full",
    no_camera: bool = False,
    camera_backend_override: str | None = None,
    detector_backend_override: str | None = None,
    sample_interval_s: float = 1.0,
    temp_warn_c: float = DEFAULT_TEMP_WARN_C,
) -> dict[str, Any]:
    """Run timed benchmark on the real Pi (or synthetic frames when ``no_camera=True``)."""
    settings = load_settings(settings_path)
    if camera_backend_override is not None and hasattr(settings.camera, "backend"):
        import dataclasses

        settings = dataclasses.replace(
            settings,
            camera=dataclasses.replace(settings.camera, backend=camera_backend_override),
        )
    if detector_backend_override is not None:
        import dataclasses

        settings = dataclasses.replace(
            settings,
            vision=dataclasses.replace(settings.vision, box_detector_backend=detector_backend_override),
        )

    use_camera = not no_camera
    if use_camera:
        lock_active, lock_pid = read_active_mission_lock(settings.logging.log_dir / "mission_active.lock")
        if lock_active:
            raise RuntimeError(
                f"Refusing camera bench run: MissionManager is currently running (pid={lock_pid}). Stop main.py first."
            )

    run_detect = mode in {"detect", "full"}
    run_qr = mode == "full"

    calib = load_camera_calibration(settings.project.camera_calib_config)
    detector = create_box_detector(settings.vision, calibration=calib) if run_detect else None
    scanner = QRScanner(settings.vision) if run_qr else None

    camera = _create_camera_from_settings(settings) if use_camera else None
    synthetic_frame = (
        np.full((settings.camera.low_res_height, settings.camera.low_res_width, 3), 120, dtype=np.uint8)
        if np is not None
        else None
    )

    stop_ev = threading.Event()
    slot_lock = threading.Lock()
    latest_img: list[Any] = [synthetic_frame]
    cam_intervals_ms: list[float] = []
    cam_sharpness: list[float] = []
    det_ms: list[float] = []
    qr_ms: list[float] = []
    ctrl_period_ms: list[float] = []
    cam_frames = 0

    def _ctrl_loop() -> None:
        last_t = time.monotonic()
        while not stop_ev.is_set():
            stop_ev.wait(0.1)
            now = time.monotonic()
            ctrl_period_ms.append((now - last_t) * 1000.0)
            last_t = now

    def _det_loop() -> None:
        assert detector is not None
        # Warmup once before recording
        with slot_lock:
            img0 = latest_img[0]
        if img0 is not None:
            detector.detect(img0)
        while not stop_ev.is_set():
            with slot_lock:
                img = latest_img[0]
            if img is None:
                stop_ev.wait(0.01)
                continue
            t0 = time.perf_counter()
            detector.detect(img)
            det_ms.append((time.perf_counter() - t0) * 1000.0)

    def _qr_loop() -> None:
        assert scanner is not None
        while not stop_ev.is_set():
            with slot_lock:
                img = latest_img[0]
            if img is not None:
                t0 = time.perf_counter()
                scanner.scan_frame(img, fast_preview=True)
                qr_ms.append((time.perf_counter() - t0) * 1000.0)
            stop_ev.wait(0.25)

    monitor = PiPowerThermalMonitor(temp_warn_c=temp_warn_c)
    monitor.sample(0.0, at_start=True)
    cpu0 = _read_proc_cpu_ticks()
    threads: list[threading.Thread] = []
    sample_step_s = max(0.2, float(sample_interval_s))
    elapsed_s = 0.0

    try:
        if camera is not None:
            camera.open()
            camera.start_stream()
            # Brief warmup so first frame arrives
            t_wait = time.monotonic()
            while (time.monotonic() - t_wait) < 2.0:
                f0 = camera.get_latest_frame(timeout_s=0.1)
                if f0 is not None:
                    with slot_lock:
                        latest_img[0] = f0.image
                    break

        t_ctrl = threading.Thread(target=_ctrl_loop, name="bench-ctrl-10hz", daemon=True)
        threads.append(t_ctrl)
        t_ctrl.start()

        if run_detect:
            t_det = threading.Thread(target=_det_loop, name="bench-detect", daemon=True)
            threads.append(t_det)
            t_det.start()

        if run_qr:
            t_qr = threading.Thread(target=_qr_loop, name="bench-qr", daemon=True)
            threads.append(t_qr)
            t_qr.start()

        t_start = time.monotonic()
        next_sample_t = t_start + sample_step_s
        last_cam_ts: float | None = None
        while (time.monotonic() - t_start) < max(0.5, float(seconds)):
            if camera is not None:
                frm = camera.get_latest_frame(timeout_s=0.15)
                if frm is not None:
                    cam_frames += 1
                    if last_cam_ts is not None:
                        cam_intervals_ms.append((frm.timestamp_mono - last_cam_ts) * 1000.0)
                    last_cam_ts = frm.timestamp_mono
                    sharp = getattr(frm, "sharpness", None)
                    if sharp is not None:
                        cam_sharpness.append(float(sharp))
                    with slot_lock:
                        latest_img[0] = frm.image
            else:
                time.sleep(0.05)

            now_m = time.monotonic()
            if now_m >= next_sample_t:
                monitor.sample(now_m - t_start)
                next_sample_t = now_m + sample_step_s

        elapsed_s = max(1e-6, time.monotonic() - t_start)
        monitor.sample(elapsed_s)
        cam_status = camera.get_status() if (camera is not None and hasattr(camera, "get_status")) else None
    finally:
        stop_ev.set()
        for t in threads:
            t.join(timeout=2.0)
        if camera is not None:
            camera.close()
        close_det = getattr(detector, "close", None)
        if callable(close_det):
            close_det()

    cpu1 = _read_proc_cpu_ticks()
    cpu_pct: float | None = None
    if cpu0 is not None and cpu1 is not None and (cpu1[1] - cpu0[1]) > 0:
        d_idle = cpu1[0] - cpu0[0]
        d_tot = cpu1[1] - cpu0[1]
        cpu_pct = round(100.0 * (1.0 - (float(d_idle) / float(d_tot))), 1)

    sys_summary = monitor.summary()
    result: dict[str, Any] = {
        "mode": mode,
        "duration_s": round(elapsed_s, 2),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "camera_backend": getattr(settings.camera, "backend", "legacy") if use_camera else "synthetic",
        "detector_backend": detector.name if detector is not None else None,
        "camera": {
            "frames_received": cam_frames,
            "consumer_fps": round(cam_frames / elapsed_s, 2) if use_camera else None,
            "interval_ms": summarize_ms(cam_intervals_ms),
            "sharpness_mean": round(sum(cam_sharpness) / len(cam_sharpness), 1) if cam_sharpness else None,
            "status": cam_status,
        },
        "detector": summarize_ms(det_ms) if run_detect else None,
        "qr_preview": summarize_ms(qr_ms) if run_qr else None,
        "control_10hz_period_ms": summarize_ms(ctrl_period_ms),
        "system": {
            "pi_cpu_percent": cpu_pct,
            **sys_summary,
        },
    }
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark camera, detector, QR, and Pi power/thermal status (props OFF).")
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "settings.json"))
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--mode", choices=("camera", "detect", "full"), default="full")
    p.add_argument("--no-camera", action="store_true", help="Use synthetic 640x480 frames instead of Picamera2")
    p.add_argument("--camera-backend", choices=("fast", "legacy"), default=None)
    p.add_argument("--detector-backend", default=None)
    p.add_argument("--sample-interval", type=float, default=1.0, help="Seconds between Pi thermal/throttle polls")
    p.add_argument("--temp-warn-c", type=float, default=DEFAULT_TEMP_WARN_C, help="SoC warning threshold in Celsius")
    p.add_argument("--json", dest="json_out", default=None, help="Optional path to save JSON report")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = run_benchmark(
            settings_path=Path(args.config),
            seconds=args.seconds,
            mode=args.mode,
            no_camera=args.no_camera,
            camera_backend_override=args.camera_backend,
            detector_backend_override=args.detector_backend,
            sample_interval_s=args.sample_interval,
            temp_warn_c=args.temp_warn_c,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
