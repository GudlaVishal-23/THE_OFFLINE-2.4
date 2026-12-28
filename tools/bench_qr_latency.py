"""Offline inspection QR timings. Default uses saved synthetic PNGs. --live opens FastCamera."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from core.config_loader import load_settings
from mission.qr_evidence import Burst
from mission.qr_payload_parser import load_qr_rule
from vision.drone_qr import DroneQR
from vision.fast_camera import FastCamera, crop_main_y
from vision.qr_scanner import QRScanner, compute_blur_score, trace_decode


def fixtures(directory, side, count):
    code = cv2.QRCodeEncoder_create().encode("42")
    code = cv2.resize(code, (side, side), interpolation=cv2.INTER_AREA)
    frames = []
    for i in range(count):
        image = np.full((1520, 2028), 208, np.uint8)
        x, y = 1014 - side // 2 + i - count // 2, 760 - side // 2
        image[y:y+side, x:x+side] = code
        path = Path(directory) / f"{i}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(path)
        frames.append(SimpleNamespace(main_y=cv2.imread(str(path), 0), main_size=(2028, 1520),
                                      width=640, height=480))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--bursts", type=int, default=5)
    parser.add_argument("--side", type=int, default=33, help="Synthetic QR width including border")
    parser.add_argument("--box", type=int, nargs=4, default=(280, 200, 80, 80), help="Lores x y w h")
    args = parser.parse_args()
    settings = load_settings()
    cfg = settings.vision
    rule = load_qr_rule(settings.project.qr_rule_config)
    worker = DroneQR(cfg, QRScanner(cfg))
    count = min(5, cfg.qr_burst_frames)
    timings = defaultdict(list)
    hits = confirmed = expired = 0
    with TemporaryDirectory() as tmp, (FastCamera(settings.camera) if args.live else nullcontext()) as cam:
        if cam:
            cam.start_stream()
            cam.set_high_res_qr_mode(True)
        else:
            frames = fixtures(tmp, args.side, count)
            # Exclude one-time model initialization from steady-state replay.
            with trace_decode() as trace:
                worker.scan(crop_main_y(frames[0], args.box)[0], trace, {})
        for _ in range(args.bursts):
            burst = Burst(rule, count, cfg.qr_burst_min_votes)
            for i in range(count):
                start = perf_counter()
                if cam:
                    frame = cam.get_latest_frame(timeout_s=.5)
                    if frame is None or frame.main_y is None or frame.main_y_timestamp_mono != frame.timestamp_mono:
                        continue
                    stamp = frame.main_y_timestamp_mono
                    metadata = frame.main_metadata if frame.main_metadata is not None else frame.metadata
                    ident = metadata.get("SensorTimestamp")
                    if not ident:
                        continue
                    timings["camera_wait"].append(1000*(perf_counter()-start))
                else:
                    frame, stamp, ident = frames[i], monotonic(), i
                if not burst.admit(ident, stamp, monotonic()):
                    continue
                start = perf_counter()
                crop, _ = crop_main_y(frame, args.box)
                if crop is None or compute_blur_score(crop) < cfg.qr_min_sharpness:
                    continue
                ready = perf_counter()
                timings["crop_sharpness"].append(1000*(ready-start))
                stats = {}
                with trace_decode() as trace:
                    result = worker.scan(crop, trace, stats)
                    if trace.stopped():
                        result = None
                done = perf_counter()
                payload_age = monotonic() - stamp if cam else done - start
                vote_start = perf_counter()
                burst.vote(result)
                timings["vote"].append(1000*(perf_counter()-vote_start))
                timings["crop_through_scan"].append(1000*(done-start))
                if result:
                    hits += 1
                    timings["capture_to_payload" if cam else "replay_to_payload"].append(1000*payload_age)
                expired += trace.expired
                inference = stats.get("inference_ms", 0)
                if inference:
                    timings["locator"].append(inference)
                for a in trace.attempts:
                    timings[f"{a['decoder']}/{a['variant']}/{a['size']}"].append(a["ms"])
                timings["other_preprocessing_and_overhead"].append(
                    1000*(done-ready)-inference-sum(a["ms"] for a in trace.attempts))
            confirmed += bool(burst.outcome and burst.outcome.consensus_reached)
    print("Live" if cam else "Saved PNG replay", "decoded", hits, "expired", expired,
          "consensus", confirmed, "/", args.bursts)
    for key, values in timings.items():
        print(f"{key}: median {median(values):.3f} ms (n={len(values)})")
    if not hits:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
