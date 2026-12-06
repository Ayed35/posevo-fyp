"""Replays a recorded video through the SAME per-frame path as the live app (camera.PosevoProcessor.recv:
mirror -> LivePose -> LiveEngine -> overlay), at a fixed frame rate, without a webcam or a browser.
Used to reproduce live bugs (REPORT_NOTES 2026-11-24: counter stopped after 2 squats).
The clock seen by the processor and by LivePose is simulated (1/fps per frame), so the engine runs at
the video's rate even though the replay runs as fast as the machine allows. Nothing is saved.

Usage: python 15_live_video_replay.py <exercise> <video.mp4> [<video.mp4> ...] [--fps 30] [--skip-check]"""
import argparse
import traceback

import av
import cv2
import numpy as np

import camera
import live_pose


class FakeClock:
    def __init__(self, fps):
        self.t, self.dt = 1000.0, 1.0 / fps

    def tick(self):
        self.t += self.dt

    def monotonic(self):
        return self.t


def _offline_frames(path):
    """Landmarks of the whole video, mirrored as in recv(), for the offline references."""
    pose, frames = live_pose.LivePose(), []
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        lm, _ = pose.detect(img[:, ::-1].copy())
        frames.append(lm)
    cap.release()
    pose.close()
    return frames


def replay_video(exercise, path, fps=30.0, verbose=True, skip_check=False):
    """Returns dict(count, frames, live_frames, error, eval_errors, counts).
    skip_check: references from the whole video (as live_engine.replay) instead of the body check, for
    datasets where the whole body is never in the frame (Mendeley); every frame still goes through recv()."""
    clock = FakeClock(fps)
    real = camera.time.monotonic, live_pose.time.monotonic
    camera.time.monotonic = live_pose.time.monotonic = clock.monotonic
    proc = camera.PosevoProcessor(exercise, "standard", player=None)
    if skip_check:
        proc.engine.fps = fps
        cap0 = cv2.VideoCapture(str(path))
        height = cap0.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap0.release()
        # recv() passes the frame size, so the engine scales landmarks to REF_HEIGHT: same for the references
        proc.engine.use_offline_references(_offline_frames(path), height=height)
        proc.started_at = clock.monotonic()
    cap = cv2.VideoCapture(str(path))
    n, live_frames, error, last = 0, 0, None, 0
    counts = []
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            clock.tick()
            if proc.snapshot["phase"] == "ready":
                proc.start_requested = True          # the user presses "Start workout" at once
            try:
                proc.recv(av.VideoFrame.from_ndarray(img, format="bgr24"))
            except Exception:
                error = traceback.format_exc()
                if verbose:
                    print(f"  EXCEPTION at frame {n}:\n{error}")
                break
            snap = proc.snapshot
            if snap["phase"] == "live":
                live_frames += 1
                if snap["count"] != last:
                    last = snap["count"]
                    if verbose:
                        print(f"  frame {n:5d}: count {last}  quality {snap['rep_quality']}")
            counts.append(snap["count"])
            n += 1
    finally:
        cap.release()
        proc.on_ended()
        camera.time.monotonic, live_pose.time.monotonic = real
    errs = getattr(proc.engine, "eval_errors", [])
    ms = np.asarray(proc.live_ms, dtype=float)
    return {"count": last, "frames": n, "live_frames": live_frames, "error": error,
            "eval_errors": len(errs), "counts": counts,
            "proc_ms_mean": round(float(ms.mean()), 1) if ms.size else None,
            "proc_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms.size else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exercise")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--skip-check", action="store_true", help="references from the whole video (Mendeley)")
    a = ap.parse_args()
    for v in a.videos:
        print(v)
        r = replay_video(a.exercise, v, a.fps, skip_check=a.skip_check)
        print(f"  -> reps {r['count']}, frames {r['frames']} (live {r['live_frames']}), "
              f"exception {'YES' if r['error'] else 'no'}, rep evaluations that failed {r['eval_errors']}, "
              f"processing ms/frame mean {r['proc_ms_mean']} p95 {r['proc_ms_p95']}")


if __name__ == "__main__":
    main()
