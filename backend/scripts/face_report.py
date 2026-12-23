"""Offline quality report for face dumps (see app/facedump.py for the format).

Answers, from a dump file: which shapes fire and how strongly, does jawOpen
track the audio envelope, how much mouth motion is there per second. With two
dumps (e.g. phoneme baseline vs NIM) it prints a side-by-side delta table.

Run from the backend/ directory:

  python scripts/face_report.py ../dumps/<baseline>.json
  python scripts/face_report.py <baseline>.json <nim>.json

Metrics:
  peak / mean / active%   per-shape weight statistics (active = weight > 0.05)
  jawOpen corr             Pearson r between jawOpen and the audio RMS envelope
  jawOpen motion /s        mean |per-frame jawOpen delta| * fps
  mouth energy /s          mean L2 of per-frame weight deltas over mouth+jaw
                           shapes (overall "how much the mouth moves")
"""

from __future__ import annotations

import base64
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.arkit import ARKIT_SHAPES  # noqa: E402

ACTIVE_AT = 0.05          # weight threshold counting a shape as "active"
JAW = ARKIT_SHAPES.index("jawOpen")
MOUTH_IDX = [i for i, n in enumerate(ARKIT_SHAPES)
             if n.startswith(("mouth", "jaw", "cheek"))]


def load_dump(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema") != 1:
        raise SystemExit(f"{path}: unknown dump schema {data.get('schema')!r}")
    return data


def _wav_pcm(rec: dict) -> np.ndarray:
    """16-bit mono PCM from a sentence record, as float32 in [-1, 1]."""
    with wave.open(io.BytesIO(base64.b64decode(rec["wav_b64"])), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()),
                             dtype=np.int16).astype(np.float32) / 32768.0


def utterance_series(dump: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate all sentences into (times_s, weights[52], envelope) arrays.

    Envelope = audio RMS in each frame's 1/fps window; NaN where a frame's
    window falls outside the sentence audio (e.g. the source's 1-frame tail).
    """
    fps = float(dump["face_fps"])
    times, weights, env = [], [], []
    for rec in dump["sentences"]:
        pcm = _wav_pcm(rec)
        sr = rec.get("sample_rate", dump["sample_rate"])
        win = max(1, int(sr / fps))
        for t_ms, w in rec["frames"]:
            t = (rec["offset_ms"] + t_ms) / 1000.0
            t_rel = t_ms / 1000.0
            start = int(t_rel * sr)
            seg = pcm[start:start + win] if 0 <= start < len(pcm) else None
            e = float(np.sqrt(np.mean(seg ** 2))) if seg is not None and len(seg) \
                else np.nan
            times.append(t)
            weights.append(w)
            env.append(e)
    return (np.asarray(times), np.asarray(weights, dtype=np.float64),
            np.asarray(env))


def metrics(dump: dict) -> dict:
    t, W, env = utterance_series(dump)
    fps = float(dump["face_fps"])
    m: dict = {
        "source": dump["source"],
        "utt_id": dump["utt_id"],
        "text": dump["text"],
        "sentences": len(dump["sentences"]),
        "frames": len(t),
    }
    if len(t) < 2:
        return m
    m["span_s"] = float(t[-1] - t[0] + 1.0 / fps)
    m["fps_eff"] = len(t) / m["span_s"]
    peak = W.max(axis=0)
    mean = W.mean(axis=0)
    active_pct = (W > ACTIVE_AT).mean(axis=0)
    m["shape_stats"] = {
        "peak": peak, "mean": mean, "active_pct": active_pct,
        "n_active": int((peak >= ACTIVE_AT).sum()),
    }
    jaw = W[:, JAW]
    m["jawOpen"] = {
        "peak": float(jaw.max()),
        "mean": float(jaw.mean()),
        "active_pct": float((jaw > ACTIVE_AT).mean()),
        "motion_per_s": float(np.abs(np.diff(jaw)).mean() * fps),
    }
    valid = ~np.isnan(env)
    if valid.sum() > 2 and np.std(jaw[valid]) > 0 and np.std(env[valid]) > 0:
        m["jawOpen"]["corr_env"] = float(np.corrcoef(jaw[valid], env[valid])[0, 1])
    else:
        m["jawOpen"]["corr_env"] = float("nan")
    dmouth = np.diff(W[:, MOUTH_IDX], axis=0)
    m["mouth_energy_per_s"] = float(
        np.linalg.norm(dmouth, axis=1).mean() * fps)
    m["env_mean"] = float(np.nanmean(env)) if valid.any() else 0.0
    return m


def _fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def print_detail(path: Path, m: dict) -> None:
    print(f"== {path.name} ==")
    print(f"source: {m['source']}   utt: {m['utt_id']}   "
          f"sentences: {m.get('sentences')}   frames: {m.get('frames')}")
    if "shape_stats" not in m:
        print("no frames recorded")
        return
    print(f"span: {m['span_s']:.2f}s   effective fps: {m['fps_eff']:.1f}   "
          f"text: {m['text']!r}")
    ss = m["shape_stats"]
    print(f"shapes active (peak>={ACTIVE_AT}): {ss['n_active']}/52")
    order = np.argsort(ss["peak"])[::-1]
    print(f"{'shape':24s} {'peak':>6s} {'mean':>6s} {'active%':>8s}")
    for i in order[:10]:
        if ss["peak"][i] < ACTIVE_AT:
            break
        print(f"{ARKIT_SHAPES[i]:24s} {ss['peak'][i]:6.2f} "
              f"{ss['mean'][i]:6.2f} {100 * ss['active_pct'][i]:7.1f}%")
    j = m["jawOpen"]
    print(f"jawOpen: peak {j['peak']:.2f}   mean {j['mean']:.2f}   "
          f"active {100 * j['active_pct']:.1f}%   "
          f"motion {j['motion_per_s']:.2f}/s   "
          f"corr(env) {j['corr_env']:+.2f}")
    print(f"mouth energy: {m['mouth_energy_per_s']:.2f}/s   "
          f"audio env mean {m['env_mean']:.3f}")
    print()


def print_compare(ma: dict, mb: dict) -> None:
    rows = [
        ("frames", ma.get("frames"), mb.get("frames"), "{:.0f}"),
        ("effective fps", ma.get("fps_eff", 0.0), mb.get("fps_eff", 0.0), "{:.1f}"),
        ("shapes active", ma.get("shape_stats", {}).get("n_active", 0),
         mb.get("shape_stats", {}).get("n_active", 0), "{:.0f}"),
        ("jawOpen peak", ma.get("jawOpen", {}).get("peak", 0.0),
         mb.get("jawOpen", {}).get("peak", 0.0), "{:.2f}"),
        ("jawOpen mean", ma.get("jawOpen", {}).get("mean", 0.0),
         mb.get("jawOpen", {}).get("mean", 0.0), "{:.2f}"),
        ("jawOpen motion /s", ma.get("jawOpen", {}).get("motion_per_s", 0.0),
         mb.get("jawOpen", {}).get("motion_per_s", 0.0), "{:.2f}"),
        ("jawOpen corr(env)", ma.get("jawOpen", {}).get("corr_env", float("nan")),
         mb.get("jawOpen", {}).get("corr_env", float("nan")), "{:+.2f}"),
        ("mouth energy /s", ma.get("mouth_energy_per_s", 0.0),
         mb.get("mouth_energy_per_s", 0.0), "{:.2f}"),
    ]
    print(f"== A/B: {ma['source']} vs {mb['source']} "
          f"(same sentence: {ma['text'] == mb['text'] and 'yes' or 'NO'}) ==")
    print(f"{'metric':20s} {'A':>10s} {'B':>10s}   {'delta':>8s}")
    for name, a, b, f in rows:
        try:
            d = f.format(float(b) - float(a)) if isinstance(a, (int, float)) \
                and isinstance(b, (int, float)) else "-"
            print(f"{name:20s} {f.format(a):>10s} {f.format(b):>10s}   {d:>8s}")
        except (ValueError, TypeError):
            print(f"{name:20s} {str(a):>10s} {str(b):>10s}")
    print()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    paths = [Path(a) for a in sys.argv[1:]]
    ms = [metrics(load_dump(p)) for p in paths]
    if len(ms) == 1:
        print_detail(paths[0], ms[0])
    elif len(ms) == 2:
        for p, m in zip(paths, ms):
            print(f"-- {p.name}: {m['source']}, {m.get('frames')} frames, "
                  f"jawOpen peak {m.get('jawOpen', {}).get('peak', 0):.2f}")
        print()
        print_compare(ms[0], ms[1])
    else:
        for p, m in zip(paths, ms):
            j = m.get("jawOpen", {})
            print(f"{p.name}: {m['source']:24s} frames={m.get('frames')} "
                  f"jawPeak={j.get('peak', 0):.2f} "
                  f"corr={j.get('corr_env', float('nan')):+.2f} "
                  f"mouthE={m.get('mouth_energy_per_s', 0):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
