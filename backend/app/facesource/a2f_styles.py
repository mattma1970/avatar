"""A2F expressiveness presets: per-request face params on the gRPC header.

The NIM's serving YAML fixes DEFAULT face params at startup (claire in our
deployment). The AudioStreamHeader of every ProcessAudioStream call can
override them PER REQUEST — no NIM restart — via
FaceParameters.float_params (camelCase keys; see nvidia_ace.a2f.v1.proto).
The presets below are the face_params sections of the quick-start
stylization configs translated to proto key names, so mark/james motion can
be auditioned on the running claire model before committing to a real model
swap (which needs a NIM restart + TRT regen).

Caveat: `input_strength` (mark: 1.3 in its YAML) exists only in the
server-side config, NOT in the per-request float_params list, so it is not
part of these presets — it only applies on a model/config switch. Keys
available per-request but unused by the presets: blinkStrength, blinkOffset.

Env wiring: A2F_STYLE=<preset|''> (empty = send nothing, server defaults)
plus optional A2F_FACE_PARAMS='key=value,...' overrides merged on top
(unknown preset/key names fail loudly at startup — a typo'd style should
never silently produce claire motion in an A/B run).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from ..config import settings

log = logging.getLogger(__name__)

PRESETS: dict[str, dict[str, float]] = {
    # configs/claire_stylization_config.yaml (our server's defaults)
    "claire": {
        "eyelidOpenOffset": 0.0,
        "faceMaskLevel": 0.6,
        "faceMaskSoftness": 0.0085,
        "lipOpenOffset": 0.0,
        "lowerFaceSmoothing": 0.006,
        "lowerFaceStrength": 1.25,
        "skinStrength": 1.0,
        "tongueDepthOffset": 0.0,
        "tongueHeightOffset": 0.0,
        "tongueStrength": 1.3,
        "upperFaceSmoothing": 0.001,
        "upperFaceStrength": 1.0,
    },
    # configs/mark_stylization_config.yaml — the expressive one: stronger
    # lower face, ~2.6x less lower-face smoothing (snappier), heavy lids,
    # lips slightly apart.
    "mark": {
        "eyelidOpenOffset": 0.06,
        "faceMaskLevel": 0.6,
        "faceMaskSoftness": 0.0085,
        "lipOpenOffset": -0.03,
        "lowerFaceSmoothing": 0.0023,
        "lowerFaceStrength": 1.4,
        "skinStrength": 1.1,
        "tongueDepthOffset": 0.0,
        "tongueHeightOffset": 0.0,
        "tongueStrength": 1.3,
        "upperFaceSmoothing": 0.001,
        "upperFaceStrength": 1.0,
    },
    # configs/james_stylization_config.yaml — heavy-lidded, subtler mouth.
    "james": {
        "eyelidOpenOffset": 0.06,
        "faceMaskLevel": 0.6,
        "faceMaskSoftness": 0.0085,
        "lipOpenOffset": -0.02,
        "lowerFaceSmoothing": 0.006,
        "lowerFaceStrength": 1.2,
        "skinStrength": 1.0,
        "tongueDepthOffset": 0.0,
        "tongueHeightOffset": 0.0,
        "tongueStrength": 1.3,
        "upperFaceSmoothing": 0.001,
        "upperFaceStrength": 1.0,
    },
}

# Keys the per-request FaceParameters.float_params accepts (proto comment in
# nvidia_ace.a2f.v1.proto) — preset keys plus the two blink knobs.
VALID_KEYS = frozenset(
    set().union(*PRESETS.values()) | {"blinkStrength", "blinkOffset"})

# UI metadata for the actor selector (GET /styles). These are motion presets
# auditioned on the running model — not model identities (a real model swap
# is a separate, heavier switch: NIM restart + TRT regen).
STYLE_META: dict[str, dict[str, str]] = {
    "claire": {"label": "Claire · neutral",
               "note": "server default motion"},
    "mark": {"label": "Mark · expressive",
             "note": "stronger mouth, snappier, heavy lids"},
    "james": {"label": "James · laid-back",
              "note": "heavy lids, softer mouth"},
}

# ---------------------------------------------------------------------------
# Tuning panel catalog (GET /styles "controls"): the sliders the UI offers on
# top of the selected preset. Face params are the actor-level dials (the
# presets themselves differ only through these); blendshape multipliers are
# the per-shape quirk layer (w' = multiplier * w, clamped 0..1 client-side).
# Keys are exactly what goes on the gRPC header; values are clamped to these
# ranges server-side, unknown keys are rejected with a warning.
# ---------------------------------------------------------------------------

FACE_CONTROLS: list[dict] = [
    {"key": "lowerFaceStrength", "label": "Lower-face strength",
     "min": 0.5, "max": 2.5, "step": 0.05, "decimals": 2, "group": "motion"},
    {"key": "upperFaceStrength", "label": "Upper-face strength",
     "min": 0.5, "max": 2.5, "step": 0.05, "decimals": 2, "group": "motion"},
    {"key": "lowerFaceSmoothing", "label": "Lower-face smoothing",
     "min": 0.0, "max": 0.02, "step": 0.0005, "decimals": 4, "group": "motion"},
    {"key": "upperFaceSmoothing", "label": "Upper-face smoothing",
     "min": 0.0, "max": 0.02, "step": 0.0005, "decimals": 4, "group": "motion"},
    {"key": "skinStrength", "label": "Skin strength",
     "min": 0.5, "max": 2.0, "step": 0.05, "decimals": 2, "group": "motion"},
    {"key": "faceMaskLevel", "label": "Face mask level",
     "min": 0.0, "max": 1.0, "step": 0.05, "decimals": 2, "group": "motion"},
    {"key": "blinkStrength", "label": "Blink strength",
     "min": 0.0, "max": 3.0, "step": 0.1, "decimals": 2, "group": "eyes"},
    {"key": "eyelidOpenOffset", "label": "Eyelid open offset",
     "min": -0.2, "max": 0.2, "step": 0.01, "decimals": 2, "group": "eyes"},
    {"key": "lipOpenOffset", "label": "Lip open offset",
     "min": -0.1, "max": 0.1, "step": 0.005, "decimals": 3, "group": "lips"},
]

# Curated high-impact blendshape multipliers (PascalCase = the NIM's own
# blendshape names; proto notes JawOpen/MouthSmile have the strongest visual
# impact). Left/right pairs are separate so asymmetry is expressible.
# The "lips" group is the complete lip-closure balance set — bilabials
# (m/b/p) can read as the lower lip overlapping the upper when the NIM's
# closure recipe (mouthClose + mouthRollUpper, ~zero mouthUpperUp
# counterweight) meets a rig whose roll retracts the upper lip: fix by
# lowering MouthRollUpper/ShrugLower and/or raising MouthUpperUp/LowerDown.
BS_CONTROLS: list[dict] = [
    # -- lip closure balance (the m/b/p overlap toolkit) --
    {"key": "JawOpen", "label": "Jaw open",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthClose", "label": "Mouth close",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthRollUpper", "label": "Upper lip roll",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthRollLower", "label": "Lower lip roll",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthShrugLower", "label": "Lower lip shrug",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthShrugUpper", "label": "Upper lip shrug",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthLowerDownLeft", "label": "Lower lip down L",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthLowerDownRight", "label": "Lower lip down R",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthUpperUpLeft", "label": "Upper lip up L",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthUpperUpRight", "label": "Upper lip up R",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthFunnel", "label": "Mouth funnel",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    {"key": "MouthPucker", "label": "Mouth pucker",
     "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "group": "lips"},
    # -- expressiveness --
    {"key": "MouthSmileLeft", "label": "Smile left",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "smile"},
    {"key": "MouthSmileRight", "label": "Smile right",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "smile"},
    {"key": "BrowInnerUp", "label": "Brow inner up",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "brows"},
    {"key": "BrowDownLeft", "label": "Brow down left",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "brows"},
    {"key": "BrowDownRight", "label": "Brow down right",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "brows"},
    {"key": "EyeWideLeft", "label": "Eye wide left",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "eyes"},
    {"key": "EyeWideRight", "label": "Eye wide right",
     "min": 0.0, "max": 2.0, "step": 0.05, "decimals": 2, "group": "eyes"},
]

# Default multiplier when a preset doesn't touch a shape (presets never do).
BS_DEFAULT = 1.0
# Face params not present in a preset use the server default; blinkStrength
# and blinkOffset aren't in any preset — assume the server default of 1.0
# for blinkStrength so the panel has a sane starting point.
FACE_PARAM_DEFAULTS = {"blinkStrength": 1.0}

_FACE_RANGES = {c["key"]: (c["min"], c["max"]) for c in FACE_CONTROLS}
_BS_RANGES = {c["key"]: (c["min"], c["max"]) for c in BS_CONTROLS}


def validate_controls(face_params: object, bs_multipliers: object
                      ) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Validate + clamp the UI's slider state for the stream header.

    Accepts JSON-decoded objects mapping control keys to numbers; values are
    clamped to the catalog ranges. Unknown or non-numeric entries are dropped
    and reported via the returned warnings list (callers log them). Raises
    TypeError if the inputs aren't objects at all.
    """
    warnings: list[str] = []

    def clean(raw: object, ranges: dict[str, tuple[float, float]]
              ) -> dict[str, float]:
        if not isinstance(raw, dict):
            raise TypeError("expected an object")
        out: dict[str, float] = {}
        for k, v in raw.items():
            if k not in ranges:
                warnings.append(f"unknown key {k!r}")
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                warnings.append(f"non-numeric value for {k!r}")
                continue
            lo, hi = ranges[k]
            out[k] = min(max(float(v), lo), hi)
        return out

    face = clean(face_params, _FACE_RANGES)
    bs = clean(bs_multipliers, _BS_RANGES)
    return face, bs, warnings


# ---------------------------------------------------------------------------
# Custom actors: slider states saved from the tuning panel as JSON files in
# A2F_CUSTOM_STYLES_DIR (one <slug>.json per actor). They appear in the
# Actor dropdown next to the builtins, are selectable by id (speak "style"
# field / A2F_STYLE env), and inherit their base preset's non-slider params
# (tongue*, faceMaskSoftness) so a saved actor is a complete configuration.
# ---------------------------------------------------------------------------

def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return s[:32]


def load_custom_styles() -> dict[str, dict]:
    """Read <dir>/*.json -> {slug: entry}. Bad files are skipped + logged."""
    out: dict[str, dict] = {}
    d = settings.a2f_custom_styles_dir
    if not d:
        return out
    try:
        paths = sorted(Path(d).glob("*.json"))
    except OSError as exc:
        log.warning("custom styles dir unreadable (%s): %s", d, exc)
        return out
    for p in paths:
        try:
            e = json.loads(p.read_text())
            face, bs, _warns = validate_controls(e.get("face_params", {}) or {},
                                                 e.get("bs_multipliers", {}) or {})
            base = e.get("base") if e.get("base") in PRESETS else "claire"
            out[p.stem] = {"label": str(e.get("label") or p.stem),
                           "base": base,
                           "face_params": face,
                           "bs_multipliers": bs,
                           "saved": str(e.get("saved", ""))}
        except Exception as exc:
            log.warning("skipping bad custom actor file %s (%s)", p, exc)
    return out


def save_custom_style(name: str, base: str | None,
                      face_params: object, bs_multipliers: object) -> dict:
    """Validate + persist a tuning-panel state as a named custom actor.

    Returns the stored entry (with its id). Raises ValueError with a
    user-facing message on bad names/bases/keys or when saving is disabled;
    TypeError when the payloads are not objects.
    """
    if not settings.a2f_custom_styles_dir:
        raise ValueError("saving custom actors is disabled "
                         "(A2F_CUSTOM_STYLES_DIR is not set)")
    slug = slugify(name or "")
    if not slug:
        raise ValueError("name must contain letters or digits "
                         "(e.g. 'Matt tuned')")
    if slug in PRESETS:
        raise ValueError(f"{slug!r} is a builtin actor; pick another name")
    base_eff = (base or "").strip().lower() or "claire"
    if base_eff not in PRESETS:
        raise ValueError(f"base must be a builtin actor "
                         f"(claire/mark/james), got {base_eff!r}")
    face, bs, warns = validate_controls(face_params or {}, bs_multipliers or {})
    if warns:
        raise ValueError("rejected: " + "; ".join(warns))

    entry = {"label": (name or "").strip() or slug,
             "base": base_eff,
             "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "face_params": face,
             "bs_multipliers": bs}
    path = Path(settings.a2f_custom_styles_dir) / f"{slug}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)  # atomic-ish: no half-written actors
    log.info("saved custom actor %r -> %s", slug, path)
    return {"id": slug, **entry}


def resolve_actor(name: str) -> dict | None:
    """Resolve an actor by id (builtin preset or custom actor file).

    Returns {"face": {...}|None, "bs": {...}, "label": str} — `face` is the
    COMPLETE face param set to send (builtin: preset ∪ A2F_FACE_PARAMS env
    overrides; custom: base preset ∪ saved params). None when name is blank
    (no actor: server defaults). Raises ValueError for unknown names.
    """
    n = (name or "").strip().lower()
    if not n:
        return None
    if n in PRESETS:
        params = resolve_style(n, settings.a2f_face_params)
        return {"face": params, "bs": {}, "label": n}
    customs = load_custom_styles()
    if n in customs:
        c = customs[n]
        face = dict(PRESETS.get(c["base"], {}))  # inherit non-slider params
        face.update(c["face_params"])
        return {"face": face, "bs": dict(c["bs_multipliers"]), "label": n}
    raise ValueError(
        f"unknown actor {n!r} (builtin: {', '.join(PRESETS)}; "
        f"custom: {', '.join(sorted(customs)) or 'none'})")


def resolve_style(preset: str, overrides_csv: str = "") -> dict[str, float] | None:
    """Build the float_params dict for the stream header.

    Returns None when no preset is named and no overrides are given (send no
    face_params -> the server's YAML defaults apply, pre-2026-12-24
    behaviour). Raises ValueError on unknown preset names, unknown keys or
    non-numeric values.
    """
    preset = (preset or "").strip().lower()
    overrides_csv = (overrides_csv or "").strip()
    if not preset and not overrides_csv:
        return None

    params: dict[str, float] = {}
    if preset:
        if preset not in PRESETS:
            raise ValueError(
                f"unknown A2F_STYLE {preset!r} (available: "
                + ", ".join(sorted(PRESETS)) + ")")
        params.update(PRESETS[preset])

    if overrides_csv:
        for item in overrides_csv.split(","):
            item = item.strip()
            if not item:
                continue
            key, sep, raw = item.partition("=")
            key = key.strip()
            if not sep or key not in VALID_KEYS:
                raise ValueError(
                    f"bad A2F_FACE_PARAMS entry {item!r} (valid keys: "
                    + ", ".join(sorted(VALID_KEYS)) + ")")
            try:
                params[key] = float(raw)
            except ValueError:
                raise ValueError(
                    f"bad A2F_FACE_PARAMS value in {item!r}: not a number") from None
    if not params:
        return None
    return params


def style_label(preset: str, overrides_csv: str = "") -> str:
    """Short label for logs/dumps ('mark', 'mark+custom', 'custom')."""
    preset = (preset or "").strip().lower()
    has_ov = bool((overrides_csv or "").strip())
    if preset and has_ov:
        return f"{preset}+custom"
    return preset or "custom"
