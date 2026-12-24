"""Kokoro voice catalog — the English voices of hexgrad/Kokoro-82M.

Kokoro ships ~54 voice packs, but only the English ones work with the single
KPipeline(lang_code='a') built at startup (other languages need their own
G2P frontend). Voice packs download on demand from the HF repo into the
models volume on first use (a few MB each) and are cached by the pipeline
thereafter — only af_heart is pre-cached by the initial model download.

No Australian voices exist in Kokoro-82M: English accents are US ('a') and
UK ('b') only. Closest male read to Australian: bm_george / bm_daniel /
bm_fable / bm_lewis.

Kokoro also supports blending voices by passing a comma-separated id list
("bm_george,am_michael"); deliberately NOT offered here to keep the UI and
validation simple.
"""

from __future__ import annotations

# (id, display name, accent, gender) — US first, then UK; male before female.
_CATALOG: list[tuple[str, str, str, str]] = [
    # American male
    ("am_adam", "Adam", "US", "male"),
    ("am_echo", "Echo", "US", "male"),
    ("am_eric", "Eric", "US", "male"),
    ("am_fenrir", "Fenrir", "US", "male"),
    ("am_liam", "Liam", "US", "male"),
    ("am_michael", "Michael", "US", "male"),
    ("am_onyx", "Onyx", "US", "male"),
    ("am_puck", "Puck", "US", "male"),
    ("am_santa", "Santa", "US", "male"),
    # American female
    ("af_alloy", "Alloy", "US", "female"),
    ("af_aoede", "Aoede", "US", "female"),
    ("af_bella", "Bella", "US", "female"),
    ("af_heart", "Heart", "US", "female"),
    ("af_jessica", "Jessica", "US", "female"),
    ("af_kore", "Kore", "US", "female"),
    ("af_nicole", "Nicole", "US", "female"),
    ("af_nova", "Nova", "US", "female"),
    ("af_river", "River", "US", "female"),
    ("af_sarah", "Sarah", "US", "female"),
    ("af_sky", "Sky", "US", "female"),
    # British male
    ("bm_daniel", "Daniel", "UK", "male"),
    ("bm_fable", "Fable", "UK", "male"),
    ("bm_george", "George", "UK", "male"),
    ("bm_lewis", "Lewis", "UK", "male"),
    # British female
    ("bf_alice", "Alice", "UK", "female"),
    ("bf_emma", "Emma", "UK", "female"),
    ("bf_isabella", "Isabella", "UK", "female"),
    ("bf_lily", "Lily", "UK", "female"),
]

VOICE_IDS = frozenset(v[0] for v in _CATALOG)


def voice_list() -> list[dict]:
    """Voice metadata for the UI dropdown, in display order."""
    return [
        {"id": vid, "name": name, "accent": accent, "gender": gender,
         "label": f"{name} · {accent} {gender}"}
        for vid, name, accent, gender in _CATALOG
    ]
