# Face quality dumps

One JSON per utterance, written by the backend (`FACE_DUMP_DIR=/dumps`,
bind-mounted here). Produced by the live server or by
`backend/scripts/dump_utterance.py`; analyzed with
`backend/scripts/face_report.py`.

Ground rule: every A/B comparison uses the same test sentence, and the first
recording is the baseline.
