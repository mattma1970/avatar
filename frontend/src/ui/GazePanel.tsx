/**
 * GazePanel — the "Head Control" panel (topbar toggle): gaze calibration
 * (auto eye contact, manual resting head/eye offsets) plus the
 * conversational head motion section (AVA-31: on/off, magnitude, nod
 * shape knobs). The name is "Head Control" because the panel owns the
 * character's head presence, not just the gaze; the code keeps the
 * Gaze* identifiers (the config type predates the role, and the
 * localStorage keys must stay stable so saved settings survive).
 * Per-character persisted via the parent (App): rigs differ, so should
 * their calibration.
 */

import type { GazeConfig, GazeMode } from "../avatar/gaze";

interface Props {
  cfg: GazeConfig;
  mode: GazeMode | null;
  onChange: (cfg: GazeConfig) => void;
  onReset: () => void;
}

const MODE_NOTE: Record<GazeMode, string> = {
  bones: "eye bones + head — full tracking",
  eyesOnly: "eye bones — eyes track, head offsets via sway",
  morphs: "eyeLook morphs + pivot — approximated tracking",
  pivot: "no eye rig — manual head offset only",
};

function Row({ label, value, min, max, onChange, title }: {
  label: string; value: number; min: number; max: number;
  onChange: (v: number) => void; title?: string;
}) {
  return (
    <label className="gaze-row" title={title}>
      <span>{label}</span>
      <input
        type="range" min={min} max={max} step={0.5} value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="gaze-val">{value > 0 ? "+" : ""}{value.toFixed(0)}°</span>
    </label>
  );
}

export default function GazePanel({ cfg, mode, onChange, onReset }: Props) {
  const set = (patch: Partial<GazeConfig>) => onChange({ ...cfg, ...patch });
  const mixTotal = Math.max(1, cfg.speechMixNod + cfg.speechMixRotate + cfg.speechMixLean);
  const mixPct = (v: number) => Math.round((100 * v) / mixTotal);
  return (
    <div className="gaze-panel">
      <div className="gaze-head">
        <span>Head Control</span>
        <button className="gaze-reset" title="Reset to defaults" onClick={onReset}>Reset</button>
      </div>
      <label className="gaze-row" title="Eyes find the camera wherever you drag/zoom the view; head follows a little. Micro-motion keeps it alive.">
        <input
          type="checkbox" checked={cfg.auto}
          onChange={(e) => set({ auto: e.target.checked })}
        />
        <span>Eye contact with camera</span>
      </label>
      <div className="gaze-sep" />
      <Row label="Head yaw" value={cfg.headYaw} min={-25} max={25}
        onChange={(v) => set({ headYaw: v })}
        title="Resting head turn (art direction; auto contact still holds on top)" />
      <Row label="Head pitch" value={cfg.headPitch} min={-15} max={15}
        onChange={(v) => set({ headPitch: v })}
        title="Resting head tilt (negative = look down)" />
      <Row label="Eye yaw" value={cfg.eyeYaw} min={-15} max={15}
        onChange={(v) => set({ eyeYaw: v })}
        title="Fine resting eye turn" />
      <Row label="Eye pitch" value={cfg.eyePitch} min={-10} max={10}
        onChange={(v) => set({ eyePitch: v })}
        title="Fine resting eye tilt" />
      <div className="gaze-sep" />
      <label className="gaze-row" title="AVA-31: small speech-correlated head motion — emphasis nods and slow drift while the avatar talks, affirmation nods while you talk. Nothing while idle or thinking.">
        <input
          type="checkbox" checked={cfg.speechHead}
          onChange={(e) => set({ speechHead: e.target.checked })}
        />
        <span>Conversational head motion</span>
      </label>
      <label className="gaze-row" title="Magnitude of the conversational head motion (1 = default; capped in code so no setting can misbehave).">
        <span>Motion amount</span>
        <input
          type="range" min={0} max={2} step={0.1} value={cfg.speechGain}
          onChange={(e) => set({ speechGain: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechGain.toFixed(1)}×</span>
      </label>
      <label className="gaze-row" title="Ceiling for every head action — nods, rotates and leans. A barely-emphasized syllable uses a quarter of this, a strong one the full amount.">
        <span>Action max</span>
        <input
          type="range" min={1} max={8} step={0.5} value={cfg.speechNodMax}
          onChange={(e) => set({ speechNodMax: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechNodMax.toFixed(1)}°</span>
      </label>
      <label className="gaze-row" title="How quickly a nod dips down, in seconds — lower is snappier.">
        <span>Nod speed</span>
        <input
          type="range" min={0.06} max={0.5} step={0.02} value={cfg.speechNodDip}
          onChange={(e) => set({ speechNodDip: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechNodDip.toFixed(2)}s</span>
      </label>
      <label className="gaze-row" title="How quickly the head comes back up after a nod, in seconds — lower is snappier.">
        <span>Nod recovery</span>
        <input
          type="range" min={0.15} max={1.2} step={0.05} value={cfg.speechNodRecover}
          onChange={(e) => set({ speechNodRecover: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechNodRecover.toFixed(2)}s</span>
      </label>
      <label className="gaze-row" title="Minimum seconds between emphasis nods — raise to nod less often. Under constant emphasis nods still space themselves out further on their own.">
        <span>Nod gap</span>
        <input
          type="range" min={0.2} max={6} step={0.1} value={cfg.speechNodGap}
          onChange={(e) => set({ speechNodGap: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechNodGap.toFixed(1)}s</span>
      </label>
      <label className="gaze-row" title="How much louder than the recent average a moment must be to act, in standard deviations — lower = more sensitive (more actions). At very low values the absolute-jump floor becomes the real gate, and the gap/cap throttling keeps it from firing constantly.">
        <span>Action trigger</span>
        <input
          type="range" min={0.1} max={5} step={0.1} value={cfg.speechNodTrigger}
          onChange={(e) => set({ speechNodTrigger: Number(e.target.value) })}
        />
        <span className="gaze-val">{cfg.speechNodTrigger.toFixed(1)}σ</span>
      </label>
      <div className="gaze-sep" />
      <div className="gaze-note" style={{ marginBottom: 4 }}>
        Action mix ({mixPct(cfg.speechMixNod)}% nod · {mixPct(cfg.speechMixRotate)}% rotate · {mixPct(cfg.speechMixLean)}% lean — shares auto-balance)
      </div>
      <label className="gaze-row" title="How often emphasis and affirmations produce a NOD (a pitch dip with a small random side turn).">
        <span>Nod share</span>
        <input
          type="range" min={0} max={100} step={5} value={cfg.speechMixNod}
          onChange={(e) => set({ speechMixNod: Number(e.target.value) })}
        />
        <span className="gaze-val">{mixPct(cfg.speechMixNod)}%</span>
      </label>
      <label className="gaze-row" title="How often emphasis and affirmations produce a ROTATE (a small head turn, randomly left or right).">
        <span>Rotate share</span>
        <input
          type="range" min={0} max={100} step={5} value={cfg.speechMixRotate}
          onChange={(e) => set({ speechMixRotate: Number(e.target.value) })}
        />
        <span className="gaze-val">{mixPct(cfg.speechMixRotate)}%</span>
      </label>
      <label className="gaze-row" title="How often emphasis and affirmations produce a LEAN (a small head tilt, randomly left or right).">
        <span>Lean share</span>
        <input
          type="range" min={0} max={100} step={5} value={cfg.speechMixLean}
          onChange={(e) => set({ speechMixLean: Number(e.target.value) })}
        />
        <span className="gaze-val">{mixPct(cfg.speechMixLean)}%</span>
      </label>
      <div className="gaze-note">
        {mode ? `rig: ${MODE_NOTE[mode]}` : "no gaze rig"}
      </div>
    </div>
  );
}
