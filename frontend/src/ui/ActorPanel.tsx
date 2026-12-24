/**
 * ActorPanel — right-side tuning panel for A2F motion parameters.
 *
 * Two layers of sliders, layered ON TOP of the selected actor
 * (builtin preset or saved custom actor):
 *   - face-param dials (actor-level: strengths, smoothing, skin, mask,
 *     blink, eyelid/lip offsets) — sent as AudioStreamHeader.face_params
 *   - curated blendshape multipliers (per-shape quirks: jaw size, smile
 *     asymmetry, lip-closure balance, brows) — sent as
 *     blendshape_params.bs_weight_multipliers
 *
 * "Save as actor" persists the current slider state server-side as a
 * named custom actor (POST /api/styles) — it then appears in the Actor
 * dropdown like a builtin.
 *
 * The state applies from the NEXT sentence (the NIM generates per
 * utterance). Values persist in localStorage via the parent (App).
 */

import { useState } from "react";

export interface ControlSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  decimals: number;
  group?: string;
}

export interface PanelCatalog {
  face_params: ControlSpec[];
  bs_multipliers: ControlSpec[];
  bs_default: number;
}

interface Props {
  catalog: PanelCatalog;
  faceValues: Record<string, number>;
  bsValues: Record<string, number>;
  presetLabel: string;
  dirty: boolean;
  onFace: (key: string, value: number) => void;
  onBs: (key: string, value: number) => void;
  onReset: () => void;
  onSave: (name: string) => void;
}

const GROUP_TITLES: Record<string, string> = {
  motion: "Motion",
  eyes: "Eyes",
  lips: "Lips",
  smile: "Smile",
  brows: "Brows",
};

function Slider({ spec, value, onChange }: {
  spec: ControlSpec; value: number; onChange: (v: number) => void;
}) {
  return (
    <label className="ap-row">
      <span className="ap-name">{spec.label}</span>
      <input
        type="range"
        min={spec.min}
        max={spec.max}
        step={spec.step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="ap-val">{value.toFixed(spec.decimals)}</span>
    </label>
  );
}

/** Split a control list into ordered groups (by spec.group, catalog order). */
function grouped(specs: ControlSpec[]): Array<[string, ControlSpec[]]> {
  const groups = new Map<string, ControlSpec[]>();
  for (const spec of specs) {
    const g = spec.group ?? "misc";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g)!.push(spec);
  }
  return [...groups.entries()];
}

export default function ActorPanel({
  catalog, faceValues, bsValues, presetLabel, dirty,
  onFace, onBs, onReset, onSave,
}: Props) {
  const [saveName, setSaveName] = useState("");

  const save = () => {
    const name = saveName.trim();
    if (!name) return;
    onSave(name);
    setSaveName("");
  };

  return (
    <div className="actor-panel">
      <div className="ap-head">
        <span className="ap-title">Actor tuning</span>
        <span className={`ap-state ${dirty ? "tuned" : ""}`}>
          {dirty ? "custom" : presetLabel}
        </span>
        <button className="ap-reset" onClick={onReset} title="Reset to the selected actor preset">Reset</button>
      </div>
      {grouped(catalog.face_params).map(([g, specs]) => (
        <div key={g} className="ap-section">
          <div className="ap-section-title">{GROUP_TITLES[g] ?? g}</div>
          {specs.map((spec) => (
            <Slider key={spec.key} spec={spec} value={faceValues[spec.key]}
                    onChange={(v) => onFace(spec.key, v)} />
          ))}
        </div>
      ))}
      <div className="ap-section">
        <div className="ap-section-title">Blendshape multipliers</div>
        {grouped(catalog.bs_multipliers).map(([g, specs]) => (
          <div key={g} className="ap-subsection">
            <div className="ap-subsection-title">{GROUP_TITLES[g] ?? g}</div>
            {specs.map((spec) => (
              <Slider key={spec.key} spec={spec} value={bsValues[spec.key]}
                      onChange={(v) => onBs(spec.key, v)} />
            ))}
          </div>
        ))}
      </div>
      <div className="ap-save">
        <input
          type="text"
          placeholder="name this actor"
          value={saveName}
          onChange={(e) => setSaveName(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") save(); }}
        />
        <button
          disabled={!saveName.trim()}
          onClick={save}
          title="Save the current slider state as a named actor (appears in the Actor dropdown, stored in ./custom-styles)"
        >
          Save as actor
        </button>
      </div>
      <div className="ap-hint">applies from the next sentence</div>
    </div>
  );
}
