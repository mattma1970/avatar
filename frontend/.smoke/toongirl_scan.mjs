#!/usr/bin/env node
/** Deep scan of toongirl.glb: materials, textures (embedded vs external),
 *  extensions, geometry sizes, and rig bone names (facial bones?). */
import { readFileSync } from "node:fs";

const path = "public/characters/toongirl.glb";
const buf = readFileSync(path);
const jsonLen = buf.readUInt32LE(12);
const json = JSON.parse(buf.slice(20, 20 + jsonLen).toString("utf8"));
const binStart = 20 + jsonLen + 8;
const binLen = buf.readUInt32LE(16 + jsonLen + 0); // chunk length at 12+jsonLen+... careful

console.log(`file: ${path}  (${(buf.length / 1e6).toFixed(1)} MB)`);
console.log(`nodes: ${json.nodes?.length}, meshes: ${json.meshes?.length}, skins: ${json.skins?.length}, animations: ${json.animations?.length}`);
console.log(`extensionsUsed: ${JSON.stringify(json.extensionsUsed ?? [])}`);
console.log(`extensionsRequired: ${JSON.stringify(json.extensionsRequired ?? [])}`);

// ---- images: embedded (bufferView) or external (uri)? --------------------
const images = json.images ?? [];
console.log(`\nimages: ${images.length}`);
for (const im of images.slice(0, 30)) {
  if (im.bufferView !== undefined) {
    const bv = json.bufferViews[im.bufferView];
    console.log(`  "${im.name ?? im.uri ?? "?"}" embedded, ${(bv.byteLength / 1e6).toFixed(2)} MB, mime ${im.mimeType}`);
  } else {
    console.log(`  "${im.uri}" EXTERNAL (uri)`);
  }
}

// ---- materials ------------------------------------------------------------
const mats = json.materials ?? [];
console.log(`\nmaterials: ${mats.length}`);
for (const m of mats.slice(0, 15)) {
  const pbr = m.pbrMetallicRoughness ?? {};
  const tex = pbr.baseColorTexture?.index;
  console.log(`  "${m.name}": baseColorTex=${tex ?? "-"} rough=${pbr.roughnessFactor ?? "?"} alphaMode=${m.alphaMode ?? "OPAQUE"}`);
}

// ---- geometry stats ---------------------------------------------------------
let totalVerts = 0, totalPrims = 0;
const primsWithMorphs = 0;
for (const mesh of json.meshes ?? []) {
  for (const p of mesh.primitives ?? []) {
    totalPrims++;
    const posAcc = json.accessors[p.attributes.POSITION];
    if (posAcc?.count) totalVerts += posAcc.count;
  }
}
console.log(`\nprimitives: ${totalPrims}, total vertices: ${totalVerts}`);
for (const mesh of json.meshes ?? []) {
  const hasTargets = (mesh.primitives ?? []).some((p) => p.targets);
  const v = (json.accessors[mesh.primitives?.[0]?.attributes?.POSITION]?.count) ?? 0;
  console.log(`  mesh "${mesh.name}": ${(mesh.primitives ?? []).length} prims, ~${v} verts${hasTargets ? " HAS MORPH TARGETS" : ""}`);
}

// ---- rig: bone names — any facial bones? -----------------------------------
const skin = json.skins?.[0];
if (skin) {
  const names = skin.joints.map((j) => json.nodes[j]?.name ?? "?");
  console.log(`\nskin "${skin.name}": ${skin.joints.length} joints`);
  const facial = names.filter((n) =>
    /jaw|mouth|lip|cheek|brow|eye|tongue|teeth|blink|smile|face|head/i.test(n));
  console.log(`facial/head-ish bones (${facial.length}): ${facial.slice(0, 40).join(", ")}`);
  const spine = names.filter((n) => /hip|spine|neck|arm|hand|leg|foot/i.test(n));
  console.log(`body bones (${spine.length}): ${spine.slice(0, 25).join(", ")}...`);
}

// ---- BIN chunk composition: where do the 90 MB go? ---------------------------
const binChunkLen = buf.readUInt32LE(20 + jsonLen - 4 + 4); // wrong calc guard
// proper: chunk header is at 20+jsonLen: [len(uint32), type(uint32)]
const chunkLen = buf.readUInt32LE(20 + jsonLen);
const chunkType = buf.readUInt32LE(20 + jsonLen + 4);
console.log(`\nBIN chunk: ${(chunkLen / 1e6).toFixed(1)} MB (type ${chunkType.toString(16)})`);
// sum accessor + bufferView usage vs chunk size
let accBytes = 0;
for (const a of json.accessors ?? []) {
  if (a.bufferView !== undefined) {
    const bv = json.bufferViews[a.bufferView];
    accBytes += (a.count ?? 0) * compSize(a) * numComp(a);
  }
}
function compSize(a) { return { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }[a.componentType] ?? 4; }
function numComp(a) { return { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[a.type] ?? 1; }
console.log(`accessor data: ~${(accBytes / 1e6).toFixed(1)} MB (rest of the chunk = embedded images)`);
