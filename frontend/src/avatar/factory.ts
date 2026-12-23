import { ARKitGLBAvatar } from "./ARKitGLBAvatar";
import { ProceduralTestAvatar } from "./ProceduralTestAvatar";
import type { AvatarRenderer } from "./types";

export type AvatarKind = "procedural" | "glb";

export function createAvatar(kind: AvatarKind, url?: string): AvatarRenderer {
  if (kind === "glb") {
    if (!url) throw new Error("createAvatar('glb') requires a url");
    return new ARKitGLBAvatar(url);
  }
  return new ProceduralTestAvatar();
}

/** Optional env override for the default GLB character; arkit52.glb
 *  (the audited 52-morph head) ships with the frontend and is the default. */
export const DEFAULT_CHARACTER_GLB: string =
  (import.meta.env.VITE_CHARACTER_GLB as string | undefined) ?? "/characters/arkit52.glb";
