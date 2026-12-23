/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_WS_URL?: string;
  readonly VITE_CHARACTER_GLB?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
