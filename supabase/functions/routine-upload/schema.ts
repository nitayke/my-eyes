// Strict validator for routine full-screen captures (spike flavor only, user 17 Dec 2026).
// Runs in Deno (Supabase Edge Functions) and in Node 22 (--experimental-strip-types) for tests.

const ID_RE = /^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$/;
const INSTALL_RE = /^[0-9a-f]{8}$/;
const PKG_RE = /^[A-Za-z0-9_.-]{1,128}$/;
const VER_RE = /^[A-Za-z0-9._-]{1,64}$/;

export const SCORE_KEYS = ["woman", "casual", "reveal", "man", "nude", "strong"] as const;
export const MAX_IMAGE_BYTES = 450 * 1024;
export const MAX_REGIONS = 40;

const ALLOWED_META_KEYS = new Set([
  "id",
  "install",
  "kind",
  "pkg",
  "level",
  "block_men",
  "frame_size",
  "nude_gate",
  "regions",
  "app_version",
  "created_at",
]);

export interface ValidatedRoutineUpload {
  install: string;
  id: string;
  meta: Record<string, unknown>;
  imageBytes: Uint8Array;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function isIntIn(v: unknown, lo: number, hi: number): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi;
}

function decodeBase64(b64: string): Uint8Array | null {
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(b64) || b64.length % 4 !== 0) return null;
  if (Math.floor((b64.length * 3) / 4) > MAX_IMAGE_BYTES + 4) return null;
  try {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  } catch {
    return null;
  }
}

export function validateRoutineUpload(body: unknown): ValidatedRoutineUpload | null {
  if (!isPlainObject(body)) return null;
  for (const k of Object.keys(body)) {
    if (k !== "meta" && k !== "image_b64") return null;
  }
  const rawMeta = body.meta;
  if (!isPlainObject(rawMeta)) return null;
  for (const k of Object.keys(rawMeta)) {
    if (!ALLOWED_META_KEYS.has(k)) return null;
  }

  const id = rawMeta.id;
  const install = rawMeta.install;
  const kind = rawMeta.kind;
  const pkg = rawMeta.pkg;
  const level = rawMeta.level;
  const blockMen = rawMeta.block_men;
  const frameSize = rawMeta.frame_size;
  const nudeGate = rawMeta.nude_gate;
  const regions = rawMeta.regions;
  const appVersion = rawMeta.app_version;
  const createdAt = rawMeta.created_at;

  if (typeof id !== "string" || !ID_RE.test(id)) return null;
  if (typeof install !== "string" || !INSTALL_RE.test(install)) return null;
  if (kind !== "routine") return null;
  if (typeof pkg !== "string" || !PKG_RE.test(pkg)) return null;
  if (!isIntIn(level, 0, 4)) return null;
  if (typeof blockMen !== "boolean") return null;
  if (!Array.isArray(frameSize) || frameSize.length !== 2 || !frameSize.every((n) => isIntIn(n, 1, 10000))) return null;
  if (!isFiniteNum(nudeGate) || nudeGate < 0 || nudeGate > 1) return null;
  if (!Array.isArray(regions) || regions.length > MAX_REGIONS) return null;
  if (typeof appVersion !== "string" || !VER_RE.test(appVersion)) return null;
  if (!isFiniteNum(createdAt) || createdAt < 1_700_000_000_000 || createdAt > 2_500_000_000_000) return null;

  for (const reg of regions) {
    if (!isPlainObject(reg)) return null;
    for (const k of Object.keys(reg)) {
      if (k !== "box" && k !== "covered" && k !== "scores") return null;
    }
    if (!Array.isArray(reg.box) || reg.box.length !== 4 || !reg.box.every((n) => isIntIn(n, 0, 10000))) return null;
    if (typeof reg.covered !== "boolean") return null;
    if (reg.scores !== undefined) {
      if (!isPlainObject(reg.scores)) return null;
      for (const k of Object.keys(reg.scores)) {
        if (!(SCORE_KEYS as readonly string[]).includes(k)) return null;
        const v = reg.scores[k];
        if (!isFiniteNum(v) || v < 0 || v > 1) return null;
      }
      // Server-side defense-in-depth nudity gate: reject the entire routine screenshot if any region is suspected nude.
      if (typeof reg.scores.nude === "number" && reg.scores.nude >= nudeGate) return null;
    }
  }

  if (typeof body.image_b64 !== "string" || body.image_b64.length === 0) return null;
  const decoded = decodeBase64(body.image_b64);
  if (!decoded || decoded.length < 4 || decoded.length > MAX_IMAGE_BYTES) return null;
  if (decoded[0] !== 0xff || decoded[1] !== 0xd8 || decoded[2] !== 0xff) return null;

  return { install, id, meta: { ...rawMeta }, imageBytes: decoded };
}
