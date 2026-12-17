// Strict validator for collector-flavor error reports (spec 6.2.7, user 17 Dec 2026).
// Runs in Deno (Supabase Edge Functions) and in Node 22 (--experimental-strip-types) for tests.

const ID_RE = /^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$/;
const INSTALL_RE = /^[0-9a-f]{8}$/;
const PKG_RE = /^[A-Za-z0-9_.-]{1,128}$/;
const VER_RE = /^[A-Za-z0-9._-]{1,64}$/;
const REASON_RE = /^[a-z_]{1,32}$/;

export const CATEGORIES_FN = new Set(["nude", "reveal", "casual", "woman", "man"]);
export const CATEGORIES_FP = new Set(["no_person", "modest", "man_dressed", "drawing", "other"]);
export const SCORE_KEYS = ["woman", "casual", "reveal", "man", "nude", "strong"] as const;

export const MAX_IMAGE_BYTES = 450 * 1024; // 512px JPEG at q90 is typically 20-80 KB

const ALLOWED_META_KEYS = new Set([
  "id",
  "install",
  "kind",
  "category",
  "pkg",
  "frame_age_s",
  "level",
  "block_men",
  "covered",
  "drawn_by_user",
  "box",
  "frame_size",
  "scores",
  "nude_gate",
  "image",
  "no_image_reason",
  "app_version",
  "created_at",
]);

export interface ValidatedUpload {
  install: string;
  id: string;
  meta: Record<string, unknown>;
  imageBytes: Uint8Array | null;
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
  // Rough upper bound before decoding to avoid allocating huge buffers.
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

export function validateUpload(body: unknown): ValidatedUpload | null {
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
  const category = rawMeta.category;
  const pkg = rawMeta.pkg;
  const level = rawMeta.level;
  const blockMen = rawMeta.block_men;
  const covered = rawMeta.covered;
  const drawnByUser = rawMeta.drawn_by_user;
  const box = rawMeta.box;
  const frameSize = rawMeta.frame_size;
  const imageFlag = rawMeta.image;
  const appVersion = rawMeta.app_version;
  const createdAt = rawMeta.created_at;

  if (typeof id !== "string" || !ID_RE.test(id)) return null;
  if (typeof install !== "string" || !INSTALL_RE.test(install)) return null;
  if (kind !== "fp" && kind !== "fn") return null;
  if (typeof category !== "string") return null;
  if (kind === "fn" && !CATEGORIES_FN.has(category)) return null;
  if (kind === "fp" && !CATEGORIES_FP.has(category)) return null;
  if (typeof pkg !== "string" || !PKG_RE.test(pkg)) return null;
  if (!isIntIn(level, 0, 4)) return null;
  if (typeof blockMen !== "boolean" || typeof covered !== "boolean" || typeof drawnByUser !== "boolean") return null;
  if (!Array.isArray(box) || box.length !== 4 || !box.every((n) => isIntIn(n, 0, 10000))) return null;
  if (!Array.isArray(frameSize) || frameSize.length !== 2 || !frameSize.every((n) => isIntIn(n, 1, 10000))) return null;
  if (typeof imageFlag !== "boolean") return null;
  if (typeof appVersion !== "string" || !VER_RE.test(appVersion)) return null;
  if (!isFiniteNum(createdAt) || createdAt < 1_700_000_000_000 || createdAt > 2_500_000_000_000) return null;

  if (rawMeta.frame_age_s !== undefined && !isIntIn(rawMeta.frame_age_s, 0, 86400)) return null;
  if (rawMeta.nude_gate !== undefined && (!isFiniteNum(rawMeta.nude_gate) || rawMeta.nude_gate < 0 || rawMeta.nude_gate > 1)) {
    return null;
  }
  if (rawMeta.no_image_reason !== undefined && (typeof rawMeta.no_image_reason !== "string" || !REASON_RE.test(rawMeta.no_image_reason))) {
    return null;
  }

  let nudeScore: number | null = null;
  if (rawMeta.scores !== undefined) {
    if (!isPlainObject(rawMeta.scores)) return null;
    for (const k of Object.keys(rawMeta.scores)) {
      if (!(SCORE_KEYS as readonly string[]).includes(k)) return null;
      const v = rawMeta.scores[k];
      if (!isFiniteNum(v) || v < 0 || v > 1) return null;
    }
    if (typeof rawMeta.scores.nude === "number") nudeScore = rawMeta.scores.nude;
  }

  const meta: Record<string, unknown> = { ...rawMeta };

  // Server-side defense-in-depth nudity gate: never store suspected nudity crops.
  const nudeGate = typeof rawMeta.nude_gate === "number" ? rawMeta.nude_gate : 0.3;
  const serverSuspectNude = category === "nude" || (nudeScore !== null && nudeScore >= nudeGate);

  let imageBytes: Uint8Array | null = null;
  if (body.image_b64 !== undefined) {
    if (typeof body.image_b64 !== "string" || body.image_b64.length === 0) return null;
    const decoded = decodeBase64(body.image_b64);
    if (!decoded || decoded.length < 4 || decoded.length > MAX_IMAGE_BYTES) return null;
    // Must be a real JPEG (FF D8 FF magic header).
    if (decoded[0] !== 0xff || decoded[1] !== 0xd8 || decoded[2] !== 0xff) return null;
    if (!serverSuspectNude && imageFlag) {
      imageBytes = decoded;
    } else if (serverSuspectNude) {
      meta.image = false;
      meta.no_image_reason = "server_nude_gate";
    }
  } else if (imageFlag) {
    // Client claimed image=true but sent no image_b64.
    return null;
  }

  return { install, id, meta, imageBytes };
}
