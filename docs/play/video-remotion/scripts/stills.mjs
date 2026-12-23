// Fast visual check: renders several frames in one browser, in parallel, then tiles them.
// node scripts/stills.mjs <outDir> 30 95 180 ...
import { bundle } from "@remotion/bundler";
import { openBrowser, renderStill, selectComposition } from "@remotion/renderer";
import { execFileSync } from "node:child_process";
import { mkdirSync, rmSync } from "node:fs";
import path from "node:path";

const [dir, ...frames] = process.argv.slice(2);
rmSync(path.join(dir, "stills"), { recursive: true, force: true });
mkdirSync(path.join(dir, "stills"), { recursive: true });
const serveUrl = await bundle({ entryPoint: path.resolve("src/index.ts"), rspack: true });
const chromiumOptions = { gl: "angle" };
const browser = await openBrowser("chrome", { chromiumOptions });
const composition = await selectComposition({ serveUrl, id: "Promo", puppeteerInstance: browser, chromiumOptions });
const queue = frames.map((frame, i) => [Number(frame), i]);
const worker = async () => {
  for (let job; (job = queue.shift()); ) {
    const output = path.join(dir, "stills", `${String(job[1]).padStart(3, "0")}.png`);
    await renderStill({ serveUrl, composition, frame: job[0], output, scale: 0.4, puppeteerInstance: browser, chromiumOptions });
  }
};
await Promise.all([worker(), worker(), worker(), worker()]);
await browser.close({ silent: true });
const cols = Math.min(6, frames.length);
execFileSync("ffmpeg", ["-v", "error", "-y", "-i", path.join(dir, "stills", "%03d.png"), "-vf", `tile=${cols}x${Math.ceil(frames.length / cols)}`, "-frames:v", "1", path.join(dir, "sheet.png")]);
