import { loadFont } from "@remotion/fonts";
import { spring, interpolate, staticFile } from "remotion";
import { FPS } from "./timeline";

// Local files (the app's own font), so a render never depends on the network.
export const fontFamily = "IBM Plex Sans Hebrew";
for (const [file, weight] of [["regular", "400"], ["medium", "500"], ["semibold", "600"], ["bold", "700"]]) {
  loadFont({ family: fontFamily, url: staticFile(`fonts/ibm_plex_sans_hebrew_${file}.ttf`), weight });
}

// The name is not final (spec 8.1): change it here only.
export const BRAND = { word: "עיניי", tag: "(בטא)" };

export const C = {
  bg0: "#03060d",
  bg1: "#0a1428",
  bg2: "#13274a",
  blue: "#3d8bff",
  sky: "#6fb6ff",
  ice: "#cfe3ff",
  mist: "#9fb5d9",
  pink: "#ff6f9f",
  card: "rgba(14, 24, 44, 0.72)",
  line: "rgba(120, 170, 255, 0.28)",
};

export const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;

// spring that starts at `start` (frames); 0 before it.
export const sp = (frame: number, start: number, damping = 200, mass = 1, stiffness = 100) =>
  spring({ frame: frame - start, fps: FPS, config: { damping, mass, stiffness } });

export const lerp = (frame: number, a: number, b: number, from: number, to: number) =>
  interpolate(frame, [a, b], [from, to], clamp);

// deterministic hash noise in [-1, 1]
export const noise = (i: number) => {
  const x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
};
