import { loadFont } from "@remotion/google-fonts/IBMPlexSansHebrew";
import { spring, interpolate } from "remotion";
import { FPS } from "./timeline";

export const { fontFamily } = loadFont("normal", {
  weights: ["400", "500", "600", "700"],
  subsets: ["hebrew", "latin"],
});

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
