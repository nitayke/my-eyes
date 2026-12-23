// The cut lives in cues.json (beats); everything here is derived from it, in frames.
import cues from "./cues.json";

export const FPS = 30;
export const BEAT = (60 / cues.bpm) * FPS; // 18 frames
export const b = (beats: number) => Math.round(beats * BEAT);
export const DURATION = b(cues.total);

export const T = {
  flicks: [
    [b(cues.flicks[0]), 0, 712],
    [b(cues.flicks[1]), 712, 1440],
    [b(cues.flicks[2]), 1440, 2168],
    [b(cues.flickB), 2168, 2992],
    [b(cues.flickC), 2992, 3720],
  ] as const,
  ad: b(cues.ad),
  lock: b(cues.lock),
  lock2: b(cues.lock2),
  pushBack: b(cues.pushBack),
  chips: cues.chips.map(b),
  chipsOut: b(cues.end) - 10,
  end: b(cues.end),
  capA: [b(1), b(9)] as const,
  capB: [b(10), b(12.7)] as const,
  capC: [b(13), b(15.7)] as const,
  capD: [b(16.3), b(21)] as const,
  capE: [b(21.3), b(25)] as const,
  capF: [b(25.3), b(29.8)] as const,
};

// Feed geometry (px inside the phone screen).
export const FEED = {
  statusH: 56,
  barH: 110,
  headH: 108,
  textH: 58,
  imgH: 470,
  btnH: 96,
  actsH: 78,
  gap: 14,
};
