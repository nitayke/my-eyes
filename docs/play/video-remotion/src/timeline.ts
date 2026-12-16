// Every cue in frames (30 fps). scripts/music.py uses the same cue times in seconds.
export const FPS = 30;
export const DURATION = 840; // 28 s

export const T = {
  introIn: 0,
  introOut: 58,
  phoneIn: 46,
  capA: [74, 186] as const,
  flicks: [
    [84, 0, 820],
    [132, 820, 1450],
    [176, 1450, 2168],
  ] as const,
  adHit: 206,
  capB: [196, 246] as const,
  capC: [248, 306] as const,
  rewind: [306, 348] as const,
  swap: 330, // feed B (protected) replaces feed A under the rewind overlay
  capD: [346, 420] as const,
  feedBScroll: [348, 1200, 2168] as const,
  scan1: [390, 420] as const,
  capE: [424, 500] as const,
  feedBScroll2: [500, 2168, 2914] as const,
  scan2: [526, 552] as const,
  capF: [546, 610] as const,
  pushBack: 604,
  chips: [628, 648, 668] as const,
  chipsOut: 712,
  end: 722,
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
