import React from "react";
import { AbsoluteFill, Img, Sequence, staticFile, useCurrentFrame, Easing, interpolate } from "remotion";
import { Audio } from "@remotion/media";
import { BRAND, C, clamp, fontFamily, lerp, noise, sp } from "./theme";
import { DURATION, FEED, T, b } from "./timeline";
import { Kinetic } from "./Kinetic";
import { Phone3D, Pose, SCREEN } from "./Phone3D";
import { Cover, Screen, postTop } from "./Feed";


const scrollAt = (f: number) => {
  let y = 0;
  for (const [s, from, to] of T.flicks) if (f >= s) y = from + (to - from) * sp(f, s, 26, 0.9, 110);
  return y;
};

// how much the ad "owns" the scene: rises when it lands, cut dead by the cover
const danger = (f: number) => lerp(f, T.ad - 3, T.ad + 12, 0, 1) * lerp(f, T.lock - 11, T.lock - 1, 1, 0);

// ---------------- background ----------------
const Background: React.FC = () => {
  const f = useCurrentFrame();
  const d = danger(f);
  const calm = lerp(f, T.lock, T.lock + 30, 0, 1);
  const pulse = interpolate(f, [T.lock, T.lock + 3, T.lock + 40], [0, 1, 0], clamp);
  return (
    <AbsoluteFill style={{ background: `radial-gradient(130% 90% at 50% 8%, ${C.bg2} 0%, ${C.bg1} 38%, ${C.bg0} 100%)` }}>
      <div style={{ position: "absolute", width: 1100, height: 1100, borderRadius: "50%", left: -420 + 80 * Math.sin(f / 70), top: 180 + 60 * Math.cos(f / 90), background: "radial-gradient(closest-side, rgba(61,139,255,.30), transparent)", opacity: 0.6 + 0.4 * calm }} />
      <div style={{ position: "absolute", width: 1000, height: 1000, borderRadius: "50%", right: -460 + 70 * Math.cos(f / 80), top: 1000 + 50 * Math.sin(f / 60), background: "radial-gradient(closest-side, rgba(111,182,255,.22), transparent)" }} />
      <AbsoluteFill style={{ background: "rgba(20,2,18,.72)", opacity: d }} />
      <AbsoluteFill style={{ background: "radial-gradient(70% 46% at 78% 46%, rgba(255,50,130,.42), transparent)", opacity: d * (0.85 + 0.15 * Math.sin(f / 5)) }} />
      <AbsoluteFill style={{ background: "radial-gradient(80% 55% at 50% 50%, rgba(70,150,255,.6), transparent)", opacity: pulse }} />
      <AbsoluteFill style={{ background: "radial-gradient(120% 100% at 50% 50%, transparent 55%, rgba(0,0,0,.55) 100%)" }} />
    </AbsoluteFill>
  );
};

// ---------------- the cover flying onto the picture ----------------
const Slab: React.FC<{ post: number; at: number; dist: number }> = ({ post, at, dist }) => {
  const f = useCurrentFrame();
  const start = at - 15;
  if (f < start || f >= at) return null;
  const p = interpolate(f, [start, at], [0, 1], { ...clamp, easing: Easing.in(Easing.cubic) });
  const top = FEED.statusH + FEED.barH + postTop(post) + FEED.headH + FEED.textH - scrollAt(f);
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        top,
        width: SCREEN.w,
        height: FEED.imgH,
        transform: `translate3d(0px, ${-0.19 * dist * (1 - p)}px, ${dist * (1 - p)}px) rotateX(${-32 * (1 - p)}deg) rotateZ(${7 * (1 - p)}deg)`,
        opacity: lerp(f, start, start + 5, 0, 1),
        borderRadius: 26 * (1 - p),
        overflow: "hidden",
        boxShadow: "0 0 0 3px rgba(130,190,255,.8), 0 0 90px rgba(61,139,255,.75)",
      }}
    >
      <Cover at={at} />
    </div>
  );
};

const Ring: React.FC<{ at: number; top: number }> = ({ at, top }) => {
  const f = useCurrentFrame();
  if (f < at || f > at + 24) return null;
  const p = interpolate(f, [at, at + 24], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) });
  return <div style={{ position: "absolute", left: -260 * p, right: -260 * p, top: top - 200 * p, height: FEED.imgH + 400 * p, borderRadius: 40 + 90 * p, border: `${10 * (1 - p) + 1}px solid rgba(140,200,255,${0.9 * (1 - p)})`, boxShadow: `0 0 70px rgba(61,139,255,${0.8 * (1 - p)})` }} />;
};

// ---------------- the phone with its camera ----------------
const mix = (a: Pose, z: Pose, t: number): Pose => ({
  x: a.x + (z.x - a.x) * t,
  y: a.y + (z.y - a.y) * t,
  z: a.z + (z.z - a.z) * t,
  rx: a.rx + (z.rx - a.rx) * t,
  ry: a.ry + (z.ry - a.ry) * t,
  rz: a.rz + (z.rz - a.rz) * t,
  s: a.s + (z.s - a.s) * t,
});

const PhoneShot: React.FC = () => {
  const f = useCurrentFrame();
  if (f >= T.end) return null;
  const drift = (from: number, to: number) => lerp(f, from, to, 0, 1);
  const enter = sp(f, -6, 19, 1, 80);
  let pose: Pose = mix({ x: 260, y: 1250, z: -300, rx: -38, ry: -50, rz: 14, s: 0.9 }, { x: 0, y: 235, z: 0, rx: 7, ry: -20 + 12 * drift(0, T.ad), rz: 1.5, s: 0.98 }, enter);
  // the ad: the camera swings to the side, we see the light, not the picture
  const side: Pose = { x: -170 - 30 * drift(T.ad, T.lock), y: 200, z: -140, rx: 5, ry: 62 + 6 * drift(T.ad, T.lock), rz: 3, s: 0.98 };
  const out = interpolate(f, [T.ad - 3, T.ad + 26], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) });
  pose = mix(pose, side, out);
  // and slams back to the front as the cover locks
  const front: Pose = { x: 0, y: 250, z: 0, rx: 3, ry: -4 + 12 * drift(T.lock, T.pushBack), rz: 0, s: 1.03 };
  const back = interpolate(f, [T.lock - 22, T.lock], [0, 1], { ...clamp, easing: Easing.in(Easing.cubic) });
  pose = mix(pose, front, back);
  for (const at of [T.lock, T.lock2]) {
    if (f >= at) {
      const k = (at === T.lock ? 1 : 0.45) * Math.exp(-(f - at) / 7) * Math.cos((f - at) / 2.6);
      pose = { ...pose, z: pose.z - 110 * k, rx: pose.rx - 3.5 * k };
    }
  }
  const leave = interpolate(f, [T.pushBack, T.pushBack + 26], [0, 1], { ...clamp, easing: Easing.inOut(Easing.cubic) });
  pose = mix(pose, { x: 0, y: 300, z: -900, rx: 14, ry: 24, rz: -5, s: 1 }, leave);
  const shake = f >= T.ad && f < T.ad + 10 ? (1 - (f - T.ad) / 10) * 8 : 0;
  pose = { ...pose, x: pose.x + noise(f * 7 + 3) * shake, y: pose.y + noise(f * 13) * shake };

  const imgTop = FEED.statusH + FEED.barH + postTop(3) + FEED.headH + FEED.textH - scrollAt(T.lock);
  const gone = lerp(f, T.chipsOut, T.end, 1, 0);
  return (
    <AbsoluteFill style={{ opacity: (1 - 0.72 * leave) * gone, filter: leave > 0.01 ? `blur(${10 * leave}px)` : undefined }}>
      <Phone3D
        pose={pose}
        spill={danger(f)}
        blue={interpolate(f, [T.lock, T.lock + 3, T.lock + 50], [0, 1, 0.2], clamp)}
        sheen={lerp(f, 0, T.end, -30, 40)}
        floating={
          <>
            <Slab post={3} at={T.lock} dist={1250} />
            <Slab post={4} at={T.lock2} dist={420} />
            <Ring at={T.lock} top={imgTop} />
          </>
        }
      >
        <Screen scroll={scrollAt(f)} guard={f >= T.lock} guardPulse={interpolate(f, [T.lock, T.lock + 5, T.lock + 34], [0, 1, 0], clamp)} covers={{ ad: T.lock, summer: T.lock2 }} />
      </Phone3D>
    </AbsoluteFill>
  );
};

// ---------------- features ----------------
const ChipIcon: React.FC<{ kind: number }> = ({ kind }) => {
  const p = { fill: "none", stroke: "#fff", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  return (
    <svg width="64" height="64" viewBox="0 0 24 24">
      {kind === 2 && (
        <g {...p}>
          <circle cx="12" cy="12" r="9" />
          <path d="M8 12.4l2.8 2.8L16 9.6" />
        </g>
      )}
      {kind === 0 && (
        <g {...p}>
          <rect x="4" y="10" width="16" height="11" rx="3" />
          <path d="M8 10V7a4 4 0 0 1 8 0v3" />
          <circle cx="12" cy="15.5" r="1.4" />
        </g>
      )}
      {kind === 1 && (
        <g {...p}>
          <path d="M4 7h10M18 7h2M4 17h2M10 17h10" />
          <circle cx="16" cy="7" r="2.2" />
          <circle cx="8" cy="17" r="2.2" />
        </g>
      )}
    </svg>
  );
};

const CHIPS = [
  ["הכול קורה בטלפון", "אף תמונה לא יוצאת ממנו"],
  ["אתם בוחרים את הרמה", "ארבע רמות, מהקלה ועד המחמירה"],
  ["בלי VPN, בלי תעודה", "מתקינים ומתחילים לגלוש"],
];

const Features: React.FC = () => {
  const f = useCurrentFrame();
  if (f < T.chips[0] - 20 || f > T.chipsOut + 20) return null;
  return (
    <AbsoluteFill style={{ fontFamily, direction: "rtl" }}>
      <Kinetic lines={[["למה", [`${BRAND.word}?`, C.sky]]]} from={T.chips[0] - 14} to={T.chipsOut + 8} top={420} size={96} />
      <div style={{ position: "absolute", top: 680, left: 80, right: 80, display: "flex", flexDirection: "column", gap: 44 }}>
        {CHIPS.map(([title, sub], i) => {
          const s = sp(f, T.chips[i], 15, 0.9, 130);
          const out = lerp(f, T.chipsOut + i * 2, T.chipsOut + i * 2 + 9, 0, 1);
          return (
            <div
              key={i}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 34,
                padding: "40px 44px",
                borderRadius: 44,
                background: C.card,
                border: `1.5px solid ${C.line}`,
                boxShadow: "0 30px 80px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.12)",
                backdropFilter: "blur(14px)",
                opacity: Math.min(1, s * 1.5) * (1 - out),
                translate: `${(1 - s) * 260}px ${-out * 80}px`,
                scale: String(0.92 + 0.08 * s),
              }}
            >
              <div style={{ width: 120, height: 120, flex: "none", borderRadius: 34, background: `linear-gradient(145deg, ${C.sky}, ${C.blue} 55%, #2257c9)`, display: "flex", alignItems: "center", justifyContent: "center", boxShadow: "0 12px 30px rgba(61,139,255,.45)" }}>
                <ChipIcon kind={i} />
              </div>
              <div>
                <div style={{ fontSize: 56, fontWeight: 700, color: "#fff", lineHeight: 1.15 }}>{title}</div>
                <div style={{ fontSize: 36, fontWeight: 500, color: C.mist, marginTop: 8 }}>{sub}</div>
              </div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

// ---------------- end card ----------------
const EndCard: React.FC = () => {
  const f = useCurrentFrame();
  if (f < T.end) return null;
  const e = T.end;
  const icon = sp(f, e, 13, 1, 120);
  const glow = lerp(f, e + 6, e + 40, 0, 1);
  const title = BRAND.word.split("");
  const tag = sp(f, e + 38);
  const sub = sp(f, e + 50);
  const cta = sp(f, e + 64, 14, 1, 130);
  const shimmer = lerp(f, e + 82, e + 112, -40, 140);
  return (
    <AbsoluteFill style={{ fontFamily, direction: "rtl", alignItems: "center", justifyContent: "center", textAlign: "center" }}>
      <div style={{ position: "relative", width: 460, height: 460, marginTop: -120 }}>
        <div style={{ position: "absolute", inset: -220, borderRadius: "50%", background: "radial-gradient(closest-side, rgba(61,139,255,.55), rgba(61,139,255,.12) 55%, transparent)", opacity: glow * (0.85 + 0.15 * Math.sin(f / 9)) }} />
        <div style={{ position: "absolute", inset: -40, borderRadius: "50%", background: "conic-gradient(from 0deg, transparent, rgba(111,182,255,.35), transparent 30%, transparent 50%, rgba(111,182,255,.25), transparent 80%)", rotate: `${f * 0.8}deg`, opacity: glow * 0.7, filter: "blur(10px)" }} />
        <Img src={staticFile("icon.png")} style={{ position: "absolute", inset: 0, width: 460, height: 460, scale: String(0.4 + 0.6 * icon + 0.03 * lerp(f, e + 30, DURATION, 0, 1)), opacity: Math.min(1, icon * 2), filter: "drop-shadow(0 30px 60px rgba(0,0,0,.5))" }} />
      </div>
      <div style={{ display: "flex", justifyContent: "center", marginTop: 20 }}>
        {title.map((ch, i) => {
          const s = sp(f, e + 18 + i * 4, 13, 0.8, 150);
          return (
            <span key={i} style={{ display: "inline-block", fontSize: 200, fontWeight: 700, color: "#fff", lineHeight: 1.05, opacity: Math.min(1, s * 1.4), translate: `0px ${(1 - s) * 90}px`, filter: `blur(${(1 - Math.min(1, s)) * 16}px)`, textShadow: "0 10px 50px rgba(61,139,255,.45)" }}>
              {ch}
            </span>
          );
        })}
      </div>
      <div style={{ fontSize: 72, fontWeight: 700, color: C.ice, marginTop: 6, opacity: tag, translate: `0px ${(1 - tag) * 30}px` }}>גולשים בראש שקט.</div>
      <div style={{ fontSize: 40, fontWeight: 500, color: C.mist, marginTop: 26, opacity: sub, translate: `0px ${(1 - sub) * 24}px` }}>סינון תמונות חכם, ישירות בטלפון · בטא</div>
      <div
        style={{
          position: "relative",
          overflow: "hidden",
          marginTop: 70,
          padding: "32px 64px",
          borderRadius: 70,
          fontSize: 48,
          fontWeight: 700,
          color: "#fff",
          background: `linear-gradient(90deg, #2f7bff, #49b0ff)`,
          boxShadow: "0 16px 60px rgba(60,140,255,.5), inset 0 1px 0 rgba(255,255,255,.4)",
          opacity: Math.min(1, cta * 1.5),
          scale: String(0.8 + 0.2 * cta),
        }}
      >
        הצטרפו לבודקים הראשונים
        <div style={{ position: "absolute", top: 0, bottom: 0, width: 140, left: `${shimmer}%`, background: "linear-gradient(100deg, transparent, rgba(255,255,255,.55), transparent)", rotate: "0deg" }} />
      </div>
    </AbsoluteFill>
  );
};

// ---------------- sound ----------------
// [frame, file, volume, length]. Hits land ON the beat; whooshes start early so their peak meets the move.
const SFX: [number, string, number, number][] = [
  [0, "air-woosh-quick", 0.32, 45],
  ...T.flicks.map(([s], i): [number, string, number, number] => (i % 2 ? [s - 2, "wind-swoosh-short", 0.24, 40] : [s - 5, "swoosh-quick", 0.28, 24])),
  // the ad: hit, then the camera swings to the side; a heart beats while the picture stares at you
  [T.ad - 3, "bass-hit-short", 0.35, 34],
  [T.ad - 3, "air-woosh-deep", 0.4, 60],
  [b(11.5), "heartbeat-single", 0.5, 33],
  [b(13), "heartbeat-single", 0.55, 33],
  [b(14.5), "heartbeat-single", 0.6, 20],
  // the cover: whoosh in, lock on the beat, glassy tail
  [T.lock - 26, "whoosh-fast", 0.6, 30],
  [T.lock - 16, "impact-deep-whoosh", 0.38, 100],
  [T.lock - 1, "lock-quick", 0.5, 33],
  [T.lock, "chime-crystal", 0.24, 60],
  [T.lock2 - 24, "whoosh-fast", 0.32, 30],
  [T.lock2 - 1, "lock-quick", 0.36, 33],
  [T.pushBack - 3, "air-woosh-deep", 0.32, 80],
  ...T.chips.map((c): [number, string, number, number] => [c, "switch-tap", 0.34, 30]),
  [T.end - 16, "impact-deep-whoosh", 0.42, 120],
  [T.end + 65, "shimmer-sparkle-sweep", 0.2, 80],
];

const HEADROOM = 0.68; // keeps the sum below full scale; scripts/master.py sets the final level

const Mix: React.FC<{ music: boolean }> = ({ music }) => (
  <>
    {music && <Audio src={staticFile("music.wav")} volume={0.9 * HEADROOM} />}
    {SFX.map(([at, name, vol, len], i) => (
      <Sequence key={i} from={at} durationInFrames={len} layout="none">
        <Audio src={staticFile(`sfx/${name}.mp3`)} volume={(f) => HEADROOM * vol * interpolate(f, [len - 8, len], [1, 0], clamp)} />
      </Sequence>
    ))}
  </>
);

export const Promo: React.FC<{ music: boolean }> = ({ music }) => (
  <AbsoluteFill style={{ background: C.bg0, overflow: "hidden" }}>
    <Background />
    <PhoneShot />
    <Kinetic lines={[["רק", "רציתם", "לראות"], ["מה", "חדש", "אצל", "החברים"]]} from={T.capA[0]} to={T.capA[1]} top={110} size={92} />
    <Kinetic lines={[[["ופתאום…", C.pink]]]} from={T.capB[0]} to={T.capB[1]} top={140} size={140} />
    <Kinetic lines={[["לא", "ביקשתם"], [["את", C.pink], ["זה.", C.pink]]]} from={T.capC[0]} to={T.capC[1]} top={100} size={116} />
    <Kinetic lines={[[[BRAND.word, C.sky]], ["מזהה", "ומכסה."]]} from={T.capD[0]} to={T.capD[1]} top={90} size={118} />
    <Kinetic lines={[["ואתם", "פשוט"], ["ממשיכים", "לגלוש."]]} from={T.capE[0]} to={T.capE[1]} top={100} size={104} />
    <Kinetic lines={[["וכל", "השאר"], ["נשאר", "רגיל."]]} from={T.capF[0]} to={T.capF[1]} top={100} size={104} />
    <Features />
    <EndCard />
    <Mix music={music} />
  </AbsoluteFill>
);
