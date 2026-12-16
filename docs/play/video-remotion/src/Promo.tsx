import React from "react";
import { AbsoluteFill, Img, Sequence, staticFile, useCurrentFrame, Easing, interpolate } from "remotion";
import { Audio } from "@remotion/media";
import { C, clamp, fontFamily, lerp, noise, sp } from "./theme";
import { T } from "./timeline";
import { Kinetic } from "./Kinetic";
import { Phone, PHONE } from "./Phone";
import { Screen } from "./Feed";

// ---------------- scroll curves ----------------
const scrollA = (f: number) => {
  let y = 0;
  for (const [s, from, to] of T.flicks) {
    if (f >= s) y = from + (to - from) * sp(f, s, 26, 0.9, 120);
  }
  return y;
};
const scrollB = (f: number) => {
  const [s1, a1, b1] = T.feedBScroll;
  const [s2, a2, b2] = T.feedBScroll2;
  if (f >= s2) return a2 + (b2 - a2) * sp(f, s2, 26, 0.9, 110);
  // during the rewind the protected feed is shown scrolling back up, then it scrolls down again
  if (f < s1) return interpolate(f, [T.swap, s1], [1500, a1], { ...clamp, easing: Easing.out(Easing.cubic) });
  return a1 + (b1 - a1) * sp(f, s1, 26, 1, 90);
};

// ---------------- background ----------------
const Background: React.FC = () => {
  const f = useCurrentFrame();
  const danger = lerp(f, T.adHit - 4, T.adHit + 10, 0, 1) * lerp(f, T.rewind[0], T.rewind[1], 1, 0);
  const calm = lerp(f, T.rewind[1], T.rewind[1] + 40, 0, 1);
  return (
    <AbsoluteFill style={{ background: `radial-gradient(130% 90% at 50% 8%, ${C.bg2} 0%, ${C.bg1} 38%, ${C.bg0} 100%)` }}>
      <div style={{ position: "absolute", width: 1100, height: 1100, borderRadius: "50%", left: -420 + 80 * Math.sin(f / 70), top: 180 + 60 * Math.cos(f / 90), background: "radial-gradient(closest-side, rgba(61,139,255,.30), transparent)", opacity: 0.6 + 0.4 * calm }} />
      <div style={{ position: "absolute", width: 1000, height: 1000, borderRadius: "50%", right: -460 + 70 * Math.cos(f / 80), top: 1000 + 50 * Math.sin(f / 60), background: "radial-gradient(closest-side, rgba(111,182,255,.22), transparent)" }} />
      <AbsoluteFill style={{ background: "radial-gradient(90% 70% at 50% 45%, rgba(255,60,120,.30), transparent)", opacity: danger }} />
      <AbsoluteFill style={{ background: "radial-gradient(120% 100% at 50% 50%, transparent 55%, rgba(0,0,0,.55) 100%)" }} />
    </AbsoluteFill>
  );
};

// ---------------- intro ----------------
const Intro: React.FC = () => (
  <Kinetic lines={[["גוללים", "רגע"], ["בפיד…"]]} from={6} to={T.introOut} top={720} size={120} stagger={6} />
);

// ---------------- rewind overlay ----------------
const Rewind: React.FC = () => {
  const f = useCurrentFrame();
  const [a, b] = T.rewind;
  if (f < a || f > b) return null;
  const o = interpolate(f, [a, a + 5, b - 8, b], [0, 1, 1, 0], clamp);
  const flash = interpolate(f, [T.swap - 2, T.swap, T.swap + 5], [0, 0.85, 0], clamp);
  return (
    <div style={{ position: "absolute", inset: 0, zIndex: 25, opacity: o }}>
      <div style={{ position: "absolute", inset: 0, background: "rgba(4,8,18,.55)" }} />
      <div style={{ position: "absolute", inset: 0, background: "repeating-linear-gradient(0deg, rgba(255,255,255,.07) 0 3px, transparent 3px 9px)" }} />
      {[0, 1, 2].map((i) => {
        const y = ((noise(f * 3 + i) + 1) / 2) * 1500;
        return <div key={i} style={{ position: "absolute", left: 0, right: 0, top: y, height: 26 + 30 * Math.abs(noise(f + i * 7)), background: "rgba(180,210,255,.10)", translate: `${noise(f * 5 + i) * 40}px 0px` }} />;
      })}
      <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 20 }}>
        <svg width="230" height="150" viewBox="0 0 46 30" style={{ filter: "drop-shadow(0 0 24px rgba(111,182,255,.9))" }}>
          <path d="M22 2 L2 15 L22 28Z M44 2 L24 15 L44 28Z" fill="#eaf3ff" />
        </svg>
        <div style={{ fontFamily, fontSize: 44, fontWeight: 700, color: "#eaf3ff", letterSpacing: 2, direction: "rtl" }}>אחורה</div>
      </div>
      <div style={{ position: "absolute", inset: 0, background: "#dbe9ff", opacity: flash }} />
    </div>
  );
};

// ---------------- the phone with its camera ----------------
const PhoneShot: React.FC = () => {
  const f = useCurrentFrame();
  const enter = sp(f, T.phoneIn, 17, 1.1, 90);
  const punch = sp(f, T.adHit, 13, 0.8, 170) * (1 - sp(f, T.rewind[0], 20));
  const push2 = sp(f, T.scan1[1], 30) * (1 - sp(f, T.capE[1] - 6, 30));
  const back = sp(f, T.pushBack, 22, 1, 80);
  const gone = lerp(f, T.chipsOut, T.chipsOut + 14, 0, 1);
  const inB = f >= T.swap;
  const rw = f >= T.rewind[0] && f <= T.rewind[1];
  const shake = f >= T.adHit && f < T.adHit + 12 ? (1 - (f - T.adHit) / 12) * 9 : 0;

  const ry = inB ? lerp(f, T.rewind[1], T.pushBack, 9, -7) : lerp(f, T.phoneIn, T.adHit, -12, -4) * (1 - punch) ;
  const rx = 26 * (1 - enter) + 4 - 4 * punch;
  const rz = rw ? noise(f) * 1.2 : 0;
  const scale = (0.86 + 0.14 * enter) * (1 + 0.12 * punch + 0.05 * push2) * (1 - 0.2 * back);
  const ty = 1500 * (1 - enter) + 150 * back + noise(f * 13) * shake;
  const tx = noise(f * 7 + 3) * shake;
  const rgb = rw ? 7 : 0;
  const scrollY = inB ? scrollB(f) : scrollA(f);
  const scrollBlur = rw ? 7 : 0;
  if (gone >= 1) return null;
  return (
    <AbsoluteFill style={{ perspective: 2600, perspectiveOrigin: "50% 40%" }}>
      <div
        style={{
          position: "absolute",
          left: (1080 - PHONE.w) / 2,
          top: 380,
          transformOrigin: "50% 36%",
          transform: `translate3d(${tx}px, ${ty}px, 0) rotateX(${rx}deg) rotateY(${ry}deg) rotateZ(${rz}deg) scale(${scale})`,
          opacity: (1 - 0.7 * back) * (1 - gone),
          filter: [back > 0.01 ? `blur(${9 * back}px)` : "", rgb ? `drop-shadow(${rgb}px 0 0 rgba(255,40,110,.55)) drop-shadow(${-rgb}px 0 0 rgba(40,200,255,.55))` : ""].join(" ") || undefined,
        }}
      >
        <Phone sheen={lerp(f, 0, 720, -30, 40)}>
          {!inB ? (
            <Screen scroll={scrollY} blur={scrollBlur} />
          ) : (
            <Screen
              scroll={scrollY}
              blur={scrollBlur}
              guard
              guardPulse={interpolate(f, [T.scan1[1], T.scan1[1] + 8, T.scan1[1] + 30], [0, 1, 0], clamp)}
              covers={{ ad: T.scan1, beach: T.scan2 }}
            />
          )}
          <Rewind />
        </Phone>
      </div>
    </AbsoluteFill>
  );
};

// ---------------- features ----------------
const ChipIcon: React.FC<{ kind: number }> = ({ kind }) => {
  const p = { fill: "none", stroke: "#fff", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  return (
    <svg width="64" height="64" viewBox="0 0 24 24">
      {kind === 0 && (
        <g {...p}>
          <rect x="3" y="3" width="7" height="7" rx="2" />
          <rect x="14" y="3" width="7" height="7" rx="2" />
          <rect x="3" y="14" width="7" height="7" rx="2" />
          <rect x="14" y="14" width="7" height="7" rx="2" />
        </g>
      )}
      {kind === 1 && (
        <g {...p}>
          <rect x="4" y="10" width="16" height="11" rx="3" />
          <path d="M8 10V7a4 4 0 0 1 8 0v3" />
          <circle cx="12" cy="15.5" r="1.4" />
        </g>
      )}
      {kind === 2 && (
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
  ["עובד בכל אפליקציה", "פייסבוק, אינסטגרם, טיקטוק, כרום…"],
  ["פרטי לגמרי", "שום תמונה לא יוצאת מהטלפון"],
  ["אתם בוחרים את הרמה", "מעירום ועד לבוש חושפני"],
];

const Features: React.FC = () => {
  const f = useCurrentFrame();
  if (f < T.chips[0] - 20 || f > T.chipsOut + 20) return null;
  return (
    <AbsoluteFill style={{ fontFamily, direction: "rtl" }}>
      <Kinetic lines={[["למה", ["עיניי?", C.sky]]]} from={T.chips[0] - 14} to={T.chipsOut + 8} top={420} size={96} />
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
  const title = "עיניי".split("");
  const tag = sp(f, e + 38);
  const sub = sp(f, e + 50);
  const cta = sp(f, e + 64, 14, 1, 130);
  const shimmer = lerp(f, e + 82, e + 112, -40, 140);
  return (
    <AbsoluteFill style={{ fontFamily, direction: "rtl", alignItems: "center", justifyContent: "center", textAlign: "center" }}>
      <div style={{ position: "relative", width: 460, height: 460, marginTop: -120 }}>
        <div style={{ position: "absolute", inset: -220, borderRadius: "50%", background: "radial-gradient(closest-side, rgba(61,139,255,.55), rgba(61,139,255,.12) 55%, transparent)", opacity: glow * (0.85 + 0.15 * Math.sin(f / 9)) }} />
        <div style={{ position: "absolute", inset: -40, borderRadius: "50%", background: "conic-gradient(from 0deg, transparent, rgba(111,182,255,.35), transparent 30%, transparent 50%, rgba(111,182,255,.25), transparent 80%)", rotate: `${f * 0.8}deg`, opacity: glow * 0.7, filter: "blur(10px)" }} />
        <Img src={staticFile("icon.png")} style={{ position: "absolute", inset: 0, width: 460, height: 460, scale: String(0.4 + 0.6 * icon + 0.03 * lerp(f, e + 30, 840, 0, 1)), opacity: Math.min(1, icon * 2), filter: "drop-shadow(0 30px 60px rgba(0,0,0,.5))" }} />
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
      <div style={{ fontSize: 40, fontWeight: 500, color: C.mist, marginTop: 26, opacity: sub, translate: `0px ${(1 - sub) * 24}px` }}>סינון תמונות חכם · ישירות על הטלפון</div>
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
        בטא חינמית · רוצים לנסות? תגידו לי
        <div style={{ position: "absolute", top: 0, bottom: 0, width: 140, left: `${shimmer}%`, background: "linear-gradient(100deg, transparent, rgba(255,255,255,.55), transparent)", rotate: "0deg" }} />
      </div>
    </AbsoluteFill>
  );
};

// ---------------- sound ----------------
const SFX: [number, string, number][] = [
  [4, "stardust-swish", 0.3],
  [T.phoneIn - 4, "whoosh-fast", 0.55],
  [T.flicks[0][0], "swoosh-quick", 0.3],
  [T.flicks[1][0], "swoosh-quick", 0.25],
  [T.flicks[2][0], "swoosh-quick", 0.3],
  [T.adHit, "bass-hit-short", 0.55],
  [T.rewind[0] - 2, "warp-slide", 0.65],
  [T.swap, "transition-snap", 0.45],
  [T.scan1[0], "light-sweep-magic", 0.3],
  [T.scan1[1], "chime-crystal", 0.28],
  [T.scan2[0], "stardust-swish", 0.25],
  [T.scan2[1], "sparkle-touch", 0.35],
  [T.pushBack, "swoosh-slow", 0.35],
  [T.chips[0], "ui-popup-dry", 0.3],
  [T.chips[1], "ui-popup-dry", 0.3],
  [T.chips[2], "ui-popup-dry", 0.3],
  [T.end - 4, "impact-deep-whoosh", 0.35],
  [T.end + 82, "shimmer-sparkle-sweep", 0.25],
];

export const Promo: React.FC = () => {
  return (
    <AbsoluteFill style={{ background: C.bg0, overflow: "hidden" }}>
      <Background />
      <PhoneShot />
      <Intro />
      <Kinetic lines={[["רק", "רציתי", "לראות"], ["מה", "חדש", "אצל", "החברים"]]} from={T.capA[0]} to={T.capA[1]} top={120} />
      <Kinetic lines={[[["ופתאום…", C.pink]]]} from={T.capB[0]} to={T.capB[1]} top={150} size={110} />
      <Kinetic lines={[["לא", "ביקשת.", "לא", "רצית."], [["זה", C.pink], ["פשוט", C.pink], ["קופץ.", C.pink]]]} from={T.capC[0]} to={T.capC[1]} top={120} />
      <Kinetic lines={[["עכשיו,", "אותו", "פיד"], [["עם", C.sky], ["עיניי", C.sky]]]} from={T.capD[0]} to={T.capD[1]} top={120} />
      <Kinetic lines={[["מזהה", "ומכסה"], [["עוד", C.sky], ["לפני", C.sky], ["שראית", C.sky]]]} from={T.capE[0]} to={T.capE[1]} top={120} />
      <Kinetic lines={[["וכל", "השאר", "נשאר", "רגיל"]]} sub="מסתיר רק את מה שאתם בוחרים" from={T.capF[0]} to={T.capF[1]} top={140} />
      <Features />
      <EndCard />
      <Audio src={staticFile("music.wav")} volume={0.85} />
      {SFX.map(([at, name, vol], i) => (
        <Sequence key={i} from={at} durationInFrames={150} layout="none">
          <Audio src={staticFile(`sfx/${name}.mp3`)} volume={vol} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};
