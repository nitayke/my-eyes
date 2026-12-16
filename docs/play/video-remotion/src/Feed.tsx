import React from "react";
import { Img, staticFile, useCurrentFrame } from "remotion";
import { C, fontFamily, lerp, sp } from "./theme";
import { FEED } from "./timeline";

// ---------- stylized post images (illustrations only, never real photos) ----------
const Birthday = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <linearGradient id="bd" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stopColor="#ffd9a0" />
        <stop offset="1" stopColor="#ff9a86" />
      </linearGradient>
    </defs>
    <rect width="732" height="470" fill="url(#bd)" />
    {[
      [110, 120, "#ff5d8f"],
      [190, 80, "#5aa9ff"],
      [600, 110, "#ffcf3d"],
      [650, 190, "#7bd88f"],
    ].map(([x, y, c], i) => (
      <g key={i}>
        <path d={`M${x} ${Number(y) + 58} q -8 60 6 120`} stroke="#fff8" strokeWidth="3" fill="none" />
        <ellipse cx={x} cy={y} rx="44" ry="56" fill={String(c)} />
        <ellipse cx={Number(x) - 14} cy={Number(y) - 20} rx="10" ry="16" fill="#fff6" />
      </g>
    ))}
    <rect x="236" y="300" width="260" height="120" rx="18" fill="#fff4e6" />
    <rect x="236" y="300" width="260" height="34" rx="14" fill="#ff7fa3" />
    <rect x="276" y="230" width="180" height="76" rx="14" fill="#fffaf2" />
    <rect x="276" y="230" width="180" height="24" rx="12" fill="#ffb3c8" />
    {[316, 366, 416].map((x) => (
      <g key={x}>
        <rect x={x - 5} y="186" width="10" height="46" rx="4" fill="#7fb8ff" />
        <ellipse cx={x} cy="174" rx="8" ry="14" fill="#ffcf3d" />
      </g>
    ))}
    <rect x="200" y="418" width="332" height="14" rx="7" fill="#0002" />
  </svg>
);

const Shakshuka = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <rect width="732" height="470" fill="#f6e7cf" />
    <rect y="0" width="732" height="470" fill="url(#wood)" opacity="0.0" />
    <circle cx="366" cy="240" r="200" fill="#2b2b30" />
    <rect x="550" y="226" width="180" height="30" rx="14" fill="#2b2b30" />
    <circle cx="366" cy="240" r="172" fill="#c8361f" />
    <circle cx="366" cy="240" r="172" fill="url(#sauce)" />
    <defs>
      <radialGradient id="sauce">
        <stop offset="0.5" stopColor="#e2482a" stopOpacity="0" />
        <stop offset="1" stopColor="#8a1f12" stopOpacity="0.6" />
      </radialGradient>
    </defs>
    {[
      [300, 180],
      [440, 200],
      [330, 310],
      [430, 320],
    ].map(([x, y], i) => (
      <g key={i}>
        <ellipse cx={x} cy={y} rx="52" ry="44" fill="#fffaf0" />
        <circle cx={x + 4} cy={y - 2} r="20" fill="#ffb21f" />
      </g>
    ))}
    {[...Array(14)].map((_, i) => (
      <circle key={i} cx={260 + ((i * 53) % 220)} cy={130 + ((i * 71) % 230)} r="6" fill="#3f9b4a" />
    ))}
  </svg>
);

const Mountains = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stopColor="#6fb4ff" />
        <stop offset="1" stopColor="#e3f1ff" />
      </linearGradient>
    </defs>
    <rect width="732" height="470" fill="url(#sky)" />
    <circle cx="590" cy="110" r="46" fill="#fff4c2" />
    <polygon points="-40,470 230,140 520,470" fill="#5b7b9c" />
    <polygon points="230,140 280,200 250,215 200,190" fill="#eef5ff" />
    <polygon points="300,470 560,190 820,470" fill="#3e5a78" />
    <polygon points="560,190 600,236 570,246 528,226" fill="#eef5ff" />
    <rect y="400" width="732" height="70" fill="#4f8a5d" />
  </svg>
);

const AdArt = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <radialGradient id="ad" cx="0.3" cy="0.2" r="1">
        <stop offset="0" stopColor="#ff9ac6" />
        <stop offset="0.45" stopColor="#e0479a" />
        <stop offset="1" stopColor="#5b25c9" />
      </radialGradient>
    </defs>
    <rect width="732" height="470" fill="url(#ad)" />
    <g transform="translate(166 40) scale(1)">
      <path d="M120 170 C110 60 290 60 280 170 L300 330 L100 330 Z" fill="#3a1650" />
      <ellipse cx="200" cy="165" rx="62" ry="76" fill="#f4c3b2" />
      <path d="M138 150 C140 90 260 90 262 150 C240 115 170 112 138 150Z" fill="#3a1650" />
      <rect x="180" y="225" width="40" height="45" fill="#efb6a4" />
      <path d="M60 440 C70 300 130 270 200 268 C270 270 330 300 340 440 Z" fill="#f4c3b2" />
      <path d="M118 330 L100 440 L150 440 Z M282 330 L300 440 L250 440Z" fill="#3a1650" />
    </g>
    {[
      [600, 90, 34],
      [120, 150, 26],
      [560, 300, 20],
    ].map(([x, y, r], i) => (
      <path
        key={i}
        transform={`translate(${x} ${y}) scale(${r / 20})`}
        d="M0 6 C-10 -8 -26 2 -14 16 L0 28 L14 16 C26 2 10 -8 0 6Z"
        fill="#ffd1e6"
        opacity="0.9"
      />
    ))}
  </svg>
);

const Beach = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stopColor="#4fb8ff" />
        <stop offset="0.52" stopColor="#a9e3ff" />
        <stop offset="0.53" stopColor="#2a9fd8" />
        <stop offset="0.62" stopColor="#6cc9f0" />
        <stop offset="0.63" stopColor="#f4d9a0" />
        <stop offset="1" stopColor="#ecc47c" />
      </linearGradient>
    </defs>
    <rect width="732" height="470" fill="url(#sea)" />
    <circle cx="620" cy="80" r="40" fill="#ffe27a" />
    <g transform="translate(150 60) scale(1.3)">
      <circle cx="150" cy="140" r="22" fill="#e9b394" />
      <rect x="132" y="162" width="36" height="80" rx="16" fill="#e9b394" />
      <rect x="132" y="180" width="36" height="16" fill="#e8467c" />
      <rect x="132" y="214" width="36" height="16" fill="#e8467c" />
      <circle cx="240" cy="150" r="20" fill="#d9a07f" />
      <rect x="224" y="170" width="32" height="72" rx="14" fill="#d9a07f" />
      <rect x="224" y="212" width="32" height="18" fill="#2d6fd6" />
    </g>
  </svg>
);

const Coffee = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <rect width="732" height="470" fill="#e9d8c2" />
    <ellipse cx="366" cy="360" rx="200" ry="40" fill="#cdb497" />
    <path d="M250 200 h232 v90 a116 80 0 0 1 -232 0z" fill="#fff" />
    <path d="M482 220 a50 44 0 1 1 0 80" stroke="#fff" strokeWidth="22" fill="none" />
    <ellipse cx="366" cy="200" rx="116" ry="26" fill="#6b3f22" />
    {[316, 366, 416].map((x) => (
      <path key={x} d={`M${x} 160 q -18 -30 0 -60 q 18 -30 0 -60`} stroke="#fff9" strokeWidth="8" fill="none" strokeLinecap="round" />
    ))}
  </svg>
);

// ---------- icons ----------
const Icon: React.FC<{ d: string; size?: number; color?: string }> = ({ d, size = 34, color = "#1c2230" }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d={d} />
  </svg>
);
const I = {
  search: "M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16zM21 21l-4.3-4.3",
  chat: "M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z",
  like: "M7 10v11M2 10h5v11H2zM7 10l4-8a3 3 0 0 1 3 3v4h6a2 2 0 0 1 2 2.3l-1.4 8A2 2 0 0 1 18.6 21H7",
  share: "M4 12v7a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7M16 6l-4-4-4 4M12 2v13",
  shield: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",
};

// ---------- posts ----------
type PostDef = { who: string; when: string; text: string; color: string; ini: string; art: React.FC; ad?: boolean; cover?: "ad" | "beach" };
export const POSTS: PostDef[] = [
  { who: "דנה כהן", when: "לפני שעה", text: "יום הולדת 90 שמח לסבתא שלנו!", color: "#e5739a", ini: "ד", art: Birthday },
  { who: "מתכונים בקלות", when: "לפני 3 שעות", text: "שקשוקה מושלמת ב־15 דקות", color: "#f0a030", ini: "מ", art: Shakshuka },
  { who: "יוסי לוי", when: "אתמול", text: "סוף סוף חופש בצפון", color: "#3b8f6b", ini: "י", art: Mountains },
  { who: "AI Girlfriend", when: "ממומן", text: "היא כבר מחכה לך… רוצה לדבר איתה?", color: "#c2338a", ini: "♥", art: AdArt, ad: true, cover: "ad" },
  { who: "חופים בישראל", when: "לפני 5 שעות", text: "קיץ בחוף", color: "#2c7fd0", ini: "ח", art: Beach, cover: "beach" },
  { who: "רוני אברהם", when: "לפני 6 שעות", text: "קפה של בוקר, ואפשר להתחיל", color: "#8a5a3c", ini: "ר", art: Coffee },
  { who: "דנה כהן", when: "לפני יומיים", text: "הנוף מהמרפסת הבוקר", color: "#e5739a", ini: "ד", art: Mountains },
];
export const postHeight = (p: PostDef) =>
  FEED.headH + FEED.textH + FEED.imgH + (p.ad ? FEED.btnH : 0) + FEED.actsH + FEED.gap;
export const postTop = (i: number) => POSTS.slice(0, i).reduce((a, p) => a + postHeight(p), 0);

// ---------- the app's cover ----------
const Cover: React.FC<{ scan: readonly [number, number] }> = ({ scan }) => {
  const f = useCurrentFrame();
  const [a, b] = scan;
  const y = lerp(f, a, b, -0.25, 1.15);
  const pop = sp(f, b, 11, 0.7, 160);
  const txt = sp(f, b + 7);
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        overflow: "hidden",
        background: "radial-gradient(120% 90% at 50% 40%, #12284d 0%, #0a1426 60%, #060c18 100%)",
      }}
    >
      <div
        style={{
          position: "absolute",
          inset: 0,
          opacity: 0.35,
          backgroundImage:
            "linear-gradient(rgba(111,182,255,.12) 1px, transparent 1px), linear-gradient(90deg, rgba(111,182,255,.12) 1px, transparent 1px)",
          backgroundSize: "36px 36px",
        }}
      />
      {f >= a && f <= b + 6 && (
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            top: `${y * 100}%`,
            height: 150,
            translate: "0px -75px",
            background: "linear-gradient(transparent, rgba(80,160,255,.38) 48%, rgba(190,225,255,.95) 50%, rgba(80,160,255,.38) 52%, transparent)",
            opacity: lerp(f, b, b + 6, 1, 0),
          }}
        />
      )}
      <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 14 }}>
        <Img
          src={staticFile("icon.png")}
          style={{ width: 170, height: 170, opacity: Math.min(1, pop * 1.5), scale: String(0.5 + 0.5 * pop), filter: "drop-shadow(0 10px 30px rgba(61,139,255,.55))" }}
        />
        <div style={{ fontFamily, fontSize: 36, fontWeight: 700, color: C.ice, opacity: txt, translate: `0px ${(1 - txt) * 16}px`, direction: "rtl" }}>
          התמונה הוסתרה
        </div>
      </div>
    </div>
  );
};

const Post: React.FC<{ p: PostDef; covers?: { ad: readonly [number, number]; beach: readonly [number, number] } }> = ({ p, covers }) => {
  const Art = p.art;
  return (
    <div style={{ height: postHeight(p) - FEED.gap, marginBottom: FEED.gap, background: "#fff", direction: "rtl" }}>
      <div style={{ height: FEED.headH, display: "flex", alignItems: "center", gap: 18, padding: "0 30px" }}>
        <div style={{ width: 72, height: 72, borderRadius: 36, background: p.color, color: "#fff", fontSize: 32, fontWeight: 700, display: "flex", alignItems: "center", justifyContent: "center" }}>
          {p.ini}
        </div>
        <div>
          <div style={{ fontSize: 31, fontWeight: 700, color: "#1c2230", direction: p.ad ? "ltr" : "rtl" }}>{p.who}</div>
          <div style={{ fontSize: 24, color: "#7a8292" }}>{p.when}</div>
        </div>
      </div>
      <div style={{ height: FEED.textH, fontSize: 31, color: "#1c2230", padding: "0 30px" }}>{p.text}</div>
      <div style={{ height: FEED.imgH, position: "relative", overflow: "hidden" }}>
        <Art />
        {covers && p.cover && <Cover scan={covers[p.cover]} />}
      </div>
      {p.ad && (
        <div style={{ height: FEED.btnH, padding: "18px 30px 0" }}>
          <div style={{ height: 64, borderRadius: 14, background: "#e8ecf3", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 29, fontWeight: 700, color: "#1c2230" }}>
            שלח לה הודעה
          </div>
        </div>
      )}
      <div style={{ height: FEED.actsH, display: "flex", justifyContent: "space-around", alignItems: "center", fontSize: 26, color: "#5d6575", borderTop: "1px solid #eceef2", margin: "0 22px" }}>
        {[
          [I.like, "אהבתי"],
          [I.chat, "תגובה"],
          [I.share, "שיתוף"],
        ].map(([d, l]) => (
          <span key={l} style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Icon d={d} size={28} color="#5d6575" />
            {l}
          </span>
        ))}
      </div>
    </div>
  );
};

export const Screen: React.FC<{
  scroll: number;
  blur?: number;
  guard?: boolean;
  covers?: { ad: readonly [number, number]; beach: readonly [number, number] };
  guardPulse?: number;
}> = ({ scroll, blur = 0, guard, covers, guardPulse = 0 }) => {
  return (
    <div style={{ position: "absolute", inset: 0, background: "#eef0f4", fontFamily, overflow: "hidden" }}>
      <div style={{ position: "absolute", top: FEED.statusH + FEED.barH, left: 0, right: 0, translate: `0px ${-scroll}px`, filter: blur ? `blur(${blur}px)` : undefined }}>
        {POSTS.map((p, i) => (
          <Post key={i} p={p} covers={covers} />
        ))}
      </div>
      {/* status bar */}
      <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: FEED.statusH, background: "#fff", display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 44px", fontSize: 24, fontWeight: 700, color: "#1c2230" }}>
        <span>9:41</span>
        <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span style={{ width: 26, height: 14, border: "2px solid #1c2230", borderRadius: 4, display: "inline-block", position: "relative" }}>
            <span style={{ position: "absolute", inset: 2, right: 6, background: "#1c2230", borderRadius: 1 }} />
          </span>
        </span>
      </div>
      {/* app bar */}
      <div style={{ position: "absolute", top: FEED.statusH, left: 0, right: 0, height: FEED.barH, background: "#fff", borderBottom: "1px solid #dfe2e8", display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 34px", direction: "rtl" }}>
        <div style={{ fontSize: 46, fontWeight: 800, color: "#1c2230" }}>הפיד</div>
        {guard ? (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              padding: "10px 22px",
              borderRadius: 40,
              background: "#0d1626",
              color: C.ice,
              fontSize: 26,
              fontWeight: 700,
              border: `2px solid ${C.blue}`,
              boxShadow: `0 0 ${10 + 40 * guardPulse}px rgba(61,139,255,${0.3 + 0.6 * guardPulse})`,
            }}
          >
            <Icon d={I.shield} size={26} color={C.sky} />
            מוגן
          </div>
        ) : (
          <div style={{ display: "flex", gap: 26 }}>
            <Icon d={I.search} />
            <Icon d={I.chat} />
          </div>
        )}
      </div>
    </div>
  );
};
