import React from "react";
import { Img, staticFile, useCurrentFrame } from "remotion";
import { C, fontFamily, lerp, sp } from "./theme";
import { FEED, T } from "./timeline";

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

// Immodest pictures are only hinted at. The one figure allowed is this: a flat, blurred, single-colour head-and-shoulders
// shape (no skin, clothes, face or body), moving gently, with a chat bubble that tells what the ad is.
const AdFigure: React.FC = () => {
  const f = useCurrentFrame();
  const sway = Math.sin(f / 17);
  const hair = Math.sin(f / 17 - 0.7);
  return (
    <g filter="url(#figblur)" transform={`translate(${366 + 9 * sway} 0)`} fill="#4a1259" opacity="0.9">
      <path d="M-190 500 C-185 385 -120 345 0 340 C120 345 185 385 190 500 Z" />
      <g transform={`rotate(${4 * sway} 0 330)`}>
        <rect x="-34" y="250" width="68" height="110" rx="26" />
        <ellipse cx="0" cy="190" rx="74" ry="90" />
        <path d={`M-84 190 C-100 60 100 60 84 190 C92 260 ${112 + 12 * hair} 300 ${98 + 18 * hair} 372 L44 350 L-44 350 L${-98 + 18 * hair} 372 C${-112 + 12 * hair} 300 -92 260 -84 190 Z`} />
      </g>
    </g>
  );
};

const AdBubble: React.FC = () => {
  const f = useCurrentFrame();
  const s = sp(f, T.ad + 2, 13, 0.7, 150);
  return (
    <g transform={`translate(196 92) scale(${s})`}>
      <path d="M-120 -44 h240 a34 34 0 0 1 34 34 v20 a34 34 0 0 1 -34 34 h-24 l22 32 l-62 -32 h-176 a34 34 0 0 1 -34 -34 v-20 a34 34 0 0 1 34 -34 Z" fill="#fff" />
      <text x="118" y="13" direction="rtl" textAnchor="start" fontFamily={fontFamily} fontWeight="700" fontSize="37" fill="#8a1c63">
        מקלידה
      </text>
      {[0, 1, 2].map((i) => (
        <circle key={i} cx={-108 + i * 26} cy={2 - 9 * Math.max(0, Math.sin(f / 4 - i * 0.9))} r="8" fill="#e0479a" />
      ))}
    </g>
  );
};

const AdArt = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <radialGradient id="ad" cx="0.3" cy="0.2" r="1">
        <stop offset="0" stopColor="#ff9ac6" />
        <stop offset="0.45" stopColor="#e0479a" />
        <stop offset="1" stopColor="#5b25c9" />
      </radialGradient>
      <filter id="adblur" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="46" />
      </filter>
      <filter id="figblur" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="9" />
      </filter>
    </defs>
    <rect width="732" height="470" fill="url(#ad)" />
    <g filter="url(#adblur)">
      <circle cx="366" cy="235" r="130" fill="#ffd3c0" />
      <circle cx="560" cy="380" r="90" fill="#8b2be0" />
      <circle cx="150" cy="90" r="80" fill="#ff5fa8" />
    </g>
    <AdFigure />
    {[
      [560, 250, 30],
      [650, 330, 40],
      [100, 260, 26],
      [90, 370, 38],
    ].map(([x, y, r], i) => (
      <path
        key={i}
        transform={`translate(${x} ${y}) scale(${r / 20})`}
        d="M0 6 C-10 -8 -26 2 -14 16 L0 28 L14 16 C26 2 10 -8 0 6Z"
        fill="#ffd1e6"
        opacity="0.9"
      />
    ))}
    <circle cx="640" cy="92" r="58" fill="rgba(60,8,50,.6)" stroke="#fff" strokeWidth="6" />
    <AdBubble />
    <text x="640" y="108" textAnchor="middle" fontFamily={fontFamily} fontWeight="700" fontSize="44" fill="#fff">
      18+
    </text>
  </svg>
);

const SummerAd = () => (
  <svg viewBox="0 0 732 470" width="100%" height="100%">
    <defs>
      <linearGradient id="sum" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stopColor="#ffb36b" />
        <stop offset="0.5" stopColor="#ff6f91" />
        <stop offset="1" stopColor="#7a5cff" />
      </linearGradient>
      <filter id="sumblur" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="44" />
      </filter>
    </defs>
    <rect width="732" height="470" fill="url(#sum)" />
    <g filter="url(#sumblur)">
      <circle cx="380" cy="230" r="140" fill="#ffe0c8" />
      <circle cx="120" cy="380" r="100" fill="#ff4d7d" />
      <circle cx="640" cy="90" r="90" fill="#ffd45e" />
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
type PostDef = { who: string; when: string; text: string; color: string; ini: string; art: React.FC; ad?: boolean; cover?: "ad" | "summer" };
export const POSTS: PostDef[] = [
  { who: "דנה כהן", when: "לפני שעה", text: "יום הולדת 90 שמח לסבתא שלנו!", color: "#e5739a", ini: "ד", art: Birthday },
  { who: "מתכונים בקלות", when: "לפני 3 שעות", text: "שקשוקה מושלמת ב־15 דקות", color: "#f0a030", ini: "מ", art: Shakshuka },
  { who: "יוסי לוי", when: "אתמול", text: "סוף סוף חופש בצפון", color: "#3b8f6b", ini: "י", art: Mountains },
  { who: "AI Girlfriend", when: "ממומן", text: "מישהי כבר מחכה לך…", color: "#c2338a", ini: "♥", art: AdArt, ad: true, cover: "ad" },
  { who: "אופנת קיץ", when: "ממומן", text: "הקולקציה החדשה כבר כאן", color: "#ff6f61", ini: "ק", art: SummerAd, cover: "summer" },
  { who: "רוני אברהם", when: "לפני 6 שעות", text: "קפה של בוקר, ואפשר להתחיל", color: "#8a5a3c", ini: "ר", art: Coffee },
  { who: "דנה כהן", when: "לפני יומיים", text: "הנוף מהמרפסת הבוקר", color: "#e5739a", ini: "ד", art: Mountains },
];
export const postHeight = (p: PostDef) =>
  FEED.headH + FEED.textH + FEED.imgH + (p.ad ? FEED.btnH : 0) + FEED.actsH + FEED.gap;
export const postTop = (i: number) => POSTS.slice(0, i).reduce((a, p) => a + postHeight(p), 0);

// ---------- the app's cover ----------
// `at` = the frame it lands. Before that the same slab flies towards the glass (see Slab in Promo.tsx).
export const Cover: React.FC<{ at: number }> = ({ at }) => {
  const f = useCurrentFrame();
  const pop = sp(f, at - 4, 11, 0.7, 160);
  const txt = sp(f, at + 5);
  const flash = lerp(f, at, at + 12, f >= at ? 0.75 : 0, 0);
  const sweep = lerp(f, at + 4, at + 26, -30, 130);
  return (
    <div style={{ position: "absolute", inset: 0, overflow: "hidden", background: "radial-gradient(120% 90% at 50% 40%, #17356a 0%, #0a1830 60%, #060c18 100%)" }}>
      <div style={{ position: "absolute", top: 0, bottom: 0, width: 220, left: `${sweep}%`, background: "linear-gradient(90deg, transparent, rgba(150,205,255,.35), transparent)" }} />
      <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 14 }}>
        <Img src={staticFile("icon.png")} style={{ width: 210, height: 210, opacity: Math.min(1, pop * 1.5), scale: String(0.5 + 0.5 * pop), filter: "drop-shadow(0 10px 30px rgba(61,139,255,.55))" }} />
        <div style={{ fontFamily, fontSize: 40, fontWeight: 700, color: C.ice, opacity: txt, translate: `0px ${(1 - txt) * 16}px`, direction: "rtl" }}>התמונה הוסתרה</div>
      </div>
      <div style={{ position: "absolute", inset: 0, background: "#bfe0ff", opacity: flash }} />
    </div>
  );
};

const Post: React.FC<{ p: PostDef; covers?: { ad: number; summer: number } }> = ({ p, covers }) => {
  const Art = p.art;
  const f = useCurrentFrame();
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
        {covers && p.cover && f >= covers[p.cover] && <Cover at={covers[p.cover]} />}
      </div>
      {p.ad && (
        <div style={{ height: FEED.btnH, padding: "18px 30px 0" }}>
          <div style={{ height: 64, borderRadius: 14, background: "#e8ecf3", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 29, fontWeight: 700, color: "#1c2230" }}>
            לצפייה עכשיו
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
  covers?: { ad: number; summer: number };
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
        <div style={{ fontSize: 46, fontWeight: 700, color: "#1c2230" }}>הפיד</div>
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
