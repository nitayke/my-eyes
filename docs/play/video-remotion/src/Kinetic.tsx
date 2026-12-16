import React from "react";
import { useCurrentFrame } from "remotion";
import { C, fontFamily, lerp, sp } from "./theme";

// A word is plain text or [text, color]. Lines are rendered RTL, words rise in one by one.
export type Word = string | [string, string];

export const Kinetic: React.FC<{
  lines: Word[][];
  from: number;
  to: number;
  top: number;
  size?: number;
  sub?: string; // smaller line under the main lines
  stagger?: number;
}> = ({ lines, from, to, top, size = 78, sub, stagger = 3 }) => {
  const f = useCurrentFrame();
  if (f < from - 1 || f > to + 1) return null;
  const out = lerp(f, to - 10, to, 0, 1);
  let idx = 0;
  return (
    <div
      style={{
        position: "absolute",
        top,
        left: 50,
        right: 50,
        direction: "rtl",
        textAlign: "center",
        fontFamily,
        color: "#fff",
        opacity: 1 - out,
        translate: `0px ${-40 * out}px`,
        filter: `blur(${8 * out}px)`,
        zIndex: 50,
      }}
    >
      {lines.map((line, li) => (
        <div
          key={li}
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "center",
            gap: `0 ${size * 0.26}px`,
            fontSize: size,
            fontWeight: 800,
            lineHeight: 1.18,
            letterSpacing: -0.5,
          }}
        >
          {line.map((w, wi) => {
            const [text, color] = typeof w === "string" ? [w, "#fff"] : w;
            const s = sp(f, from + idx++ * stagger, 14, 0.8, 140);
            return (
              <span
                key={wi}
                style={{
                  display: "inline-block",
                  color,
                  opacity: Math.min(1, s * 1.4),
                  translate: `0px ${(1 - s) * 70}px`,
                  scale: String(0.86 + 0.14 * s),
                  filter: `blur(${(1 - Math.min(1, s)) * 14}px)`,
                  textShadow: "0 6px 30px rgba(0,0,0,.55)",
                }}
              >
                {text}
              </span>
            );
          })}
        </div>
      ))}
      {sub && (
        <div
          style={{
            marginTop: 18,
            fontSize: size * 0.56,
            fontWeight: 500,
            color: C.mist,
            opacity: sp(f, from + idx * stagger + 4),
            translate: `0px ${(1 - sp(f, from + idx * stagger + 4)) * 30}px`,
          }}
        >
          {sub}
        </div>
      )}
    </div>
  );
};
