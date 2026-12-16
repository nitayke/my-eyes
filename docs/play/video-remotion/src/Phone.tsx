import React from "react";

export const PHONE = { w: 780, h: 1600, frame: 14, bezel: 10 };

// A modern Android-style phone: titanium frame, black bezel, punch-hole camera, glass sheen.
export const Phone: React.FC<{ children: React.ReactNode; sheen: number }> = ({ children, sheen }) => {
  const { w, h, frame, bezel } = PHONE;
  return (
    <div style={{ position: "relative", width: w, height: h }}>
      {/* side buttons */}
      {[
        [-6, 300, 150],
        [-6, 480, 90],
        [w - 2, 380, 120],
      ].map(([x, y, hh], i) => (
        <div key={i} style={{ position: "absolute", left: x, top: y, width: 8, height: hh, borderRadius: 4, background: "linear-gradient(90deg,#20263a,#5a6580,#20263a)" }} />
      ))}
      <div
        style={{
          position: "absolute",
          inset: 0,
          borderRadius: 112,
          padding: frame,
          background: "linear-gradient(145deg,#6d7891 0%,#2a3144 22%,#151a26 50%,#38415a 78%,#7a86a2 100%)",
          boxShadow: "0 60px 140px rgba(0,0,0,.65), 0 20px 50px rgba(0,0,0,.5), 0 0 120px rgba(61,139,255,.18), inset 0 0 0 1px rgba(255,255,255,.25)",
        }}
      >
        <div style={{ width: "100%", height: "100%", borderRadius: 98, background: "#05070b", padding: bezel }}>
          <div style={{ position: "relative", width: "100%", height: "100%", borderRadius: 88, overflow: "hidden" }}>
            {children}
            {/* punch-hole */}
            <div style={{ position: "absolute", top: 16, left: "50%", translate: "-50% 0px", width: 26, height: 26, borderRadius: 13, background: "#05070b", boxShadow: "inset 0 0 0 3px #10141e", zIndex: 30 }} />
            {/* glass sheen, slides with the camera */}
            <div
              style={{
                position: "absolute",
                inset: -200,
                zIndex: 29,
                background: `linear-gradient(115deg, transparent ${30 + sheen}%, rgba(255,255,255,.13) ${38 + sheen}%, transparent ${50 + sheen}%)`,
                pointerEvents: "none",
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
