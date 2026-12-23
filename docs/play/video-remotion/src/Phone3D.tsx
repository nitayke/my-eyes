import React, { useMemo } from "react";
import { AbsoluteFill, useCurrentFrame, interpolate, Easing } from "remotion";
import { ThreeCanvas } from "@remotion/three";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { clamp, noise, sp } from "./theme";
import { T } from "./timeline";

// A real 3D phone whose screen is live HTML. CSS and three.js share one matrix and one perspective, so the DOM screen
// sits exactly on the 3D glass. Layers: body canvas -> DOM screen -> front canvas (thumb, light beam, hearts).
export const PHONE = { w: 780, h: 1600, d: 76, inset: 24, r: 112 };
export const SCREEN = { w: PHONE.w - 2 * PHONE.inset, h: PHONE.h - 2 * PHONE.inset };
const W = 1080;
const H = 1920;
const PERSP = 2600;

export type Pose = { x: number; y: number; z: number; rx: number; ry: number; rz: number; s: number };

// Matrix in CSS space (y down), origin at the phone's centre.
const cssMatrix = (p: Pose) => {
  const d = Math.PI / 180;
  return new THREE.Matrix4().compose(
    new THREE.Vector3(p.x, p.y, p.z),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(p.rx * d, p.ry * d, p.rz * d, "XYZ")),
    new THREE.Vector3(p.s, p.s, p.s),
  );
};
const FLIP = new THREE.Matrix4().makeScale(1, -1, 1);
const toThree = (m: THREE.Matrix4) => FLIP.clone().multiply(m).multiply(FLIP);

const roundedRect = (w: number, h: number, r: number) => {
  const s = new THREE.Shape();
  const x = -w / 2;
  const y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.absarc(x + w - r, y + r, r, -Math.PI / 2, 0, false);
  s.lineTo(x + w, y + h - r);
  s.absarc(x + w - r, y + h - r, r, 0, Math.PI / 2, false);
  s.lineTo(x + r, y + h);
  s.absarc(x + r, y + h - r, r, Math.PI / 2, Math.PI, false);
  s.lineTo(x, y + r);
  s.absarc(x + r, y + r, r, Math.PI, Math.PI * 1.5, false);
  return s;
};

const Env: React.FC = () => {
  const { gl, scene } = useThree();
  useMemo(() => {
    const pm = new THREE.PMREMGenerator(gl);
    scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;
  }, [gl, scene]);
  return null;
};

const camera = { fov: (2 * Math.atan(H / 2 / PERSP) * 180) / Math.PI, position: [0, 0, PERSP] as [number, number, number], near: 50, far: 9000 };

const Body: React.FC<{ pink: number; blue: number }> = ({ pink, blue }) => {
  const geo = useMemo(() => {
    const bevel = 16;
    const g = new THREE.ExtrudeGeometry(roundedRect(PHONE.w - 2 * bevel, PHONE.h - 2 * bevel, PHONE.r - bevel), {
      depth: PHONE.d - 2 * bevel,
      bevelEnabled: true,
      bevelThickness: bevel,
      bevelSize: bevel,
      bevelSegments: 10,
      curveSegments: 40,
    });
    g.translate(0, 0, -PHONE.d / 2 + bevel);
    return g;
  }, []);
  const glass = useMemo(() => new THREE.ShapeGeometry(roundedRect(PHONE.w - 26, PHONE.h - 26, PHONE.r - 13), 40), []);
  return (
    <>
      <mesh geometry={geo}>
        <meshPhysicalMaterial color="#5c6780" metalness={0.95} roughness={0.28} clearcoat={0.6} clearcoatRoughness={0.2} />
      </mesh>
      <mesh geometry={glass} position={[0, 0, PHONE.d / 2 + 0.6]}>
        <meshStandardMaterial color="#04060a" roughness={0.3} metalness={0.2} />
      </mesh>
      {[
        [1, 330, 170],
        [1, 120, 110],
      ].map(([side, y, len], i) => (
        <mesh key={i} position={[side * (PHONE.w / 2 + 2), y, 0]}>
          <boxGeometry args={[10, len, 22]} />
          <meshStandardMaterial color="#7d89a5" metalness={0.95} roughness={0.25} />
        </mesh>
      ))}
      <pointLight position={[200, 200, 420]} color="#ff3d8a" intensity={pink * 9} decay={0} />
      <pointLight position={[-500, 500, 500]} color="#3d8bff" intensity={1.2 + blue * 5} decay={0} />
    </>
  );
};

// ---------- thumb: a tube with a changing radius along a curve ----------
const thumbGeometry = (tip: THREE.Vector3) => {
  const base = new THREE.Vector3(700, -1150, 150);
  const mid = tip.clone().lerp(base, 0.36).add(new THREE.Vector3(75, 40, 95));
  const curve = new THREE.CatmullRomCurve3([tip, tip.clone().lerp(mid, 0.45).add(new THREE.Vector3(8, 0, 26)), mid, base]);
  const seg = 70;
  const rad = 36;
  const pos: number[] = [];
  const idx: number[] = [];
  const up = new THREE.Vector3(0, 0, 1);
  const total = curve.getLength();
  for (let i = 0; i <= seg; i++) {
    const u = Math.pow(i / seg, 1.7);
    const c = curve.getPointAt(u);
    const t = curve.getTangentAt(u);
    const side = new THREE.Vector3().crossVectors(up, t).normalize();
    const nrm = new THREE.Vector3().crossVectors(t, side).normalize();
    const s = u * total;
    const cap = s < 74 ? Math.sqrt(Math.max(0, 1 - Math.pow(1 - s / 74, 2))) : 1;
    const knuckle = 9 * Math.exp(-Math.pow((s - 330) / 85, 2)) - 7 * Math.exp(-Math.pow((s - 215) / 70, 2));
    const r = cap * (70 + knuckle + 0.045 * s);
    for (let j = 0; j <= rad; j++) {
      const a = (j / rad) * Math.PI * 2;
      const v = c.clone().addScaledVector(side, Math.cos(a) * r).addScaledVector(nrm, Math.sin(a) * r * 0.82);
      pos.push(v.x, v.y, v.z);
      if (i < seg && j < rad) {
        const k = i * (rad + 1) + j;
        idx.push(k, k + 1, k + rad + 1, k + 1, k + rad + 2, k + rad + 1);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  const t0 = curve.getTangentAt(0.09);
  const at = curve.getPointAt(0.085);
  const side = new THREE.Vector3().crossVectors(up, t0).normalize();
  const nrm = new THREE.Vector3().crossVectors(t0, side).normalize();
  const nail = new THREE.Matrix4().makeBasis(side, t0.clone().negate(), nrm.clone());
  if (nail.determinant() < 0) nail.makeBasis(side.clone().negate(), t0.clone().negate(), nrm);
  nail.setPosition(at.addScaledVector(nrm, 49));
  return { g, nail };
};

export const thumbAt = (f: number) => {
  // rests low, sweeps up on each flick, lifts and comes back; leaves the frame while the ad is on
  let y = -330;
  let z = 95;
  for (const [s] of T.flicks) {
    y += interpolate(f, [s - 3, s + 7, s + 15, s + 32], [0, 430, 430, 0], { ...clamp, easing: Easing.inOut(Easing.quad) });
    z -= interpolate(f, [s - 9, s - 3, s + 5, s + 14], [0, 58, 58, 0], clamp);
  }
  const away =
    1 -
    interpolate(f, [4, 26], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) }) +
    interpolate(f, [T.ad + 2, T.ad + 16, T.flicks[3][0] - 26, T.flicks[3][0] - 8], [0, 1, 1, 0], { ...clamp, easing: Easing.inOut(Easing.cubic) }) +
    interpolate(f, [T.flicks[4][0] + 22, T.flicks[4][0] + 44], [0, 1], { ...clamp, easing: Easing.in(Easing.cubic) });
  return { x: 215 + away * 620, y: y - away * 760, z: z + away * 60, away };
};

const Thumb: React.FC = () => {
  const f = useCurrentFrame();
  const p = thumbAt(f);
  if (p.away >= 0.999) return null;
  const { g, nail } = thumbGeometry(new THREE.Vector3(p.x, p.y, PHONE.d / 2 + p.z));
  return (
    <>
      <mesh geometry={g}>
        <meshPhysicalMaterial color="#d79a78" roughness={0.55} sheen={0.6} sheenColor="#ff9d7a" sheenRoughness={0.5} side={THREE.DoubleSide} />
      </mesh>
      <group matrixAutoUpdate={false} matrix={nail}>
        <mesh scale={[40, 50, 13]}>
          <sphereGeometry args={[1, 40, 28]} />
          <meshPhysicalMaterial color="#efc1aa" roughness={0.25} clearcoat={0.7} />
        </mesh>
      </group>
    </>
  );
};

// ---------- the ad "jumps out": light sheets + glossy hearts leaving the screen ----------
const beamTexture = () => {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const x = c.getContext("2d")!;
  const img = x.createImageData(256, 256);
  for (let j = 0; j < 256; j++)
    for (let i = 0; i < 256; i++) {
      const along = Math.pow(1 - i / 255, 1.6);
      const across = Math.pow(Math.sin((Math.PI * (j + 0.5)) / 256), 1.4);
      const k = (j * 256 + i) * 4;
      img.data[k] = 255;
      img.data[k + 1] = 70 + 50 * along;
      img.data[k + 2] = 155;
      img.data[k + 3] = 255 * along * across;
    }
  x.putImageData(img, 0, 0);
  return new THREE.CanvasTexture(c);
};

const heartGeometry = () => {
  const s = new THREE.Shape();
  s.moveTo(0, -1);
  s.bezierCurveTo(-1.5, 0, -1.1, 1.15, -0.45, 1.05);
  s.bezierCurveTo(-0.15, 1, 0, 0.75, 0, 0.55);
  s.bezierCurveTo(0, 0.75, 0.15, 1, 0.45, 1.05);
  s.bezierCurveTo(1.1, 1.15, 1.5, 0, 0, -1);
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.28, bevelEnabled: true, bevelSize: 0.16, bevelThickness: 0.2, bevelSegments: 8, curveSegments: 20 });
  g.translate(0, 0, -0.14);
  return g;
};

const AD_Y = PHONE.h / 2 - 607; // centre of the ad picture, phone space (y up)

const Spill: React.FC<{ power: number }> = ({ power }) => {
  const f = useCurrentFrame();
  const tex = useMemo(beamTexture, []);
  const heart = useMemo(heartGeometry, []);
  if (power <= 0.001) return null;
  const z0 = PHONE.d / 2 + 2;
  const len = 1500;
  return (
    <>
      {Array.from({ length: 11 }).map((_, i) => (
        <mesh key={i} position={[-330 + i * 66, AD_Y, z0 + len / 2]} rotation={[0, -Math.PI / 2, 0]}>
          <planeGeometry args={[len, 640]} />
          <meshBasicMaterial map={tex} transparent opacity={power * 0.14} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      ))}
      {Array.from({ length: 13 }).map((_, i) => {
        const born = T.ad + 3 + i * 4.5;
        const age = Math.max(0, f - born);
        const grow = sp(f, born, 12, 0.7, 130);
        const z = z0 + 20 + 640 * (1 - Math.exp(-age / 42)) * (0.55 + 0.45 * Math.abs(noise(i + 9)));
        const size = (26 + 26 * Math.abs(noise(i * 3 + 1))) * grow * power;
        return (
          <mesh
            key={i}
            geometry={heart}
            position={[noise(i + 2) * 280, AD_Y + noise(i * 7 + 4) * 200 + age * 0.9, z]}
            rotation={[0.2 * Math.sin(f / 16 + i), 0.9 + 0.7 * Math.sin(f / 22 + i * 2), 0.25 * noise(i + 5)]}
            scale={size}
          >
            <meshPhysicalMaterial color="#ff4f93" roughness={0.22} clearcoat={1} emissive="#c2185b" emissiveIntensity={0.35} />
          </mesh>
        );
      })}
    </>
  );
};

export const Phone3D: React.FC<{
  pose: Pose;
  spill: number;
  blue: number;
  sheen: number;
  children: React.ReactNode;
  floating?: React.ReactNode; // DOM placed in screen space that may leave the glass (the cover slab)
}> = ({ pose, spill, blue, sheen, children, floating }) => {
  const f = useCurrentFrame();
  const css = cssMatrix(pose);
  const m = toThree(css);
  const onGlass = css.clone().multiply(new THREE.Matrix4().makeTranslation(0, 0, PHONE.d / 2 + 1.2));
  const th = thumbAt(f);
  const cam = { camera, gl: { antialias: true, alpha: true } } as const;
  return (
    <AbsoluteFill>
      <AbsoluteFill>
        <ThreeCanvas width={W} height={H} {...cam}>
          <Env />
          <directionalLight position={[-900, 1400, 1800]} intensity={1.6} />
          <directionalLight position={[1400, 300, 500]} intensity={0.9} color="#9cc4ff" />
          <group matrixAutoUpdate={false} matrix={m}>
            <Body pink={spill} blue={blue} />
          </group>
        </ThreeCanvas>
      </AbsoluteFill>
      <AbsoluteFill style={{ perspective: PERSP, perspectiveOrigin: "50% 50%" }}>
        <div
          style={{
            position: "absolute",
            left: "50%",
            top: "50%",
            width: SCREEN.w,
            height: SCREEN.h,
            transformStyle: "preserve-3d",
            // centre the box first, then apply the shared matrix around the centre
            translate: "-50% -50%",
            transformOrigin: "50% 50%",
            transform: `matrix3d(${onGlass.elements.join(",")})`,
          }}
        >
          <div style={{ position: "absolute", inset: 0, borderRadius: 88, overflow: "hidden", background: "#05070b" }}>
            {children}
            <div style={{ position: "absolute", top: 16, left: "50%", translate: "-50% 0px", width: 26, height: 26, borderRadius: 13, background: "#05070b", boxShadow: "inset 0 0 0 3px #10141e", zIndex: 30 }} />
            {/* thumb shadow */}
            <div
              style={{
                position: "absolute",
                zIndex: 28,
                left: SCREEN.w / 2 + th.x - 110,
                top: SCREEN.h / 2 - th.y - 80,
                width: 330,
                height: 620,
                rotate: "-32deg",
                transformOrigin: "30% 10%",
                borderRadius: 160,
                background: "rgba(8,14,30,.42)",
                filter: `blur(${26 + th.z * 0.25}px)`,
                opacity: 1 - Math.min(1, th.away),
              }}
            />
            <div style={{ position: "absolute", inset: -200, zIndex: 29, background: `linear-gradient(115deg, transparent ${30 + sheen}%, rgba(255,255,255,.12) ${38 + sheen}%, transparent ${50 + sheen}%)` }} />
          </div>
          {floating}
        </div>
      </AbsoluteFill>
      <AbsoluteFill>
        <ThreeCanvas width={W} height={H} {...cam}>
          <Env />
          <ambientLight intensity={0.35} />
          <directionalLight position={[-900, 1400, 1800]} intensity={1.7} />
          <group matrixAutoUpdate={false} matrix={m}>
            <Spill power={spill} />
            <Thumb />
          </group>
        </ThreeCanvas>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
