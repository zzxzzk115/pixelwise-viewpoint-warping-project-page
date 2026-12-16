// Camera tracks of the public repository (assets/camera_tracks/*.track):
//   px py pz  tx ty tz  frames [easing]
// eye position, look-at target, frames from the previous keyframe (60 fps), and an easing of
// linear | quad | cubic | smoothstep | sine. Lines starting with # are comments.

import type { Vec3 } from "./math";

interface Key {
  eye: Vec3;
  target: Vec3;
  frames: number;
  easing: string;
}

export interface CameraTrack {
  keys: Key[];
  totalFrames: number;
}

export function parseTrack(text: string): CameraTrack {
  const keys: Key[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const f = line.split(/\s+/);
    keys.push({
      eye: [Number(f[0]), Number(f[1]), Number(f[2])],
      target: [Number(f[3]), Number(f[4]), Number(f[5])],
      frames: Number(f[6] ?? 0),
      easing: f[7] ?? "linear",
    });
  }
  return { keys, totalFrames: keys.slice(1).reduce((a, k) => a + k.frames, 0) };
}

function ease(kind: string, t: number) {
  switch (kind) {
    case "quad": return t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t);
    case "cubic": return t < 0.5 ? 4 * t * t * t : 1 - 4 * (1 - t) ** 3;
    case "smoothstep": return t * t * (3 - 2 * t);
    case "sine": return 0.5 - 0.5 * Math.cos(Math.PI * t);
    default: return t;
  }
}

const lerp = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Pose at a frame (60 fps), looping over the track.
export function sampleTrack(track: CameraTrack, frame: number): { eye: Vec3; target: Vec3 } {
  if (track.keys.length < 2 || track.totalFrames <= 0) return track.keys[0];
  let f = frame % track.totalFrames;
  for (let i = 1; i < track.keys.length; ++i) {
    const k = track.keys[i];
    if (f <= k.frames) {
      const t = ease(k.easing, k.frames > 0 ? f / k.frames : 1);
      const p = track.keys[i - 1];
      return { eye: lerp(p.eye, k.eye, t), target: lerp(p.target, k.target, t) };
    }
    f -= k.frames;
  }
  const last = track.keys[track.keys.length - 1];
  return { eye: last.eye, target: last.target };
}
