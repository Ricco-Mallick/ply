// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Lining up with a photo: the twin ships real capture photos with their exact cameras (manifest.heldOut, written by
   the pipeline's heldout.py). The person stands where one was taken, looks the same way, and taps when the
   see-through photo sits on the live camera. One tap then fixes both where the phone is and which way it faces.

   Pure (no DOM): test/arnav.test.mts runs it. Quaternions are three.js order [x, y, z, w] for a camera that looks
   down its own -z, as the viewer's photo-vs-twin check uses them. */
import type { V2 } from './align.ts';

export interface Photo { image: string; width: number; height: number; fy: number; position: [number, number, number]; quaternion: [number, number, number, number]; name?: string }
export interface View extends Photo {
  /** where the photo was taken, on the floor plane (twin metres) */
  x: number; z: number;
  /** which way it looks: yaw in the viewer's convention (0 looks down -z), pitch up positive (radians) */
  yaw: number; pitch: number;
  /** how far the view reaches across the room (metres), and the rank from it */
  reach: number; score: number;
}

/** The direction a camera with quaternion q looks (its -z axis). */
export function forwardOf(q: [number, number, number, number]): [number, number, number] {
  const [x, y, z, w] = q;
  // q * (0, 0, -1) * q^-1, expanded
  return [-(2 * (x * z + w * y)), -(2 * (y * z - w * x)), -(1 - 2 * (x * x + y * y))];
}

/** Photos ranked by how well they line up a phone: one that looks across the room (far reach, held about level)
    beats a close-up of a wall or of the floor. A photo taken outside the twin's box is kept but ranked last. */
export function rankViews(photos: Photo[], box: { min: V2; max: V2 } | null): View[] {
  const inBox = (x: number, z: number) => !box || (x >= box.min[0] && x <= box.max[0] && z >= box.min[1] && z <= box.max[1]);
  const out: View[] = photos.map(p => {
    const f = forwardOf(p.quaternion), h = Math.hypot(f[0], f[2]) || 1e-9, x = p.position[0], z = p.position[2];
    const yaw = Math.atan2(-f[0], -f[2]), pitch = Math.atan2(f[1], h);
    let reach = 0; const dx = f[0] / h, dz = f[2] / h;
    if (inBox(x, z)) while (reach < 15 && inBox(x + dx * (reach + .1), z + dz * (reach + .1))) reach += .1;
    const level = Math.max(0, Math.cos(pitch * 2));            // 0 at 45 degrees up or down
    return { ...p, x, z, yaw, pitch, reach, score: inBox(x, z) ? Math.min(reach, 12) * level : -1 };
  });
  return out.sort((a, b) => b.score - a.score);
}

/** Where to draw the photo over a W x H screen whose camera sees `fovY` (radians) top to bottom, so that it lines up
    with the live picture when the phone stands where the photo was taken: same focal length in screen pixels, centred. */
export function photoOnScreen(p: Pick<Photo, 'width' | 'height' | 'fy'>, W: number, H: number, fovY: number) {
  const F = H / 2 / Math.tan(fovY / 2), k = F / p.fy, width = p.width * k, height = p.height * k;
  return { left: (W - width) / 2, top: (H - height) / 2, width, height };
}
