/*
 * Copyright (c) 2026 CNCKitchen (Stefan Hermann) and contributors
 * SPDX-License-Identifier: AGPL-3.0-only
 */

// Linked parts: several model files that belong together (e.g. separate
// bodies exported from one CAD assembly) are textured in ONE shared
// coordinate frame so the texture runs seamlessly across the joints, and are
// then exported as separate files again.
//
// Why: every loader centres its mesh on its own bounding box
// (stlLoader.setupGeometry) and all mapping reads the model's bounds, so two
// parts loaded one at a time get texture grids that are offset against each
// other. Here each part is put back at its original (file) position, the parts
// are merged for preview/painting, and every part is exported through the
// normal pipeline on its own triangles but with the COMBINED bounds. Parts are
// never welded together, so flush joints need no gap.

import * as THREE from 'three';
import { setupGeometry, computeBounds } from './stlLoader.js';

/**
 * Merge loaded parts at their original file positions.
 *
 * @param {Array<{name:string, geometry:THREE.BufferGeometry, originOffset:THREE.Vector3}>} loaded
 *   results of loadModelFile (geometry centred on its own bbox, originOffset = that centre)
 * @returns {{geometry, bounds, nanCount, degenerateCount, originOffset,
 *            parts:{names:string[], triPart:Uint16Array}}}
 */
export function mergeLinkedParts(loaded) {
  if (loaded.length > 65535) throw new Error('Too many linked parts');
  const flat = loaded.map(({ geometry }) => (geometry.index ? geometry.toNonIndexed() : geometry));
  let total = 0;
  for (const g of flat) total += g.attributes.position.count;
  const pos = new Float32Array(total * 3);
  const triPart = new Uint16Array(total / 3);

  let v = 0;
  flat.forEach((g, p) => {
    const src = g.attributes.position.array;
    const o = loaded[p].originOffset || { x: 0, y: 0, z: 0 };
    for (let i = 0; i < src.length; i += 3, v++) {
      pos[v * 3]     = src[i]     + o.x;   // undo the per-part centring
      pos[v * 3 + 1] = src[i + 1] + o.y;
      pos[v * 3 + 2] = src[i + 2] + o.z;
    }
    triPart.fill(p, (v - src.length / 3) / 3, v / 3);
  });
  flat.forEach((g, p) => { if (g !== loaded[p].geometry) g.dispose(); });

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geometry.computeVertexNormals();
  // Centre the merged assembly ONCE — on the combined bbox. Every part is
  // already clean (each loader validated it), so no triangle is removed here
  // and triPart stays aligned; checked anyway.
  const { nanCount, degenerateCount, originOffset } = setupGeometry(geometry);
  if (geometry.attributes.position.count / 3 !== triPart.length) {
    throw new Error('Linked parts: triangles were removed while merging');
  }
  const bounds = computeBounds(geometry);
  const jointFaces = findJointFaces(pos, triPart);
  return {
    geometry, bounds, nanCount, degenerateCount, originOffset,
    parts: {
      names: uniqueNames(loaded.map(l => l.name)), triPart, jointFaces,
      // Per-part texture turn about the cylinder axis, degrees anticlockwise
      // seen from +Z — lines the pattern up on parts that screw together and
      // stop a little short of (or past) the CAD position.
      texAngles: new Float32Array(loaded.length),
    },
  };
}

/**
 * Joint faces: triangles pressed flush against ANOTHER part — a face whose
 * centroid lies on a triangle of a different part that faces the opposite way
 * (e.g. the bottle's shoulder and the cap's top rim where they meet). They are
 * internal to the assembly: the export never textures them, and the
 * displacement ignores them where they meet the textured surface, so the
 * Smooth Mask does not fade the texture at the joint and both parts' edges
 * move identically (no band, no step).
 *
 * @param {Float32Array} pos   merged positions (non-indexed, 9 floats per tri)
 * @param {Uint16Array} triPart part per triangle
 * @param {number} [tol]       mm — max gap still counted as touching
 * @returns {Uint8Array} 1 per joint triangle
 */
export function findJointFaces(pos, triPart, tol = 0.02) {
  const n = triPart.length;
  const out = new Uint8Array(n);
  if (n === 0) return out;

  // Per-triangle unit normal, centroid and bbox.
  const nrm = new Float32Array(n * 3), cen = new Float32Array(n * 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let edgeSum = 0;
  for (let t = 0; t < n; t++) {
    const b = t * 9;
    const ux = pos[b+3]-pos[b], uy = pos[b+4]-pos[b+1], uz = pos[b+5]-pos[b+2];
    const vx = pos[b+6]-pos[b], vy = pos[b+7]-pos[b+1], vz = pos[b+8]-pos[b+2];
    let nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nrm[t*3] = nx/l; nrm[t*3+1] = ny/l; nrm[t*3+2] = nz/l;
    cen[t*3]   = (pos[b] + pos[b+3] + pos[b+6]) / 3;
    cen[t*3+1] = (pos[b+1] + pos[b+4] + pos[b+7]) / 3;
    cen[t*3+2] = (pos[b+2] + pos[b+5] + pos[b+8]) / 3;
    edgeSum += Math.hypot(ux, uy, uz);
    for (let k = 0; k < 9; k += 3) {
      const x = pos[b+k], y = pos[b+k+1], z = pos[b+k+2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }

  // Uniform grid; each triangle is listed in every cell its (padded) bbox covers.
  const size = Math.max(maxX - minX, maxY - minY, maxZ - minZ) || 1;
  const cell = Math.max(edgeSum / n, size / 128, tol * 4);
  const gx = Math.max(1, Math.ceil((maxX - minX) / cell) + 1);
  const gy = Math.max(1, Math.ceil((maxY - minY) / cell) + 1);
  const gz = Math.max(1, Math.ceil((maxZ - minZ) / cell) + 1);
  const ci = (v, lo, g) => Math.min(g - 1, Math.max(0, Math.floor((v - lo) / cell)));
  const cells = new Map();
  for (let t = 0; t < n; t++) {
    const b = t * 9;
    const x0 = ci(Math.min(pos[b], pos[b+3], pos[b+6]) - tol, minX, gx), x1 = ci(Math.max(pos[b], pos[b+3], pos[b+6]) + tol, minX, gx);
    const y0 = ci(Math.min(pos[b+1], pos[b+4], pos[b+7]) - tol, minY, gy), y1 = ci(Math.max(pos[b+1], pos[b+4], pos[b+7]) + tol, minY, gy);
    const z0 = ci(Math.min(pos[b+2], pos[b+5], pos[b+8]) - tol, minZ, gz), z1 = ci(Math.max(pos[b+2], pos[b+5], pos[b+8]) + tol, minZ, gz);
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
      const k = (x * gy + y) * gz + z;
      let list = cells.get(k);
      if (!list) cells.set(k, list = []);
      list.push(t);
    }
  }

  // A face counts as a joint face when ANY of several points spread over it
  // lies on an opposing face of another part — the centre alone misses long
  // CAD slivers (a ring fan from inner to outer radius) whose centre falls
  // just past the other part's edge, which then pins the joint edge there.
  const OPPOSED = -0.95; // normals within ~18° of exactly opposite
  const W = [
    [1/3, 1/3, 1/3],
    [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9],      // near each corner
    [0.475, 0.475, 0.05], [0.05, 0.475, 0.475], [0.475, 0.05, 0.475], // near each edge's middle
  ];
  for (let t = 0; t < n; t++) {
    const b = t * 9, part = triPart[t];
    const tnx = nrm[t*3], tny = nrm[t*3+1], tnz = nrm[t*3+2];
    let hit = false;
    for (let s = 0; s < W.length && !hit; s++) {
      const [w0, w1, w2] = W[s];
      const px = w0*pos[b] + w1*pos[b+3] + w2*pos[b+6];
      const py = w0*pos[b+1] + w1*pos[b+4] + w2*pos[b+7];
      const pz = w0*pos[b+2] + w1*pos[b+5] + w2*pos[b+8];
      const list = cells.get((ci(px, minX, gx) * gy + ci(py, minY, gy)) * gz + ci(pz, minZ, gz));
      if (!list) continue;
      for (const u of list) {
        if (triPart[u] === part) continue;
        const nx = nrm[u*3], ny = nrm[u*3+1], nz = nrm[u*3+2];
        if (tnx*nx + tny*ny + tnz*nz > OPPOSED) continue;
        if (pointOnTriangle(pos, u, px, py, pz, nx, ny, nz, tol)) { hit = true; break; }
      }
    }
    if (hit) out[t] = 1;
  }
  return out;
}

// Is p within `tol` of triangle u (plane distance, and inside it with a small margin)?
function pointOnTriangle(pos, u, px, py, pz, nx, ny, nz, tol) {
  const b = u * 9;
  const ax = pos[b], ay = pos[b+1], az = pos[b+2];
  const d = (px - ax) * nx + (py - ay) * ny + (pz - az) * nz;
  if (Math.abs(d) > tol) return false;
  const qx = px - d * nx, qy = py - d * ny, qz = pz - d * nz;   // projected onto the plane
  const e0x = pos[b+3]-ax, e0y = pos[b+4]-ay, e0z = pos[b+5]-az;
  const e1x = pos[b+6]-ax, e1y = pos[b+7]-ay, e1z = pos[b+8]-az;
  const wx = qx - ax, wy = qy - ay, wz = qz - az;
  const d00 = e0x*e0x + e0y*e0y + e0z*e0z, d01 = e0x*e1x + e0y*e1y + e0z*e1z, d11 = e1x*e1x + e1y*e1y + e1z*e1z;
  const d20 = wx*e0x + wy*e0y + wz*e0z, d21 = wx*e1x + wy*e1y + wz*e1z;
  const den = d00 * d11 - d01 * d01;
  if (!(den > 1e-20)) return false;
  const v = (d11 * d20 - d01 * d21) / den, w = (d00 * d21 - d01 * d20) / den;
  const eps = 1e-4;
  return v >= -eps && w >= -eps && v + w <= 1 + eps;
}

function uniqueNames(names) {
  const seen = new Map();
  return names.map((n) => {
    const base = n || 'part';
    const k = (seen.get(base) || 0) + 1;
    seen.set(base, k);
    return k === 1 ? base : `${base}_${k}`;
  });
}

/**
 * Part id per triangle of the mesh the pipeline is fed (the base mesh, or the
 * paint tree's split mesh mapped back through its parent-face map).
 *
 * @param {Uint16Array} baseTriPart  part per base triangle
 * @param {number} triCount          triangles in the pipeline input
 * @param {Int32Array|Uint32Array|null} faceParentId  split mesh → base face, or null
 */
export function triPartForInput(baseTriPart, triCount, faceParentId) {
  // (Also used for any other per-base-triangle array, e.g. jointFaces.)
  if (!faceParentId) return triCount === baseTriPart.length ? baseTriPart : null;
  if (faceParentId.length !== triCount) return null;
  const out = new Uint16Array(triCount);
  for (let t = 0; t < triCount; t++) out[t] = baseTriPart[faceParentId[t]];
  return out;
}

/**
 * The pipeline input restricted to one part's triangles. Per-corner arrays
 * (positions ×9, faceWeights / softExclude / layer exclude ×3) and per-face
 * arrays (layer hardFaces) are gathered; everything else is shared.
 * Returns null when the part has no triangles.
 */
export function slicePipelineInput(inputs, triPart, part, jointFaces = null) {
  const tris = [];
  for (let t = 0; t < triPart.length; t++) if (triPart[t] === part) tris.push(t);
  if (!tris.length) return null;

  const gather = (arr, stride, Ctor = arr.constructor) => {
    if (!arr) return null;
    const out = new Ctor(tris.length * stride);
    for (let i = 0; i < tris.length; i++) {
      const s = tris[i] * stride;
      for (let k = 0; k < stride; k++) out[i * stride + k] = arr[s + k];
    }
    return out;
  };

  return {
    positions: gather(inputs.positions, 9, Float32Array),
    faceWeights: gather(inputs.faceWeights, 3, Float32Array),
    softExclude: gather(inputs.softExclude, 3, Float32Array),
    jointFaces: gather(jointFaces, 1, Uint8Array),
    imageData: inputs.imageData,
    imgWidth: inputs.imgWidth,
    imgHeight: inputs.imgHeight,
    layers: inputs.layers
      ? inputs.layers.map(l => ({
          ...l,
          exclude: gather(l.exclude, 3, Float32Array),
          hardFaces: gather(l.hardFaces, 1, Uint8Array),
        }))
      : null,
  };
}
