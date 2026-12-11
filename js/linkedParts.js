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
  return {
    geometry, bounds, nanCount, degenerateCount, originOffset,
    parts: { names: uniqueNames(loaded.map(l => l.name)), triPart },
  };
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
export function slicePipelineInput(inputs, triPart, part) {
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
