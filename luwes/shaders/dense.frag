// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
//
// The back vector per pixel of half the frame, in frame pixels, for the output pass to warp by:
// the game's own velocity where it renders one Luwes could fit, the block search's field where the
// block matches the two frames well and the game's vector clearly does not (particles,
// transparency and anything else the game leaves out of its velocity) or there is none. Where
// neither matches, the pixel is an occlusion: content the frame before did not show, behind a
// moving character. The game's vector is still its motion there; the block field's is noise.
// The match is a 3x3 luma difference at half size. Alpha carries the game's depth as a distance
// order (0 near, 1 far) for splat.comp, 0.5 without depth.
// The game's vector is never filtered: a blend of a character's and the background's is neither,
// and warps a band along every edge. With depth the pixel takes the vector of the nearest texel
// around it, so the character's edge keeps the character's motion.
layout(BINDING(0, 0)) uniform sampler2D velocity;  // the game's, raw
layout(BINDING(1, 1)) uniform sampler2D field;     // finest block field, its level's pixels
layout(BINDING(2, 2)) uniform sampler2D lumaNow;   // pyramid level 0 of the current frame
layout(BINDING(3, 3)) uniform sampler2D lumaBefore;
layout(BINDING(4, 4)) uniform sampler2D depth;     // the game's, rows as the velocity's
layout(location = 0) out vec4 back;

PARAMS;  // P(0): the game's encoding: x kind (0 none, 1 linear, 2 squared), y bias, zw scale to
         //       frame pixels   P(1): x 1 to read the velocity's rows flipped, y field-to-frame
         //       scale, zw this target's size   P(2): xy frame size / aligned size, z 1 with depth,
         //       w 1 when depth is reversed

vec2 decode(vec2 raw) {
    vec2 v = raw - P(0).y;
    if (P(0).x > 1.5) {
        v *= 2.0;
        v = sign(v) * v * v;
    }
    return v * P(0).zw;
}

// 3x3 luma difference at half size between now at x and before at x + b (b in frame pixels).
float mismatch(vec2 x, vec2 b) {
    vec2 texel = 1.0 / P(1).zw;
    float e = 0.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 o = vec2(float(i), float(j));
            float a = textureLod(lumaNow, (x + o) * texel, 0.0).r;
            float c = textureLod(lumaBefore, (x + o + 0.5 * b) * texel, 0.0).r;
            e += abs(a - c);
        }
    }
    return e;
}

float orderOf(float z) { return P(2).w > 0.5 ? 1.0 - z : z; }

// Fast 3-tap half-res luma mismatch for photometric edge-aware coarse flow upsampling.
float edgeMismatch(vec2 x, vec2 texel, float l0, float lx, float ly, vec2 bFrame) {
    vec2 shift = 0.5 * bFrame;
    float e = abs(l0 - textureLod(lumaBefore, (x + shift) * texel, 0.0).r);
    e += abs(lx - textureLod(lumaBefore, (x + vec2(1.0, 0.0) + shift) * texel, 0.0).r);
    e += abs(ly - textureLod(lumaBefore, (x + vec2(0.0, 1.0) + shift) * texel, 0.0).r);
    return e;
}

// Joint luma-edge-aware upsampling of the coarse flow field (`ofRefined` or block field).
// Interior pixels with uniform motion take the fast bilinear blend; silhouette pixels where the
// 4 surrounding coarse blocks diverge by > 2 full-res pixels snap to the photometrically best
// candidate (or static zero-motion on HUD/UI edges), eliminating 16px motion-boundary halos.
vec4 upsampleField(vec2 x, vec2 uv) {
    ivec2 fsize = textureSize(field, 0);
    ivec2 flim = fsize - 1;
    vec2 fc = uv * vec2(fsize) - 0.5;
    ivec2 i0 = ivec2(floor(fc));
    vec2 ff = clamp(fc - vec2(i0), 0.0, 1.0);
    vec4 s00 = texelFetch(field, clamp(i0 + ivec2(0, 0), ivec2(0), flim), 0);
    vec4 s10 = texelFetch(field, clamp(i0 + ivec2(1, 0), ivec2(0), flim), 0);
    vec4 s01 = texelFetch(field, clamp(i0 + ivec2(0, 1), ivec2(0), flim), 0);
    vec4 s11 = texelFetch(field, clamp(i0 + ivec2(1, 1), ivec2(0), flim), 0);
    vec2 lo = min(min(s00.xy, s10.xy), min(s01.xy, s11.xy));
    vec2 hi = max(max(s00.xy, s10.xy), max(s01.xy, s11.xy));
    vec2 spread = (hi - lo) * P(1).y;
    if (max(spread.x, spread.y) <= 2.0) {
        return mix(mix(s00, s10, ff.x), mix(s01, s11, ff.x), ff.y);
    }
    vec2 texel = 1.0 / P(1).zw;
    float l0 = textureLod(lumaNow, x * texel, 0.0).r;
    float lx = textureLod(lumaNow, (x + vec2(1.0, 0.0)) * texel, 0.0).r;
    float ly = textureLod(lumaNow, (x + vec2(0.0, 1.0)) * texel, 0.0).r;
    float scale = P(1).y;
    vec4 best = s00;
    float bestCost = edgeMismatch(x, texel, l0, lx, ly, s00.xy * scale) +
                     0.004 * dot(ff, ff);
    float c10 = edgeMismatch(x, texel, l0, lx, ly, s10.xy * scale) +
                0.004 * dot(ff - vec2(1.0, 0.0), ff - vec2(1.0, 0.0));
    if (c10 < bestCost) { bestCost = c10; best = s10; }
    float c01 = edgeMismatch(x, texel, l0, lx, ly, s01.xy * scale) +
                0.004 * dot(ff - vec2(0.0, 1.0), ff - vec2(0.0, 1.0));
    if (c01 < bestCost) { bestCost = c01; best = s01; }
    float c11 = edgeMismatch(x, texel, l0, lx, ly, s11.xy * scale) +
                0.004 * dot(ff - vec2(1.0, 1.0), ff - vec2(1.0, 1.0));
    if (c11 < bestCost) { bestCost = c11; best = s11; }
    // Protect crisp static HUD/UI edges against bleeding from adjacent moving blocks.
    float cZero = edgeMismatch(x, texel, l0, lx, ly, vec2(0.0));
    if (cZero < 0.045 && cZero + 0.02 < bestCost) {
        best = vec4(0.0, 0.0, 1.0, 0.0);
    }
    return best;
}

void main() {
    vec2 x = gl_FragCoord.xy;
    vec2 uv = x / P(1).zw;
    vec4 fieldSample = upsampleField(x, uv);
    vec2 block = fieldSample.xy * P(1).y;
    // The target covers the aligned frame; the game's buffers cover the frame.
    vec2 vuv = uv * P(2).xy;
    if (P(1).x > 0.5) vuv.y = 1.0 - vuv.y;
    ivec2 vsize = textureSize(velocity, 0);
    ivec2 vt = clamp(ivec2(vuv * vec2(vsize)), ivec2(0), vsize - 1);
    float order = 0.5;
    float here = 0.5;
    ivec2 dsize = textureSize(depth, 0);
    if (P(2).z > 0.5) {
        vec2 dscale = vec2(dsize) / vec2(vsize);
        ivec2 dt = clamp(ivec2(vuv * vec2(dsize)), ivec2(0), dsize - 1);
        order = orderOf(texelFetch(depth, dt, 0).r);
        here = order;
        ivec2 best = vt;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                ivec2 o = ivec2(i, j);
                ivec2 dq = clamp(dt + o, ivec2(0), dsize - 1);
                float k = orderOf(texelFetch(depth, dq, 0).r);
                if (k < order) {
                    order = k;
                    best = clamp(ivec2((vec2(dq) + 0.5) / dscale), ivec2(0), vsize - 1);
                }
            }
        }
        vt = best;
    }
    if (P(0).x < 0.5) {
        // Preserve refined OFE metadata (confidence, disocclusion) in .zw when no game velocity.
        back = vec4(block, fieldSample.z, fieldSample.w);
        return;
    }
    vec2 game = decode(texelFetch(velocity, vt, 0).xy);
    // Where the content came from, something nearer stands now: it was hidden in the frame
    // before, so no vector matches there and the block field's only matches by chance (a plain
    // floor). The game's vector is the motion.
    bool hidden = false;
    if (P(2).z > 0.5) {
        vec2 frame = 2.0 * P(1).zw * P(2).xy;
        vec2 from = vuv + vec2(game.x, P(1).x > 0.5 ? -game.y : game.y) / frame;
        ivec2 dq = clamp(ivec2(from * vec2(dsize)), ivec2(0), dsize - 1);
        hidden = orderOf(texelFetch(depth, dq, 0).r) < here - 0.01;
    }
    // Mean luma difference under 2 % is a match.
    const float kMatched = 9.0 * 0.02;
    float mb = mismatch(x, block);
    bool useGame = hidden || !(mb < kMatched && mb * 3.0 < mismatch(x, game));
    back = vec4(useGame ? game : block, useGame ? 1.0 : 0.0, order);
}
