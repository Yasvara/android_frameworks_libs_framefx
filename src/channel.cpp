/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "channel.h"

#include <cstring>

#include "core_ffi.h"

namespace framefx {

bool DecodeChannel(const uint8_t* r, Sections* out) {
    if (r == nullptr || out == nullptr) return false;
    FfxDecodedChannel dec{};
    if (!ffx_decode_channel(r, &dec)) return false;
    Sections s;
    s.sequence = dec.sequence;
    if (dec.luwes.length > 0) {
        s.luwes = r + dec.luwes.offset;
        s.luwesLength = dec.luwes.length;
    }
    if (dec.kelir.length > 0) {
        s.kelir = r + dec.kelir.offset;
        s.kelirLength = dec.kelir.length;
    }
    if (dec.lapis.length > 0) {
        s.lapis = r + dec.lapis.offset;
        s.lapisLength = dec.lapis.length;
    }
    if (dec.upscale.length > 0) {
        s.upscale = r + dec.upscale.offset;
        s.upscaleLength = dec.upscale.length;
    }
    if (dec.texture.length > 0) {
        s.texture = r + dec.texture.offset;
        s.textureLength = dec.texture.length;
    }
    if (dec.video_kelir.length > 0) {
        s.videoKelir = r + dec.video_kelir.offset;
        s.videoKelirLength = dec.video_kelir.length;
    }
    if (dec.video.length > 0) {
        s.video = r + dec.video.offset;
        s.videoLength = dec.video.length;
    }
    *out = s;
    return true;
}

bool SnapshotChannel(const uint8_t* shared, uint8_t* out) {
    return ffx_snapshot_channel(shared, out);
}

bool DecodeLuwes(const uint8_t* d, size_t length, LuwesSettings* out) {
    if (out == nullptr) return false;
    FfxLuwesSettings v{};
    if (!ffx_decode_luwes(d, length, &v)) return false;
    out->multiplier = v.multiplier;
    out->mode = static_cast<Mode>(v.mode);
    out->ownEngine = v.own_engine;
    out->pacing = static_cast<PacingMode>(v.pacing);
    out->targetFps = v.target_fps;
    out->capReal = v.cap_real;
    out->lowLatency = v.low_latency;
    out->presentMode = static_cast<LuwesPresentMode>(v.present_mode);
    out->minFps = v.min_fps;
    out->quality = static_cast<LuwesQuality>(v.quality);
    out->surfaceHz = v.surface_hz;
    return true;
}

bool DecodeLapis(const uint8_t* d, size_t length, LapisSettings* out) {
    if (out == nullptr) return false;
    FfxLapisSettings v{};
    if (!ffx_decode_lapis(d, length, &v)) return false;
    out->mode = static_cast<LapisMode>(v.mode);
    out->hideHud = v.hide_hud;
    out->textTap = v.text_tap;
    out->wholeScreen = v.whole_screen;
    out->soundTap = v.sound_tap;
    out->soundPatch = v.sound_patch;
    return true;
}

bool DecodeUpscale(const uint8_t* d, size_t length, UpscaleSettings* out) {
    if (out == nullptr) return false;
    FfxUpscaleSettings v{};
    if (!ffx_decode_upscale(d, length, &v)) return false;
    out->mode = static_cast<UpscaleMode>(v.mode);
    out->method = static_cast<UpscaleFilter>(v.method);
    out->sharpness = v.sharpness;
    out->written = v.written;
    return true;
}

bool DecodeTexture(const uint8_t* d, size_t length, TextureSettings* out) {
    if (out == nullptr) return false;
    FfxTextureSettings v{};
    if (!ffx_decode_texture(d, length, &v)) return false;
    out->anisotropy = v.anisotropy;
    out->lodBiasEighths = v.lod_bias_eighths;
    out->shadingRate = v.shading_rate;
    out->shadingAdaptive = v.shading_adaptive;
    return true;
}

bool DecodeVideo(const uint8_t* d, size_t length, VideoSettings* out) {
    if (out == nullptr) return false;
    FfxVideoSettings v{};
    if (!ffx_decode_video(d, length, &v)) return false;
    out->motionHz = v.motion_hz;
    out->upscale = v.upscale;
    out->afme = v.afme;
    out->smoothness = v.smoothness;
    out->displayLong = v.display_long;
    out->displayShort = v.display_short;
    return true;
}

void EncodeUpscaleStatus(const UpscaleStatus& s, uint8_t* out) {
    FfxUpscaleStatus f{};
    f.state = static_cast<uint8_t>(s.state);
    f.reason = static_cast<uint8_t>(s.reason);
    f.method = static_cast<uint8_t>(s.method);
    f.real_frames_per_10s = s.realFramesPer10s;
    f.scene_width = s.sceneWidth;
    f.scene_height = s.sceneHeight;
    f.width = s.width;
    f.height = s.height;
    f.drawn_width = s.drawnWidth;
    f.drawn_height = s.drawnHeight;
    f.gpu_ns = s.gpuNs;
    ffx_encode_upscale_status(&f, out);
}

void EncodeLapisStatus(const LapisStatus& s, uint8_t* out) {
    FfxLapisStatus f{};
    f.state = static_cast<uint8_t>(s.state);
    f.tier = s.tier;
    f.roles = s.roles;
    f.miss = s.miss;
    f.scene_width = s.sceneWidth;
    f.scene_height = s.sceneHeight;
    ffx_encode_lapis_status(&f, out);
}

void EncodeLuwesStatus(const LuwesStatus& s, uint8_t* out) {
    FfxLuwesStatus f{};
    f.state = static_cast<uint8_t>(s.state);
    f.reason = static_cast<uint8_t>(s.reason);
    f.api = static_cast<uint8_t>(s.api);
    f.source = static_cast<uint8_t>(s.source);
    f.multiplier = s.multiplier;
    f.generated = s.generated;
    f.mode = static_cast<uint8_t>(s.mode);
    f.paced = s.paced;
    f.scene = s.scene;
    f.hw_optical_flow = s.hwOpticalFlow;
    f.depth_active = s.depthActive;
    f.game_vel_active = s.gameVelActive;
    f.bypassed = s.bypassed;
    f.width = s.width;
    f.height = s.height;
    f.real_fps = s.realFps;
    f.presented_fps = s.presentedFps;
    f.panel_hz = s.panelHz;
    f.frames_generated = s.framesGenerated;
    f.gpu_ns = s.gpuNs;
    ffx_encode_luwes_status(&f, out);
}

void EncodeKelirStatus(const KelirStatus& s, uint8_t* out) {
    FfxKelirStatus f{};
    f.state = static_cast<uint8_t>(s.state);
    f.reason = static_cast<uint8_t>(s.reason);
    f.api = static_cast<uint8_t>(s.api);
    f.format = static_cast<uint8_t>(s.format);
    f.rotation = s.rotation;
    f.path = static_cast<uint8_t>(s.path);
    f.reject = static_cast<uint8_t>(s.reject);
    f.width = s.width;
    f.height = s.height;
    f.applied_revision = s.appliedRevision;
    f.rejected_revision = s.rejectedRevision;
    f.gpu_ns = s.gpuNs;
    f.signature = s.signature;
    memcpy(f.swatch, s.swatch, sizeof(f.swatch));
    memcpy(f.curves, s.curves, sizeof(f.curves));
    ffx_encode_kelir_status(&f, out);
}

void EncodeVideoStatus(const VideoStatus& s, uint8_t* out) {
    FfxVideoStatus f{};
    f.state = static_cast<uint8_t>(s.state);
    f.reason = static_cast<uint8_t>(s.reason);
    f.upscaled = s.upscaled;
    f.superres = s.superres;
    f.hw_optical_flow = s.hwOpticalFlow;
    f.source_width = s.sourceWidth;
    f.source_height = s.sourceHeight;
    f.width = s.width;
    f.height = s.height;
    f.fps = s.fps;
    f.gpu_ns = s.gpuNs;
    f.frames = s.frames;
    f.dropped = s.dropped;
    f.applied_revision = s.appliedRevision;
    f.presented_fps = s.presentedFps;
    f.generated = s.generated;
    f.delay_us = s.delayUs;
    ffx_encode_video_status(&f, out);
}

void StatusPage::attach(uint8_t* page) {
    std::lock_guard lock(lock_);
    ffx_status_page_init(page);
    // Published last: presents count on a page whose header is already in place.
    __atomic_store_n(&page_, page, __ATOMIC_RELEASE);
}

void StatusPage::writeLuwes(const LuwesStatus& status) {
    uint8_t block[kLuwesStatusSize];
    EncodeLuwesStatus(status, block);
    write(kLuwesStatusOffset, block, sizeof(block));
}

void StatusPage::writeKelir(const KelirStatus& status) {
    uint8_t block[kKelirStatusSize];
    EncodeKelirStatus(status, block);
    write(kKelirStatusOffset, block, sizeof(block));
}

void StatusPage::writeUpscale(const UpscaleStatus& status) {
    uint8_t block[kUpscaleStatusSize];
    EncodeUpscaleStatus(status, block);
    write(kUpscaleStatusOffset, block, sizeof(block));
}

void StatusPage::writeLapis(const LapisStatus& status) {
    uint8_t block[kLapisStatusSize];
    EncodeLapisStatus(status, block);
    write(kLapisStatusOffset, block, sizeof(block));
}

void StatusPage::writeVideo(const VideoStatus& status) {
    uint8_t block[kVideoStatusSize];
    EncodeVideoStatus(status, block);
    write(kVideoStatusOffset, block, sizeof(block));
}

void StatusPage::write(size_t offset, const uint8_t* block, size_t size) {
    std::lock_guard lock(lock_);
    if (page_ == nullptr) return;
    ffx_status_page_write_block(page_, offset, block, size);
}

}  // namespace framefx
