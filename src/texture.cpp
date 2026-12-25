/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "src/texture.h"

#include "src/core_ffi.h"

namespace framefx::texture {

bool Override(const TextureSettings& s, const Limits& l, VkSamplerCreateInfo* info) {
    if (info == nullptr) return false;
    FfxTextureSettings fs{s.anisotropy, s.lodBiasEighths, s.shadingRate, s.shadingAdaptive};
    FfxTextureLimits fl{l.anisotropy, l.maxAnisotropy, l.maxLodBias};
    FfxVkSamplerFields fi{
            info->pNext != nullptr,
            info->flags,
            info->unnormalizedCoordinates != VK_FALSE,
            info->compareEnable != VK_FALSE,
            static_cast<uint32_t>(info->magFilter),
            static_cast<uint32_t>(info->minFilter),
            static_cast<uint32_t>(info->mipmapMode),
            info->maxLod,
            info->anisotropyEnable != VK_FALSE,
            info->maxAnisotropy,
            info->mipLodBias,
    };
    if (!ffx_texture_override_vk(&fs, &fl, &fi)) return false;
    info->anisotropyEnable = fi.anisotropy_enable ? VK_TRUE : VK_FALSE;
    info->maxAnisotropy = fi.max_anisotropy;
    info->mipmapMode = static_cast<VkSamplerMipmapMode>(fi.mipmap_mode);
    info->mipLodBias = fi.mip_lod_bias;
    return true;
}

bool OverrideGl(const TextureSettings& s, float maxAnisotropy, int minFilter, GlFilter* out) {
    if (out == nullptr) return false;
    FfxTextureSettings fs{s.anisotropy, s.lodBiasEighths, s.shadingRate, s.shadingAdaptive};
    FfxGlFilter fg{};
    if (!ffx_texture_override_gl(&fs, maxAnisotropy, minFilter, &fg)) return false;
    out->minFilter = fg.min_filter;
    out->anisotropy = fg.anisotropy;
    out->lodBias = fg.lod_bias;
    return true;
}

}  // namespace framefx::texture
