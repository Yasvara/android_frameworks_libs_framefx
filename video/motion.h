/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include "luwes/of_ffi.h"
#include "video/gpu.h"

// Luwes's motion on a video's frames: uses Adreno hardware VK_NV_optical_flow (clean-room AFME
// rewrite, zero proprietary blob) when available, with automatic fallback to the compute-shader
// luma pyramid + block search + kSubpixel refinement. The output pass warps the pair at any phase.
namespace framefx::video {

class Motion {
public:
    explicit Motion(const Gpu& gpu) : g_(gpu) {}
    ~Motion();

    // Pipelines. `pass` is the render pass the output pass draws in.
    bool warm(VkRenderPass pass);

    // The pyramid and field of a `width`x`height` frame read from `source`, and the pair of
    // `pairWidth`x`pairHeight` frames the output pass warps.
    bool resize(uint32_t width, uint32_t height, VkImageView source, const VkImageView pair[2],
                uint32_t pairWidth, uint32_t pairHeight);

    // The pyramid of the frame in `source` as frame `cur` of the pair, then, with `search`, its
    // motion against the other one.
    void record(VkCommandBuffer cb, int cur, bool search);

    // Whether what `record` just searched is a cut: most of the frame matches nothing in the frame
    // before. Valid once its submission is done.
    bool cut() const;

    // One frame at `phase` between the pair's other frame and `cur`, into `target`.
    void recordOutput(VkCommandBuffer cb, VkFramebuffer target, int cur, float phase);

    bool usingHardwareOpticalFlow() const { return hwOpticalFlow_; }

private:
    static constexpr int kLevels = 4;  // 1/2 to 1/16 of the frame
    static constexpr int kFinest = 1;  // compute fallback stops at 1/4: 32-pixel blocks
    static constexpr int kMotionSets = 3 + 5 * (kLevels - 1 - kFinest) + 1;  // +1 for kSubpixel

    struct Dispatch {
        VkDescriptorSet set = VK_NULL_HANDLE;
        int pass = 0;
        int level = 0;
    };

    uint32_t levelWidth(int level) const { return alignedWidth_ >> (level + 1); }
    uint32_t levelHeight(int level) const { return alignedHeight_ >> (level + 1); }
    bool setupHwOpticalFlow();
    void freeHwOpticalFlow();
    void freeSized();

    const Gpu& g_;
    VkRenderPass pass_ = VK_NULL_HANDLE;
    VkRenderPass r8Pass_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE;
    VkSampler nearest_ = VK_NULL_HANDLE;
    VkShaderModule vertex_ = VK_NULL_HANDLE;
    VkShaderModule pyramidModule_ = VK_NULL_HANDLE;
    VkShaderModule motionModule_ = VK_NULL_HANDLE;
    VkShaderModule ofRefineModule_ = VK_NULL_HANDLE;
    VkShaderModule outputModule_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pyramidLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout motionLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ofRefineLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout outputLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pyramidPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout motionPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout ofRefinePipe_ = VK_NULL_HANDLE;
    VkPipelineLayout outputPipe_ = VK_NULL_HANDLE;
    VkPipeline pyramid_ = VK_NULL_HANDLE;
    VkPipeline motion_ = VK_NULL_HANDLE;
    VkPipeline ofRefine_ = VK_NULL_HANDLE;
    VkPipeline output_ = VK_NULL_HANDLE;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t alignedWidth_ = 0;
    uint32_t alignedHeight_ = 0;
    uint32_t pairWidth_ = 0;
    uint32_t pairHeight_ = 0;
    Image luma_[2][kLevels];
    VkFramebuffer lumaTarget_[2][kLevels] = {};
    Image field_[kLevels][2];  // compute fallback: kFinest and coarser
    Image global_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet pyramidSet_[2][kLevels] = {};
    Dispatch dispatch_[2][kMotionSets];
    VkDescriptorSet outputSet_[2] = {};
    bool primed_ = false;
    bool searched_ = false;
    int lastCur_ = 0;

    // Clean-room Adreno hardware VK_NV_optical_flow + of_refine.comp + Rust governor state.
    bool hwOpticalFlow_ = false;
    uint32_t ofGridW_ = 0;
    uint32_t ofGridH_ = 0;
    luwes::afme::OfSessionState ofState_ = {};
    VkOpticalFlowSessionNV ofSession_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    Image hwFlow_[2];
    Image ofMid_[2];
    Image refinedFlow_[2];
    VkDescriptorSet ofRefineSet_[2][2] = {};
    VkBuffer lumaReadback_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory lumaReadbackMem_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    void* lumaReadbackMap_[2] = {nullptr, nullptr};

    // Compute fallback cut() readback.
    VkBuffer errors_ = VK_NULL_HANDLE;
    VkDeviceMemory errorsMemory_ = VK_NULL_HANDLE;
    void* errorsMap_ = nullptr;
};

}  // namespace framefx::video
