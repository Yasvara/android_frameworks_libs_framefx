/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#define LOG_TAG "framefx"

#include "video/motion.h"

#include <log/log.h>

#include <algorithm>
#include <cstring>

#include "luwes/shaders.h"
#include "video/ffi.h"

namespace framefx::video {
namespace {

constexpr uint32_t kAlign = 128;   // the coarsest level holds whole blocks
constexpr int kSearchRadius = 12;  // coarsest level, its pixels: +-192 frame pixels
constexpr float kSmoothness = 0.004f;
constexpr float kFieldScale = 4.0f;    // compute finest level (1/4 res) pixels to frame pixels
// Adreno VK_NV_optical_flow outputs forward flow (cur - prev) in 1/2-res pixels;
// negate and double (-2.0) to obtain exact full-frame back vectors (prev - cur).
constexpr float kHwFieldScale = -2.0f;
constexpr int kInterpolate = 1;        // output.frag's mode

// motion.comp's passes.
constexpr int kSearch = 0;
constexpr int kCandidates = 1;
constexpr int kPropagate = 2;
constexpr int kRefine = 3;
constexpr int kMedian = 4;
constexpr int kGlobal = 5;
constexpr int kSubpixel = 6;

constexpr VkFormat kFieldFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

}  // namespace

Motion::~Motion() {
    freeSized();
    for (VkPipeline p : {pyramid_, motion_, ofRefine_, output_}) {
        if (p != VK_NULL_HANDLE) g_.DestroyPipeline(g_.device, p, nullptr);
    }
    for (VkPipelineLayout l : {pyramidPipe_, motionPipe_, ofRefinePipe_, outputPipe_}) {
        if (l != VK_NULL_HANDLE) g_.DestroyPipelineLayout(g_.device, l, nullptr);
    }
    for (VkDescriptorSetLayout l :
         {pyramidLayout_, motionLayout_, ofRefineLayout_, outputLayout_}) {
        if (l != VK_NULL_HANDLE) g_.DestroyDescriptorSetLayout(g_.device, l, nullptr);
    }
    for (VkShaderModule m :
         {vertex_, pyramidModule_, motionModule_, ofRefineModule_, outputModule_}) {
        if (m != VK_NULL_HANDLE) g_.DestroyShaderModule(g_.device, m, nullptr);
    }
    for (VkSampler s : {linear_, nearest_}) {
        if (s != VK_NULL_HANDLE) g_.DestroySampler(g_.device, s, nullptr);
    }
    if (r8Pass_ != VK_NULL_HANDLE) g_.DestroyRenderPass(g_.device, r8Pass_, nullptr);
}

bool Motion::warm(VkRenderPass pass) {
    namespace shaders = luwes::shaders;
    pass_ = pass;
    linear_ = MakeSampler(g_, VK_FILTER_LINEAR);
    nearest_ = MakeSampler(g_, VK_FILTER_NEAREST);
    r8Pass_ = MakePass(g_, VK_FORMAT_R8_UNORM);
    vertex_ = MakeModule(g_, shaders::kFullscreenVertSpirv.code, shaders::kFullscreenVertSpirv.size);
    pyramidModule_ = MakeModule(g_, shaders::kPyramidFragSpirv.code, shaders::kPyramidFragSpirv.size);
    outputModule_ = MakeModule(g_, shaders::kOutputFragSpirv.code, shaders::kOutputFragSpirv.size);
    pyramidLayout_ = MakeSetLayout(g_, 1, 0, VK_SHADER_STAGE_FRAGMENT_BIT);
    outputLayout_ = MakeSetLayout(g_, 5, 0, VK_SHADER_STAGE_FRAGMENT_BIT);
    pyramidPipe_ = MakePipelineLayout(g_, pyramidLayout_);
    outputPipe_ = MakePipelineLayout(g_, outputLayout_);
    if (linear_ == VK_NULL_HANDLE || nearest_ == VK_NULL_HANDLE || r8Pass_ == VK_NULL_HANDLE ||
        vertex_ == VK_NULL_HANDLE || pyramidModule_ == VK_NULL_HANDLE ||
        outputModule_ == VK_NULL_HANDLE || pyramidPipe_ == VK_NULL_HANDLE ||
        outputPipe_ == VK_NULL_HANDLE) {
        ALOGE("motion warm: core resources failed");
        return false;
    }
    pyramid_ = MakeFullscreen(g_, vertex_, pyramidModule_, pyramidPipe_, r8Pass_);
    output_ = MakeFullscreen(g_, vertex_, outputModule_, outputPipe_, pass_);

    if (g_.computeMotion) {
        motionModule_ =
                MakeModule(g_, shaders::kMotionCompSpirv.code, shaders::kMotionCompSpirv.size);
        motionLayout_ = MakeSetLayout(g_, 6, 1, VK_SHADER_STAGE_COMPUTE_BIT);
        motionPipe_ = MakePipelineLayout(g_, motionLayout_);
        if (motionModule_ != VK_NULL_HANDLE && motionPipe_ != VK_NULL_HANDLE) {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroupSize = {};
            subgroupSize.sType =
                    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            subgroupSize.requiredSubgroupSize = 64;

            VkComputePipelineCreateInfo compute = {};
            compute.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            compute.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            if (g_.requireSubgroup64) compute.stage.pNext = &subgroupSize;
            compute.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            compute.stage.module = motionModule_;
            compute.stage.pName = "main";
            compute.layout = motionPipe_;
            const VkResult created = g_.CreateComputePipelines(g_.device, g_.pipelineCache, 1,
                                                               &compute, nullptr, &motion_);
            if (created != VK_SUCCESS) {
                ALOGW("motion warm: compute fallback pipeline failed: %d", created);
            }
        }
    }

    if (g_.opticalFlow) {
        ofRefineModule_ =
                MakeModule(g_, shaders::kOfRefineCompSpirv.code, shaders::kOfRefineCompSpirv.size);
        ofRefineLayout_ = MakeSetLayout(g_, 7, 1, VK_SHADER_STAGE_COMPUTE_BIT);
        ofRefinePipe_ = MakePipelineLayout(g_, ofRefineLayout_);
        if (ofRefineModule_ != VK_NULL_HANDLE && ofRefinePipe_ != VK_NULL_HANDLE) {
            VkComputePipelineCreateInfo refine = {};
            refine.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            refine.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            refine.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            refine.stage.module = ofRefineModule_;
            refine.stage.pName = "main";
            refine.layout = ofRefinePipe_;
            if (g_.CreateComputePipelines(g_.device, g_.pipelineCache, 1, &refine, nullptr,
                                          &ofRefine_) != VK_SUCCESS) {
                ALOGW("motion warm: of_refine.comp pipeline failed");
                ofRefine_ = VK_NULL_HANDLE;
            }
        }
    }

    if (pyramid_ == VK_NULL_HANDLE || output_ == VK_NULL_HANDLE ||
        (motion_ == VK_NULL_HANDLE && !g_.opticalFlow)) {
        ALOGE("motion warm: pipelines pyramid %d output %d compute %d hwOF %d",
              pyramid_ != VK_NULL_HANDLE, output_ != VK_NULL_HANDLE, motion_ != VK_NULL_HANDLE,
              g_.opticalFlow);
        return false;
    }
    return true;
}

void Motion::freeHwOpticalFlow() {
    for (int p = 0; p < 2; p++) {
        if (ofSession_[p] != VK_NULL_HANDLE && g_.DestroyOpticalFlowSessionNV != nullptr) {
            g_.DestroyOpticalFlowSessionNV(g_.device, ofSession_[p], nullptr);
        }
        ofSession_[p] = VK_NULL_HANDLE;
        FreeImage(g_, hwFlow_[p]);
        FreeImage(g_, ofMid_[p]);
        FreeImage(g_, refinedFlow_[p]);
        ofRefineSet_[p][0] = VK_NULL_HANDLE;
        ofRefineSet_[p][1] = VK_NULL_HANDLE;
        if (lumaReadbackMap_[p] != nullptr) g_.UnmapMemory(g_.device, lumaReadbackMem_[p]);
        lumaReadbackMap_[p] = nullptr;
        if (lumaReadback_[p] != VK_NULL_HANDLE) g_.DestroyBuffer(g_.device, lumaReadback_[p], nullptr);
        lumaReadback_[p] = VK_NULL_HANDLE;
        if (lumaReadbackMem_[p] != VK_NULL_HANDLE) {
            g_.FreeMemory(g_.device, lumaReadbackMem_[p], nullptr);
        }
        lumaReadbackMem_[p] = VK_NULL_HANDLE;
    }
    hwOpticalFlow_ = false;
    ofGridW_ = 0;
    ofGridH_ = 0;
}

void Motion::freeSized() {
    freeHwOpticalFlow();
    for (auto& parity : lumaTarget_) {
        for (VkFramebuffer& f : parity) {
            if (f != VK_NULL_HANDLE) g_.DestroyFramebuffer(g_.device, f, nullptr);
            f = VK_NULL_HANDLE;
        }
    }
    for (auto& parity : luma_) {
        for (Image& image : parity) FreeImage(g_, image);
    }
    for (auto& level : field_) {
        for (Image& image : level) FreeImage(g_, image);
    }
    FreeImage(g_, global_);
    if (pool_ != VK_NULL_HANDLE) g_.DestroyDescriptorPool(g_.device, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    if (errorsMap_ != nullptr) g_.UnmapMemory(g_.device, errorsMemory_);
    errorsMap_ = nullptr;
    if (errors_ != VK_NULL_HANDLE) g_.DestroyBuffer(g_.device, errors_, nullptr);
    errors_ = VK_NULL_HANDLE;
    if (errorsMemory_ != VK_NULL_HANDLE) g_.FreeMemory(g_.device, errorsMemory_, nullptr);
    errorsMemory_ = VK_NULL_HANDLE;
    primed_ = false;
    searched_ = false;
}

bool Motion::setupHwOpticalFlow() {
    if (!g_.opticalFlow) return false;
    const uint32_t ofW = levelWidth(0);
    const uint32_t ofH = levelHeight(0);
    luwes::afme::OfSessionConfig cfg = {};
    cfg.input_width = ofW;
    cfg.input_height = ofH;
    cfg.min_width = g_.ofMinWidth;
    cfg.min_height = g_.ofMinHeight;
    cfg.max_width = g_.ofMaxWidth;
    cfg.max_height = g_.ofMaxHeight;
    cfg.grid_size = 8;
    cfg.perf_level = luwes::afme::kOfPerfMedium;
    cfg.target_budget_ns = 4000000ULL;
    cfg.fallback_streak_limit = 4;
    cfg.recover_streak_limit = 30;
    cfg.supported_grids_mask = g_.ofGridMask;
    cfg.is_video = 1;
    luwes::afme::framefx_afme_session_reset(&ofState_);
    const luwes::afme::OfSessionDecision dec =
            luwes::afme::framefx_afme_session_configure(&ofState_, &cfg);
    if (!dec.use_hw_ofe) {
        ALOGW("motion: Rust AFME governor declined HW OFE %ux%u (reason=%u)", ofW, ofH,
              dec.reject_reason);
        return false;
    }
    const uint32_t gridW = dec.grid_width;
    const uint32_t gridH = dec.grid_height;
    const int top = kLevels - 1;
    const VkDeviceSize lumaBytes = static_cast<VkDeviceSize>(levelWidth(top)) * levelHeight(top);

    const VkImageUsageFlags flowUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    for (int p = 0; p < 2; p++) {
        if (!MakeImage(g_, &hwFlow_[p], VK_FORMAT_R16G16B16A16_SFLOAT, gridW, gridH, flowUsage)) {
            freeHwOpticalFlow();
            return false;
        }
        if (ofRefine_ != VK_NULL_HANDLE) {
            if (!MakeImage(g_, &ofMid_[p], kFieldFormat, gridW, gridH, flowUsage) ||
                !MakeImage(g_, &refinedFlow_[p], kFieldFormat, gridW, gridH, flowUsage)) {
                freeHwOpticalFlow();
                return false;
            }
        }
        VkOpticalFlowSessionCreateInfoNV ci = {};
        ci.sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_INFO_NV;
        ci.width = ofW;
        ci.height = ofH;
        ci.imageFormat = VK_FORMAT_R8_UNORM;
        ci.flowVectorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        ci.costFormat = VK_FORMAT_UNDEFINED;
        ci.outputGridSize = VK_OPTICAL_FLOW_GRID_SIZE_8X8_BIT_NV;
        ci.hintGridSize = VK_OPTICAL_FLOW_GRID_SIZE_UNKNOWN_NV;
        ci.performanceLevel = VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_MEDIUM_NV;
        ci.flags = 0;
        const VkResult created = g_.CreateOpticalFlowSessionNV(g_.device, &ci, nullptr, &ofSession_[p]);
        if (created != VK_SUCCESS || ofSession_[p] == VK_NULL_HANDLE) {
            ALOGW("motion: hardware VK_NV_optical_flow session refused %ux%u (%d), falling back",
                  ofW, ofH, created);
            luwes::afme::framefx_afme_session_on_reject(&ofState_, luwes::afme::kOfRejectDriverError);
            freeHwOpticalFlow();
            return false;
        }
        const int q = 1 - p;
        if (g_.BindOpticalFlowSessionImageNV(g_.device, ofSession_[p],
                                             VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV,
                                             luma_[p][0].view, VK_IMAGE_LAYOUT_GENERAL) != VK_SUCCESS ||
            g_.BindOpticalFlowSessionImageNV(g_.device, ofSession_[p],
                                             VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV,
                                             luma_[q][0].view, VK_IMAGE_LAYOUT_GENERAL) != VK_SUCCESS ||
            g_.BindOpticalFlowSessionImageNV(g_.device, ofSession_[p],
                                             VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV,
                                             hwFlow_[p].view, VK_IMAGE_LAYOUT_GENERAL) != VK_SUCCESS) {
            ALOGW("motion: hardware VK_NV_optical_flow bind failed, falling back");
            freeHwOpticalFlow();
            return false;
        }

        VkBufferCreateInfo buf = {};
        buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf.size = lumaBytes;
        buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (g_.CreateBuffer(g_.device, &buf, nullptr, &lumaReadback_[p]) != VK_SUCCESS) {
            freeHwOpticalFlow();
            return false;
        }
        VkMemoryRequirements req;
        g_.GetBufferMemoryRequirements(g_.device, lumaReadback_[p], &req);
        VkMemoryAllocateInfo alloc = {};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(
                g_, req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX ||
            g_.AllocateMemory(g_.device, &alloc, nullptr, &lumaReadbackMem_[p]) != VK_SUCCESS ||
            g_.BindBufferMemory(g_.device, lumaReadback_[p], lumaReadbackMem_[p], 0) != VK_SUCCESS ||
            g_.MapMemory(g_.device, lumaReadbackMem_[p], 0, VK_WHOLE_SIZE, 0,
                         &lumaReadbackMap_[p]) != VK_SUCCESS) {
            freeHwOpticalFlow();
            return false;
        }
    }
    hwOpticalFlow_ = true;
    ofGridW_ = gridW;
    ofGridH_ = gridH;
    ALOGI("motion: clean-room hardware VK_NV_optical_flow active (%ux%u, 8x8 grid -> %ux%u, refine=%d)",
          ofW, ofH, gridW, gridH, ofRefine_ != VK_NULL_HANDLE);
    return true;
}

bool Motion::resize(uint32_t width, uint32_t height, VkImageView source, const VkImageView pair[2],
                    uint32_t pairWidth, uint32_t pairHeight) {
    freeSized();
    width_ = width;
    height_ = height;
    pairWidth_ = pairWidth;
    pairHeight_ = pairHeight;
    alignedWidth_ = (width + kAlign - 1) / kAlign * kAlign;
    alignedHeight_ = (height + kAlign - 1) / kAlign * kAlign;
    const VkImageUsageFlags r8 = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags vectors = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    bool ok = true;
    for (int p = 0; p < 2 && ok; p++) {
        for (int k = 0; k < kLevels && ok; k++) {
            ok = MakeImage(g_, &luma_[p][k], VK_FORMAT_R8_UNORM, levelWidth(k), levelHeight(k), r8);
            if (ok) {
                lumaTarget_[p][k] = MakeFramebuffer(g_, r8Pass_, luma_[p][k].view, levelWidth(k),
                                                    levelHeight(k));
                ok = lumaTarget_[p][k] != VK_NULL_HANDLE;
            }
        }
    }
    if (!ok) {
        freeSized();
        return false;
    }

    // Prefer clean-room Adreno hardware VK_NV_optical_flow; fall back to compute motion.comp.
    setupHwOpticalFlow();
    if (!hwOpticalFlow_ && motion_ == VK_NULL_HANDLE) {
        freeSized();
        return false;
    }

    if (!hwOpticalFlow_) {
        for (int k = kFinest; k < kLevels && ok; k++) {
            for (int j = 0; j < 2 && ok; j++) {
                ok = MakeImage(g_, &field_[k][j], kFieldFormat, levelWidth(k) / 8,
                               levelHeight(k) / 8, vectors);
            }
        }
        ok = ok && MakeImage(g_, &global_, kFieldFormat, 1, 1, vectors);
        if (!ok) {
            freeSized();
            return false;
        }
    }

    const uint32_t motionSetsPerParity = hwOpticalFlow_ ? 0u : static_cast<uint32_t>(kMotionSets);
    const uint32_t refineSetsPerParity = (hwOpticalFlow_ && ofRefine_ != VK_NULL_HANDLE) ? 2u : 0u;
    const uint32_t sets = 2 * (kLevels + motionSetsPerParity + refineSetsPerParity + 1);
    const uint32_t storageCount = 2 * (motionSetsPerParity + refineSetsPerParity);
    VkDescriptorPoolSize sizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             2 * (kLevels + 6 * motionSetsPerParity + 7 * refineSetsPerParity + 5)},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::max<uint32_t>(1, storageCount)},
    };
    VkDescriptorPoolCreateInfo pool = {};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = sets;
    pool.poolSizeCount = storageCount > 0 ? 2u : 1u;
    pool.pPoolSizes = sizes;
    if (g_.CreateDescriptorPool(g_.device, &pool, nullptr, &pool_) != VK_SUCCESS) {
        freeSized();
        return false;
    }

    const VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout general = VK_IMAGE_LAYOUT_GENERAL;
    const int top = kLevels - 1;
    for (int p = 0; p < 2; p++) {
        const int q = 1 - p;
        for (int k = 0; k < kLevels; k++) {
            pyramidSet_[p][k] = AllocateSet(g_, pool_, pyramidLayout_);
            if (pyramidSet_[p][k] == VK_NULL_HANDLE) {
                freeSized();
                return false;
            }
            const Binding in = k == 0 ? Binding{source, read, linear_}
                                      : Binding{luma_[p][k - 1].view, read, linear_};
            WriteSet(g_, pyramidSet_[p][k], {in}, nullptr);
        }

        if (!hwOpticalFlow_) {
            const auto field = [&](int k, int j) {
                return Binding{field_[k][j].view, general, nearest_};
            };
            const Binding global = {global_.view, general, nearest_};
            int n = 0;
            const auto motion = [&](int pass, int k, Binding parent, Binding input,
                                    Binding globalIn, Binding out) -> bool {
                const VkDescriptorSet set = AllocateSet(g_, pool_, motionLayout_);
                if (set == VK_NULL_HANDLE) return false;
                WriteSet(g_, set,
                         {Binding{luma_[p][k].view, read, nearest_},
                          Binding{luma_[q][k].view, read, nearest_}, parent, input, globalIn,
                          Binding{luma_[p][k].view, read, nearest_}},
                         &out);
                dispatch_[p][n++] = {set, pass, k};
                return true;
            };
            if (!motion(kSearch, top, field(top, 1), field(top, 1), global, field(top, 0)) ||
                !motion(kMedian, top, field(top, 0), field(top, 0), global, field(top, 1)) ||
                !motion(kGlobal, top, field(top, 0), field(top, 1), field(top, 0), global)) {
                freeSized();
                return false;
            }
            for (int k = top - 1; k >= kFinest; k--) {
                const Binding parent = k + 1 == top ? field(top, 1) : field(k + 1, 0);
                if (!motion(kCandidates, k, parent, field(k, 1), global, field(k, 0)) ||
                    !motion(kPropagate, k, parent, field(k, 0), global, field(k, 1)) ||
                    !motion(kRefine, k, parent, field(k, 1), global, field(k, 0)) ||
                    !motion(kRefine, k, parent, field(k, 0), global, field(k, 1)) ||
                    !motion(kMedian, k, parent, field(k, 1), global, field(k, 0))) {
                    freeSized();
                    return false;
                }
                if (k == kFinest &&
                    !motion(kSubpixel, k, parent, field(k, 0), global, field(k, 1))) {
                    freeSized();
                    return false;
                }
            }
        }

        if (hwOpticalFlow_ && ofRefine_ != VK_NULL_HANDLE) {
            const Binding raw = {hwFlow_[p].view, general, nearest_};
            const Binding lCur = {luma_[p][0].view, read, linear_};
            const Binding lPrev = {luma_[q][0].view, read, linear_};
            const Binding midIn = {ofMid_[p].view, general, nearest_};
            const Binding midOut = {ofMid_[p].view, general, VK_NULL_HANDLE};
            const Binding refOut = {refinedFlow_[p].view, general, VK_NULL_HANDLE};
            ofRefineSet_[p][0] = AllocateSet(g_, pool_, ofRefineLayout_);
            ofRefineSet_[p][1] = AllocateSet(g_, pool_, ofRefineLayout_);
            if (ofRefineSet_[p][0] == VK_NULL_HANDLE || ofRefineSet_[p][1] == VK_NULL_HANDLE) {
                freeSized();
                return false;
            }
            WriteSet(g_, ofRefineSet_[p][0], {raw, raw, lCur, lCur, lCur, raw, lPrev}, &midOut);
            WriteSet(g_, ofRefineSet_[p][1], {raw, raw, lCur, lCur, lCur, midIn, lPrev}, &refOut);
        }

        const Binding current = {pair[p], read, linear_};
        const VkImageView fieldView = hwOpticalFlow_
                ? (ofRefine_ != VK_NULL_HANDLE ? refinedFlow_[p].view : hwFlow_[p].view)
                : field_[kFinest][1].view;
        outputSet_[p] = AllocateSet(g_, pool_, outputLayout_);
        if (outputSet_[p] == VK_NULL_HANDLE) {
            freeSized();
            return false;
        }
        WriteSet(g_, outputSet_[p],
                 {current, Binding{pair[q], read, linear_}, Binding{fieldView, general, linear_},
                  current, current},
                 nullptr);
    }

    if (!hwOpticalFlow_) {
        const VkDeviceSize bytes = (levelWidth(top) / 8) * (levelHeight(top) / 8) * 8;
        VkBufferCreateInfo buffer = {};
        buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer.size = bytes;
        buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (g_.CreateBuffer(g_.device, &buffer, nullptr, &errors_) != VK_SUCCESS) {
            freeSized();
            return false;
        }
        VkMemoryRequirements requirements;
        g_.GetBufferMemoryRequirements(g_.device, errors_, &requirements);
        VkMemoryAllocateInfo allocate = {};
        allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = MemoryType(
                g_, requirements.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (allocate.memoryTypeIndex == UINT32_MAX ||
            g_.AllocateMemory(g_.device, &allocate, nullptr, &errorsMemory_) != VK_SUCCESS ||
            g_.BindBufferMemory(g_.device, errors_, errorsMemory_, 0) != VK_SUCCESS ||
            g_.MapMemory(g_.device, errorsMemory_, 0, VK_WHOLE_SIZE, 0, &errorsMap_) != VK_SUCCESS) {
            freeSized();
            return false;
        }
    }
    return true;
}

void Motion::record(VkCommandBuffer cb, int cur, bool search) {
    lastCur_ = cur;
    if (!primed_) {
        if (hwOpticalFlow_) {
            for (int p = 0; p < 2; p++) {
                Barrier(g_, cb, luma_[p][0].image, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                Barrier(g_, cb, hwFlow_[p].image, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT);
                if (ofRefine_ != VK_NULL_HANDLE) {
                    Barrier(g_, cb, ofMid_[p].image, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                    Barrier(g_, cb, refinedFlow_[p].image, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                }
            }
        } else {
            for (int k = kFinest; k < kLevels; k++) {
                for (Image& image : field_[k]) {
                    Barrier(g_, cb, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                }
            }
            Barrier(g_, cb, global_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT);
        }
        primed_ = true;
    }

    for (int k = 0; k < kLevels; k++) {
        const float sw = static_cast<float>(k == 0 ? width_ : levelWidth(k - 1));
        const float sh = static_cast<float>(k == 0 ? height_ : levelHeight(k - 1));
        const float params[16] = {1.0f / sw, 1.0f / sh, k == 0 ? 1.0f : 0.0f};
        Fullscreen(g_, cb, r8Pass_, lumaTarget_[cur][k], levelWidth(k), levelHeight(k), pyramid_,
                   pyramidPipe_, pyramidSet_[cur][k], params);
    }

    searched_ = search;
    const int top = kLevels - 1;

    if (hwOpticalFlow_) {
        // Copy coarse luma (1/16 res, ~1-4 KB) for NEON scene-cut detection.
        Barrier(g_, cb, luma_[cur][top].image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy lumaRegion = {};
        lumaRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        lumaRegion.imageExtent = {levelWidth(top), levelHeight(top), 1};
        g_.CmdCopyImageToBuffer(cb, luma_[cur][top].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                lumaReadback_[cur], 1, &lumaRegion);
        Barrier(g_, cb, luma_[cur][top].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        if (!search) return;

        // Transition luma pair to GENERAL + guard hwFlow_[cur] against prior reads.
        const int prev = 1 - cur;
        Barrier(g_, cb, luma_[cur][0].image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT);
        Barrier(g_, cb, luma_[prev][0].image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT);
        Barrier(g_, cb, hwFlow_[cur].image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT);

        VkOpticalFlowExecuteInfoNV exec = {};
        exec.sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_EXECUTE_INFO_NV;
        g_.CmdOpticalFlowExecuteNV(cb, ofSession_[cur], &exec);

        // Restore luma pair layouts back to SHADER_READ_ONLY_OPTIMAL for of_refine.comp / output.
        Barrier(g_, cb, luma_[cur][0].image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        Barrier(g_, cb, luma_[prev][0].image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT);

        if (ofRefine_ != VK_NULL_HANDLE) {
            VkMemoryBarrier ofToComp = {};
            ofToComp.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            ofToComp.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            ofToComp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ofToComp, 0, nullptr,
                                  0, nullptr);

            g_.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ofRefine_);
            const uint32_t gx = (ofGridW_ + 7) / 8;
            const uint32_t gy = (ofGridH_ + 7) / 8;
            float refineParams[16] = {
                    0.0f, kHwFieldScale, 0.08f, 0.02f,  // P(0): pass=0, flowScale=2.0, lumaSigma, depthSigma
                    64.0f, 1.15f, 3.5f, 0.0f,           // P(1): flags=kFlagVideo(64), spatialSigma, fbThresh, gameKind
                    0.0f, 0.0f, 0.0f, 0.0f,             // P(2): game params unused in video
                    static_cast<float>(alignedWidth_), static_cast<float>(alignedHeight_), 8.0f,
                    6.0f,                               // P(3): frameW, frameH, gridBlockPx, outlierThresh
            };
            g_.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ofRefinePipe_, 0, 1,
                                     &ofRefineSet_[cur][0], 0, nullptr);
            g_.CmdPushConstants(cb, ofRefinePipe_, VK_SHADER_STAGE_ALL, 0, 64, refineParams);
            g_.CmdDispatch(cb, gx, gy, 1);

            VkMemoryBarrier pass0To1 = {};
            pass0To1.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            pass0To1.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            pass0To1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pass0To1, 0, nullptr,
                                  0, nullptr);

            refineParams[0] = 1.0f;  // Pass 1: foreground dilation + disocclusion/confidence
            g_.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ofRefinePipe_, 0, 1,
                                     &ofRefineSet_[cur][1], 0, nullptr);
            g_.CmdPushConstants(cb, ofRefinePipe_, VK_SHADER_STAGE_ALL, 0, 64, refineParams);
            g_.CmdDispatch(cb, gx, gy, 1);

            VkMemoryBarrier compToFrag = {};
            compToFrag.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            compToFrag.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            compToFrag.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &compToFrag, 0,
                                  nullptr, 0, nullptr);
        } else {
            VkMemoryBarrier ofDone = {};
            ofDone.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            ofDone.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            ofDone.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &ofDone, 0, nullptr,
                                  0, nullptr);
        }
        return;
    }

    if (!search) return;

    // Compute fallback path: last frame's output pass still reads the field this frame rewrites.
    g_.CmdPipelineBarrier(cb,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
    g_.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, motion_);
    VkMemoryBarrier written = {};
    written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    for (int i = 0; i < kMotionSets; i++) {
        const Dispatch& m = dispatch_[cur][i];
        const float params[16] = {static_cast<float>(m.pass), static_cast<float>(kSearchRadius),
                                  kSmoothness, static_cast<float>(1 << (kLevels - 1 - m.level))};
        g_.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, motionPipe_, 0, 1, &m.set, 0,
                                 nullptr);
        g_.CmdPushConstants(cb, motionPipe_, VK_SHADER_STAGE_ALL, 0, 64, params);
        if (m.pass == kGlobal) {
            g_.CmdDispatch(cb, 1, 1, 1);
        } else {
            g_.CmdDispatch(cb, levelWidth(m.level) / 8, levelHeight(m.level) / 8, 1);
        }
        if (i + 1 < kMotionSets) {
            g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &written, 0, nullptr,
                                  0, nullptr);
        }
    }
    VkMemoryBarrier done = {};
    done.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    done.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    done.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    g_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          1, &done, 0, nullptr, 0, nullptr);
    VkBufferImageCopy region = {};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {levelWidth(top) / 8, levelHeight(top) / 8, 1};
    g_.CmdCopyImageToBuffer(cb, field_[top][1].image, VK_IMAGE_LAYOUT_GENERAL, errors_, 1, &region);
}

bool Motion::cut() const {
    if (!searched_) return false;
    const int top = kLevels - 1;
    if (hwOpticalFlow_) {
        if (lumaReadbackMap_[0] == nullptr || lumaReadbackMap_[1] == nullptr) return false;
        const size_t pixels = static_cast<size_t>(levelWidth(top)) * levelHeight(top);
        return luwes::afme::framefx_afme_eval_cut_luma_u8(
                static_cast<const uint8_t*>(lumaReadbackMap_[1 - lastCur_]),
                static_cast<const uint8_t*>(lumaReadbackMap_[lastCur_]), pixels);
    }
    if (errorsMap_ == nullptr) return false;
    const uint32_t blocks = (levelWidth(top) / 8) * (levelHeight(top) / 8);
    return luwes::afme::framefx_afme_eval_cut_fp16(static_cast<const uint16_t*>(errorsMap_),
                                                   blocks);
}

void Motion::recordOutput(VkCommandBuffer cb, VkFramebuffer target, int cur, float phase) {
    // The field is in the decoded frame's pixels; the pair may be larger.
    const float scaleX = static_cast<float>(pairWidth_) / static_cast<float>(width_);
    const float scaleY = static_cast<float>(pairHeight_) / static_cast<float>(height_);
    const bool refined = hwOpticalFlow_ && ofRefine_ != VK_NULL_HANDLE;
    // of_refine.comp already converts raw 1/2-res OFE vectors into full-frame pixels.
    const float baseScale = refined ? 1.0f : (hwOpticalFlow_ ? kHwFieldScale : kFieldScale);
    const float params[16] = {
            static_cast<float>(pairWidth_),
            static_cast<float>(pairHeight_),
            static_cast<float>(alignedWidth_) * scaleX,
            static_cast<float>(alignedHeight_) * scaleY,
            phase,
            static_cast<float>(kInterpolate),
            baseScale * 0.5f * (scaleX + scaleY),
            0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, refined ? 1.0f : 0.0f, 0.0f, 0.0f,  // P(3).y = 1.0 for RGBA16F refined OFE
    };
    Fullscreen(g_, cb, pass_, target, pairWidth_, pairHeight_, output_, outputPipe_, outputSet_[cur],
               params);
}

}  // namespace framefx::video
