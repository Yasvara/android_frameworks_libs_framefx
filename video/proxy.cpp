/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#define LOG_TAG "framefx"

#include "video/proxy.h"

#include <android/hardware_buffer.h>
#include <gui/BufferItem.h>
#include <gui/BufferItemConsumer.h>
#include <gui/IGraphicBufferConsumer.h>
#include <gui/Surface.h>
#include <log/log.h>
#include <pthread.h>
#include <sys/resource.h>
#include <system/graphics.h>
#include <system/window.h>
#include <ui/Fence.h>
#include <ui/GraphicBuffer.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "kelir/vulkan.h"
#include "luwes/shaders.h"
#include "src/engine.h"
#include "video/ffi.h"
#include "video/gpu.h"
#include "video/motion.h"
#include "video/sizing.h"
#include "video/timeline.h"

namespace framefx::video {
namespace {

using android::BufferItem;
using android::BufferItemConsumer;
using android::Fence;
using android::GraphicBuffer;
using android::sp;
using android::Surface;

constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr int kRing = 8;              // submissions in flight: a real frame's and its presents'
constexpr size_t kMaxSources = 40;    // decoder buffers imported; the decoder keeps fewer
constexpr size_t kMaxOutputs = 12;    // window buffers imported
constexpr int kMaxDequeued = 4;       // queued frames wait for their time on the window's side
constexpr int kMinSide = 16;          // smaller is a blank buffer pushed at shutdown, not video
// A window size a layout animation steps through must hold before we reallocate for it.
constexpr uint32_t kResizeStableFrames = 4;
// The motion target is voted again at most this often per stream if the panel sits below it.
constexpr int kMaxVoteRetries = 3;
constexpr int64_t kPanelCheckNs = 500'000'000;
constexpr uint64_t kFenceTimeoutNs = 1'000'000'000;
constexpr uint64_t kTeardownFenceTimeoutNs = 100'000'000;
constexpr nsecs_t kDequeueTimeoutNs = 16'000'000;
constexpr int64_t kReportNs = 1'000'000'000;
constexpr int64_t kRenderBudgetNs = 3'000'000;  // to get one present through the GPU
constexpr int64_t kMaxRenderBudgetNs = 10'000'000;
constexpr int64_t kMaxQueueAheadNs = 20'000'000;
constexpr int64_t kMaxPresentWaitNs = 100'000'000;

std::atomic<uint64_t> gNextProxyId{1};

int64_t now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1'000'000'000LL + t.tv_nsec;
}

bool isSurfaceAbandoned(int err) {
    return err == -ENODEV || err == android::NO_INIT || err == android::DEAD_OBJECT ||
            err == -EPIPE;
}

// Decoders tag the frame's standard and transfer, or nothing for an unknown one.
android_dataspace_t knownDataspace(android_dataspace_t asked, uint32_t height) {
    if ((asked & HAL_DATASPACE_STANDARD_MASK) != 0) return asked;
    return static_cast<android_dataspace_t>(
            (height < 720 ? HAL_DATASPACE_STANDARD_BT601_625 : HAL_DATASPACE_STANDARD_BT709) |
            HAL_DATASPACE_TRANSFER_SMPTE_170M | HAL_DATASPACE_RANGE_LIMITED);
}

bool isHdr(android_dataspace_t dataspace) {
    const int transfer = dataspace & HAL_DATASPACE_TRANSFER_MASK;
    return transfer == HAL_DATASPACE_TRANSFER_ST2084 || transfer == HAL_DATASPACE_TRANSFER_HLG;
}

VkSamplerYcbcrModelConversion modelOf(android_dataspace_t dataspace) {
    switch (dataspace & HAL_DATASPACE_STANDARD_MASK) {
        case HAL_DATASPACE_STANDARD_BT601_625:
        case HAL_DATASPACE_STANDARD_BT601_625_UNADJUSTED:
        case HAL_DATASPACE_STANDARD_BT601_525:
        case HAL_DATASPACE_STANDARD_BT601_525_UNADJUSTED:
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
        case HAL_DATASPACE_STANDARD_BT2020:
        case HAL_DATASPACE_STANDARD_BT2020_CONSTANT_LUMINANCE:
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020;
        default:
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
    }
}

VkSamplerYcbcrRange rangeOf(android_dataspace_t dataspace) {
    return (dataspace & HAL_DATASPACE_RANGE_MASK) == HAL_DATASPACE_RANGE_FULL
            ? VK_SAMPLER_YCBCR_RANGE_ITU_FULL
            : VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
}

int turnsOf(uint32_t transform) {
    switch (transform & (HAL_TRANSFORM_ROT_90 | HAL_TRANSFORM_ROT_180)) {
        case HAL_TRANSFORM_ROT_90:
            return 1;
        case HAL_TRANSFORM_ROT_180:
            return 2;
        case HAL_TRANSFORM_ROT_270:
            return 3;
        default:
            return 0;
    }
}

// RAII guard for a BufferItem acquired from BufferItemConsumer.
class AcquiredBuffer {
public:
    AcquiredBuffer(const sp<BufferItemConsumer>& consumer, BufferItem item)
        : consumer_(consumer), item_(std::move(item)), releaseFence_(item_.mFence) {}
    ~AcquiredBuffer() { release(); }

    AcquiredBuffer(const AcquiredBuffer&) = delete;
    AcquiredBuffer& operator=(const AcquiredBuffer&) = delete;

    const BufferItem& item() const { return item_; }
    void setReleaseFence(sp<Fence> fence) { releaseFence_ = std::move(fence); }

    android::status_t release() {
        if (!released_) {
            released_ = true;
            return consumer_->releaseBuffer(item_, releaseFence_);
        }
        return android::OK;
    }

private:
    sp<BufferItemConsumer> consumer_;
    BufferItem item_;
    sp<Fence> releaseFence_;
    bool released_ = false;
};

// RAII guard for an ANativeWindowBuffer dequeued from a target Surface.
class DequeuedBuffer {
public:
    DequeuedBuffer(ANativeWindow* window, ANativeWindowBuffer* buffer, int fenceFd)
        : window_(window), buffer_(buffer), fenceFd_(fenceFd) {}
    ~DequeuedBuffer() {
        if (window_ != nullptr && buffer_ != nullptr) {
            window_->cancelBuffer(window_, buffer_, fenceFd_);
        } else if (fenceFd_ >= 0) {
            ::close(fenceFd_);
        }
    }

    DequeuedBuffer(const DequeuedBuffer&) = delete;
    DequeuedBuffer& operator=(const DequeuedBuffer&) = delete;

    ANativeWindowBuffer* buffer() const { return buffer_; }
    int takeFence() {
        const int fd = fenceFd_;
        fenceFd_ = -1;
        return fd;
    }
    void commit() {
        window_ = nullptr;
        buffer_ = nullptr;
        if (fenceFd_ >= 0) {
            ::close(fenceFd_);
            fenceFd_ = -1;
        }
    }

private:
    ANativeWindow* window_ = nullptr;
    ANativeWindowBuffer* buffer_ = nullptr;
    int fenceFd_ = -1;
};

class Proxy : public BufferItemConsumer::FrameAvailableListener {
public:
    Proxy() : proxyId_(gNextProxyId.fetch_add(1, std::memory_order_relaxed)) {
        std::tie(consumer_, input_) =
                BufferItemConsumer::create(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, 2);
        consumer_->setName(android::String8("framefx-video"));
    }

    void start() {
        consumer_->setFrameAvailableListener(this);
        worker_ = std::thread([this] { run(); });
    }

    int32_t state() const { return state_.load(std::memory_order_acquire); }
    ANativeWindow* input() const { return input_.get(); }
    bool wantsSuperres() const { return false; }

    int32_t attach(ANativeWindow* window) {
        if (window == nullptr) {
            detach();
            return -EINVAL;
        }
        int err = 0;
        bool changed = false;
        {
            std::lock_guard target(targetLock_);
            const sp<Surface> surface = static_cast<Surface*>(window);
            uint64_t newId = 0;
            const bool hasNewId = (surface->getUniqueId(&newId) == android::OK);
            const bool sameTarget = (hasNewId && targetId_ != 0)
                    ? (targetId_ == newId)
                    : (target_.get() == window);
            if (sameTarget) {
                err = 0;
            } else {
                err = native_window_api_connect(window, NATIVE_WINDOW_API_MEDIA);
                if (err == 0) {
                    disconnectLocked();
                    surface->setDequeueTimeout(kDequeueTimeoutNs);
                    surface->setMaxDequeuedBufferCount(kMaxDequeued);
                    native_window_set_usage(window, AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT |
                                                    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE);
                    native_window_set_buffers_format(window, HAL_PIXEL_FORMAT_RGBA_8888);
                    target_ = surface;
                    targetId_ = hasNewId ? newId : 0;
                    changed = true;
                } else {
                    ALOGW("video: the app's surface refused a connection: %d", err);
                }
            }
        }
        std::lock_guard lock(lock_);
        open_ = true;
        if (changed) targetChanged_ = true;
        frames_.notify_all();
        return err;
    }

    void detach() {
        {
            std::lock_guard target(targetLock_);
            disconnectLocked();
            drainConsumerLocked();
        }
        std::lock_guard lock(lock_);
        open_ = false;
        targetChanged_ = true;
        pending_ = 0;
        frames_.notify_all();
    }

    void close() {
        {
            std::lock_guard lock(lock_);
            stopping_ = true;
            frames_.notify_all();
        }
        if (worker_.joinable()) worker_.join();
        consumer_.clear();  // abandons the queue
        {
            std::lock_guard target(targetLock_);
            disconnectLocked();
        }
        Engine::get().unregisterVideo(proxyId_);
    }

    void flush() {
        {
            std::lock_guard lock(lock_);
            flushing_ = true;
            pending_ = 0;
            frames_.notify_all();
        }
        std::lock_guard target(targetLock_);
        if (gpu_ != nullptr) waitRing(kTeardownFenceTimeoutNs);
        drainConsumerLocked();
        timeline_.reset();
        clockSync_ = {};
        hasPair_ = false;
        pairPrimed_ = false;
        resizeState_ = {};
        {
            std::lock_guard lock(lock_);
            flushing_ = false;
        }
    }

    void onFrameAvailable(const BufferItem&) override {
        std::lock_guard lock(lock_);
        pending_++;
        frames_.notify_all();
    }

    void onFrameReplaced(const BufferItem&) override {
        std::lock_guard lock(lock_);
        pending_++;
        frames_.notify_all();
    }

private:
    struct Source {
        sp<GraphicBuffer> buffer;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t lastUsed = 0;
    };

    struct Output {
        sp<GraphicBuffer> buffer;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        uint64_t lastUsed = 0;
    };

    struct Slot {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore sourceReady = VK_NULL_HANDLE;
        VkSemaphore outputFree = VK_NULL_HANDLE;
        VkSemaphore drawn = VK_NULL_HANDLE;
        bool pending = false;
        bool timed = false;
        bool present = false;
        uint64_t stage = 0;
    };

    struct ReportSnapshot {
        bool hasVideo = false;
        VideoStatus video;
        bool hasKelir = false;
        KelirTargetStatus kelir;
    };

    void run() {
        pthread_setname_np(pthread_self(), "framefx-video");
        const int64_t began = now();
        gpu_ = GetGpu();
        const int64_t gpu = now();
        if (gpu_ == nullptr || !warm()) {
            ReportSnapshot snap;
            {
                std::lock_guard target(targetLock_);
                declineLocked(VideoReason::kGpu, &snap);
            }
            publishReport(snap);
            state_.store(FRAMEFX_VIDEO_FAILED, std::memory_order_release);
        } else {
            state_.store(FRAMEFX_VIDEO_READY, std::memory_order_release);
        }
        ALOGI("%s: video path warm: device %.0f ms, the rest %.0f ms",
              Engine::get().package().c_str(), (gpu - began) / 1e6, (now() - gpu) / 1e6);
        setpriority(PRIO_PROCESS, 0, -4);
        for (;;) {
            bool doDrain = false;
            {
                std::unique_lock lock(lock_);
                frames_.wait(lock, [this] {
                    return stopping_ || flushing_ || targetChanged_ || pending_ > 0;
                });
                if (stopping_) break;
                if (targetChanged_) targetChanged_ = false;
                if (flushing_) {
                    flushing_ = false;
                    pending_ = 0;
                    doDrain = true;
                } else if (!open_) {
                    pending_ = 0;
                    doDrain = true;
                } else if (pending_ > 0) {
                    pending_--;
                } else {
                    continue;
                }
            }
            if (doDrain) {
                std::lock_guard target(targetLock_);
                drainConsumerLocked();
                continue;
            }
            frame();
        }
        if (gpu_ != nullptr) destroy();
    }

    // What every frame needs but the decoder's format, so the first frame costs little.
    bool warm() {
        const Gpu& g = *gpu_;
        queueIndex_ = g.pickQueue();
        pass_ = MakePass(g, kFormat);
        if (pass_ == VK_NULL_HANDLE) return false;
        namespace shaders = luwes::shaders;
        vertex_ = MakeModule(g, shaders::kFullscreenVertSpirv.code,
                             shaders::kFullscreenVertSpirv.size);
        fragment_ = MakeModule(g, shaders::kYcbcrFragSpirv.code, shaders::kYcbcrFragSpirv.size);
        upscaleModule_ = MakeModule(g, shaders::kUpscaleFragSpirv.code,
                                    shaders::kUpscaleFragSpirv.size);
        linear_ = MakeSampler(g, VK_FILTER_LINEAR);
        upscaleLayout_ = MakeSetLayout(g, 1, 0, VK_SHADER_STAGE_FRAGMENT_BIT);
        if (vertex_ == VK_NULL_HANDLE || fragment_ == VK_NULL_HANDLE ||
            upscaleModule_ == VK_NULL_HANDLE || linear_ == VK_NULL_HANDLE ||
            upscaleLayout_ == VK_NULL_HANDLE) {
            return false;
        }
        upscalePipe_ = MakePipelineLayout(g, upscaleLayout_);
        upscale_ = MakeFullscreen(g, vertex_, upscaleModule_, upscalePipe_, pass_);
        if (upscale_ == VK_NULL_HANDLE) return false;
        if (g.motion) {
            motion_ = std::make_unique<Motion>(g);
            if (!motion_->warm(pass_)) motion_.reset();
        }
        ALOGI("motion engine %s (gpu subgroup capable %d, queue %u/%u)", motion_ ? "on" : "off",
              g.motion, queueIndex_, g.queueCount);

        VkCommandPoolCreateInfo commands = {};
        commands.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commands.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commands.queueFamilyIndex = g.family;
        if (g.CreateCommandPool(g.device, &commands, nullptr, &commandPool_) != VK_SUCCESS) {
            return false;
        }
        if (g.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo timer = {};
            timer.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            timer.queryType = VK_QUERY_TYPE_TIMESTAMP;
            timer.queryCount = 2 * kRing;
            if (g.CreateQueryPool(g.device, &timer, nullptr, &timer_) != VK_SUCCESS) {
                timer_ = VK_NULL_HANDLE;
            }
        }
        VkExportSemaphoreCreateInfo exportable = {};
        exportable.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        exportable.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo plain = {};
        plain.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphoreCreateInfo signalled = plain;
        signalled.pNext = &exportable;
        VkFenceCreateInfo fence = {};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for (Slot& s : ring_) {
            VkCommandBufferAllocateInfo allocate = {};
            allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            allocate.commandPool = commandPool_;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            if (g.AllocateCommandBuffers(g.device, &allocate, &s.commands) != VK_SUCCESS ||
                g.CreateFence(g.device, &fence, nullptr, &s.fence) != VK_SUCCESS ||
                g.CreateSemaphore(g.device, &plain, nullptr, &s.sourceReady) != VK_SUCCESS ||
                g.CreateSemaphore(g.device, &plain, nullptr, &s.outputFree) != VK_SUCCESS ||
                g.CreateSemaphore(g.device, &signalled, nullptr, &s.drawn) != VK_SUCCESS) {
                return false;
            }
        }

        // What is asked for now: compiling it later would hold frames back.
        watch_.refresh(Engine::get());
        desired_ = watch_.config().videoKelir;
        const int hz = motion_ != nullptr ? watch_.config().video.motionHz : 0;
        if (!desired_->bypass()) {
            uint64_t signatures[2];
            const int count = signaturesOf(*desired_, hz > 0, signatures);
            for (int i = 0; i < count; i++) {
                kelir::vulkan::offscreenCompile(g.device, kFormat, signatures[i]);
            }
        }
        running_ = desired_;
        hz_ = hz;
        return true;
    }

    // Kelir's passes for a plan: one over the whole frame, or with generation the grade once per
    // real frame and what goes over every present.
    static bool gradesRealFrames(const kelir::Plan& plan) {
        return plan.detailCount + plan.colourCount > 0;
    }
    static bool finishesPresents(const kelir::Plan& plan) {
        return plan.screenCount > 0 || plan.split;
    }
    static int signaturesOf(const kelir::Plan& plan, bool motion, uint64_t out[2]) {
        using kelir::Role;
        if (!motion) {
            out[0] = kelir::vulkan::offscreenSignature(plan, Role::kFull);
            return 1;
        }
        int count = 0;
        if (gradesRealFrames(plan)) {
            out[count++] = kelir::vulkan::offscreenSignature(plan, Role::kStageA);
        }
        if (finishesPresents(plan)) {
            out[count++] = kelir::vulkan::offscreenSignature(plan, Role::kStageB);
        }
        return count;
    }

    void declineLocked(VideoReason reason, ReportSnapshot* snap) {
        status_.state = VideoState::kDeclined;
        status_.reason = reason;
        status_.superres = false;
        if (snap != nullptr) {
            snap->hasVideo = true;
            snap->video = status_;
            snap->hasKelir = true;
            snap->kelir = KelirTargetStatus{};
            snap->kelir.state = KelirState::kDeclined;
            snap->kelir.reason =
                    reason == VideoReason::kHdr ? KelirReason::kHdr : KelirReason::kResources;
            snap->kelir.api = Api::kVulkan;
        }
    }

    void publishReport(const ReportSnapshot& snap) {
        if (snap.hasVideo) Engine::get().reportVideo(proxyId_, snap.video);
        if (snap.hasKelir) Engine::get().reportKelir(proxyId_, snap.kelir);
    }

    void frame() {
        frameBegan_ = now();
        Present presents[kMaxPresents];
        int count = 0;
        bool newerWaiting;
        {
            std::lock_guard lock(lock_);
            newerWaiting = pending_ > 0;
        }
        ReportSnapshot snap;
        {
            std::lock_guard target(targetLock_);
            BufferItem rawItem;
            if (consumer_->acquireBuffer(&rawItem, 0, false) != android::OK) return;
            AcquiredBuffer acquired(consumer_, std::move(rawItem));
            const BufferItem& item = acquired.item();
            const uint64_t bufferId =
                    item.mGraphicBuffer != nullptr ? item.mGraphicBuffer->getId() : 0;
            if (target_ == nullptr) {
                status_.dropped++;
                const android::status_t releaseErr = acquired.release();
                if (releaseErr == android::IGraphicBufferConsumer::STALE_BUFFER_SLOT &&
                    bufferId != 0) {
                    evictSourceByIdLocked(bufferId);
                }
                return;
            }
            // Far behind with newer frames waiting, after a stall of any kind: going through them
            // all would show as the video rushing to catch up.
            if (newerWaiting && isBehind(item, frameBegan_)) {
                status_.dropped++;
                const android::status_t releaseErr = acquired.release();
                if (releaseErr == android::IGraphicBufferConsumer::STALE_BUFFER_SLOT &&
                    bufferId != 0) {
                    evictSourceByIdLocked(bufferId);
                }
                return;
            }
            sp<Fence> done = Fence::NO_FENCE;
            bool ok = state() == FRAMEFX_VIDEO_READY && prepare(item, &snap);
            if (ok) {
                ok = hz_ > 0 ? analyze(item, presents, &count, &snap) : draw(item, &done, &snap);
            }
            if (!ok) status_.dropped++;
            acquired.setReleaseFence(done);
            const android::status_t releaseErr = acquired.release();
            if (releaseErr == android::IGraphicBufferConsumer::STALE_BUFFER_SLOT &&
                bufferId != 0) {
                evictSourceByIdLocked(bufferId);
            }
        }
        if (snap.hasVideo || snap.hasKelir) {
            publishReport(snap);
            snap = ReportSnapshot{};
        }
        for (int i = 0; i < count; i++) {
            const Present& p = presents[i];
            const int64_t tNow = now();
            const int64_t start = ffi::framefx_video_clamp_wait_until(p.when - readyNs_, tNow,
                                                                      kMaxPresentWaitNs);
            {
                std::unique_lock lock(lock_);
                if (stopping_ || flushing_ || targetChanged_) return;
                // A generated frame is what goes when a newer real frame has already arrived.
                if (!p.real && pending_ > 0) continue;
                const auto due =
                        std::chrono::steady_clock::time_point(std::chrono::nanoseconds(start));
                frames_.wait_until(lock, due, [this] {
                    return stopping_ || flushing_ || targetChanged_ || pending_ > 0;
                });
                if (stopping_ || flushing_ || targetChanged_) return;
                if (!p.real && pending_ > 0) continue;
            }
            ReportSnapshot presentSnap;
            bool ok = false;
            {
                std::lock_guard target(targetLock_);
                ok = present(p, &presentSnap);
                if (!ok) status_.dropped += p.real ? 1 : 0;
            }
            if (presentSnap.hasVideo || presentSnap.hasKelir) publishReport(presentSnap);
            // If the target surface timed out or detached, bail out of the remaining presents
            // immediately so we never stack dequeue timeouts and starve the video decoder.
            if (!ok) break;
        }
        ReportSnapshot periodicSnap;
        {
            std::lock_guard target(targetLock_);
            collectReportLocked(&periodicSnap);
        }
        publishReport(periodicSnap);
    }

    bool isBehind(const BufferItem& item, int64_t t0) const {
        return ffi::framefx_video_clock_is_behind(&clockSync_, item.mTimestamp,
                                                  item.mIsAutoTimestamp, t0);
    }

    // Takes what Pentas asks for and sizes everything by this frame. Holds targetLock_.
    bool prepare(const BufferItem& item, ReportSnapshot* snap) {
        const sp<GraphicBuffer>& buffer = item.mGraphicBuffer;
        if (buffer == nullptr || target_ == nullptr) return false;
        const android_dataspace_t dataspace =
                knownDataspace(item.mDataSpace, static_cast<uint32_t>(buffer->getHeight()));
        if (isHdr(dataspace)) {
            failLocked(VideoReason::kHdr, snap);
            return false;
        }
        android::Rect crop = item.mCrop;
        if (crop.isEmpty()) crop = buffer->getBounds();
        crop.intersect(buffer->getBounds(), &crop);
        const auto width = static_cast<uint32_t>(crop.width());
        const auto height = static_cast<uint32_t>(crop.height());
        if (width < kMinSide || height < kMinSide) return false;
        applySettings();
        // The app's vote for its stream can overwrite ours (last writer wins): if the panel sits
        // below the motion target, say ours again, rarely and at most a few times per stream.
        const int64_t t = now();
        if (hz_ > 0) {
            // Honor the requested motion target (e.g. 120 Hz) rather than clamping down to a
            // transient 60 Hz compositor_timing report on TextureView/video surfaces, which would
            // otherwise trap 30 fps video at 30->60 forever.
            effectiveHz_ = hz_;
            if (t - lastPanelNs_ >= kPanelCheckNs) {
                lastPanelNs_ = t;
                panelHz_ = panelHz();
                if (panelHz_ >= hz_) {
                    voteRetries_ = 0;
                } else if (panelHz_ > 0 && voteRetries_ < kMaxVoteRetries &&
                           t - lastVoteNs_ > 1'000'000'000LL) {
                    voteFrameRateLocked(hz_);
                    voteRetries_++;
                }
            }
        } else {
            effectiveHz_ = 0;
        }
        decodedWidth_ = width;
        decodedHeight_ = height;
        const int turns = turnsOf(item.mTransform);
        int winWidth = 0;
        int winHeight = 0;
        ANativeWindow* window = target_.get();
        window->query(window, NATIVE_WINDOW_DEFAULT_WIDTH, &winWidth);
        window->query(window, NATIVE_WINDOW_DEFAULT_HEIGHT, &winHeight);
        uint32_t outWidth = width;
        uint32_t outHeight = height;
        if (upscaleOn_ && WindowSizeIsReal(winWidth, winHeight)) {
            int w = winWidth;
            int h = winHeight;
            if ((turns & 1) != 0) std::swap(w, h);
            if (static_cast<uint32_t>(w) == decodedWidth_ &&
                static_cast<uint32_t>(h) == decodedHeight_) {
                int hint = 0;
                window->query(window, NATIVE_WINDOW_TRANSFORM_HINT, &hint);
                const bool sideways = (hint & HAL_TRANSFORM_ROT_90) != 0;
                fitDisplay(width, height, turns, sideways, &w, &h);
            }
            const auto shownWidth = static_cast<uint32_t>(w);
            const auto shownHeight = static_cast<uint32_t>(h);
            const Extent fitted = FitExtent(width, height, shownWidth, shownHeight);
            if ((fitted.width * 100 >= width * 105 && fitted.height * 100 >= height * 105) ||
                (fitted.width <= width && fitted.height <= height)) {
                outWidth = fitted.width;
                outHeight = fitted.height;
            }
        }
        // Adreno UBWC tile alignment (16x4 for RGBA8888).
        const ffi::FfiExtent aligned = ffi::framefx_video_align_ubwc_tile(outWidth, outHeight);
        outWidth = aligned.width;
        outHeight = aligned.height;
        const bool motion = hz_ > 0;
        const bool inputChanged = (std::min(width, outWidth_) != width_ ||
                                   std::min(height, outHeight_) != height_ ||
                                   turns != turns_ || motion != chainMotion_ ||
                                   outWidth_ == 0 || outHeight_ == 0);
        const ffi::FfiExtent debounced = ffi::framefx_video_resize_debounce(
                &resizeState_, inputChanged, outWidth_, outHeight_, outWidth, outHeight,
                kResizeStableFrames);
        outWidth = debounced.width;
        outHeight = debounced.height;

        const uint32_t sceneWidth = std::min(width, outWidth);
        const uint32_t sceneHeight = std::min(height, outHeight);
        if ((sceneWidth != width_ || sceneHeight != height_ || outWidth != outWidth_ ||
             outHeight != outHeight_ || turns != turns_ || motion != chainMotion_) &&
            !resize(sceneWidth, sceneHeight, outWidth, outHeight, turns, motion)) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        source_ = sourceFor(buffer, dataspace);
        if (source_ == nullptr) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        crop_ = crop;
        dataspace_ = dataspace;
        transform_ = item.mTransform;
        scalingMode_ = item.mScalingMode;
        status_.sourceWidth = static_cast<uint16_t>(decodedWidth_);
        status_.sourceHeight = static_cast<uint16_t>(decodedHeight_);
        status_.width = static_cast<uint16_t>(outWidth);
        status_.height = static_cast<uint16_t>(outHeight);
        status_.upscaled = outWidth != decodedWidth_ || outHeight != decodedHeight_;
        status_.superres = false;
        status_.hwOpticalFlow = motion_ != nullptr && motion_->usingHardwareOpticalFlow();
        return true;
    }

    // The frame at its aspect, as large as fits the display as it is turned now.
    void fitDisplay(uint32_t width, uint32_t height, int turns, bool sideways, int* w, int* h) {
        const VideoSettings& v = watch_.config().video;
        if (v.displayLong <= 0 || v.displayShort <= 0) return;
        int fitW = sideways ? v.displayLong : v.displayShort;
        int fitH = sideways ? v.displayShort : v.displayLong;
        // In the frame's axes, before its transform turns it.
        if ((turns & 1) != 0) std::swap(fitW, fitH);
        const double scale = std::min(static_cast<double>(fitW) / width,
                                      static_cast<double>(fitH) / height);
        *w = static_cast<int>(width * scale + 0.5);
        *h = static_cast<int>(height * scale + 0.5);
    }

    // Draws one frame straight into the window, under its own timestamp. `done` is when the GPU has
    // finished reading the frame.
    bool draw(const BufferItem& item, sp<Fence>* done, ReportSnapshot* snap) {
        const Gpu& g = *gpu_;
        ANativeWindow* window = target_.get();
        if (window == nullptr) return false;
        ANativeWindowBuffer* anb = nullptr;
        int dequeueFence = -1;
        const int dequeued = window->dequeueBuffer(window, &anb, &dequeueFence);
        if (dequeued != 0) {
            if (isSurfaceAbandoned(dequeued)) {
                ALOGI("video: target surface abandoned on dequeue (%d), detaching", dequeued);
                disconnectLocked();
            } else {
                ALOGW_IF(dequeued != -ETIMEDOUT, "video: window dequeue: %d", dequeued);
            }
            return false;
        }
        DequeuedBuffer dequeuedBuf(window, anb, dequeueFence);
        Output* output = outputFor(GraphicBuffer::from(anb));
        Slot* s = output != nullptr ? beginSlot() : nullptr;
        if (s == nullptr) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        takeIn(s->commands, *source_);
        takeOut(s->commands, *output);
        const std::shared_ptr<const kelir::Plan> plan = running_;
        kelir::vulkan::Stage stage;
        const bool staged = !plan->bypass() &&
                kelir::vulkan::beginOffscreen(g.device, kelirKey(), g.family, plan,
                                              kelir::Role::kFull, &stage);
        const bool upscaled = outWidth_ != width_ || outHeight_ != height_;
        if (!staged && !upscaled) {
            convert(s->commands, *source_, output->framebuffer);
        } else {
            convert(s->commands, *source_, sceneTarget_);
            if (upscaled && staged) {
                upscaleInto(s->commands, upTarget_, !upscaleOn_);
                kelir::vulkan::recordOffscreen(stage, s->commands, up_.view, output->view,
                                               kelir::Role::kFull);
            } else if (upscaled) {
                upscaleInto(s->commands, output->framebuffer, !upscaleOn_);
            } else {
                kelir::vulkan::recordOffscreen(stage, s->commands, scene_.view, output->view,
                                               kelir::Role::kFull);
            }
        }
        if (staged) s->stage = stage.serial;
        giveBack(s->commands, *source_);
        giveOut(s->commands, *output);
        int drawn = -1;
        const int sourceFence = item.mFence != nullptr ? item.mFence->dup() : -1;
        if (!submit(*s, sourceFence, dequeuedBuf.takeFence(), &drawn)) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        *done = drawn >= 0 ? sp<Fence>::make(dup(drawn)) : Fence::NO_FENCE;
        dequeuedBuf.commit();
        if (!queue(window, anb,
                   item.mIsAutoTimestamp ? NATIVE_WINDOW_TIMESTAMP_AUTO : item.mTimestamp, drawn)) {
            return false;
        }
        status_.state = VideoState::kRunning;
        status_.reason = VideoReason::kNone;
        status_.frames++;
        presented_++;
        return true;
    }

    // One real frame on its way to being a pair: converted, upscaled and graded into the pair, its
    // motion searched. The presents are planned from what that found.
    bool analyze(const BufferItem& item, Present presents[kMaxPresents], int* count,
                 ReportSnapshot* snap) {
        const Gpu& g = *gpu_;
        Slot* s = beginSlot();
        if (s == nullptr) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        const VkCommandBuffer cb = s->commands;
        takeIn(cb, *source_);
        convert(cb, *source_, sceneTarget_);
        giveBack(cb, *source_);
        if (!pairPrimed_) {
            for (const Image& image : history_) {
                Barrier(g, cb, image.image, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            }
            pairPrimed_ = true;
        }
        current_ = 1 - current_;
        const std::shared_ptr<const kelir::Plan> plan = running_;
        kelir::vulkan::Stage stage;
        const bool graded = !plan->bypass() && gradesRealFrames(*plan) &&
                kelir::vulkan::beginOffscreen(g.device, kelirKey(), g.family, plan,
                                              kelir::Role::kStageA, &stage);
        const bool upscaled = outWidth_ != width_ || outHeight_ != height_;
        if (upscaled && graded) {
            upscaleInto(cb, upTarget_, !upscaleOn_);
            kelir::vulkan::recordOffscreen(stage, cb, up_.view, history_[current_].view,
                                           kelir::Role::kStageA);
        } else if (graded) {
            kelir::vulkan::recordOffscreen(stage, cb, scene_.view, history_[current_].view,
                                           kelir::Role::kStageA);
        } else {
            upscaleInto(cb, historyTarget_[current_], !upscaled || !upscaleOn_);
        }
        if (graded) s->stage = stage.serial;
        motion_->record(cb, current_, hasPair_);
        const int sourceFence = item.mFence != nullptr ? item.mFence->dup() : -1;
        int drawn = -1;
        if (!submit(*s, sourceFence, -1, &drawn)) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        if (drawn >= 0) ::close(drawn);
        // The presents hang on what the search found, and the decoder's buffer goes back free.
        if (!retire(*s)) return false;
        const bool cut = hasPair_ && motion_->cut();
        ALOGD_IF(cut, "video path: a cut");
        hasPair_ = true;

        const int64_t t0 = now();
        const int64_t t = ffi::framefx_video_clock_normalize(&clockSync_, item.mTimestamp,
                                                             item.mIsAutoTimestamp, t0);
        // Pace to what the panel can show: generating for refreshes that never latch is waste.
        const int pacedHz = std::max(1, effectiveHz_ > 0 ? effectiveHz_ : hz_);
        const int64_t period = 1'000'000'000LL / pacedHz;
        const int64_t ahead = std::min(period * 3 / 2, kMaxQueueAheadNs);
        // A present's GPU work has to end before the composer latches it.
        readyNs_ = ahead + std::clamp(presentNs_ * 3 / 2, kRenderBudgetNs, kMaxRenderBudgetNs);
        *count = timeline_.plan(t, t0, cut ? 0 : period, readyNs_, smoothness_, presents);
        status_.delayUs = static_cast<uint32_t>(timeline_.delay() / 1000);
        status_.state = VideoState::kRunning;
        status_.reason = VideoReason::kNone;
        status_.frames++;
        return true;
    }

    // One frame of the pair at its phase into the window, under its display time. Holds targetLock_.
    bool present(const Present& p, ReportSnapshot* snap) {
        const Gpu& g = *gpu_;
        if (target_ == nullptr || state() != FRAMEFX_VIDEO_READY || !hasPair_) return false;
        ANativeWindow* window = target_.get();
        ANativeWindowBuffer* anb = nullptr;
        int dequeueFence = -1;
        const int dequeued = window->dequeueBuffer(window, &anb, &dequeueFence);
        if (dequeued != 0) {
            if (isSurfaceAbandoned(dequeued)) {
                ALOGI("video: target surface abandoned on present dequeue (%d), detaching",
                      dequeued);
                disconnectLocked();
            } else {
                ALOGW_IF(dequeued != -ETIMEDOUT, "video: window dequeue: %d", dequeued);
            }
            return false;
        }
        DequeuedBuffer dequeuedBuf(window, anb, dequeueFence);
        Output* output = outputFor(GraphicBuffer::from(anb));
        Slot* s = output != nullptr ? beginSlot() : nullptr;
        if (s == nullptr) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        s->present = true;
        takeOut(s->commands, *output);
        const std::shared_ptr<const kelir::Plan> plan = running_;
        kelir::vulkan::Stage stage;
        const bool finished = !plan->bypass() && finishesPresents(*plan) &&
                kelir::vulkan::beginOffscreen(g.device, kelirKey(), g.family, plan,
                                              kelir::Role::kStageB, &stage);
        const VkFramebuffer into = finished ? tempTarget_ : output->framebuffer;
        motion_->recordOutput(s->commands, into, current_, p.phase);
        if (finished) {
            kelir::vulkan::recordOffscreen(stage, s->commands, temp_.view, output->view,
                                           kelir::Role::kStageB);
            s->stage = stage.serial;
        }
        giveOut(s->commands, *output);
        int drawn = -1;
        if (!submit(*s, -1, dequeuedBuf.takeFence(), &drawn)) {
            failLocked(VideoReason::kGpu, snap);
            return false;
        }
        dequeuedBuf.commit();
        if (!queue(window, anb, p.when, drawn)) return false;
        presented_++;
        if (!p.real) status_.generated++;
        return true;
    }

    bool queue(ANativeWindow* window, ANativeWindowBuffer* anb, int64_t when, int drawn) {
        native_window_set_buffers_timestamp(window, when);
        native_window_set_buffers_transform(window, static_cast<int>(transform_));
        native_window_set_scaling_mode(window, static_cast<int>(scalingMode_));
        // What the matrix produced: the frame's standard and transfer, now at full range.
        native_window_set_buffers_data_space(
                window, static_cast<android_dataspace_t>(
                                (dataspace_ & ~HAL_DATASPACE_RANGE_MASK) | HAL_DATASPACE_RANGE_FULL));
        const int queued = window->queueBuffer(window, anb, drawn);
        if (queued != 0) {
            if (isSurfaceAbandoned(queued)) {
                ALOGI("video: target surface abandoned on queue (%d), detaching", queued);
                disconnectLocked();
            } else {
                ALOGW("video: window queue: %d", queued);
            }
            return false;
        }
        return true;
    }

    void failLocked(VideoReason reason, ReportSnapshot* snap) {
        declineLocked(reason, snap);
        state_.store(FRAMEFX_VIDEO_FAILED, std::memory_order_release);
    }

    // The ring's next slot, retired, with its command buffer open and the frame's timer started.
    Slot* beginSlot() {
        const Gpu& g = *gpu_;
        const int index = ringIndex_;
        Slot& s = ring_[index];
        if (!retire(s)) return nullptr;
        ringIndex_ = (ringIndex_ + 1) % kRing;
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.BeginCommandBuffer(s.commands, &begin);
        s.timed = timer_ != VK_NULL_HANDLE;
        s.present = false;
        if (s.timed) {
            const uint32_t base = static_cast<uint32_t>(index) * 2;
            g.CmdResetQueryPool(s.commands, timer_, base, 2);
            g.CmdWriteTimestamp(s.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer_, base);
        }
        return &s;
    }

    // Ends the slot's commands and submits them behind the fds, which it takes over. `drawn` gets
    // the sync fd of the GPU's end, or -1 when that has already passed.
    bool submit(Slot& s, int sourceFence, int outputFence, int* drawn) {
        const Gpu& g = *gpu_;
        if (s.timed) {
            const auto base = static_cast<uint32_t>(&s - ring_) * 2;
            g.CmdWriteTimestamp(s.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer_, base + 1);
        }
        g.EndCommandBuffer(s.commands);
        VkSemaphore waits[2];
        VkPipelineStageFlags stages[2];
        uint32_t waitCount = 0;
        if (importFence(s.sourceReady, sourceFence)) {
            waits[waitCount] = s.sourceReady;
            stages[waitCount++] = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        }
        if (importFence(s.outputFree, outputFence)) {
            waits[waitCount] = s.outputFree;
            stages[waitCount++] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        }
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.waitSemaphoreCount = waitCount;
        submit.pWaitSemaphores = waits;
        submit.pWaitDstStageMask = stages;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &s.commands;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &s.drawn;
        VkResult result;
        {
            std::lock_guard queue(g.queueLocks[queueIndex_]);
            result = g.QueueSubmit(g.queues[queueIndex_], 1, &submit, s.fence);
        }
        if (result != VK_SUCCESS) {
            ALOGW("video: submit: %d", result);
            return false;
        }
        s.pending = true;
        VkSemaphoreGetFdInfoKHR get = {};
        get.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        get.semaphore = s.drawn;
        get.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        if (g.GetSemaphoreFdKHR(g.device, &get, drawn) != VK_SUCCESS) {
            // Nothing to wait on left: what follows must see the GPU done.
            g.WaitForFences(g.device, 1, &s.fence, VK_TRUE, kFenceTimeoutNs);
            *drawn = -1;
        }
        return true;
    }

    // Both images come from outside the device. The source's contents must survive it; the output's
    // are all overwritten.
    void takeIn(VkCommandBuffer cb, const Source& source) {
        transfer(cb, source.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_QUEUE_FAMILY_FOREIGN_EXT, gpu_->family, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    void giveBack(VkCommandBuffer cb, const Source& source) {
        transfer(cb, source.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 gpu_->family, VK_QUEUE_FAMILY_FOREIGN_EXT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
    }
    void takeOut(VkCommandBuffer cb, const Output& output) {
        transfer(cb, output.image, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_QUEUE_FAMILY_FOREIGN_EXT, gpu_->family,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    }
    void giveOut(VkCommandBuffer cb, const Output& output) {
        transfer(cb, output.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, gpu_->family, VK_QUEUE_FAMILY_FOREIGN_EXT,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
    }

    // SGSR 1 from the converted frame to the output size; `plain` copies it instead, same size.
    void upscaleInto(VkCommandBuffer cb, VkFramebuffer target, bool plain) {
        const float params[16] = {
                1.0f / static_cast<float>(width_), 1.0f / static_cast<float>(height_),
                static_cast<float>(width_), static_cast<float>(height_),
                static_cast<float>(outWidth_), static_cast<float>(outHeight_), 0.0f, 0.0f,
                plain ? 1.0f : 0.0f,
        };
        Fullscreen(*gpu_, cb, pass_, target, outWidth_, outHeight_, upscale_, upscalePipe_, sceneSet_,
                   params);
    }

    // Takes up what Pentas last asked for. A stack that changes a pass compiles beside the frames,
    // which stay on what they had until it is built; one that only moves a value goes straight on.
    void applySettings() {
        const Gpu& g = *gpu_;
        if (watch_.refresh(Engine::get())) desired_ = watch_.config().videoKelir;
        upscaleOn_ = watch_.config().video.upscale;
        smoothness_ = watch_.config().video.smoothness;
        const int hz = motion_ != nullptr ? watch_.config().video.motionHz : 0;
        if (desired_ != running_ || hz != hz_) {
            bool ready = true;
            uint64_t signatures[2] = {};
            int count = 0;
            if (!desired_->bypass()) {
                count = signaturesOf(*desired_, hz > 0, signatures);
                for (int i = 0; i < count; i++) {
                    ready = ready && kelir::vulkan::offscreenReady(g.device, kFormat, signatures[i]);
                }
            }
            if (ready) {
                running_ = desired_;
                hz_ = hz;
            } else if (!compiling_.exchange(true)) {
                if (compileThread_.joinable()) compileThread_.join();
                VkDevice device = g.device;
                compileThread_ = std::thread([this, device, signatures, count] {
                    const int64_t began = now();
                    for (int i = 0; i < count; i++) {
                        kelir::vulkan::offscreenCompile(device, kFormat, signatures[i]);
                    }
                    ALOGI("video path: a stack's passes compiled in %.0f ms",
                          static_cast<double>(now() - began) / 1e6);
                    compiling_.store(false);
                });
            }
        }
        // The panel at the rate the frames are laid out for. A surface drawn into the app's own
        // window, a TextureView, has no layer to vote with, and its redraws speak for it.
        if (hz_ != votedHz_) {
            voteFrameRateLocked(hz_);
        }
    }

    // One Binder transaction per call (BLASTBufferQueue::setFrameRate commits a transaction), so
    // only on a change, a stream start, or a rare retry - never per frame.
    void voteFrameRateLocked(int hz) {
        if (target_ == nullptr) return;
        target_->setFrameRate(static_cast<float>(hz),
                              hz > 0 ? ANATIVEWINDOW_FRAME_RATE_COMPATIBILITY_FIXED_SOURCE
                                     : ANATIVEWINDOW_FRAME_RATE_COMPATIBILITY_DEFAULT,
                              hz > 0 ? ANATIVEWINDOW_CHANGE_FRAME_RATE_ALWAYS
                                     : ANATIVEWINDOW_CHANGE_FRAME_RATE_ONLY_IF_SEAMLESS);
        votedHz_ = hz;
        lastVoteNs_ = now();
        ALOGI("frame rate vote %d Hz (panel %d Hz)", hz, panelHz_);
    }

    // The panel's actual refresh from the local frame timing (no IPC), 0 when unknown.
    int panelHz() {
        if (target_ == nullptr) return 0;
        if (!timestampsEnabled_) {
            if (native_window_enable_frame_timestamps(target_.get(), true) != 0) return 0;
            timestampsEnabled_ = true;
        }
        int64_t interval = 0;
        if (native_window_get_compositor_timing(target_.get(), nullptr, &interval, nullptr) != 0) {
            return 0;
        }
        if (interval < 4'000'000 || interval > 50'000'000) return 0;
        return static_cast<int>((1'000'000'000LL + interval / 2) / interval);
    }

    void convert(VkCommandBuffer cb, const Source& source, VkFramebuffer target) {
        const float params[16] = {1.0f / static_cast<float>(source.buffer->getWidth()),
                                  1.0f / static_cast<float>(source.buffer->getHeight()),
                                  static_cast<float>(crop_.left),
                                  static_cast<float>(crop_.top),
                                  static_cast<float>(crop_.width()) / static_cast<float>(width_),
                                  static_cast<float>(crop_.height()) / static_cast<float>(height_)};
        Fullscreen(*gpu_, cb, pass_, target, width_, height_, pipeline_, layout_, source.set, params);
    }

    void transfer(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to,
                  uint32_t fromFamily, uint32_t toFamily, VkPipelineStageFlags srcStage,
                  VkAccessFlags srcAccess, VkPipelineStageFlags dstStage,
                  VkAccessFlags dstAccess) {
        VkImageMemoryBarrier b = {};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = srcAccess;
        b.dstAccessMask = dstAccess;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = fromFamily;
        b.dstQueueFamilyIndex = toFamily;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        gpu_->CmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    // Takes over a sync fd as the semaphore's next wait; false when there is nothing to wait on.
    bool importFence(VkSemaphore semaphore, int fd) {
        if (fd < 0) return false;
        VkImportSemaphoreFdInfoKHR info = {};
        info.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        info.semaphore = semaphore;
        info.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        info.fd = fd;
        if (gpu_->ImportSemaphoreFdKHR(gpu_->device, &info) == VK_SUCCESS) return true;
        // The wait is lost, so sit it out here.
        sp<Fence> fence = sp<Fence>::make(fd);
        fence->wait(1000);
        return false;
    }

    bool retire(Slot& s, uint64_t timeoutNs = kFenceTimeoutNs) {
        if (!s.pending) return true;
        const Gpu& g = *gpu_;
        if (g.WaitForFences(g.device, 1, &s.fence, VK_TRUE, timeoutNs) != VK_SUCCESS) {
            return false;
        }
        g.ResetFences(g.device, 1, &s.fence);
        s.pending = false;
        if (s.timed) {
            uint64_t ticks[2] = {};
            const auto base = static_cast<uint32_t>(&s - ring_) * 2;
            if (g.GetQueryPoolResults(g.device, timer_, base, 2, sizeof(ticks), ticks,
                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                const auto ns = static_cast<int64_t>(static_cast<double>(ticks[1] - ticks[0]) *
                                                     g.timestampPeriod);
                gpuTotalNs_ += static_cast<uint64_t>(ns);
                if (s.present) presentNs_ = presentNs_ == 0 ? ns : (presentNs_ * 7 + ns) / 8;
            }
        }
        if (s.stage != 0) {
            kelir::vulkan::stageRetired(g.device, kelirKey(), s.stage);
            s.stage = 0;
        }
        return true;
    }

    void waitRing(uint64_t timeoutNs = kFenceTimeoutNs) {
        for (Slot& s : ring_) retire(s, timeoutNs);
    }

    VkSwapchainKHR kelirKey() { return reinterpret_cast<VkSwapchainKHR>(this); }

    // Everything sized by the frame. Holds targetLock_.
    bool resize(uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight, int turns,
                bool motion) {
        const Gpu& g = *gpu_;
        waitRing();
        freeSized();
        width_ = width;
        height_ = height;
        outWidth_ = outWidth;
        outHeight_ = outHeight;
        turns_ = turns;
        chainMotion_ = motion;
        if (target_ != nullptr) {
            native_window_set_buffers_dimensions(target_.get(), static_cast<int>(outWidth),
                                                 static_cast<int>(outHeight));
        }
        ALOGI("%s: video path %ux%u to %ux%u%s", Engine::get().package().c_str(), width, height,
              outWidth, outHeight, motion ? ", generating" : "");
        const VkImageUsageFlags drawn =
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const auto make = [&](Image* image, VkFramebuffer* framebuffer, uint32_t w, uint32_t h) {
            if (!MakeImage(g, image, kFormat, w, h, drawn)) return false;
            *framebuffer = MakeFramebuffer(g, pass_, image->view, w, h);
            return *framebuffer != VK_NULL_HANDLE;
        };
        if (!make(&scene_, &sceneTarget_, width, height)) {
            freeSized();
            return false;
        }
        const bool upscaled = outWidth != width || outHeight != height;
        if (upscaled && !make(&up_, &upTarget_, outWidth, outHeight)) {
            freeSized();
            return false;
        }
        if (motion) {
            for (int p = 0; p < 2; p++) {
                if (!make(&history_[p], &historyTarget_[p], outWidth, outHeight)) {
                    freeSized();
                    return false;
                }
            }
            if (!make(&temp_, &tempTarget_, outWidth, outHeight)) {
                freeSized();
                return false;
            }
            const VkImageView pair[2] = {history_[0].view, history_[1].view};
            if (!motion_->resize(width, height, scene_.view, pair, outWidth, outHeight)) {
                freeSized();
                return false;
            }
        }
        const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2};
        VkDescriptorPoolCreateInfo pool = {};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = 2;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        if (g.CreateDescriptorPool(g.device, &pool, nullptr, &chainPool_) != VK_SUCCESS) {
            freeSized();
            return false;
        }
        sceneSet_ = AllocateSet(g, chainPool_, upscaleLayout_);
        if (sceneSet_ == VK_NULL_HANDLE) {
            freeSized();
            return false;
        }
        WriteSet(g, sceneSet_, {Binding{scene_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, linear_}},
                 nullptr);
        kelir::vulkan::onOffscreen(g.device, kelirKey(), kFormat, {outWidth, outHeight}, turns);
        hasKelirTarget_ = true;
        timeline_.reset();
        hasPair_ = false;
        pairPrimed_ = false;
        if (hz_ > 0) {
            voteFrameRateLocked(hz_);
            voteRetries_ = 0;
        }
        return true;
    }

    void freeSized() {
        const Gpu& g = *gpu_;
        if (hasKelirTarget_) kelir::vulkan::destroySwapchain(g.device, kelirKey());
        hasKelirTarget_ = false;
        for (auto& [id, o] : outputs_) freeOutput(o);
        outputs_.clear();
        const auto free = [&](Image& image, VkFramebuffer& framebuffer) {
            if (framebuffer != VK_NULL_HANDLE) g.DestroyFramebuffer(g.device, framebuffer, nullptr);
            framebuffer = VK_NULL_HANDLE;
            FreeImage(g, image);
        };
        free(scene_, sceneTarget_);
        free(up_, upTarget_);
        free(temp_, tempTarget_);
        for (int p = 0; p < 2; p++) free(history_[p], historyTarget_[p]);
        if (chainPool_ != VK_NULL_HANDLE) g.DestroyDescriptorPool(g.device, chainPool_, nullptr);
        chainPool_ = VK_NULL_HANDLE;
        sceneSet_ = VK_NULL_HANDLE;
    }

    // Imports `buffer`'s memory into `image`, dedicated. False leaves what was made for the caller.
    bool importBuffer(const sp<GraphicBuffer>& buffer, const VkImageCreateInfo& info,
                      VkImage* image, VkDeviceMemory* memory,
                      const VkAndroidHardwareBufferPropertiesANDROID& properties) {
        const Gpu& g = *gpu_;
        if (g.CreateImage(g.device, &info, nullptr, image) != VK_SUCCESS) return false;
        VkImportAndroidHardwareBufferInfoANDROID imported = {};
        imported.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
        imported.buffer = buffer->toAHardwareBuffer();
        VkMemoryDedicatedAllocateInfo dedicated = {};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated.pNext = &imported;
        dedicated.image = *image;
        VkMemoryAllocateInfo allocate = {};
        allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocate.pNext = &dedicated;
        allocate.allocationSize = properties.allocationSize;
        allocate.memoryTypeIndex = MemoryType(*gpu_, properties.memoryTypeBits, 0);
        return allocate.memoryTypeIndex != UINT32_MAX &&
                g.AllocateMemory(g.device, &allocate, nullptr, memory) == VK_SUCCESS &&
                g.BindImageMemory(g.device, *image, *memory, 0) == VK_SUCCESS;
    }

    void evictSourceByIdLocked(uint64_t bufferId) {
        if (gpu_ == nullptr) return;
        const auto it = sources_.find(bufferId);
        if (it == sources_.end()) return;
        waitRing(kTeardownFenceTimeoutNs);
        freeSource(it->second);
        sources_.erase(it);
    }

    void drainConsumerLocked() {
        if (consumer_ == nullptr) return;
        BufferItem rawItem;
        while (consumer_->acquireBuffer(&rawItem, 0, false) == android::OK) {
            const uint64_t bufferId =
                    rawItem.mGraphicBuffer != nullptr ? rawItem.mGraphicBuffer->getId() : 0;
            const android::status_t releaseErr =
                    consumer_->releaseBuffer(rawItem, rawItem.mFence);
            if (releaseErr == android::IGraphicBufferConsumer::STALE_BUFFER_SLOT &&
                bufferId != 0) {
                evictSourceByIdLocked(bufferId);
            }
            status_.dropped++;
        }
    }

    void evictLruSource() {
        if (sources_.empty()) return;
        waitRing(kTeardownFenceTimeoutNs);
        auto oldest = sources_.begin();
        for (auto it = sources_.begin(); it != sources_.end(); ++it) {
            if (it->second.lastUsed < oldest->second.lastUsed) oldest = it;
        }
        freeSource(oldest->second);
        sources_.erase(oldest);
    }

    void evictLruOutput() {
        if (outputs_.empty()) return;
        const Gpu& g = *gpu_;
        waitRing(kTeardownFenceTimeoutNs);
        if (hasKelirTarget_) {
            kelir::vulkan::destroySwapchain(g.device, kelirKey());
            kelir::vulkan::onOffscreen(g.device, kelirKey(), kFormat, {outWidth_, outHeight_},
                                       turns_);
        }
        auto oldest = outputs_.begin();
        for (auto it = outputs_.begin(); it != outputs_.end(); ++it) {
            if (it->second.lastUsed < oldest->second.lastUsed) oldest = it;
        }
        freeOutput(oldest->second);
        outputs_.erase(oldest);
    }

    Source* sourceFor(const sp<GraphicBuffer>& buffer, android_dataspace_t dataspace) {
        const Gpu& g = *gpu_;
        const auto found = sources_.find(buffer->getId());
        if (found != sources_.end() && streamDataspace_ == dataspace) {
            found->second.lastUsed = ++useTick_;
            return &found->second;
        }
        VkAndroidHardwareBufferFormatPropertiesANDROID format = {};
        format.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
        VkAndroidHardwareBufferPropertiesANDROID properties = {};
        properties.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        properties.pNext = &format;
        if (g.GetAndroidHardwareBufferPropertiesANDROID(g.device, buffer->toAHardwareBuffer(),
                                                        &properties) != VK_SUCCESS) {
            return nullptr;
        }
        if ((format.externalFormat != streamFormat_ || dataspace != streamDataspace_ ||
             format.format != streamVkFormat_) &&
            !conversion(format, dataspace)) {
            return nullptr;
        }
        const auto again = sources_.find(buffer->getId());
        if (again != sources_.end()) {
            again->second.lastUsed = ++useTick_;
            return &again->second;
        }
        if (sources_.size() >= kMaxSources) evictLruSource();

        Source s;
        s.buffer = buffer;
        s.lastUsed = ++useTick_;
        VkExternalFormatANDROID external = {};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        external.externalFormat = format.format == VK_FORMAT_UNDEFINED ? format.externalFormat : 0;
        VkExternalMemoryImageCreateInfo memory = {};
        memory.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        memory.pNext = &external;
        memory.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkImageCreateInfo image = {};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image.pNext = &memory;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format.format;
        image.extent = {static_cast<uint32_t>(buffer->getWidth()),
                        static_cast<uint32_t>(buffer->getHeight()), 1};
        image.mipLevels = 1;
        image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!importBuffer(buffer, image, &s.image, &s.memory, properties)) {
            freeSource(s);
            return nullptr;
        }
        VkSamplerYcbcrConversionInfo convert = {};
        convert.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        convert.conversion = conversion_;
        s.view = MakeView(g, s.image, format.format, &convert);
        VkDescriptorSetAllocateInfo allocate = {};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &setLayout_;
        if (s.view == VK_NULL_HANDLE ||
            g.AllocateDescriptorSets(g.device, &allocate, &s.set) != VK_SUCCESS) {
            freeSource(s);
            return nullptr;
        }
        VkDescriptorImageInfo descriptor = {VK_NULL_HANDLE, s.view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write = {};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = s.set;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &descriptor;
        g.UpdateDescriptorSets(g.device, 1, &write, 0, nullptr);
        return &sources_.emplace(buffer->getId(), std::move(s)).first->second;
    }

    // The sampler, and what is built on it, for the stream's format and colour.
    bool conversion(const VkAndroidHardwareBufferFormatPropertiesANDROID& format,
                    android_dataspace_t dataspace) {
        const Gpu& g = *gpu_;
        waitRing();
        for (auto& [id, s] : sources_) freeSource(s);
        sources_.clear();
        freeConversion();

        VkExternalFormatANDROID external = {};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        external.externalFormat = format.format == VK_FORMAT_UNDEFINED ? format.externalFormat : 0;
        VkSamplerYcbcrConversionCreateInfo create = {};
        create.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
        create.pNext = &external;
        create.format = format.format;
        // The driver knows an RGB buffer from a Y'CbCr one; the frame knows its colour.
        const bool rgb = format.suggestedYcbcrModel == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
        create.ycbcrModel = rgb ? format.suggestedYcbcrModel : modelOf(dataspace);
        create.ycbcrRange = rgb ? format.suggestedYcbcrRange : rangeOf(dataspace);
        create.components = format.samplerYcbcrConversionComponents;
        create.xChromaOffset = format.suggestedXChromaOffset;
        create.yChromaOffset = format.suggestedYChromaOffset;
        const bool linear = (format.formatFeatures &
                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT) != 0;
        const VkFilter filter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        create.chromaFilter = filter;
        if (g.CreateSamplerYcbcrConversion(g.device, &create, nullptr, &conversion_) != VK_SUCCESS) {
            freeConversion();
            return false;
        }
        VkSamplerYcbcrConversionInfo convert = {};
        convert.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        convert.conversion = conversion_;
        VkSamplerCreateInfo sampler = {};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.pNext = &convert;
        sampler.magFilter = sampler.minFilter = filter;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (g.CreateSampler(g.device, &sampler, nullptr, &sampler_) != VK_SUCCESS) {
            freeConversion();
            return false;
        }
        VkDescriptorSetLayoutBinding binding = {};
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        binding.pImmutableSamplers = &sampler_;
        VkDescriptorSetLayoutCreateInfo set = {};
        set.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        set.bindingCount = 1;
        set.pBindings = &binding;
        if (g.CreateDescriptorSetLayout(g.device, &set, nullptr, &setLayout_) != VK_SUCCESS) {
            freeConversion();
            return false;
        }
        layout_ = MakePipelineLayout(g, setLayout_);
        if (layout_ == VK_NULL_HANDLE) {
            freeConversion();
            return false;
        }
        // A multi-planar view can take several descriptors of the pool per set.
        const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           3 * static_cast<uint32_t>(kMaxSources)};
        VkDescriptorPoolCreateInfo pool = {};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = kMaxSources;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        if (g.CreateDescriptorPool(g.device, &pool, nullptr, &pool_) != VK_SUCCESS) {
            freeConversion();
            return false;
        }
        pipeline_ = MakeFullscreen(g, vertex_, fragment_, layout_, pass_);
        if (pipeline_ == VK_NULL_HANDLE) {
            freeConversion();
            return false;
        }
        streamFormat_ = format.externalFormat;
        streamVkFormat_ = format.format;
        streamDataspace_ = dataspace;
        ALOGI("%s: video stream format %#llx, model %d, range %d", Engine::get().package().c_str(),
              static_cast<unsigned long long>(format.externalFormat), create.ycbcrModel,
              create.ycbcrRange);
        return true;
    }

    Output* outputFor(const sp<GraphicBuffer>& buffer) {
        const Gpu& g = *gpu_;
        const auto found = outputs_.find(buffer->getId());
        if (found != outputs_.end()) {
            found->second.lastUsed = ++useTick_;
            return &found->second;
        }
        if (outputs_.size() >= kMaxOutputs) evictLruOutput();
        VkAndroidHardwareBufferFormatPropertiesANDROID format = {};
        format.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
        VkAndroidHardwareBufferPropertiesANDROID properties = {};
        properties.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        properties.pNext = &format;
        if (g.GetAndroidHardwareBufferPropertiesANDROID(g.device, buffer->toAHardwareBuffer(),
                                                        &properties) != VK_SUCCESS) {
            return nullptr;
        }
        Output o;
        o.buffer = buffer;
        o.lastUsed = ++useTick_;
        VkExternalMemoryImageCreateInfo memory = {};
        memory.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        memory.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkImageCreateInfo image = {};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image.pNext = &memory;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = kFormat;
        image.extent = {static_cast<uint32_t>(buffer->getWidth()),
                        static_cast<uint32_t>(buffer->getHeight()), 1};
        image.mipLevels = 1;
        image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!importBuffer(buffer, image, &o.image, &o.memory, properties)) {
            ALOGW("video: a window buffer (%dx%d, format %d) could not be imported",
                  buffer->getWidth(), buffer->getHeight(), buffer->getPixelFormat());
            freeOutput(o);
            return nullptr;
        }
        o.view = MakeView(g, o.image, kFormat, nullptr);
        o.framebuffer = o.view != VK_NULL_HANDLE
                ? MakeFramebuffer(g, pass_, o.view, outWidth_, outHeight_)
                : VK_NULL_HANDLE;
        if (o.framebuffer == VK_NULL_HANDLE) {
            freeOutput(o);
            return nullptr;
        }
        return &outputs_.emplace(buffer->getId(), std::move(o)).first->second;
    }

    void freeSource(Source& s) {
        const Gpu& g = *gpu_;
        if (s.set != VK_NULL_HANDLE) g.FreeDescriptorSets(g.device, pool_, 1, &s.set);
        if (s.view != VK_NULL_HANDLE) g.DestroyImageView(g.device, s.view, nullptr);
        if (s.image != VK_NULL_HANDLE) g.DestroyImage(g.device, s.image, nullptr);
        if (s.memory != VK_NULL_HANDLE) g.FreeMemory(g.device, s.memory, nullptr);
        s = Source();
    }

    void freeOutput(Output& o) {
        const Gpu& g = *gpu_;
        if (o.framebuffer != VK_NULL_HANDLE) g.DestroyFramebuffer(g.device, o.framebuffer, nullptr);
        if (o.view != VK_NULL_HANDLE) g.DestroyImageView(g.device, o.view, nullptr);
        if (o.image != VK_NULL_HANDLE) g.DestroyImage(g.device, o.image, nullptr);
        if (o.memory != VK_NULL_HANDLE) g.FreeMemory(g.device, o.memory, nullptr);
        o = Output();
    }

    void freeConversion() {
        const Gpu& g = *gpu_;
        if (pipeline_ != VK_NULL_HANDLE) g.DestroyPipeline(g.device, pipeline_, nullptr);
        if (pool_ != VK_NULL_HANDLE) g.DestroyDescriptorPool(g.device, pool_, nullptr);
        if (layout_ != VK_NULL_HANDLE) g.DestroyPipelineLayout(g.device, layout_, nullptr);
        if (setLayout_ != VK_NULL_HANDLE) g.DestroyDescriptorSetLayout(g.device, setLayout_, nullptr);
        if (sampler_ != VK_NULL_HANDLE) g.DestroySampler(g.device, sampler_, nullptr);
        if (conversion_ != VK_NULL_HANDLE) {
            g.DestroySamplerYcbcrConversion(g.device, conversion_, nullptr);
        }
        pipeline_ = VK_NULL_HANDLE;
        pool_ = VK_NULL_HANDLE;
        layout_ = VK_NULL_HANDLE;
        setLayout_ = VK_NULL_HANDLE;
        sampler_ = VK_NULL_HANDLE;
        conversion_ = VK_NULL_HANDLE;
        streamFormat_ = 0;
        streamVkFormat_ = VK_FORMAT_UNDEFINED;
        streamDataspace_ = HAL_DATASPACE_UNKNOWN;
    }

    void destroy() {
        const Gpu& g = *gpu_;
        if (compileThread_.joinable()) compileThread_.join();
        waitRing(kTeardownFenceTimeoutNs);
        motion_.reset();
        freeSized();
        for (auto& [id, s] : sources_) freeSource(s);
        sources_.clear();
        freeConversion();
        for (Slot& s : ring_) {
            if (s.fence != VK_NULL_HANDLE) g.DestroyFence(g.device, s.fence, nullptr);
            for (VkSemaphore sem : {s.sourceReady, s.outputFree, s.drawn}) {
                if (sem != VK_NULL_HANDLE) g.DestroySemaphore(g.device, sem, nullptr);
            }
        }
        if (timer_ != VK_NULL_HANDLE) g.DestroyQueryPool(g.device, timer_, nullptr);
        if (commandPool_ != VK_NULL_HANDLE) g.DestroyCommandPool(g.device, commandPool_, nullptr);
        if (upscale_ != VK_NULL_HANDLE) g.DestroyPipeline(g.device, upscale_, nullptr);
        if (upscalePipe_ != VK_NULL_HANDLE) g.DestroyPipelineLayout(g.device, upscalePipe_, nullptr);
        if (upscaleLayout_ != VK_NULL_HANDLE) {
            g.DestroyDescriptorSetLayout(g.device, upscaleLayout_, nullptr);
        }
        if (linear_ != VK_NULL_HANDLE) g.DestroySampler(g.device, linear_, nullptr);
        for (VkShaderModule m : {upscaleModule_, fragment_, vertex_}) {
            if (m != VK_NULL_HANDLE) g.DestroyShaderModule(g.device, m, nullptr);
        }
        if (pass_ != VK_NULL_HANDLE) g.DestroyRenderPass(g.device, pass_, nullptr);
    }

    void collectReportLocked(ReportSnapshot* snap) {
        const int64_t t = now();
        if (reportedAt_ == 0) {
            reportedAt_ = t;
            reportedFrames_ = status_.frames;
            reportedPresents_ = presented_;
            gpuTotalNs_ = 0;
            return;
        }
        if (t - reportedAt_ < kReportNs) return;
        const uint32_t frames = status_.frames - reportedFrames_;
        const auto seconds = static_cast<float>(t - reportedAt_) / 1e9f;
        status_.fps = static_cast<float>(frames) / seconds;
        status_.presentedFps = static_cast<float>(presented_ - reportedPresents_) / seconds;
        if (frames > 0) status_.gpuNs = static_cast<uint32_t>(gpuTotalNs_ / frames);
        status_.appliedRevision = running_ != nullptr ? running_->revision : 0;
        status_.superres = false;
        reportedAt_ = t;
        reportedFrames_ = status_.frames;
        reportedPresents_ = presented_;
        gpuTotalNs_ = 0;
        snap->hasVideo = true;
        snap->video = status_;
        if (running_ == nullptr || running_->empty()) return;
        snap->hasKelir = true;
        snap->kelir = KelirTargetStatus{};
        snap->kelir.state = KelirState::kRunning;
        snap->kelir.api = Api::kVulkan;
        snap->kelir.width = status_.width;
        snap->kelir.height = status_.height;
        snap->kelir.rotation = static_cast<uint8_t>(turns_);
        snap->kelir.path = KelirPath::kVulkan;
        snap->kelir.signature = kelir::vulkan::offscreenSignature(*running_, kelir::Role::kFull);
        snap->kelir.gpuNs = status_.gpuNs;
    }

    void disconnectLocked() {
        if (target_ == nullptr) return;
        // The window's buffers belong to that connection; release cached imports cleanly.
        if (gpu_ != nullptr) {
            waitRing(kTeardownFenceTimeoutNs);
            if (hasKelirTarget_) {
                kelir::vulkan::destroySwapchain(gpu_->device, kelirKey());
                hasKelirTarget_ = false;
            }
            for (auto& [id, o] : outputs_) freeOutput(o);
            outputs_.clear();
            for (auto& [id, s] : sources_) freeSource(s);
            sources_.clear();
        }
        if (votedHz_ != 0) {
            voteFrameRateLocked(0);
        }
        target_->setDequeueTimeout(-1);
        native_window_api_disconnect(target_.get(), NATIVE_WINDOW_API_MEDIA);
        target_.clear();
        targetId_ = 0;
        decodedWidth_ = 0;
        decodedHeight_ = 0;
        outWidth_ = 0;
        outHeight_ = 0;
        resizeState_ = {};
        clockSync_ = {};
        timeline_.reset();
        hasPair_ = false;
        pairPrimed_ = false;
        effectiveHz_ = 0;
        panelHz_ = 0;
        voteRetries_ = 0;
        timestampsEnabled_ = false;
    }

    const uint64_t proxyId_;
    sp<BufferItemConsumer> consumer_;
    sp<Surface> input_;
    std::thread worker_;
    std::thread compileThread_;
    std::atomic<int32_t> state_{FRAMEFX_VIDEO_WARMING};

    // Never held across a frame, so the decoder's queue never waits on the GPU.
    std::mutex lock_;
    std::condition_variable frames_;
    bool open_ = false;
    bool stopping_ = false;
    bool flushing_ = false;
    bool targetChanged_ = false;
    int pending_ = 0;

    // Held across a frame, so a window changes between frames. Covers everything below.
    std::mutex targetLock_;
    sp<Surface> target_;
    uint64_t targetId_ = 0;

    const Gpu* gpu_ = nullptr;
    uint32_t queueIndex_ = 0;
    VkRenderPass pass_ = VK_NULL_HANDLE;
    VkShaderModule vertex_ = VK_NULL_HANDLE;
    VkShaderModule fragment_ = VK_NULL_HANDLE;
    VkShaderModule upscaleModule_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout upscaleLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout upscalePipe_ = VK_NULL_HANDLE;
    VkPipeline upscale_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkQueryPool timer_ = VK_NULL_HANDLE;
    Slot ring_[kRing];
    int ringIndex_ = 0;

    // The stream's format and colour.
    uint64_t streamFormat_ = 0;
    VkFormat streamVkFormat_ = VK_FORMAT_UNDEFINED;
    android_dataspace_t streamDataspace_ = HAL_DATASPACE_UNKNOWN;
    VkSamplerYcbcrConversion conversion_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    std::unordered_map<uint64_t, Source> sources_;
    uint64_t useTick_ = 0;

    // This frame.
    Source* source_ = nullptr;
    android::Rect crop_;
    android_dataspace_t dataspace_ = HAL_DATASPACE_UNKNOWN;
    uint32_t transform_ = 0;
    uint32_t scalingMode_ = 0;

    // The frame's size and what it goes through. The scene is no larger than what is shown.
    uint32_t decodedWidth_ = 0;
    uint32_t decodedHeight_ = 0;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t outWidth_ = 0;
    uint32_t outHeight_ = 0;
    ffi::FfiResizeState resizeState_ = {};
    int turns_ = 0;
    bool chainMotion_ = false;
    Image scene_;  // the frame as RGB
    VkFramebuffer sceneTarget_ = VK_NULL_HANDLE;
    VkDescriptorPool chainPool_ = VK_NULL_HANDLE;
    VkDescriptorSet sceneSet_ = VK_NULL_HANDLE;
    Image up_;     // upscaled, for Kelir to grade
    VkFramebuffer upTarget_ = VK_NULL_HANDLE;
    bool hasKelirTarget_ = false;
    std::unordered_map<uint64_t, Output> outputs_;

    // With generation: the pair, and a frame of it on its way to Kelir's finish.
    std::unique_ptr<Motion> motion_;
    Image history_[2];
    VkFramebuffer historyTarget_[2] = {};
    Image temp_;
    VkFramebuffer tempTarget_ = VK_NULL_HANDLE;
    int current_ = 0;
    bool hasPair_ = false;
    bool pairPrimed_ = false;
    Timeline timeline_;
    int64_t frameBegan_ = 0;
    int64_t readyNs_ = 0;
    int64_t presentNs_ = 0;
    ffi::FfiClockSync clockSync_ = {};

    Engine::Watch watch_;
    std::shared_ptr<const kelir::Plan> desired_;
    std::shared_ptr<const kelir::Plan> running_;
    int hz_ = 0;
    int votedHz_ = 0;
    int effectiveHz_ = 0;
    int panelHz_ = 0;
    int voteRetries_ = 0;
    int64_t lastVoteNs_ = 0;
    int64_t lastPanelNs_ = 0;
    bool timestampsEnabled_ = false;
    bool upscaleOn_ = false;
    float smoothness_ = 1.0f;
    std::atomic<bool> compiling_{false};

    VideoStatus status_;
    int64_t reportedAt_ = 0;
    uint32_t reportedFrames_ = 0;
    uint32_t presented_ = 0;
    uint32_t reportedPresents_ = 0;
    uint64_t gpuTotalNs_ = 0;
};

Proxy* from(framefx_video* video) { return reinterpret_cast<Proxy*>(video); }

int32_t wanted() { return Engine::get().videoWanted() ? 1 : 0; }

int32_t superres(framefx_video* video) { return from(video)->wantsSuperres() ? 1 : 0; }

Proxy* makeProxy() {
    auto* proxy = new Proxy();
    proxy->incStrong(reinterpret_cast<void*>(makeProxy));
    proxy->start();
    return proxy;
}

// One waits warm for the next decoder, so that its first frame already goes through: a feed of
// short videos starts a decoder per video. It holds no image, and lives as long as the process.
std::mutex gSpareLock;
Proxy* gSpare = nullptr;

framefx_video* open() {
    Proxy* proxy = nullptr;
    {
        std::lock_guard lock(gSpareLock);
        proxy = gSpare;
        gSpare = nullptr;
    }
    if (proxy == nullptr) proxy = makeProxy();
    if (proxy->state() != FRAMEFX_VIDEO_FAILED) {
        Proxy* nextSpare = makeProxy();
        Proxy* discard = nullptr;
        {
            std::lock_guard lock(gSpareLock);
            if (gSpare == nullptr) {
                gSpare = nextSpare;
            } else {
                discard = nextSpare;
            }
        }
        if (discard != nullptr) {
            discard->close();
            discard->decStrong(reinterpret_cast<void*>(makeProxy));
        }
    }
    return reinterpret_cast<framefx_video*>(proxy);
}

int32_t state(framefx_video* video) { return from(video)->state(); }

ANativeWindow* input(framefx_video* video) { return from(video)->input(); }

int32_t attach(framefx_video* video, ANativeWindow* target) { return from(video)->attach(target); }

void detach(framefx_video* video) { from(video)->detach(); }

void flush(framefx_video* video) { from(video)->flush(); }

void close(framefx_video* video) {
    Proxy* proxy = from(video);
    proxy->close();
    proxy->decStrong(reinterpret_cast<void*>(makeProxy));
}

const framefx_video_api kApi = {
        .abi = FRAMEFX_VIDEO_ABI,
        .wanted = wanted,
        .open = open,
        .state = state,
        .input = input,
        .attach = attach,
        .detach = detach,
        .close = close,
        .superres = superres,
        .flush = flush,
};

}  // namespace

const framefx_video_api* api() { return &kApi; }

}  // namespace framefx::video
