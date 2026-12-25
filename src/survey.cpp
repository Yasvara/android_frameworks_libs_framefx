/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#define LOG_TAG "framefx"

#include "src/survey.h"

#include <android-base/stringprintf.h>
#include <log/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "lapis/projection.h"
#include "lapis/recorder.h"
#include "src/core_ffi.h"
#include "src/engine.h"

namespace framefx::survey {
namespace {

using android::base::StringAppendF;
using android::base::StringPrintf;
using lapis::Frame;
using lapis::Image;
using lapis::ImageId;
using lapis::Images;
using lapis::Op;
using lapis::OpKind;
using lapis::Pass;
using lapis::Step;
using lapis::Target;

constexpr char kProperty[] = "debug.framefx.survey";

const prop_info* gProp = nullptr;
FfxSurveyState gState = {0, 0, 0, 0, false, false, -1, false, 0};
// Lock-free atomic mirrors for hot-path polling from recorder / vulkan threads.
std::atomic<bool> gEnabled = false;
std::atomic<bool> gDrawList = false;
std::atomic<int> gCutDraw = -1;
std::atomic<int> gMissesLeft = 0;

FfxSurveyImageInfo toFfiImage(const Image& i) {
    FfxSurveyImageInfo out = {};
    out.id = i.id;
    out.format = static_cast<int32_t>(i.format);
    out.width = i.width;
    out.height = i.height;
    out.mips = i.mips;
    out.layers = i.layers;
    out.samples = static_cast<int32_t>(i.samples);
    out.usage = static_cast<uint32_t>(i.usage);
    out.swapchain = i.swapchain;
    out.memory_type = i.memoryType;
    out.lazy_mem = (i.memory & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0;
    out.descriptor_writes = i.descriptorWrites;
    out.sampled_as = i.sampledAs;
    return out;
}

class Log {
  public:
    explicit Log(const Images& images) : images_(images) {}

    const Image* image(ImageId id) const {
        const auto i = images_.find(id);
        return i == images_.end() ? nullptr : &i->second;
    }

    bool depth(ImageId id) const {
        const Image* i = image(id);
        return i != nullptr &&
                (lapis::IsDepthFormat(i->format) || lapis::IsDepthLikeFormat(i->format));
    }

    bool swapchain(ImageId id) const {
        const Image* i = image(id);
        return i != nullptr && i->swapchain;
    }

    uint32_t shown(ImageId id) const { return swapchain(id) ? 0 : id; }

    std::string target(const Target& t) const {
        FfxSurveyTargetInfo info = {};
        info.image = t.image;
        info.swapchain = swapchain(t.image);
        info.format = static_cast<int32_t>(t.format);
        info.samples = static_cast<int32_t>(t.samples);
        info.load = static_cast<int32_t>(t.load);
        info.store = static_cast<int32_t>(t.store);
        info.final_layout = static_cast<int32_t>(t.final);
        char buf[160];
        ffx_survey_fmt_target(&info, reinterpret_cast<uint8_t*>(buf), sizeof(buf));
        return buf;
    }

    std::string brief(ImageId id) const {
        const Image* i = image(id);
        char buf[128];
        if (i == nullptr) {
            ffx_survey_fmt_brief(nullptr, shown(id), reinterpret_cast<uint8_t*>(buf), sizeof(buf));
        } else {
            const FfxSurveyImageInfo info = toFfiImage(*i);
            ffx_survey_fmt_brief(&info, shown(id), reinterpret_cast<uint8_t*>(buf), sizeof(buf));
        }
        return buf;
    }

    std::string full(const Image& i) const {
        const FfxSurveyImageInfo info = toFfiImage(i);
        char buf[384];
        ffx_survey_fmt_image_full(&info, reinterpret_cast<uint8_t*>(buf), sizeof(buf));
        return buf;
    }

    std::string reads(const std::vector<ImageId>& reads, const std::vector<ImageId>& made) const {
        std::vector<ImageId> first;
        std::vector<ImageId> rest;
        for (ImageId id : reads) {
            (std::find(made.begin(), made.end(), id) != made.end() ? first : rest).push_back(id);
        }
        std::string s;
        for (ImageId id : first) s += " " + brief(id) + "*";
        for (size_t k = 0; k < rest.size() && k < 4; k++) s += " " + brief(rest[k]);
        if (rest.size() > 4) StringAppendF(&s, " +%zu", rest.size() - 4);
        return s;
    }

  private:
    const Images& images_;
};

bool zero(float v) {
    return std::fabs(v) < 1e-6f;
}

void scanProjections() {
    constexpr size_t kMaxMapping = 128ull << 20;
    constexpr size_t kBudget = 768ull << 20;
    struct Seen {
        lapis::Projection p;
        uint32_t count = 0;
        uint32_t type = 0;
    };
    std::map<std::string, Seen> seen;
    std::map<std::string, uint32_t> reprojections;
    size_t mapped = 0;
    size_t scanned = 0;
    const auto start = std::chrono::steady_clock::now();
    lapis::forEachMapping([&](const uint8_t* data, size_t size, uint32_t type) {
        mapped += size;
        if (size < 64 || size > kMaxMapping || scanned + size > kBudget) return;
        scanned += size;
        const auto* f = reinterpret_cast<const float*>(data);
        const size_t floats = size / sizeof(float);
        for (size_t i = 0; i + 16 <= floats; i += 4) {
            if (reprojections.size() < 64 && ffx_survey_is_near_identity(f + i)) {
                std::string v;
                for (int k = 0; k < 16; k++) StringAppendF(&v, " %.5f", f[i + k]);
                reprojections[v]++;
            }
            if (!zero(f[i + 1]) && !zero(f[i + 4])) continue;
            lapis::Projection p;
            if (!lapis::AsProjection(f + i, false, &p) && !lapis::AsProjection(f + i, true, &p)) {
                continue;
            }
            const std::string key = StringPrintf("%.4f %.4f %.4f %.4f %.4f %.4f %d", p.sx, p.sy,
                                                 p.jx, p.jy, p.a, p.b, p.rowMajor);
            Seen& s = seen[key];
            if (s.count++ == 0) {
                s.p = p;
                s.type = type;
            }
        }
    });
    const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
    ALOGI("survey   projections: %zu distinct in %.0f of %.0f MB mapped, %.1f ms", seen.size(),
          scanned / 1048576.0, mapped / 1048576.0, ms);
    for (const auto& [values, count] : reprojections) {
        ALOGI("survey   near-identity x%u:%s", count, values.c_str());
    }
    std::vector<const Seen*> order;
    for (const auto& [key, s] : seen) order.push_back(&s);
    std::sort(order.begin(), order.end(),
              [](const Seen* x, const Seen* y) { return x->count > y->count; });
    for (size_t k = 0; k < order.size() && k < 10; k++) {
        const lapis::Projection& p = order[k]->p;
        std::string planes;
        for (const auto& [range, name] : {std::pair{lapis::DepthRange::kReversed, "reversed"},
                                          std::pair{lapis::DepthRange::kForward, "forward"},
                                          std::pair{lapis::DepthRange::kForwardGl, "gl"}}) {
            float n;
            float f;
            if (p.planes(range, &n, &f)) {
                StringAppendF(&planes, " | %s: near=%.4f far=%.1f", name, n, f);
            }
        }
        ALOGI("survey   proj x%u %s fovY=%.1f aspect=%.3f jitter=(%.5f,%.5f) a=%.6f b=%.6f "
              "w=%+.0f%s | mem type %u",
              order[k]->count, p.rowMajor ? "row" : "col", p.fovY(), p.aspect(), p.jx, p.jy, p.a,
              p.b, p.w, planes.c_str(), order[k]->type);
    }
}

void logFrame(const Frame& frame, const Images& images, const lapis::Roles& roles, uint32_t shot,
              uint32_t frameIdx) {
    const Log log(images);
    const std::string& pkg = Engine::get().package();
    const lapis::Calls c = lapis::calls();
    std::vector<ImageId> referenced;
    const auto refer = [&](ImageId id, bool any = false) {
        if (id == 0 || (!any && !log.depth(id))) return;
        if (std::find(referenced.begin(), referenced.end(), id) == referenced.end()) {
            referenced.push_back(id);
        }
    };
    {
        FfxSurveyCalls fc = {c.renderPass, c.renderPass2, c.rendering, c.draw,
                             c.submit,     c.submit2,     c.execute};
        char hdr[512];
        ffx_survey_fmt_frame_header(reinterpret_cast<const uint8_t*>(pkg.data()), pkg.size(), shot,
                                    frameIdx, frame.steps.size(), &fc,
                                    reinterpret_cast<uint8_t*>(hdr), sizeof(hdr));
        ALOGI("%s", hdr);
    }
    if (frameIdx == 0 && gState.full) scanProjections();
    int n = 0;
    int uiPass = -1;
    std::vector<ImageId> made;
    for (size_t index = 0; index < frame.steps.size(); index++) {
        const Step& e = frame.steps[index];
        if (!e.isPass) {
            const Op& o = e.op;
            switch (o.kind) {
                case OpKind::kOpticalFlow: {
                    static const char* kPoints[] = {"?", "input", "reference", "hint", "flow",
                                                    "back-flow", "cost", "back-cost", "global"};
                    std::string line = "survey   optical-flow |";
                    for (uint32_t v : o.reads) {
                        const uint32_t point = v >> 24;
                        const ImageId id = v & 0xffffff;
                        StringAppendF(&line, " %s=%s%s", point < 9 ? kPoints[point] : "?",
                                      log.brief(id).c_str(),
                                      std::find(made.begin(), made.end(), id) != made.end() ? "*"
                                                                                            : "");
                        refer(id, true);
                    }
                    ALOGI("%s", line.c_str());
                    break;
                }
                case OpKind::kDispatch:
                    ALOGI("survey   dispatch x%u |%s", o.count, log.reads(o.reads, made).c_str());
                    for (ImageId id : o.reads) refer(id);
                    break;
                case OpKind::kSubmit:
                    ALOGI("survey   submit q%04x", o.src);
                    break;
                case OpKind::kLayout:
                    if (!log.depth(o.dst)) break;
                    ALOGI("survey   layout #%u %s>%s", o.dst,
                          ffx_survey_layout_name(static_cast<int32_t>(o.from)),
                          ffx_survey_layout_name(static_cast<int32_t>(o.to)));
                    refer(o.dst);
                    break;
                case OpKind::kClear:
                    ALOGI("survey   clear #%u depth=%.3f", o.dst, o.depth);
                    refer(o.dst);
                    break;
                default: {
                    if (!log.depth(o.src) && !log.depth(o.dst) && !log.swapchain(o.dst)) break;
                    const char* what = o.kind == OpKind::kCopy   ? "copy"
                            : o.kind == OpKind::kBlit          ? "blit"
                            : o.kind == OpKind::kResolve       ? "resolve"
                                                               : "to_buffer";
                    ALOGI("survey   %s #%u > #%u", what, log.shown(o.src), log.shown(o.dst));
                    refer(o.src);
                    refer(o.dst);
                    break;
                }
            }
            continue;
        }
        const Pass& p = e.pass;
        if (static_cast<int>(index) == roles.ui) uiPass = n;
        std::string line = StringPrintf("survey   pass %d %s %ux%u", n++, p.dynamic ? "dyn" : "rp",
                                        p.width, p.height);
        if (p.subpasses > 1) StringAppendF(&line, " sub%u", p.subpasses);
        if (p.viewportWidth > 0) {
            StringAppendF(&line, " vp %.0fx%.0f@%.0f,%.0f", p.viewportWidth, p.viewportHeight,
                          p.viewportX, p.viewportY);
        }
        StringAppendF(&line, " draws=%u ztest=%u zwrite=%u |", p.draws, p.depthTests,
                      p.depthWrites);
        for (const Target& t : p.colors) {
            line += " C " + log.target(t);
            refer(t.image);
        }
        if (p.hasDepth) {
            line += " | D " + log.target(p.depth);
            if (!std::isnan(p.clearDepth)) StringAppendF(&line, " clear=%.3f", p.clearDepth);
            if (p.stencilStore == VK_ATTACHMENT_STORE_OP_STORE) line += " s:STORE";
            if (p.depthInput) line += " d-as-input";
            if (p.depthResolve) line += " d-resolve";
            refer(p.depth.image);
        }
        if (!p.reads.empty()) {
            line += " | R" + log.reads(p.reads, made);
            for (ImageId id : p.reads) {
                if (std::find(made.begin(), made.end(), id) != made.end()) refer(id, true);
            }
        }
        ALOGI("%s", line.c_str());
        if (p.draws > 8 && !p.drawTrace.empty()) ALOGI("survey     draws %s", p.drawTrace.c_str());
        const bool readsDepth = std::any_of(p.reads.begin(), p.reads.end(),
                                            [&](ImageId id) { return log.depth(id); });
        for (const lapis::Constants& c :
             readsDepth && gState.full ? p.constants : std::vector<lapis::Constants>()) {
            ALOGI("survey     const draw %u set %u binding %u floats %zu shader %08x", c.draw, c.set,
                  c.binding, c.values.size(), c.shader);
            for (size_t k = 0; k < c.values.size(); k += 16) {
                std::string row =
                        StringPrintf("survey     c %u:%u.%u @%zu:", c.draw, c.set, c.binding, k);
                for (size_t j = k; j < k + 16 && j < c.values.size(); j++) {
                    StringAppendF(&row, " %.7g", c.values[j]);
                }
                ALOGI("%s", row.c_str());
            }
        }
        for (const Target& t : p.colors) made.push_back(t.image);
        if (p.hasDepth) made.push_back(p.depth.image);
    }
    for (ImageId id : referenced) {
        if (const Image* i = log.image(id)) ALOGI("survey   image %s", log.full(*i).c_str());
    }
    FfxSurveyRoles fr = {};
    fr.tier = static_cast<int32_t>(roles.tier);
    fr.miss = static_cast<int32_t>(roles.miss);
    fr.depth = roles.depth;
    fr.depth_stored = roles.depthStored;
    fr.scene = roles.scene;
    fr.ui_pass = uiPass;
    fr.target_shown = log.shown(roles.target);
    fr.velocity = roles.velocity;
    char sum[256];
    ffx_survey_fmt_lapis_summary(&fr, reinterpret_cast<uint8_t*>(sum), sizeof(sum));
    ALOGI("%s", sum);
}

struct PropRead {
    std::string value;
    uint32_t serial = 0;
};

}  // namespace

bool enabled() {
    return gEnabled.load(std::memory_order_relaxed);
}

bool shooting() {
    return gState.shots_left > 0;
}

bool drawList() {
    return gDrawList.load(std::memory_order_relaxed) && shooting();
}

static const FfxSurveyStartWords& startWords() {
    static const FfxSurveyStartWords words = [] {
        FfxSurveyStartWords w = {};
        char value[PROP_VALUE_MAX] = {};
        const int len = __system_property_get(kProperty, value);
        if (len <= 0) return w;
        const std::string& process = Engine::get().package();
        ffx_survey_parse_start_words(reinterpret_cast<const uint8_t*>(value),
                                     static_cast<size_t>(len),
                                     reinterpret_cast<const uint8_t*>(process.data()),
                                     process.size(), &w);
        ALOGI("survey: atlas %d textcost %d fontscan %d for %s", w.atlas, w.text_cost, w.font_scan,
              process.c_str());
        return w;
    }();
    return words;
}

bool atlas() {
    return startWords().atlas;
}

bool textCost() {
    return startWords().text_cost;
}

bool fontScan() {
    return startWords().font_scan;
}

int cutDraw() {
    return gCutDraw.load(std::memory_order_relaxed);
}

bool wantsFrame() {
    if (gState.shots_left > 0) return true;
    if (gProp == nullptr) gProp = __system_property_find(kProperty);
    if (gProp == nullptr || __system_property_serial(gProp) == gState.prop_serial) return false;
    PropRead rd;
    __system_property_read_callback(
            gProp,
            [](void* cookie, const char*, const char* v, uint32_t serial) {
                auto* out = static_cast<PropRead*>(cookie);
                out->value = v;
                out->serial = serial;
            },
            &rd);
    const std::string& process = Engine::get().package();
    FfxSurveyOptions opts = {};
    ffx_survey_parse_property(reinterpret_cast<const uint8_t*>(rd.value.data()), rd.value.size(),
                              reinterpret_cast<const uint8_t*>(process.data()), process.size(),
                              &opts);
    const bool started = ffx_survey_on_property_change(&gState, rd.serial, &opts);
    gEnabled.store(gState.enabled, std::memory_order_relaxed);
    gDrawList.store(gState.draw_list, std::memory_order_relaxed);
    gCutDraw.store(gState.cut_draw, std::memory_order_relaxed);
    gMissesLeft.store(gState.misses_left, std::memory_order_relaxed);
    if (!started) return false;
    ALOGI("survey: shot %u", gState.shot);
    return true;
}

void onFrame(const Frame& frame, const Images& images, const lapis::Roles& roles) {
    uint32_t shot = 0;
    uint32_t frameIdx = 0;
    if (!ffx_survey_consume_frame(&gState, &shot, &frameIdx)) return;
    logFrame(frame, images, roles, shot, frameIdx);
}

void onMiss(const Frame& frame, const Images& images, const lapis::Roles& roles) {
    if (gMissesLeft.load(std::memory_order_relaxed) <= 0) return;
    gMissesLeft--;
    ffx_survey_consume_miss(&gState);
    ALOGI("survey: miss");
    logFrame(frame, images, roles, gState.shot, gState.frame);
}

}  // namespace framefx::survey
