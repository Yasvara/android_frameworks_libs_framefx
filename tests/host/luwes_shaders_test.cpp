/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>

#include "luwes/shaders/spirv.inc"

namespace framefx::luwes {
namespace {

constexpr uint32_t kOpDecorate = 71;
constexpr uint32_t kDecorationBinding = 33;
constexpr uint32_t kDecorationDescriptorSet = 34;

// Set 0 bindings a SPIR-V module declares, from its decoration instructions.
std::set<uint32_t> SetZeroBindings(const uint32_t* code, size_t words) {
    std::map<uint32_t, uint32_t> bindingOf;  // id -> binding
    std::map<uint32_t, uint32_t> setOf;      // id -> descriptor set
    for (size_t i = 5; i < words;) {
        const uint32_t first = code[i];
        const uint32_t count = first >> 16;
        const uint32_t opcode = first & 0xffffu;
        if (count == 0 || i + count > words) break;
        if (opcode == kOpDecorate && count >= 4) {
            const uint32_t id = code[i + 1];
            const uint32_t decoration = code[i + 2];
            if (decoration == kDecorationBinding) bindingOf[id] = code[i + 3];
            if (decoration == kDecorationDescriptorSet) setOf[id] = code[i + 3];
        }
        i += count;
    }
    std::set<uint32_t> bindings;
    for (const auto& [id, binding] : bindingOf) {
        if (setOf[id] == 0) bindings.insert(binding);
    }
    return bindings;
}

// video/motion.cpp writes set 0 as six samplers (bindings 0-5) then the field image (6).
// A shader that declares another binding than the layout provides fails pipeline creation
// on the driver (VK_ERROR_UNKNOWN), which is what once turned the motion engine off.
TEST(Shaders, MotionComputeDeclaresEveryBindingTheLayoutWrites) {
    const std::set<uint32_t> bindings =
            SetZeroBindings(spirv::kMotionComp, sizeof(spirv::kMotionComp) / sizeof(uint32_t));
    EXPECT_EQ(bindings, (std::set<uint32_t>{0, 1, 2, 3, 4, 5, 6}));
}

TEST(Shaders, OfRefineComputeDeclaresEveryBindingTheLayoutWrites) {
    const std::set<uint32_t> bindings =
            SetZeroBindings(spirv::kOfRefineComp, sizeof(spirv::kOfRefineComp) / sizeof(uint32_t));
    EXPECT_EQ(bindings, (std::set<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
}

}  // namespace
}  // namespace framefx::luwes
