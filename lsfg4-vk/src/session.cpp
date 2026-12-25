// SPDX-License-Identifier: GPL-3.0-only
#include <ff4/session.hpp>
#include "vk4.hpp"
#include <cstring>

namespace ff4 {
bool supports(VkPhysicalDevice p) {
    if (!p)
        return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(p, &props);
    if (props.apiVersion < VK_API_VERSION_1_1)
        return false;
    if (props.apiVersion < VK_API_VERSION_1_2) {
        uint32_t count = 0;
        if (vkEnumerateDeviceExtensionProperties(p, nullptr, &count, nullptr) != VK_SUCCESS)
            return false;
        std::vector<VkExtensionProperties> available(count);
        if (vkEnumerateDeviceExtensionProperties(p, nullptr, &count, available.data()) != VK_SUCCESS)
            return false;
        for (const char* name : extensions11)
            if (std::none_of(available.begin(), available.end(),
                             [&](const auto& ext) { return std::strcmp(ext.extensionName, name) == 0; }))
                return false;
    }
    VkPhysicalDeviceVulkanMemoryModelFeatures memory{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &memory};
    vkGetPhysicalDeviceFeatures2(p, &query);
    return memory.vulkanMemoryModel && query.features.robustBufferAccess &&
           query.features.shaderStorageImageExtendedFormats &&
           query.features.shaderStorageImageWriteWithoutFormat;
}
bool supportsMixedPrecision(VkPhysicalDevice physical) {
    if (!physical)
        return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical, &props);
    if (props.apiVersion < VK_API_VERSION_1_2)
        return false;
    VkPhysicalDeviceShaderFloat16Int8Features precision{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &precision};
    vkGetPhysicalDeviceFeatures2(physical, &query);
    return precision.shaderFloat16;
}
bool accepts(const std::vector<uint8_t>& file) { return fg4::Module::matches(file); }
struct Session::State {
    const uint32_t multiplier;
    const bool dual, alternate;
    fg4::Executor engine;
    State(Device d, Config c, const Images& images, const std::vector<uint8_t>& file)
        : multiplier(c.multiplier), dual(images.outputs.size() == 2 * (multiplier - 1)),
          alternate(images.alternate != VK_NULL_HANDLE),
          engine(d, {int(c.extent.width), int(c.extent.height)}, c.flowScale, true) {
        engine.init(file, images.input, images.outputs, 0, images.alternate, dual);
    }
};
Session::Session(Device d, Config c, const Images& images, const std::vector<uint8_t>& file) {
    if (c.multiplier < 2 || c.multiplier > 4 || c.extent.width > 4096 || c.extent.height > 4096 ||
        (images.outputs.size() != c.multiplier - 1 && images.outputs.size() != 2 * (c.multiplier - 1)))
        throw std::invalid_argument("Invalid image dimensions, multiplier or output count");
    if (!d.device || !d.physical || !images.input || images.input == images.alternate)
        throw std::invalid_argument("Missing device or invalid input images");
    for (size_t i = 0; i < images.outputs.size(); ++i) {
        auto image = images.outputs[i];
        if (!image || image == images.input || image == images.alternate ||
            std::find(images.outputs.begin(), images.outputs.begin() + i, image) !=
                images.outputs.begin() + i)
            throw std::invalid_argument("Missing or aliased output");
    }
#ifndef FF4_AUX_SHADERS
    if (d.edgeGuard || d.pyramidMode == PyramidMode::tiled)
        throw std::invalid_argument("Tiled preprocessing and edge guard require FF4_BUILD_AUX_SHADERS");
#endif
    if (d.mixedWeightDots && !supportsMixedPrecision(d.physical))
        throw std::invalid_argument("Mixed precision requires Vulkan 1.2 and shaderFloat16");
    if (!supports(d.physical))
        throw std::runtime_error("Required LSFG 4.0 Vulkan features unavailable");
    state = std::make_unique<State>(d, c, images, file);
}
Session::~Session() = default;
bool Session::usesTiledPyramid() const { return state->engine.tiled; }
VkDeviceSize Session::allocatedBytes() const { return state->engine.allocated; }
Session::Range Session::record(VkCommandBuffer cmd, uint32_t bank, Step step, bool alt) const {
    if (!cmd || bank > 1 || (alt && !state->alternate))
        throw std::invalid_argument("Invalid command buffer, bank or input slot");
    const unsigned n = step == Step::interpolate ? state->multiplier - 1 : 0;
    state->engine.run(cmd, int(bank), step == Step::seed, n + 1, alt);
    return {state->dual && n ? bank * n : 0, n};
}
} // namespace ff4