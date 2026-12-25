#include <volk.h>
#include <vulkan/vulkan_core.h>

#include "v3_1/shaders/generate.hpp"
#include "common/utils.hpp"
#include "core/commandbuffer.hpp"
#include "core/image.hpp"

#include <algorithm>
#include <vector>
#include <utility>
#include <cstddef>
#include <cstdint>

using namespace LSFG_3_1::Shaders;

Generate::Generate(Vulkan& vk,
    Core::Image inImg1, Core::Image inImg2,
    std::vector<Core::Image> inImgs3, std::vector<Core::Image> inImgs4,
    std::vector<Core::Image> inImgs5,
    const std::vector<int>& fds, VkFormat format)
        : inImg1(std::move(inImg1)), inImg2(std::move(inImg2)),
          inImgs3(std::move(inImgs3)), inImgs4(std::move(inImgs4)),
          inImgs5(std::move(inImgs5)) {
    // create resources
    this->shaderModule = vk.shaders.getShader(vk.device, "generate",
        { { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
          { 2, VK_DESCRIPTOR_TYPE_SAMPLER },
          { 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
          { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE } });
    this->pipeline = vk.shaders.getPipeline(vk.device, "generate");
    this->samplers.at(0) = vk.resources.getSampler(vk.device);
    this->samplers.at(1) = vk.resources.getSampler(vk.device,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_ALWAYS);

    // create internal images/outputs
    const VkExtent2D extent = this->inImg1.getExtent();
    for (size_t i = 0; i < vk.generationCount; i++)
        this->outImgs.emplace_back(vk.device, extent, format,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, fds.empty() ? -1 : fds.at(i));

    // hook up shaders
    for (size_t i = 0; i < vk.generationCount; i++) {
        auto& pass = this->passes.emplace_back();
        pass.buffer = vk.resources.getBuffer(vk.device,
            static_cast<float>(i + 1) / static_cast<float>(vk.generationCount + 1));
        for (size_t j = 0; j < 2; j++) {
            pass.descriptorSet.at(j) = Core::DescriptorSet(vk.device, vk.descriptorPool,
                this->shaderModule);
            pass.descriptorSet.at(j).update(vk.device)
                .add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, pass.buffer)
                .add(VK_DESCRIPTOR_TYPE_SAMPLER, this->samplers)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, j == 0 ? this->inImg2 : this->inImg1)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, j == 0 ? this->inImg1 : this->inImg2)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs3.at(std::min(i, this->inImgs3.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs4.at(std::min(i, this->inImgs4.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs5.at(std::min(i, this->inImgs5.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, this->outImgs.at(i))
                .build();
        }
    }
}

void Generate::Dispatch(const Core::CommandBuffer& buf, uint64_t frameCount, uint64_t pass_idx) {
    auto& pass = this->passes.at(pass_idx);

    // first pass
    const auto extent = this->inImg1.getExtent();
    const uint32_t threadsX = (extent.width + 15) >> 4;
    const uint32_t threadsY = (extent.height + 15) >> 4;

    Utils::BarrierBuilder(buf)
        .addW2R(this->inImg1)
        .addW2R(this->inImg2)
        .addW2R(this->inImgs3.at(std::min<size_t>(pass_idx, this->inImgs3.size() - 1)))
        .addW2R(this->inImgs4.at(std::min<size_t>(pass_idx, this->inImgs4.size() - 1)))
        .addW2R(this->inImgs5.at(std::min<size_t>(pass_idx, this->inImgs5.size() - 1)))
        .addR2W(this->outImgs.at(pass_idx))
        .build();

    this->pipeline.bind(buf);
    pass.descriptorSet.at(frameCount % 2).bind(buf, this->pipeline);
    buf.dispatch(threadsX, threadsY, 1);
}

Generate::Generate(Vulkan& vk,
    Core::Image inImg1, Core::Image inImg2,
    std::vector<Core::Image> inImgs3, std::vector<Core::Image> inImgs4,
    std::vector<Core::Image> inImgs5,
    std::vector<Core::Image> outImgs)
        : inImg1(std::move(inImg1)), inImg2(std::move(inImg2)),
          inImgs3(std::move(inImgs3)), inImgs4(std::move(inImgs4)),
          inImgs5(std::move(inImgs5)),
          outImgs(std::move(outImgs)) {
    // create resources (same as the FD-based ctor)
    this->shaderModule = vk.shaders.getShader(vk.device, "generate",
        { { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
          { 2, VK_DESCRIPTOR_TYPE_SAMPLER },
          { 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
          { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE } });
    this->pipeline = vk.shaders.getPipeline(vk.device, "generate");
    this->samplers.at(0) = vk.resources.getSampler(vk.device);
    this->samplers.at(1) = vk.resources.getSampler(vk.device,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_ALWAYS);

    // hook up shaders — outImgs already populated by the caller
    for (size_t i = 0; i < vk.generationCount; i++) {
        auto& pass = this->passes.emplace_back();
        pass.buffer = vk.resources.getBuffer(vk.device,
            static_cast<float>(i + 1) / static_cast<float>(vk.generationCount + 1));
        for (size_t j = 0; j < 2; j++) {
            pass.descriptorSet.at(j) = Core::DescriptorSet(vk.device, vk.descriptorPool,
                this->shaderModule);
            pass.descriptorSet.at(j).update(vk.device)
                .add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, pass.buffer)
                .add(VK_DESCRIPTOR_TYPE_SAMPLER, this->samplers)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, j == 0 ? this->inImg2 : this->inImg1)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, j == 0 ? this->inImg1 : this->inImg2)
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs3.at(std::min(i, this->inImgs3.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs4.at(std::min(i, this->inImgs4.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, this->inImgs5.at(std::min(i, this->inImgs5.size() - 1)))
                .add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, this->outImgs.at(i))
                .build();
        }
    }
}
