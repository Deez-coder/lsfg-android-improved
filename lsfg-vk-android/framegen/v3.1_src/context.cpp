#include <volk.h>
#include <vulkan/vulkan_core.h>

#include "v3_1/context.hpp"
#include "common/utils.hpp"
#include "common/exception.hpp"
#include "lsfg_tuning.hpp"

#include <vector>
#include <cstddef>
#include <algorithm>
#include <optional>
#include <cstdint>

using namespace LSFG_3_1;

#ifdef __ANDROID__
namespace {

void add_external_acquire(std::vector<VkImageMemoryBarrier2>& barriers,
        Vulkan& vk, Core::Image& image, VkAccessFlags2 accessMask) {
    if (!image.isExternalShared())
        return;

    barriers.emplace_back(VkImageMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
        .srcAccessMask = 0,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = accessMask,
        .oldLayout = image.getLayout(),
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
        .dstQueueFamilyIndex = vk.device.getComputeFamilyIdx(),
        .image = image.handle(),
        .subresourceRange = {
            .aspectMask = image.getAspectFlags(),
            .levelCount = 1,
            .layerCount = 1,
        },
    });
}

void add_external_release(std::vector<VkImageMemoryBarrier2>& barriers,
        Vulkan& vk, Core::Image& image, VkAccessFlags2 accessMask) {
    if (!image.isExternalShared())
        return;

    barriers.emplace_back(VkImageMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = accessMask,
        .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
        .dstAccessMask = 0,
        .oldLayout = image.getLayout(),
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = vk.device.getComputeFamilyIdx(),
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
        .image = image.handle(),
        .subresourceRange = {
            .aspectMask = image.getAspectFlags(),
            .levelCount = 1,
            .layerCount = 1,
        },
    });
}

void emit_external_barriers(const Core::CommandBuffer& buf,
        const std::vector<VkImageMemoryBarrier2>& barriers) {
    if (barriers.empty())
        return;

    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
        .pImageMemoryBarriers = barriers.data(),
    };
    LSFG::Utils::cmdPipelineBarrier2(buf.handle(), &dependencyInfo);
}

} // namespace
#endif

Context::Context(Vulkan& vk,
        int in0, int in1, const std::vector<int>& outN,
        VkExtent2D extent, VkFormat format) {
    // import input images
    this->inImg_0 = Core::Image(vk.device, extent, format,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, in0);
    this->inImg_1 = Core::Image(vk.device, extent, format,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, in1);

    // prepare render data
    for (size_t i = 0; i < 8; i++) {
        auto& data = this->data.at(i);
        data.internalSemaphores.resize(vk.generationCount);
        data.outSemaphores.resize(vk.generationCount);
        data.completionFences.resize(vk.generationCount);
        data.cmdBuffers2.resize(vk.generationCount);
    }

    this->buildShaders(vk);
    this->generate = Shaders::Generate(vk,
        this->inImg_0, this->inImg_1,
        this->flowOutputs(0), this->flowOutputs(1), this->flowOutputs(2),
        outN, format);
}

void Context::buildShaders(Vulkan& vk) {
    this->mipmaps = Shaders::Mipmaps(vk, this->inImg_0, this->inImg_1);
    for (size_t i = 0; i < 7; i++)
        this->alpha.at(i) = Shaders::Alpha(vk, this->mipmaps.getOutImages().at(i));
    this->beta = Shaders::Beta(vk, this->alpha.at(0).getOutImages());

    const size_t sets = vk.batched ? static_cast<size_t>(vk.generationCount) : 1;
    this->gamma.resize(sets);
    this->delta.resize(sets);
    for (size_t s = 0; s < sets; s++) {
        auto& gamma = this->gamma.at(s);
        auto& delta = this->delta.at(s);
        const std::optional<size_t> onlyPass = vk.batched ? std::make_optional(s) : std::nullopt;
        for (size_t i = 0; i < 7; i++) {
            gamma.at(i) = Shaders::Gamma(vk,
                this->alpha.at(6 - i).getOutImages(),
                this->beta.getOutImages().at(std::min<size_t>(6 - i, 5)),
                (i == 0) ? std::nullopt : std::make_optional(gamma.at(i - 1).getOutImage()),
                onlyPass);
            if (i < 4) continue;

            delta.at(i - 4) = Shaders::Delta(vk,
                this->alpha.at(6 - i).getOutImages(),
                this->beta.getOutImages().at(6 - i),
                (i == 4) ? std::nullopt : std::make_optional(gamma.at(i - 1).getOutImage()),
                (i == 4) ? std::nullopt : std::make_optional(delta.at(i - 5).getOutImage1()),
                (i == 4) ? std::nullopt : std::make_optional(delta.at(i - 5).getOutImage2()),
                onlyPass);
        }
    }
}

std::vector<Core::Image> Context::flowOutputs(int which) const {
    std::vector<Core::Image> images;
    for (size_t s = 0; s < this->gamma.size(); s++)
        images.push_back(which == 0 ? this->gamma.at(s).at(6).getOutImage()
            : which == 1 ? this->delta.at(s).at(2).getOutImage1()
            : this->delta.at(s).at(2).getOutImage2());
    return images;
}

void Context::presentBatched(Vulkan& vk) {
    const size_t index = this->frameIdx % this->batched.size();
    const auto firstQuery = static_cast<uint32_t>(index * 2);
    auto& frame = this->batched.at(index);
    if (frame.pending) {
        if (!frame.fence.wait(vk.device, UINT64_MAX))
            throw LSFG::vulkan_error(VK_TIMEOUT, "Fence wait timed out");
        frame.pending = false;
    }

    if (frame.reusable) {
        frame.cmd.rearm();
    } else {
        if (!this->timestamps && vk.device.getTimestampPeriod() > 0.0F) {
            const VkQueryPoolCreateInfo desc{
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = static_cast<uint32_t>(this->batched.size() * 2),
            };
            VkQueryPool pool{};
            if (vkCreateQueryPool(vk.device.handle(), &desc, nullptr, &pool) == VK_SUCCESS)
                this->timestamps = std::shared_ptr<VkQueryPool>(new VkQueryPool(pool),
                    [dev = vk.device.handle()](VkQueryPool* pool) {
                        vkDestroyQueryPool(dev, *pool, nullptr);
                        delete pool;
                    });
        }
        if (!frame.hasFence) {
            frame.fence = Core::Fence(vk.device);
            frame.hasFence = true;
        }

        frame.cmd = Core::CommandBuffer(vk.device, vk.commandPool);
        frame.cmd.beginDeferred();
        if (this->timestamps) {
            vkCmdResetQueryPool(frame.cmd.handle(), *this->timestamps, firstQuery, 2);
            vkCmdWriteTimestamp(frame.cmd.handle(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                *this->timestamps, firstQuery);
        }

        bool settled = true; // no first-use layout transition in this recording
#ifdef __ANDROID__
        // The capture side hands the inputs over in GENERAL.
        for (auto* image : { &this->inImg_0, &this->inImg_1 })
            if (image->isExternalShared()) image->setLayout(VK_IMAGE_LAYOUT_GENERAL);

        std::vector<VkImageMemoryBarrier2> acquires;
        add_external_acquire(acquires, vk, this->inImg_0, VK_ACCESS_2_SHADER_READ_BIT);
        add_external_acquire(acquires, vk, this->inImg_1, VK_ACCESS_2_SHADER_READ_BIT);
        for (auto& image : this->generate.getOutImages()) {
            settled = settled && image.getLayout() == VK_IMAGE_LAYOUT_GENERAL;
            add_external_acquire(acquires, vk, image, VK_ACCESS_2_SHADER_WRITE_BIT);
            if (image.isExternalShared()) image.setLayout(VK_IMAGE_LAYOUT_GENERAL);
        }
        emit_external_barriers(frame.cmd, acquires);
#endif

        this->mipmaps.Dispatch(frame.cmd, this->frameIdx);
        for (size_t i = 0; i < 7; i++)
            this->alpha.at(6 - i).Dispatch(frame.cmd, this->frameIdx);
        this->beta.Dispatch(frame.cmd, this->frameIdx);
        for (size_t pass = 0; pass < vk.generationCount; pass++) {
            for (size_t i = 0; i < 7; i++) {
                this->gamma.at(this->set(pass)).at(i).Dispatch(frame.cmd, this->frameIdx, pass);
                if (i >= 4)
                    this->delta.at(this->set(pass)).at(i - 4).Dispatch(frame.cmd, this->frameIdx, pass);
            }
            this->generate.Dispatch(frame.cmd, this->frameIdx, pass);
        }
        const auto stats = frame.cmd.flushDeferred();
        LSFG_Tuning::detail::reportGraphStats(stats.dispatches, stats.steps);
        settled = settled && stats.transitions == 0;

#ifdef __ANDROID__
        std::vector<VkImageMemoryBarrier2> releases;
        for (auto& image : this->generate.getOutImages())
            add_external_release(releases, vk, image, VK_ACCESS_2_SHADER_WRITE_BIT);
        add_external_release(releases, vk, this->inImg_0, VK_ACCESS_2_SHADER_READ_BIT);
        add_external_release(releases, vk, this->inImg_1, VK_ACCESS_2_SHADER_READ_BIT);
        emit_external_barriers(frame.cmd, releases);
#endif
        if (this->timestamps)
            vkCmdWriteTimestamp(frame.cmd.handle(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                *this->timestamps, firstQuery + 1);
        frame.cmd.end();
        frame.reusable = settled;
    }

    frame.fence.reset(vk.device);
    frame.cmd.submit(vk.device.getComputeQueue(), frame.fence);
    frame.pending = true;
    this->lastBatched = index;
    this->frameIdx++;
}

bool Context::wait(Vulkan& vk) {
    if (!vk.batched) return false;
    if (this->lastBatched >= this->batched.size()) return true;
    auto& frame = this->batched.at(this->lastBatched);
    if (!frame.pending) return true;
    // Like vkDeviceWaitIdle() before it, a lost device is left for the next submit to report.
    VkFence fence = frame.fence.handle();
    if (vkWaitForFences(vk.device.handle(), 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
        return true;
    frame.pending = false;
    if (this->timestamps) {
        std::array<uint64_t, 2> ticks{};
        if (vkGetQueryPoolResults(vk.device.handle(), *this->timestamps,
                static_cast<uint32_t>(this->lastBatched * 2), 2, sizeof(ticks), ticks.data(),
                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ticks[1] > ticks[0])
            LSFG_Tuning::detail::reportGpuTimeNs(static_cast<int64_t>(
                static_cast<double>(ticks[1] - ticks[0]) * vk.device.getTimestampPeriod()));
    }
    return true;
}

void Context::present(Vulkan& vk,
        int inSem, const std::vector<int>& outSem) {
    if (vk.batched) {
        if (inSem >= 0 || !outSem.empty())
            throw LSFG::vulkan_error(VK_ERROR_FEATURE_NOT_PRESENT,
                "Batched dispatch does not take semaphores");
        this->presentBatched(vk);
        return;
    }

    auto& data = this->data.at(this->frameIdx % 8);

    // 3. wait for completion of previous frame in this slot
    if (data.shouldWait)
        for (auto& fence : data.completionFences)
            if (!fence.wait(vk.device, UINT64_MAX))
                throw LSFG::vulkan_error(VK_TIMEOUT, "Fence wait timed out");
    data.shouldWait = true;

    // 1. create mipmaps and process input image
    if (inSem >= 0) data.inSemaphore = Core::Semaphore(vk.device, inSem);
    for (size_t i = 0; i < vk.generationCount; i++)
        data.internalSemaphores.at(i) = Core::Semaphore(vk.device);

    data.cmdBuffer1 = Core::CommandBuffer(vk.device, vk.commandPool);
    data.cmdBuffer1.begin();

#ifdef __ANDROID__
    {
        std::vector<VkImageMemoryBarrier2> acquireBarriers;
        acquireBarriers.reserve(2);
        add_external_acquire(acquireBarriers, vk, this->inImg_0, VK_ACCESS_2_SHADER_READ_BIT);
        add_external_acquire(acquireBarriers, vk, this->inImg_1, VK_ACCESS_2_SHADER_READ_BIT);
        emit_external_barriers(data.cmdBuffer1, acquireBarriers);
    }
#endif

    this->mipmaps.Dispatch(data.cmdBuffer1, this->frameIdx);
    for (size_t i = 0; i < 7; i++)
        this->alpha.at(6 - i).Dispatch(data.cmdBuffer1, this->frameIdx);
    this->beta.Dispatch(data.cmdBuffer1, this->frameIdx);

    data.cmdBuffer1.end();
    std::vector<Core::Semaphore> waits = { data.inSemaphore };
    if (inSem < 0) waits.clear();
    data.cmdBuffer1.submit(vk.device.getComputeQueue(), std::nullopt,
        waits, std::nullopt,
        data.internalSemaphores, std::nullopt);

    // 2. generate intermediary frames
    for (size_t pass = 0; pass < vk.generationCount; pass++) {
        auto& internalSemaphore = data.internalSemaphores.at(pass);
        auto& outSemaphore = data.outSemaphores.at(pass);
        if (inSem >= 0) outSemaphore = Core::Semaphore(vk.device, outSem.empty() ? -1 : outSem.at(pass));
        auto& completionFence = data.completionFences.at(pass);
        completionFence = Core::Fence(vk.device);

        auto& buf2 = data.cmdBuffers2.at(pass);
        buf2 = Core::CommandBuffer(vk.device, vk.commandPool);
        buf2.begin();

#ifdef __ANDROID__
        {
            std::vector<VkImageMemoryBarrier2> acquireBarriers;
            acquireBarriers.reserve(1);
            add_external_acquire(acquireBarriers, vk, this->generate.getOutImages().at(pass),
                VK_ACCESS_2_SHADER_WRITE_BIT);
            emit_external_barriers(buf2, acquireBarriers);
        }
#endif

        for (size_t i = 0; i < 7; i++) {
            this->gamma.at(0).at(i).Dispatch(buf2, this->frameIdx, pass);
            if (i >= 4)
                this->delta.at(0).at(i - 4).Dispatch(buf2, this->frameIdx, pass);
        }
        this->generate.Dispatch(buf2, this->frameIdx, pass);

#ifdef __ANDROID__
        {
            std::vector<VkImageMemoryBarrier2> releaseBarriers;
            releaseBarriers.reserve(pass + 1 == vk.generationCount ? 3 : 1);
            add_external_release(releaseBarriers, vk, this->generate.getOutImages().at(pass),
                VK_ACCESS_2_SHADER_WRITE_BIT);
            if (pass + 1 == vk.generationCount) {
                add_external_release(releaseBarriers, vk, this->inImg_0, VK_ACCESS_2_SHADER_READ_BIT);
                add_external_release(releaseBarriers, vk, this->inImg_1, VK_ACCESS_2_SHADER_READ_BIT);
            }
            emit_external_barriers(buf2, releaseBarriers);
        }
#endif

        buf2.end();
        std::vector<Core::Semaphore> signals = { outSemaphore };
        if (inSem < 0) signals.clear();
        buf2.submit(vk.device.getComputeQueue(), completionFence,
            { internalSemaphore }, std::nullopt,
            signals, std::nullopt);
    }

    this->frameIdx++;
}

#ifdef __ANDROID__

#include <android/hardware_buffer.h>

Context::Context(Vulkan& vk,
        AHardwareBuffer* in0, AHardwareBuffer* in1,
        const std::vector<AHardwareBuffer*>& outN,
        VkExtent2D extent, VkFormat format) {
    // import inputs from AHB
    this->inImg_0 = Core::Image(vk.device, extent, format,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, in0);
    this->inImg_1 = Core::Image(vk.device, extent, format,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, in1);

    // import outputs from AHB into Core::Image instances; we'll hand them to
    // Generate's from-images ctor below.
    std::vector<Core::Image> outImgs;
    outImgs.reserve(outN.size());
    for (auto* ahb : outN) {
        outImgs.emplace_back(vk.device, extent, format,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, ahb);
    }

    // prepare render data
    for (size_t i = 0; i < 8; i++) {
        auto& data = this->data.at(i);
        data.internalSemaphores.resize(vk.generationCount);
        data.outSemaphores.resize(vk.generationCount);
        data.completionFences.resize(vk.generationCount);
        data.cmdBuffers2.resize(vk.generationCount);
    }

    this->buildShaders(vk);
    this->generate = Shaders::Generate(vk,
        this->inImg_0, this->inImg_1,
        this->flowOutputs(0), this->flowOutputs(1), this->flowOutputs(2),
        std::move(outImgs));
}

#endif // __ANDROID__
