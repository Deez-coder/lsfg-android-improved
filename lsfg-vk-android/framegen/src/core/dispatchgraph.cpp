#include <volk.h>
#include <vulkan/vulkan_core.h>

#include "core/dispatchgraph.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

using namespace LSFG::Core;

void DispatchGraph::transition(VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout) {
    this->transitions.push_back(VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = oldLayout,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { .aspectMask = aspect, .levelCount = 1, .layerCount = 1 },
    });
}

void DispatchGraph::dispatch(uint32_t x, uint32_t y, uint32_t z) {
    if (this->pipeline == VK_NULL_HANDLE || this->set == VK_NULL_HANDLE || !this->accesses)
        throw std::logic_error("Deferred dispatch without pipeline or descriptor set");
    this->nodes.push_back(Node{
        .pipeline = this->pipeline, .layout = this->layout, .set = this->set,
        .accesses = this->accesses, .x = x, .y = y, .z = z });
}

DispatchGraph::Stats DispatchGraph::record(VkCommandBuffer cb) {
    Stats stats{
        .dispatches = static_cast<uint32_t>(this->nodes.size()),
        .transitions = static_cast<uint32_t>(this->transitions.size()),
    };

    // Earliest step for each dispatch. For every image: the step after which its last writer is
    // done, and the step after which every reader of that content is done.
    struct ImageState { uint32_t afterWrite{0}; uint32_t afterReads{0}; };
    std::unordered_map<VkImage, ImageState> images;
    for (auto& node : this->nodes) {
        uint32_t step = 0;
        for (VkImage image : node.accesses->reads)
            step = std::max(step, images[image].afterWrite);
        for (VkImage image : node.accesses->writes) {
            const auto& state = images[image];
            step = std::max({ step, state.afterWrite, state.afterReads });
        }
        node.step = step;
        for (VkImage image : node.accesses->reads)
            images[image].afterReads = std::max(images[image].afterReads, step + 1);
        for (VkImage image : node.accesses->writes)
            images[image].afterWrite = step + 1;
        stats.steps = std::max(stats.steps, step + 1);
    }

    // Within a step the order is free: group equal pipelines to save binds.
    std::stable_sort(this->nodes.begin(), this->nodes.end(), [](const Node& a, const Node& b) {
        return a.step != b.step ? a.step < b.step
            : reinterpret_cast<uintptr_t>(a.pipeline) < reinterpret_cast<uintptr_t>(b.pipeline);
    });

    const VkMemoryBarrier stepBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    VkPipeline bound = VK_NULL_HANDLE;
    uint32_t nextStep = 0;
    for (const auto& node : this->nodes) {
        if (node.step == nextStep) {
            // The first one also orders this frame after earlier submissions on the queue, which
            // use the same intermediate images, and carries the one-time layout transitions.
            const bool first = nextStep == 0;
            vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                1, &stepBarrier, 0, nullptr,
                first ? static_cast<uint32_t>(this->transitions.size()) : 0,
                first ? this->transitions.data() : nullptr);
            nextStep++;
        }
        if (node.pipeline != bound) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, node.pipeline);
            bound = node.pipeline;
        }
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, node.layout,
            0, 1, &node.set, 0, nullptr);
        vkCmdDispatch(cb, node.x, node.y, node.z);
    }

    this->nodes.clear();
    this->transitions.clear();
    this->pipeline = VK_NULL_HANDLE;
    this->set = VK_NULL_HANDLE;
    this->accesses.reset();
    return stats;
}
