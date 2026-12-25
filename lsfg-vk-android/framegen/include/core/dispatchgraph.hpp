#pragma once

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace LSFG::Core {

    /// Images a descriptor set gives a shader access to. Filled while the set is written, so it is
    /// exactly what the shader can touch, not what a caller remembered to declare.
    struct ImageAccesses {
        std::vector<VkImage> reads;  // sampled images
        std::vector<VkImage> writes; // storage images (treated as read + write)
    };

    ///
    /// Collects the dispatches of one frame and records them in batches.
    ///
    /// The shader chain was written as a strictly serial list: every dispatch had its own barrier
    /// (about 100 per generated frame), and each barrier drains the GPU. Most of those dispatches
    /// are tiny and many do not depend on each other. This class places every dispatch at the
    /// earliest step at which all images it reads are finished and all images it writes are no
    /// longer in use, then records one barrier per step. The shaders, their inputs and their
    /// outputs are unchanged, so the picture is identical.
    ///
    class DispatchGraph {
    public:
        struct Stats {
            uint32_t dispatches{0};
            uint32_t steps{0};
            uint32_t transitions{0};
        };

        /// Request the one-time UNDEFINED -> GENERAL transition of an image.
        void transition(VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout);

        void setPipeline(VkPipeline pipeline, VkPipelineLayout layout) {
            this->pipeline = pipeline; this->layout = layout; }
        void setDescriptorSet(VkDescriptorSet set, std::shared_ptr<const ImageAccesses> accesses) {
            this->set = set; this->accesses = std::move(accesses); }

        /// Queue a dispatch with the current pipeline and descriptor set.
        void dispatch(uint32_t x, uint32_t y, uint32_t z);

        /// Record everything queued so far and clear the graph.
        Stats record(VkCommandBuffer cb);

    private:
        struct Node {
            VkPipeline pipeline{};
            VkPipelineLayout layout{};
            VkDescriptorSet set{};
            std::shared_ptr<const ImageAccesses> accesses;
            uint32_t x{}, y{}, z{};
            uint32_t step{};
        };
        std::vector<Node> nodes;
        std::vector<VkImageMemoryBarrier> transitions;

        VkPipeline pipeline{};
        VkPipelineLayout layout{};
        VkDescriptorSet set{};
        std::shared_ptr<const ImageAccesses> accesses;
    };

}
