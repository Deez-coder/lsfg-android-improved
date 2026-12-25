#pragma once
// Only what surface_output.cpp and the session header name; the check supplies the functions.
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_ANDROID_KHR
#include <vulkan/vulkan.h>
struct VolkDeviceTable {
#define F(n) PFN_##n n = nullptr;
    F(vkAllocateCommandBuffers) F(vkFreeCommandBuffers) F(vkResetCommandBuffer) F(vkBeginCommandBuffer)
    F(vkEndCommandBuffer) F(vkCmdPipelineBarrier) F(vkCmdCopyImage) F(vkQueueSubmit) F(vkCreateFence)
    F(vkDestroyFence) F(vkWaitForFences) F(vkResetFences) F(vkDeviceWaitIdle)
#undef F
};
