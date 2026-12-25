// Checks the batched dispatch path of the LSFG 3.1 engine against the original serial one.
//
// Runs the real engine sources (Android path) on a fake Vulkan driver: no GPU, no Lossless.dll.
// Every fake dispatch computes a hash of (shader, group count, constants, contents of the images it
// reads, binding order) and stores it as the content of the images it writes. Two things are checked:
//   1. synchronisation: any read or write of an image that conflicts with an earlier access and is
//      not separated from it by a covering barrier (also across submissions) is an error, as is a
//      wrong image layout, resubmitting a pending command buffer or reusing a pending fence;
//   2. result: the content of every generated frame is the same in both modes.
//
// Build + run: src/tools/engine_check/run.sh
#include <volk.h>
#include <android/hardware_buffer.h>

#include "lsfg_3_1.hpp"
#include "lsfg_3_1p.hpp"
#include "lsfg_tuning.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using u64 = uint64_t;
static u64 mix(u64 h, u64 v) { h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); h *= 0xBF58476D1CE4E5B9ULL; return h ^ (h >> 29); }

static int gErrors = 0; static bool gQuiet = false;
static void err(const std::string& s) { if (gErrors++ < 3 && !gQuiet) printf("    ERROR %s\n", s.c_str()); }

struct Img {
    VkExtent3D ext{}; VkFormat fmt{}; u64 own = 0; AHardwareBuffer* ahb = nullptr;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    // Accesses not yet covered by a barrier.
    bool wPending = false;      // a write whose result was not made visible
    bool rPending = false;      // a read not yet followed by an execution dependency
    bool owned = true;          // false while released to the external queue family
    int id = 0;
    u64& content() { return ahb ? ahb->content : own; }
};
struct Bind { VkDescriptorType type; Img* img = nullptr; u64 constant = 0; };
struct Cmd {
    enum K { Barrier, Dispatch, Timestamp } k;
    VkPipelineStageFlags src = 0, dst = 0; std::vector<VkMemoryBarrier> mem; std::vector<VkImageMemoryBarrier> imgs;
    u64 pipe = 0; VkDescriptorSet set{}; uint32_t x = 0, y = 0, z = 0;
};
struct Cb { std::vector<Cmd> cmds; bool pending = false; bool oneTime = false; bool ended = false; int submits = 0; u64 order = 0; VkFence fence{}; u64 pipe = 0; VkDescriptorSet set{}; };
struct Buf { std::vector<uint8_t> data; };

static u64 gNext = 0x1000;
template<class T> T H() { gNext += 0x10; return (T)gNext; }
static std::unordered_map<VkImage, Img> imgs;
static std::unordered_map<VkImageView, VkImage> views;
static std::unordered_map<VkBuffer, Buf> bufs;
static std::unordered_map<VkDeviceMemory, std::vector<uint8_t>> mems;
static std::unordered_map<VkBuffer, VkDeviceMemory> bufMem;
static std::unordered_map<VkDescriptorSet, std::map<uint32_t, Bind>> sets;
static std::unordered_map<VkShaderModule, u64> modules;
static std::unordered_map<VkPipeline, u64> pipes;
static std::unordered_map<VkCommandBuffer, Cb> cbs;
static std::unordered_map<VkFence, int> fences; // 0 unsignaled, 1 pending, 2 signaled
static std::unordered_map<VkSampler, u64> samplers;

struct Counters { u64 barriers = 0, dispatches = 0, submits = 0, recorded = 0, allocCb = 0; } C;

#define F(ret, name) static VKAPI_ATTR ret VKAPI_CALL m_##name
F(VkResult, vkCreateInstance)(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* o) { *o = H<VkInstance>(); return VK_SUCCESS; }
F(void, vkDestroyInstance)(VkInstance, const VkAllocationCallbacks*) {}
F(VkResult, vkEnumeratePhysicalDevices)(VkInstance, uint32_t* n, VkPhysicalDevice* o) { if (o) o[0] = (VkPhysicalDevice)0x77; *n = 1; return VK_SUCCESS; }
F(void, vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties* p) { *p = {}; p->apiVersion = VK_API_VERSION_1_3; p->vendorID = 1; p->deviceID = 2; p->limits.timestampPeriod = 52.08f; }
F(void, vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t* n, VkQueueFamilyProperties* o) { if (o) { o[0] = {}; o[0].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT; o[0].queueCount = 1; o[0].timestampValidBits = 48; } *n = 1; }
static const char* kExts[] = {"VK_KHR_external_memory_fd","VK_KHR_external_semaphore_fd","VK_KHR_external_memory","VK_KHR_external_semaphore",
    "VK_ANDROID_external_memory_android_hardware_buffer","VK_EXT_queue_family_foreign","VK_EXT_robustness2","VK_KHR_sampler_ycbcr_conversion",
    "VK_KHR_dedicated_allocation","VK_KHR_get_memory_requirements2","VK_KHR_bind_memory2","VK_KHR_maintenance1"};
F(VkResult, vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t* n, VkExtensionProperties* o) {
    const uint32_t c = sizeof(kExts) / sizeof(*kExts);
    if (o) for (uint32_t i = 0; i < c; i++) { o[i] = {}; strcpy(o[i].extensionName, kExts[i]); }
    *n = c; return VK_SUCCESS; }
F(void, vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2* f) {
    f->features.shaderStorageImageExtendedFormats = 1;
    for (auto* n = (VkBaseOutStructure*)f->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) ((VkPhysicalDeviceVulkan13Features*)n)->synchronization2 = 1;
        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) { ((VkPhysicalDeviceVulkan12Features*)n)->timelineSemaphore = 1; ((VkPhysicalDeviceVulkan12Features*)n)->vulkanMemoryModel = 1; } } }
F(void, vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* p) { *p = {}; p->memoryTypeCount = 1; p->memoryTypes[0].propertyFlags = 0xF; p->memoryHeapCount = 1; }
F(VkResult, vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* o) { *o = H<VkDevice>(); return VK_SUCCESS; }
F(void, vkDestroyDevice)(VkDevice, const VkAllocationCallbacks*) {}
F(PFN_vkVoidFunction, vkGetDeviceProcAddr)(VkDevice, const char*) { return nullptr; }
F(void, vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue* q) { *q = (VkQueue)0x99; }
#define SIMPLE(name, CI, T) F(VkResult, name)(VkDevice, const CI*, const VkAllocationCallbacks*, T* o) { *o = H<T>(); return VK_SUCCESS; }
#define KILL(name, T) F(void, name)(VkDevice, T, const VkAllocationCallbacks*) {}
SIMPLE(vkCreateCommandPool, VkCommandPoolCreateInfo, VkCommandPool) KILL(vkDestroyCommandPool, VkCommandPool)
SIMPLE(vkCreateDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPool) KILL(vkDestroyDescriptorPool, VkDescriptorPool)
SIMPLE(vkCreateDescriptorSetLayout, VkDescriptorSetLayoutCreateInfo, VkDescriptorSetLayout) KILL(vkDestroyDescriptorSetLayout, VkDescriptorSetLayout)
SIMPLE(vkCreatePipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineLayout) KILL(vkDestroyPipelineLayout, VkPipelineLayout)
SIMPLE(vkCreateSemaphore, VkSemaphoreCreateInfo, VkSemaphore) KILL(vkDestroySemaphore, VkSemaphore)
SIMPLE(vkCreateQueryPool, VkQueryPoolCreateInfo, VkQueryPool) KILL(vkDestroyQueryPool, VkQueryPool)
KILL(vkDestroyShaderModule, VkShaderModule) KILL(vkDestroyPipeline, VkPipeline) KILL(vkDestroyImageView, VkImageView)
KILL(vkDestroySampler, VkSampler) KILL(vkDestroyBuffer, VkBuffer) KILL(vkFreeMemory, VkDeviceMemory) KILL(vkDestroyFence, VkFence)
F(VkResult, vkCreateSampler)(VkDevice, const VkSamplerCreateInfo* c, const VkAllocationCallbacks*, VkSampler* o) { *o = H<VkSampler>(); samplers[*o] = mix(mix(c->addressModeU, c->compareOp), c->borderColor); return VK_SUCCESS; }
F(VkResult, vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo* c, const VkAllocationCallbacks*, VkShaderModule* o) { *o = H<VkShaderModule>(); u64 h = 7; for (size_t i = 0; i < c->codeSize; i++) h = mix(h, ((const uint8_t*)c->pCode)[i]); modules[*o] = h; return VK_SUCCESS; }
F(VkResult, vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t n, const VkComputePipelineCreateInfo* c, const VkAllocationCallbacks*, VkPipeline* o) { for (uint32_t i = 0; i < n; i++) { o[i] = H<VkPipeline>(); pipes[o[i]] = modules.at(c[i].stage.module); } return VK_SUCCESS; }
F(VkResult, vkCreateImage)(VkDevice, const VkImageCreateInfo* c, const VkAllocationCallbacks*, VkImage* o) { *o = H<VkImage>(); Img i; i.ext = c->extent; i.fmt = c->format; i.id = (int)imgs.size(); imgs[*o] = i; return VK_SUCCESS; }
F(void, vkDestroyImage)(VkDevice, VkImage i, const VkAllocationCallbacks*) { imgs.erase(i); }
F(VkResult, vkCreateImageView)(VkDevice, const VkImageViewCreateInfo* c, const VkAllocationCallbacks*, VkImageView* o) { *o = H<VkImageView>(); views[*o] = c->image; return VK_SUCCESS; }
F(void, vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements* r) { *r = {4096, 16, 1}; }
F(void, vkGetBufferMemoryRequirements)(VkDevice, VkBuffer b, VkMemoryRequirements* r) { *r = {bufs[b].data.size(), 16, 1}; }
static std::unordered_map<VkDeviceMemory, AHardwareBuffer*> memAhb;
F(VkResult, vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks*, VkDeviceMemory* o) {
    *o = H<VkDeviceMemory>(); mems[*o].resize((size_t)a->allocationSize);
    for (auto* n = (const VkBaseInStructure*)a->pNext; n; n = n->pNext) if (n->sType == VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID) memAhb[*o] = ((const VkImportAndroidHardwareBufferInfoANDROID*)n)->buffer;
    return VK_SUCCESS; }
F(VkResult, vkBindImageMemory)(VkDevice, VkImage i, VkDeviceMemory m, VkDeviceSize) { if (memAhb.count(m)) { imgs[i].ahb = memAhb[m]; imgs[i].owned = false; } return VK_SUCCESS; }
F(VkResult, vkCreateBuffer)(VkDevice, const VkBufferCreateInfo* c, const VkAllocationCallbacks*, VkBuffer* o) { *o = H<VkBuffer>(); bufs[*o].data.resize((size_t)c->size); return VK_SUCCESS; }
F(VkResult, vkBindBufferMemory)(VkDevice, VkBuffer b, VkDeviceMemory m, VkDeviceSize) { bufMem[b] = m; return VK_SUCCESS; }
F(VkResult, vkMapMemory)(VkDevice, VkDeviceMemory m, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** p) { *p = mems[m].data(); return VK_SUCCESS; }
F(void, vkUnmapMemory)(VkDevice, VkDeviceMemory) {}
F(VkResult, vkGetAndroidHardwareBufferPropertiesANDROID)(VkDevice, const AHardwareBuffer*, VkAndroidHardwareBufferPropertiesANDROID* p) {
    p->allocationSize = 4096; p->memoryTypeBits = 1;
    for (auto* n = (VkBaseOutStructure*)p->pNext; n; n = n->pNext) if (n->sType == VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID) ((VkAndroidHardwareBufferFormatPropertiesANDROID*)n)->format = VK_FORMAT_R8G8B8A8_UNORM;
    return VK_SUCCESS; }
F(VkResult, vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo* a, VkDescriptorSet* o) { for (uint32_t i = 0; i < a->descriptorSetCount; i++) { o[i] = H<VkDescriptorSet>(); sets[o[i]]; } return VK_SUCCESS; }
F(VkResult, vkFreeDescriptorSets)(VkDevice, VkDescriptorPool, uint32_t n, const VkDescriptorSet* s) { for (uint32_t i = 0; i < n; i++) sets.erase(s[i]); return VK_SUCCESS; }
F(void, vkUpdateDescriptorSets)(VkDevice, uint32_t n, const VkWriteDescriptorSet* w, uint32_t, const VkCopyDescriptorSet*) {
    for (uint32_t i = 0; i < n; i++) { Bind b; b.type = w[i].descriptorType;
        if (w[i].pBufferInfo) for (uint8_t x : mems[bufMem[w[i].pBufferInfo->buffer]]) b.constant = mix(b.constant, x);
        else if (b.type == VK_DESCRIPTOR_TYPE_SAMPLER) b.constant = samplers[w[i].pImageInfo->sampler];
        else if (w[i].pImageInfo->imageView) b.img = &imgs.at(views.at(w[i].pImageInfo->imageView));
        sets[w[i].dstSet][w[i].dstBinding] = b; } }
F(VkResult, vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo* a, VkCommandBuffer* o) { for (uint32_t i = 0; i < a->commandBufferCount; i++) { o[i] = H<VkCommandBuffer>(); cbs[o[i]]; C.allocCb++; } return VK_SUCCESS; }
F(void, vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t n, const VkCommandBuffer* c) { for (uint32_t i = 0; i < n; i++) { if (cbs[c[i]].pending) err("command buffer freed while pending"); cbs.erase(c[i]); } }
F(VkResult, vkBeginCommandBuffer)(VkCommandBuffer c, const VkCommandBufferBeginInfo* b) { cbs[c].oneTime = b->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; C.recorded++; return VK_SUCCESS; }
F(VkResult, vkEndCommandBuffer)(VkCommandBuffer c) { cbs[c].ended = true; return VK_SUCCESS; }
F(void, vkCmdBindPipeline)(VkCommandBuffer c, VkPipelineBindPoint, VkPipeline p) { cbs[c].pipe = pipes.at(p); }
F(void, vkCmdBindDescriptorSets)(VkCommandBuffer c, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet* s, uint32_t, const uint32_t*) { cbs[c].set = s[0]; }
F(void, vkCmdDispatch)(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { auto& b = cbs[c]; Cmd m{}; m.k = Cmd::Dispatch; m.pipe = b.pipe; m.set = b.set; m.x = x; m.y = y; m.z = z; b.cmds.push_back(m); }
F(void, vkCmdPipelineBarrier)(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags, uint32_t nm, const VkMemoryBarrier* mb, uint32_t, const VkBufferMemoryBarrier*, uint32_t ni, const VkImageMemoryBarrier* ib) {
    Cmd m{}; m.k = Cmd::Barrier; m.src = s; m.dst = d; m.mem.assign(mb, mb + nm); m.imgs.assign(ib, ib + ni); cbs[c].cmds.push_back(m); }
F(void, vkCmdPipelineBarrier2)(VkCommandBuffer c, const VkDependencyInfo* d) {
    Cmd m{}; m.k = Cmd::Barrier;
    for (uint32_t i = 0; i < d->imageMemoryBarrierCount; i++) { const auto& b = d->pImageMemoryBarriers[i]; m.src |= (uint32_t)b.srcStageMask; m.dst |= (uint32_t)b.dstStageMask;
        VkImageMemoryBarrier x{}; x.srcAccessMask = (uint32_t)b.srcAccessMask; x.dstAccessMask = (uint32_t)b.dstAccessMask; x.oldLayout = b.oldLayout; x.newLayout = b.newLayout;
        x.srcQueueFamilyIndex = b.srcQueueFamilyIndex; x.dstQueueFamilyIndex = b.dstQueueFamilyIndex; x.image = b.image; m.imgs.push_back(x); }
    cbs[c].cmds.push_back(m); }
F(void, vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}
F(void, vkCmdWriteTimestamp)(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t) {}
F(void, vkCmdClearColorImage)(VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*, uint32_t, const VkImageSubresourceRange*) {}
F(void, vkCmdCopyBufferToImage)(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*) {}
F(VkResult, vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void* o, VkDeviceSize, VkQueryResultFlags) { ((u64*)o)[0] = 1000; ((u64*)o)[1] = 2000; return VK_SUCCESS; }

static u64 gOrder = 0;
static int gDropBarrier = -1, gBarrierNo = 0; // negative control: ignore the n-th batched barrier of a frame
static bool gSerialImageBarriers = false; // set for the original path: image barriers only
static void exec(Cb& cb) {
    gBarrierNo = 0;
    for (auto& m : cb.cmds) {
        if (m.k == Cmd::Barrier) {
            C.barriers++;
            if (gDropBarrier >= 0 && !m.mem.empty() && gBarrierNo++ == gDropBarrier) continue;
            const bool compSrc = m.src & (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            const bool compDst = m.dst & (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            if (compSrc && compDst) for (auto& [h, i] : imgs) i.rPending = false; // execution dependency
            for (auto& b : m.mem) if (compSrc && compDst && (b.srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) &&
                    (b.dstAccessMask & VK_ACCESS_SHADER_READ_BIT) && (b.dstAccessMask & VK_ACCESS_SHADER_WRITE_BIT))
                for (auto& [h, i] : imgs) i.wPending = false;
            for (auto& b : m.imgs) {
                Img& i = imgs.at(b.image);
                const bool acquire = b.srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL, release = b.dstQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL;
                if (acquire) { i.owned = true; if (b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED) i.layout = b.oldLayout; }
                if (b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) { if (b.newLayout != b.oldLayout) i.content() = 0xDEAD; }
                else if (b.oldLayout != i.layout) err("image " + std::to_string(i.id) + ": barrier with the wrong old layout");
                i.layout = b.newLayout;
                if (compSrc && compDst && (b.srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT)) i.wPending = false;
                // The original code marks a first write over older writes as "read -> write"; the
                // execution dependency is there but the older write is not flushed. Accept that in
                // the reference run: it is how upstream works and not what is under test.
                if (gSerialImageBarriers && compSrc && compDst) i.wPending = false;
                if (release) { if (!(b.srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) && i.wPending) err("released without flushing writes"); i.wPending = i.rPending = false; i.owned = false; }
            }
        } else {
            C.dispatches++;
            auto& set = sets.at(m.set);
            u64 h = mix(mix(mix(mix(1, m.pipe), m.x), m.y), m.z);
            for (auto& [slot, b] : set) {
                h = mix(h, slot);
                if (b.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
                    if (!b.img) { h = mix(h, 0); continue; }
                    if (b.img->wPending) err("dispatch reads image " + std::to_string(b.img->id) + " without a barrier after its write");
                    if (b.img->layout != VK_IMAGE_LAYOUT_GENERAL) err("dispatch reads an image that is not in GENERAL");
                    if (!b.img->owned) err("dispatch reads an image owned by the other device");
                    h = mix(h, b.img->content());
                } else if (b.type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) h = mix(h, b.constant);
            }
            for (auto& [slot, b] : set) if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                if (b.img->wPending || b.img->rPending) err("dispatch writes image " + std::to_string(b.img->id) + " still in use");
                if (b.img->layout != VK_IMAGE_LAYOUT_GENERAL) err("dispatch writes an image that is not in GENERAL");
                if (!b.img->owned) err("dispatch writes an image owned by the other device");
                b.img->content() = mix(mix(h, slot), (u64)b.img->ext.width << 32 | b.img->ext.height);
                b.img->wPending = true;
            }
            for (auto& [slot, b] : set) if (b.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && b.img) b.img->rPending = true;
        }
    }
}
F(VkResult, vkQueueSubmit)(VkQueue, uint32_t n, const VkSubmitInfo* s, VkFence f) {
    C.submits += n;
    for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < s[i].commandBufferCount; j++) { Cb& c = cbs.at(s[i].pCommandBuffers[j]);
        if (!c.ended) err("submitted while recording"); if (c.pending) err("command buffer resubmitted while pending");
        if (c.oneTime && c.submits) err("one-time command buffer resubmitted"); c.submits++; c.pending = true; c.fence = f; c.order = ++gOrder; exec(c); }
    if (f) { if (fences[f] != 0) err("fence submitted without reset"); fences[f] = 1; }
    return VK_SUCCESS; }
// A signalled fence also means that everything submitted before it is done.
static void done(VkFence f) { u64 upTo = f ? 0 : ~0ULL; for (auto& [h, c] : cbs) if (f && c.pending && c.fence == f) upTo = std::max(upTo, c.order);
    for (auto& [h, c] : cbs) if (c.order <= upTo) c.pending = false; }
F(VkResult, vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* o) { *o = H<VkFence>(); fences[*o] = 0; return VK_SUCCESS; }
F(VkResult, vkResetFences)(VkDevice, uint32_t, const VkFence* f) { if (fences[*f] == 1) err("pending fence reset"); fences[*f] = 0; return VK_SUCCESS; }
F(VkResult, vkWaitForFences)(VkDevice, uint32_t, const VkFence* f, VkBool32, uint64_t) { if (fences[*f] == 0) err("waiting on a fence nobody signals"); fences[*f] = 2; done(*f); return VK_SUCCESS; }
F(VkResult, vkDeviceWaitIdle)(VkDevice) { for (auto& [f, s] : fences) if (s == 1) s = 2; done(VK_NULL_HANDLE); return VK_SUCCESS; }
F(VkResult, vkImportSemaphoreFdKHR)(VkDevice, const VkImportSemaphoreFdInfoKHR*) { return VK_SUCCESS; }
F(VkResult, vkSignalSemaphore)(VkDevice, const VkSemaphoreSignalInfo*) { return VK_SUCCESS; }
F(VkResult, vkWaitSemaphores)(VkDevice, const VkSemaphoreWaitInfo*, uint64_t) { return VK_SUCCESS; }

extern "C" {
VkResult volkInitialize(void) { return VK_SUCCESS; }
void volkLoadInstance(VkInstance) {}
void volkLoadDevice(VkDevice) {}
#define D(n) PFN_##n n = m_##n;
#include "vk_functions.inc"
}

struct Result { std::vector<std::vector<u64>> frames; Counters steady; uint32_t graph = 0; int errors = 0; };
static Result run(bool perf, int gens, bool batched, float flow, VkExtent2D ext, int frames, bool wait) {
    imgs.clear(); views.clear(); sets.clear(); cbs.clear(); fences.clear(); mems.clear(); memAhb.clear(); bufMem.clear(); bufs.clear();
    gErrors = 0; gSerialImageBarriers = !batched;
    LSFG_Tuning::setBatchedDispatch(batched); LSFG_Tuning::setHighQueuePriority(false);
    auto loader = [](const std::string& n) { std::string s = n; while (s.size() % 4) s += '_'; return std::vector<uint8_t>(s.begin(), s.end()); };
    AHardwareBuffer in[2]{}; std::vector<AHardwareBuffer> out((size_t)gens); std::vector<AHardwareBuffer*> outP; for (auto& o : out) outP.push_back(&o);
    auto init = perf ? LSFG_3_1P::initialize : LSFG_3_1::initialize;
    auto create = perf ? LSFG_3_1P::createContextFromAHB : LSFG_3_1::createContextFromAHB;
    auto present = perf ? LSFG_3_1P::presentContext : LSFG_3_1::presentContext;
    auto idle = perf ? LSFG_3_1P::waitIdle : LSFG_3_1::waitIdle;
    auto fin = perf ? LSFG_3_1P::finalize : LSFG_3_1::finalize;
    init(0x100000002ULL, false, 1.0f / flow, (u64)gens, loader);
    const int id = create(&in[0], &in[1], outP, ext, VK_FORMAT_R8G8B8A8_UNORM);
    Result r;
    for (int f = 0; f < frames; f++) {
        if (f == frames - 12) C = {};
        in[f % 2].content = mix(0xABC, (u64)f);
        present(id, -1, {});
        if (wait) idle();
        std::vector<u64> v; for (auto& o : out) v.push_back(o.content); r.frames.push_back(v);
    }
    idle(); r.steady = C; r.graph = LSFG_Tuning::graphStats(); r.errors = gErrors; fin(); return r;
}

int main() {
    bool ok = true;
    for (bool perf : {true, false}) for (int gens : {1, 2, 3, 7}) for (float flow : {0.7f, 1.0f, 0.25f}) for (bool wait : {true, false}) {
        const VkExtent2D ext = flow == 1.0f ? VkExtent2D{2340, 1080} : VkExtent2D{1638, 756};
        const Result a = run(perf, gens, false, flow, ext, 40, wait), b = run(perf, gens, true, flow, ext, 40, wait);
        int diff = 0, distinct = 0;
        for (size_t f = 4; f < a.frames.size(); f++) { diff += a.frames[f] != b.frames[f]; distinct += a.frames[f] != a.frames[f - 1]; }
        const bool pass = !diff && distinct == 36 && !a.errors && !b.errors; ok = ok && pass;
        if (!wait && pass) continue;
        printf("%s x%d flow %.2f%s: %s | per frame: dispatches %llu -> %llu, barriers %llu -> %llu, submits %llu -> %llu, recordings %llu -> %.1f | errors %d/%d differing frames %d\n",
            perf ? "performance" : "quality    ", gens + 1, flow, wait ? "" : " (no wait)", pass ? "SAME" : "FAIL",
            a.steady.dispatches / 12, b.steady.dispatches / 12, a.steady.barriers / 12, b.steady.barriers / 12,
            a.steady.submits / 12, b.steady.submits / 12, a.steady.recorded / 12, b.steady.recorded / 12.0, a.errors, b.errors, diff);
    }
    // Negative control: dropping any single batched barrier must be noticed. Barrier 0 only orders the
    // frame after the previous submission, so it matters without the wait in between as well.
    int caught = 0, total = 0; gQuiet = true;
    for (gDropBarrier = 0; gDropBarrier < (int)(LSFG_Tuning::graphStats() & 0xFFFF); gDropBarrier++, total++)
        caught += run(true, 1, true, 0.7f, {1638, 756}, 14, true).errors > 0;
    gDropBarrier = -1;
    printf("negative control: %d of %d dropped barriers detected\n", caught, total); ok = ok && caught == total && total > 0;
    printf(ok ? "ALL PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}
