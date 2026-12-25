// SPDX-License-Identifier: GPL-3.0-only
// Android host for the LSFG4-VK runtime: own Vulkan device, AHardwareBuffer imports, one
// command buffer in flight.
#define VK_USE_PLATFORM_ANDROID_KHR
#include "lsfg4_android.h"
#include <ff4/session.hpp>
#include <vulkan/vulkan_android.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " VkResult " + std::to_string(int(r)));
}
struct Buffer {
    VkImage image{};
    VkDeviceMemory memory{};
};
} // namespace

struct Lsfg4Engine {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family = 0;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID ahbProps{};
    Buffer in[2], out[3];
    uint32_t outCount = 0;
    std::unique_ptr<ff4::Session> session;
    uint32_t bank = 0;
    bool seeded = false;
    bool pending = false;
    std::string info;

    ~Lsfg4Engine() {
        if (device) vkDeviceWaitIdle(device);
        session.reset();
        auto drop = [&](Buffer &b) {
            if (b.image) vkDestroyImage(device, b.image, nullptr);
            if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        };
        for (auto &b : in) drop(b);
        for (auto &b : out) drop(b);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void createDevice(bool &fp16) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "lsfg-android";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ii.pApplicationInfo = &app;
        check(vkCreateInstance(&ii, nullptr, &instance), "vkCreateInstance");
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "enumerate GPUs");
        std::vector<VkPhysicalDevice> gpus(n);
        check(vkEnumeratePhysicalDevices(instance, &n, gpus.data()), "enumerate GPUs");
        for (auto g : gpus)
            if (ff4::supports(g)) {
                physical = g;
                break;
            }
        if (!physical) throw std::runtime_error("GPU lacks the Vulkan features LSFG 4 needs");
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        const bool api12 = props.apiVersion >= VK_API_VERSION_1_2;
        fp16 = fp16 && ff4::supportsMixedPrecision(physical);

        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> fams(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, fams.data());
        family = n;
        for (uint32_t i = 0; i < n; ++i)
            if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                family = i;
                break;
            }
        if (family == n) throw std::runtime_error("no compute queue");

        std::vector<const char *> ext{VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
                                      VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME};
        if (!api12) ext.insert(ext.end(), std::begin(ff4::extensions11), std::end(ff4::extensions11));
        VkPhysicalDeviceVulkanMemoryModelFeatures vmm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
        vmm.vulkanMemoryModel = VK_TRUE;
        VkPhysicalDeviceShaderFloat16Int8Features half{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        half.shaderFloat16 = VK_TRUE;
        if (fp16) vmm.pNext = &half;
        VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &vmm};
        feats.features.robustBufferAccess = VK_TRUE;
        feats.features.shaderStorageImageExtendedFormats = VK_TRUE;
        feats.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats};
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(ext.size());
        di.ppEnabledExtensionNames = ext.data();
        check(vkCreateDevice(physical, &di, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        ahbProps = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
            vkGetDeviceProcAddr(device, "vkGetAndroidHardwareBufferPropertiesANDROID"));
        if (!ahbProps) throw std::runtime_error("AHardwareBuffer import unavailable");

        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pi, nullptr, &pool), "command pool");
        VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ci.commandPool = pool;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &ci, &cmd), "command buffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fi, nullptr, &fence), "fence");
    }

    void import(AHardwareBuffer *ahb, uint32_t w, uint32_t h, Buffer &b) {
        VkAndroidHardwareBufferPropertiesANDROID p{
            VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
        check(ahbProps(device, ahb, &p), "AHB properties");
        VkExternalMemoryImageCreateInfo ei{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        ei.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ei};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {w, h, 1};
        ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        check(vkCreateImage(device, &ii, nullptr, &b.image), "import image");
        if (!p.memoryTypeBits) throw std::runtime_error("AHB has no memory type");
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        ded.image = b.image;
        VkImportAndroidHardwareBufferInfoANDROID imp{
            VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, &ded, ahb};
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        ai.allocationSize = p.allocationSize;
        ai.memoryTypeIndex = uint32_t(__builtin_ctz(p.memoryTypeBits));
        check(vkAllocateMemory(device, &ai, nullptr, &b.memory), "import memory");
        check(vkBindImageMemory(device, b.image, b.memory, 0), "bind import");
    }

    VkImageMemoryBarrier barrier(const Buffer &b, VkImageLayout from, uint32_t srcFam, uint32_t dstFam,
                                 VkAccessFlags src, VkAccessFlags dst) const {
        VkImageMemoryBarrier m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        m.srcAccessMask = src;
        m.dstAccessMask = dst;
        m.oldLayout = from;
        m.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        m.srcQueueFamilyIndex = srcFam;
        m.dstQueueFamilyIndex = dstFam;
        m.image = b.image;
        m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return m;
    }

    int submit(int slot) {
        if (pending || slot < 0 || slot > 1) return VK_ERROR_UNKNOWN;
        VkResult r = vkResetCommandBuffer(cmd, 0);
        if (r != VK_SUCCESS) return r;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if ((r = vkBeginCommandBuffer(cmd, &bi)) != VK_SUCCESS) return r;

        VkImageMemoryBarrier acq[4];
        uint32_t n = 0;
        acq[n++] = barrier(in[slot], VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_EXTERNAL, family, 0,
                           VK_ACCESS_SHADER_READ_BIT);
        // Outputs are fully rewritten, so their old contents can be discarded.
        for (uint32_t i = 0; i < outCount; ++i)
            acq[n++] = barrier(out[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_QUEUE_FAMILY_IGNORED,
                               VK_QUEUE_FAMILY_IGNORED, 0, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, n, acq);
        if (!seeded) {
            // First frame: seed the history and interpolate the frame with itself, so the outputs
            // hold a real picture instead of garbage.
            session->record(cmd, bank, ff4::Step::seed, slot == 1);
            bank ^= 1;
        }
        session->record(cmd, bank, ff4::Step::interpolate, slot == 1);

        VkImageMemoryBarrier rel[4];
        n = 0;
        rel[n++] = barrier(in[slot], VK_IMAGE_LAYOUT_GENERAL, family, VK_QUEUE_FAMILY_EXTERNAL,
                           VK_ACCESS_SHADER_READ_BIT, 0);
        for (uint32_t i = 0; i < outCount; ++i)
            rel[n++] = barrier(out[i], VK_IMAGE_LAYOUT_GENERAL, family, VK_QUEUE_FAMILY_EXTERNAL,
                               VK_ACCESS_SHADER_WRITE_BIT, 0);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, n, rel);
        if ((r = vkEndCommandBuffer(cmd)) != VK_SUCCESS) return r;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if ((r = vkQueueSubmit(queue, 1, &si, fence)) != VK_SUCCESS) return r;
        pending = true;
        seeded = true;
        bank ^= 1;
        return 0;
    }

    int wait() {
        if (!pending) return 0;
        VkResult r = vkWaitForFences(device, 1, &fence, VK_TRUE, 2'000'000'000ull);
        if (r != VK_SUCCESS) return r;
        pending = false;
        return vkResetFences(device, 1, &fence);
    }
};

#define LSFG4_API extern "C" __attribute__((visibility("default")))

LSFG4_API Lsfg4Engine *lsfg4_create(const uint8_t *pack, size_t packSize, AHardwareBuffer *in0,
                                    AHardwareBuffer *in1, AHardwareBuffer *const *outputs,
                                    uint32_t outputCount, uint32_t width, uint32_t height, float flowScale,
                                    int fp16, char *err, size_t errSize) {
    try {
        if (!pack || !in0 || !in1 || !outputs || outputCount < 1 || outputCount > 3)
            throw std::invalid_argument("unsupported multiplier or missing buffers");
        auto e = std::make_unique<Lsfg4Engine>();
        bool half = fp16 != 0;
        e->createDevice(half);
        e->import(in0, width, height, e->in[0]);
        e->import(in1, width, height, e->in[1]);
        ff4::Images images{e->in[0].image, e->in[1].image, {}};
        e->outCount = outputCount;
        for (uint32_t i = 0; i < outputCount; ++i) {
            e->import(outputs[i], width, height, e->out[i]);
            images.outputs.push_back(e->out[i].image);
        }
        ff4::Device d{e->physical, e->device};
        d.probeQueue = e->queue;
        d.probeFamily = e->family;
        d.mixedWeightDots = half;
        const std::vector<uint8_t> bytes(pack, pack + packSize);
        e->session = std::make_unique<ff4::Session>(
            d, ff4::Config{{width, height}, flowScale, outputCount + 1}, images, bytes);
        e->info = std::string(half ? "mixed FP16" : "FP32") + ", " +
                  (e->session->usesTiledPyramid() ? "tiled" : "original") + " first pass, " +
                  std::to_string(e->session->allocatedBytes() >> 20) + " MiB";
        return e.release();
    } catch (const std::exception &ex) {
        if (err && errSize) std::snprintf(err, errSize, "%s", ex.what());
    } catch (...) {
        // The DXBC translator throws its own type that is not a std::exception.
        if (err && errSize) std::snprintf(err, errSize, "shader translation or setup failed");
    }
    return nullptr;
}
LSFG4_API int lsfg4_submit(Lsfg4Engine *e, int inputSlot) {
    try {
        return e ? e->submit(inputSlot) : VK_ERROR_UNKNOWN;
    } catch (...) {
        return VK_ERROR_UNKNOWN;
    }
}
LSFG4_API int lsfg4_wait(Lsfg4Engine *e) { return e ? e->wait() : 0; }
LSFG4_API const char *lsfg4_info(const Lsfg4Engine *e) { return e ? e->info.c_str() : ""; }
LSFG4_API void lsfg4_destroy(Lsfg4Engine *e) { delete e; }
