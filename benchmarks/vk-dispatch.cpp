// Raw Vulkan dispatch-cost probe: N tiny dispatches in one command buffer, GPU timestamps.
// Usage: vk-dispatch SHADER.spv [device_index] [local_size_x]
// Prints per-dispatch GPU time for barrier modes none / compute / full (shader+transfer, as ggml-vulkan),
// with and without rebinding descriptors and push constants before every dispatch.
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s failed: %d\n", #x, r_); std::exit(1); } } while (0)

static std::vector<char> read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: vk-dispatch shader.spv [device] [local_size]\n"); return 1; }
    const uint32_t dev_idx = argc > 2 ? std::atoi(argv[2]) : 0;
    const uint32_t n_elems = 2048;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n_pd = 0;
    vkEnumeratePhysicalDevices(inst, &n_pd, nullptr);
    std::vector<VkPhysicalDevice> pds(n_pd);
    vkEnumeratePhysicalDevices(inst, &n_pd, pds.data());
    if (dev_idx >= n_pd) { std::fprintf(stderr, "no device %u\n", dev_idx); return 1; }
    VkPhysicalDevice pd = pds[dev_idx];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < n_qf; i++) {  // prefer a compute-only queue, as ggml-vulkan does
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qf = i; break; }
    }
    if (qf == UINT32_MAX) {
        for (uint32_t i = 0; i < n_qf; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = n_elems * 4; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mt = i; break; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VkDeviceMemory mem;
    CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    CHECK(vkBindBufferMemory(dev, buf, mem, 0));

    // "ggml" mode: run ggml's scale_f32 shader (binding 0 = A, 1 = D, 128-byte push constants, 128 threads x 4 iterations)
    const bool ggml_mode = argc > 4 && std::string(argv[4]) == "ggml";
    VkDescriptorSetLayoutBinding bs[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                          {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    const uint32_t n_bind = ggml_mode ? 2 : 1;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = n_bind; dslci.pBindings = bs;
    VkDescriptorSetLayout dsl;
    CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
    const uint32_t n_sets = 1001;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * n_sets};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = n_sets; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    VkDescriptorPool dp;
    CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    std::vector<VkDescriptorSet> sets(n_sets);
    for (auto & set : sets) {
        CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
        VkDescriptorBufferInfo dbi{buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t k = 0; k < 2; k++) {
            w[k].dstSet = set; w[k].dstBinding = k; w[k].descriptorCount = 1; w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[k].pBufferInfo = &dbi;
        }
        vkUpdateDescriptorSets(dev, n_bind, w, 0, nullptr);
    }
    VkDescriptorSet ds = sets[0];

    auto code = read_file(argv[1]);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size(); smci.pCode = reinterpret_cast<const uint32_t *>(code.data());
    VkShaderModule sm;
    CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
    const uint32_t local = argc > 3 ? std::atoi(argv[3]) : 512;
    VkSpecializationMapEntry sme{0, 0, 4};
    VkSpecializationInfo si{1, &sme, 4, &local};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si};
    cpci.layout = pl;
    VkPipeline pipe;
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
    VkQueryPool qp;
    CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qf; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp;
    CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    std::printf("device=%s queue_family=%u local=%u timestamp_period_ns=%.2f\n", props.deviceName, qf, local, props.limits.timestampPeriod);
    std::printf("barrier,rebind,dispatches,gpu_us_total,gpu_us_per_dispatch\n");
    const char * modes[] = {"none", "compute", "full"};
    for (int mode = 0; mode < 3; mode++) {
        for (int rebind = 0; rebind < 3; rebind++) {
            const int n = 1000;
            double best = 1e30;
            for (int rep = 0; rep < 5; rep++) {
                vkResetCommandBuffer(cb, 0);
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(cb, &cbbi);
                vkCmdResetQueryPool(cb, qp, 0, 2);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                uint32_t pc[32] = {n_elems, 0};
                if (ggml_mode) {
                    // ne, nb03 = nb13 = 1, param1 = 1.0001; zero divisors reduce the fastdiv index math to idx
                    pc[1] = 0; pc[8] = 1; pc[16] = 1;
                    const float p1 = 1.0001f; std::memcpy(&pc[18], &p1, 4);
                }
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, ggml_mode ? 128 : 8, pc);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                for (int i = 0; i < n; i++) {
                    if (rebind) {
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                        VkDescriptorSet set_i = rebind == 2 ? sets[1 + i] : ds;
                        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set_i, 0, nullptr);
                        uint32_t big[32] = {n_elems, (uint32_t) i};
                        if (ggml_mode) {
                            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, pc);
                        } else {
                            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, rebind == 2 ? 128 : 8, rebind == 2 ? big : pc);
                        }
                    }
                    vkCmdDispatch(cb, ggml_mode ? (n_elems + 511) / 512 : (n_elems + local - 1) / local, 1, 1);
                    if (mode > 0) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                        VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                        mb.srcAccessMask = mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                        if (mode == 2) {
                            st |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                            mb.srcAccessMask = mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                        }
                        vkCmdPipelineBarrier(cb, st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    }
                }
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                vkEndCommandBuffer(cb);
                VkSubmitInfo sinfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                sinfo.commandBufferCount = 1; sinfo.pCommandBuffers = &cb;
                vkResetFences(dev, 1, &fence);
                CHECK(vkQueueSubmit(queue, 1, &sinfo, fence));
                CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                uint64_t ts[2];
                vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                const double us = (ts[1] - ts[0]) * props.limits.timestampPeriod / 1000.0;
                if (us < best) best = us;
            }
            std::printf("%s,%d,%d,%.1f,%.2f\n", modes[mode], rebind, n, best, best / n);
        }
    }
    return 0;
}
