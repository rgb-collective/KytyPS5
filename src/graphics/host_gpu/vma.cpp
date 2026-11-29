#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <mutex>
#include <chrono>
#include <cinttypes>

namespace Libs::Graphics {

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	TrimImagePool(0, std::chrono::seconds(0));
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	const auto adopt = [&] {
		image.format     = image_info.format;
		image.image_type = image_info.imageType;
		image.extent     = image_info.extent;
		image.layers     = image_info.arrayLayers;
		image.mip_levels = image_info.mipLevels;
		image.samples    = static_cast<uint32_t>(image_info.samples);
		image.usage      = image_info.usage;
		image.flags      = image_info.flags;
		image.tiling     = image_info.tiling;
		image.state      = {.layout = image_info.initialLayout};
		image.subresource_states.clear();
	};
	if (image_info.pNext == nullptr && image_info.initialLayout == vk::ImageLayout::eUndefined &&
	    image_info.sharingMode == vk::SharingMode::eExclusive) {
		std::lock_guard lock(image_pool_mutex);
		const auto pooled = std::ranges::find_if(image_pool, [&](const PooledImage& entry) {
			const auto& info = entry.info;
			return info.format == image_info.format && info.imageType == image_info.imageType &&
			       info.extent == image_info.extent && info.arrayLayers == image_info.arrayLayers &&
			       info.mipLevels == image_info.mipLevels && info.samples == image_info.samples &&
			       info.usage == image_info.usage && info.flags == image_info.flags &&
			       info.tiling == image_info.tiling;
		});
		if (pooled != image_pool.end()) {
			// Its contents are undefined, as a new image's are; the first transition discards them.
			image.image      = pooled->image;
			image.allocation = pooled->allocation;
			image_pool_bytes -= pooled->size;
			image_pool.erase(pooled);
			adopt();
			return true;
		}
	}

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

	vk::Image::CType native_image = VK_NULL_HANDLE;
	auto              result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
	                   &alloc_info, &native_image, &image.allocation, nullptr));
	if (result != vk::Result::eSuccess) {
		// Pooled images hold memory this one may need.
		TrimImagePool(0, std::chrono::seconds(0));
		result = static_cast<vk::Result>(
		    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
		                   &alloc_info, &native_image, &image.allocation, nullptr));
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}
	adopt();
	return true;
}

void GraphicContext::TrimImagePool(uint64_t max_bytes, std::chrono::seconds max_age) {
	std::lock_guard lock(image_pool_mutex);
	const auto      now = std::chrono::steady_clock::now();
	// Oldest first.
	while (!image_pool.empty() &&
	       (image_pool_bytes > max_bytes || now - image_pool.front().released > max_age)) {
		auto& entry = image_pool.front();
		vmaDestroyImage(allocator, entry.image, entry.allocation);
		image_pool_bytes -= entry.size;
		image_pool.erase(image_pool.begin());
	}
}


void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	// Large images in device memory are worth keeping: they are the ones recreated every frame
	// and the ones a full heap cannot place again.
	constexpr uint64_t           MinPooledSize = 1ull << 20;
	constexpr uint64_t           MaxPoolBytes  = 512ull << 20;
	constexpr std::chrono::seconds MaxPoolAge {4};
	VmaAllocationInfo     allocation {};
	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationInfo(allocator, image.allocation, &allocation);
	vmaGetAllocationMemoryProperties(allocator, image.allocation, &properties);
	if (allocation.size >= MinPooledSize && (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
		vk::ImageCreateInfo info {};
		info.format      = image.format;
		info.imageType   = image.image_type;
		info.extent      = image.extent;
		info.arrayLayers = image.layers;
		info.mipLevels   = image.mip_levels;
		info.samples     = static_cast<vk::SampleCountFlagBits>(image.samples);
		info.usage       = image.usage;
		info.flags       = image.flags;
		info.tiling      = image.tiling;
		{
			std::lock_guard lock(image_pool_mutex);
			image_pool.push_back({info, image.image, image.allocation, allocation.size,
			                      std::chrono::steady_clock::now()});
			image_pool_bytes += allocation.size;
		}
		TrimImagePool(MaxPoolBytes, MaxPoolAge);
	} else {
		vmaDestroyImage(allocator, image.image, image.allocation);
	}
	image.image      = nullptr;
	image.allocation = nullptr;
}

} // namespace Libs::Graphics
