#include <Resource/DefaultBuffer.h>
#include <luisa/core/logging.h>
namespace lc::dx {
DefaultBuffer::DefaultBuffer(
    Device *device,
    uint64 byteSize,
    GpuAllocator *allocator,
    D3D12_RESOURCE_STATES initState,
    bool shared_adaptor,
    char const *name)
    : Buffer(device),
      allocHandle(allocator),
      byteSize(byteSize),
      initState(initState) {
    // The logical size stays byte-exact. The last word of a structured
    // or raw descriptor must fit entirely inside the native resource.
    auto capacity = CalcAlign(std::max<uint64>(byteSize, 4u), 4u);
    LUISA_ASSERT(capacity >= byteSize, "DX buffer capacity overflow.");
    auto flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (initState == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE && device->feature_check.enhanced_barriers_supported()) {
        flag |= D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;
    }
    if (allocator) {
        ID3D12Heap *heap;
        uint64 offset;
        allocHandle.allocateHandle = allocHandle.allocator->AllocateBufferHeap(
            device, name ? name : "default buffer", capacity, D3D12_HEAP_TYPE_DEFAULT, &heap, &offset,
            shared_adaptor ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE);
        auto buffer = CD3DX12_RESOURCE_DESC::Buffer(capacity, flag);
        auto func = [&]() {
            return device->device->CreatePlacedResource(
                heap, offset,
                &buffer,
                initState,
                nullptr,
                IID_PPV_ARGS(&allocHandle.resource));
        };
        ThrowIfFailed(func());
        _is_heap_resource = true;
    } else {
        auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto buffer = CD3DX12_RESOURCE_DESC::Buffer(capacity, flag);
        auto func = [&]() {
            return device->device->CreateCommittedResource(
                &prop,
                shared_adaptor ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE,
                &buffer,
                initState,
                nullptr,
                IID_PPV_ARGS(&allocHandle.resource));
        };
        ThrowIfFailed(func());
        _is_heap_resource = false;
    }
}
DefaultBuffer::DefaultBuffer(
    Device *device,
    uint64 byteSize,
    ID3D12Resource *resource,
    D3D12_RESOURCE_STATES initState)
    : Buffer(device),
      allocHandle(nullptr),
      byteSize(byteSize),
      initState(initState) {
    allocHandle.resource = resource;
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> DefaultBuffer::GetColorSrvDesc(bool isRaw) const {
    return GetColorSrvDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> DefaultBuffer::GetColorUavDesc(bool isRaw) const {
    return GetColorUavDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> DefaultBuffer::GetColorSrvDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorSrvDescBase(offset, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> DefaultBuffer::GetColorUavDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorUavDescBase(offset, byteSize, isRaw);
}
DefaultBuffer::~DefaultBuffer() {
}
}// namespace lc::dx
