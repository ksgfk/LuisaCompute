#include <Resource/DescriptorHeap.h>
#include <luisa/core/logging.h>
namespace lc::dx {
DescriptorHeap::DescriptorHeap(
    Device *device,
    D3D12_DESCRIPTOR_HEAP_TYPE Type,
    uint32_t numDescriptors,
    bool bShaderVisible)
    : Resource(device),
      numDescriptors(numDescriptors),
      subAlloc(numDescriptors, 1) {
    allocIndex = 0;
    Desc.Type = Type;
    Desc.NumDescriptors = numDescriptors;
    Desc.Flags = (bShaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
    Desc.NodeMask = 0;
    ThrowIfFailed(device->device->CreateDescriptorHeap(
        &Desc,
        IID_PPV_ARGS(&pDH)));
    hCPUHeapStart = pDH->GetCPUDescriptorHandleForHeapStart();
    if (bShaderVisible) {
        hGPUHeapStart = pDH->GetGPUDescriptorHandleForHeapStart();
    } else {
        hGPUHeapStart.ptr = 0;
    }
    HandleIncrementSize = device->device->GetDescriptorHandleIncrementSize(Desc.Type);
}
DescriptorHeap::~DescriptorHeap() {
}
D3D12_GPU_DESCRIPTOR_HANDLE DescriptorHeap::hGPU(uint64 index) const {
    D3D12_GPU_DESCRIPTOR_HANDLE h = {hGPUHeapStart.ptr + index * HandleIncrementSize};
    return h;
}
D3D12_CPU_DESCRIPTOR_HANDLE DescriptorHeap::hCPU(uint64 index) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = {hCPUHeapStart.ptr + index * HandleIncrementSize};
    return h;
}
uint32_t DescriptorHeap::AllocateIndex() {
    std::lock_guard lck(heapMtx);
    if (freeList.empty()) {
        LUISA_ASSERT(allocIndex < (table_offsets.empty() ? numDescriptors : *table_offsets.begin()),
                     "DX descriptor heap exhausted ({} descriptors).", numDescriptors);
        auto v = allocIndex;
        allocIndex++;
        return v;
    }
    auto i = *freeList.begin();
    freeList.erase(freeList.begin());
    return i;
}
void DescriptorHeap::ReturnIndex(uint32_t v) {
    std::lock_guard lck(heapMtx);
    LUISA_ASSERT(v < allocIndex, "Returned descriptor index is outside the allocated range.");
    if (v + 1u == allocIndex) {
        --allocIndex;
        while (allocIndex && freeList.erase(allocIndex - 1u)) { --allocIndex; }
    } else {
        freeList.emplace(v);
    }
}
void DescriptorHeap::Reset() {
    std::lock_guard lck(heapMtx);
    LUISA_ASSERT(table_offsets.empty(), "Cannot reset a descriptor heap with live descriptor tables.");
    table_offsets.clear();
    freeList.clear();
    allocIndex = 0;
}
void DescriptorHeap::CreateUAV(ID3D12Resource *resource, const D3D12_UNORDERED_ACCESS_VIEW_DESC &pDesc, uint64 index) {
    device->device->CreateUnorderedAccessView(resource, nullptr, &pDesc, hCPU(index));
}
void DescriptorHeap::CreateSRV(ID3D12Resource *resource, const D3D12_SHADER_RESOURCE_VIEW_DESC &pDesc, uint64 index) {
    device->device->CreateShaderResourceView(resource, &pDesc, hCPU(index));
}
void DescriptorHeap::CreateRTV(ID3D12Resource *resource, const D3D12_RENDER_TARGET_VIEW_DESC &pDesc, uint64 index) {
    device->device->CreateRenderTargetView(resource, &pDesc, hCPU(index));
}
void DescriptorHeap::CreateDSV(ID3D12Resource *resource, const D3D12_DEPTH_STENCIL_VIEW_DESC &pDesc, uint64 index) {
    device->device->CreateDepthStencilView(resource, &pDesc, hCPU(index));
}
void DescriptorHeap::CreateSampler(D3D12_SAMPLER_DESC const &desc, uint64 index) {
    device->device->CreateSampler(&desc, hCPU(index));
}
luisa::FirstFit::Node *DescriptorHeap::SubAllocate(uint32_t size) {
    std::lock_guard lck(heapMtx);
    auto ptr = subAlloc.allocate_best_fit(size);
    if (ptr == nullptr || ptr->offset() + ptr->size() > (numDescriptors - allocIndex)) [[unlikely]] {
        if (ptr) { subAlloc.free(ptr); }
        return nullptr;
    }
    table_offsets.emplace(GetSubAllocOffset(ptr));
    return ptr;
}
void DescriptorHeap::DeAllocate(luisa::FirstFit::Node *ptr) {
    std::lock_guard lck(heapMtx);
    if (!ptr) { return; }
    table_offsets.erase(GetSubAllocOffset(ptr));
    subAlloc.free(ptr);
}
uint DescriptorHeap::GetSubAllocOffset(luisa::FirstFit::Node const *ptr) const {
    return numDescriptors - (ptr->offset() + ptr->size());
}
}// namespace lc::dx
