#pragma once
#include <Resource/Resource.h>
#include <mutex>
#include <luisa/core/first_fit.h>
#include <set>
namespace lc::dx {

class DescriptorHeap final : public Resource {
private:
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> pDH;
    D3D12_DESCRIPTOR_HEAP_DESC Desc;
    D3D12_CPU_DESCRIPTOR_HANDLE hCPUHeapStart;
    D3D12_GPU_DESCRIPTOR_HANDLE hGPUHeapStart;
    uint HandleIncrementSize;
    uint32_t numDescriptors;
    std::set<uint32_t> freeList;
    uint32_t allocIndex;
    std::mutex heapMtx;
    luisa::FirstFit subAlloc;
    std::set<uint32_t> table_offsets;

public:

    uint64 Length() const { return numDescriptors; }
    ID3D12DescriptorHeap *GetHeap() const { return pDH.Get(); }
    D3D12_GPU_DESCRIPTOR_HANDLE hGPU(uint64 index) const;
    D3D12_CPU_DESCRIPTOR_HANDLE hCPU(uint64 index) const;

    DescriptorHeap(
        Device *pDevice,
        D3D12_DESCRIPTOR_HEAP_TYPE Type,
        uint32_t numDescriptors,
        bool bShaderVisible);
    luisa::FirstFit::Node *SubAllocate(uint32_t size);
    void DeAllocate(luisa::FirstFit::Node *ptr);
    uint GetSubAllocOffset(luisa::FirstFit::Node const *ptr) const;
    uint32_t AllocateIndex();
    void ReturnIndex(uint32_t v);
    void Reset();
    void CreateUAV(ID3D12Resource *resource, const D3D12_UNORDERED_ACCESS_VIEW_DESC &pDesc, uint64 index);
    void CreateSRV(ID3D12Resource *resource, const D3D12_SHADER_RESOURCE_VIEW_DESC &pDesc, uint64 index);
    void CreateRTV(ID3D12Resource *resource, const D3D12_RENDER_TARGET_VIEW_DESC &pDesc, uint64 index);
    void CreateDSV(ID3D12Resource *resource, const D3D12_DEPTH_STENCIL_VIEW_DESC &pDesc, uint64 index);
    void CreateSampler(D3D12_SAMPLER_DESC const &desc, uint64 index);
    ~DescriptorHeap();
    Tag get_tag() const override { return Tag::DescriptorHeap; }
};
struct DescriptorHeapView {
    DescriptorHeap const *heap;
    uint64 index;
    DescriptorHeapView(
        DescriptorHeap const *heap,
        uint64 index)
        : heap(heap),
          index(index) {}
    DescriptorHeapView(
        DescriptorHeap const *heap)
        : heap(heap),
          index(0) {}
};
}// namespace lc::dx
