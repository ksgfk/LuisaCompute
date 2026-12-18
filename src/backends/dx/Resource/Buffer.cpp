#include <Resource/Buffer.h>
#include <luisa/core/logging.h>
namespace lc::dx {
BufferView::BufferView(Buffer const *buffer)
    : buffer(buffer),
      offset(0),
      byteSize(buffer ? buffer->GetByteSize() : 0) {
}
BufferView::BufferView(
    Buffer const *buffer,
    uint64 offset)
    : buffer(buffer),
      offset(offset) {
    byteSize = buffer->GetByteSize() - offset;
}
Buffer::Buffer(
    Device *device)
    : Resource(device) {
}
Buffer::~Buffer() {
    if (device) {
        device->note_resource_destroyed();
    }
}
uint64 Buffer::view_word_count(uint64 offset, uint64 size) const {
    auto capacity = GetResource()->GetDesc().Width;
    constexpr uint64 max_words = 1073741536ull;
    LUISA_ASSERT(offset % 4u == 0u && offset <= capacity && offset / 4u < max_words,
                 "Invalid DX buffer view byte offset {}.", offset);
    auto words = std::max<uint64>(1u, size / 4u + (size % 4u != 0u));
    LUISA_ASSERT(words <= (capacity - offset) / 4u, "DX buffer view requires a complete final 4-byte word. Pad the external buffer allocation (offset {}, logical bytes {}, physical capacity {}).", offset, size, capacity);
    return std::min({words, (capacity - offset) / 4u, max_words - offset / 4u});
}

D3D12_SHADER_RESOURCE_VIEW_DESC Buffer::GetColorSrvDescBase(uint64 offset, uint64 byteSize, bool isRaw) const {
    D3D12_SHADER_RESOURCE_VIEW_DESC res{};
    res.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    res.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    res.Format = isRaw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
    res.Buffer.FirstElement = offset / 4u;
    res.Buffer.NumElements = static_cast<UINT>(view_word_count(offset, byteSize));
    res.Buffer.StructureByteStride = isRaw ? 0u : 4u;
    res.Buffer.Flags = isRaw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
    return res;
}
D3D12_UNORDERED_ACCESS_VIEW_DESC Buffer::GetColorUavDescBase(uint64 offset, uint64 byteSize, bool isRaw) const {
    D3D12_UNORDERED_ACCESS_VIEW_DESC res;
    res.Format = isRaw ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
    res.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    res.Buffer.CounterOffsetInBytes = 0;
    if (isRaw) {
        LUISA_ASSUME((offset & 15) == 0);
        res.Buffer.FirstElement = offset / 4;
        res.Buffer.NumElements = static_cast<UINT>(view_word_count(offset, byteSize));
        res.Buffer.StructureByteStride = 0;
        res.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        LUISA_ASSUME((offset & 3) == 0);
        res.Buffer.FirstElement = offset / 4;
        res.Buffer.NumElements = static_cast<UINT>(view_word_count(offset, byteSize));
        res.Buffer.StructureByteStride = 4;
        res.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;
    }
    return res;
}
}// namespace lc::dx
