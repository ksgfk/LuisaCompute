#include <Resource/ExternalBuffer.h>
namespace lc::dx {
ExternalBuffer::ExternalBuffer(Device *device, ID3D12Resource *resource, D3D12_RESOURCE_STATES initState)
    : Buffer(device), resource(resource), initState(initState) {
    auto desc = resource->GetDesc();
    byteSize = desc.Width;
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> ExternalBuffer::GetColorSrvDesc(bool isRaw) const {
    return GetColorSrvDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> ExternalBuffer::GetColorUavDesc(bool isRaw) const {
    return GetColorUavDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> ExternalBuffer::GetColorSrvDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorSrvDescBase(offset, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> ExternalBuffer::GetColorUavDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorUavDescBase(offset, byteSize, isRaw);
}
}// namespace lc::dx
