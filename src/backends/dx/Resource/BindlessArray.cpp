#include <Resource/BindlessArray.h>
#include <Resource/TextureBase.h>
#include <Resource/Buffer.h>
#include <Resource/DescriptorHeap.h>
#include <DXRuntime/CommandBuffer.h>
#include <DXRuntime/GlobalSamplers.h>
#include <DXRuntime/CommandAllocator.h>
#include <luisa/core/logging.h>
#include "../../common/dxil/descriptor_abi.h"
#include <algorithm>

#include "../../common/bindless_update_contract.h"

namespace lc::dx {

namespace {

using DxPage = dxil::DxBindlessPage;
constexpr auto table_slots = DxPage::slots;
[[nodiscard]] constexpr size_t table_count(uint size) noexcept {
    return (size + (table_slots - 1ull)) / table_slots;
}
[[nodiscard]] constexpr size_t table_stride(BindlessSlotType type, uint size) noexcept {
    if (type != BindlessSlotType::BUFFER_ONLY) { return 1u; }
    return size >= table_slots ? DxPage::buffer_words : 1u + (size + 15ull) / 16u;
}
using Update = BindlessArrayUpdateCommand;
using Op = Update::Operation;

template<typename T>
[[nodiscard]] const auto &typed_resource(const T &mod) noexcept {
    if constexpr (std::is_same_v<T, Update::BufferModification>) {
        return mod.buffer;
    } else if constexpr (std::is_same_v<T, Update::Texture2DModification>) {
        return mod.tex2d;
    } else {
        return mod.tex3d;
    }
}

[[nodiscard]] BufferView bindless_buffer_view(
    const BindlessArrayUpdateCommand::ModifiedBuffer &modified) {
    auto buffer = reinterpret_cast<Buffer *>(modified.handle);
    LUISA_ASSERT((modified.offset_bytes & 15ull) == 0ull,
                 "DirectX bindless buffer view offset {} must be 16-byte aligned for raw SRV.",
                 modified.offset_bytes);
    LUISA_ASSERT(modified.offset_bytes <= buffer->GetByteSize(),
                 "Bindless buffer offset {} exceeds buffer size {}.",
                 modified.offset_bytes, buffer->GetByteSize());
    auto remaining_size = buffer->GetByteSize() - modified.offset_bytes;
    auto size = modified.size_bytes ==
                        BindlessArrayUpdateCommand::ModifiedBuffer::whole_buffer_size ?
                    remaining_size :
                    modified.size_bytes;
    LUISA_ASSERT(size > 0u && size <= remaining_size,
                 "Bindless buffer view [{}, {}) exceeds buffer size {}.",
                 modified.offset_bytes, modified.offset_bytes + size,
                 buffer->GetByteSize());
    LUISA_ASSERT(size <= UINT32_MAX, "DX bindless buffer view size exceeds the slot ABI.");
    return BufferView{buffer, modified.offset_bytes, size};
}

[[nodiscard]] auto bindless_srv(BufferView view) {
    auto desc = view.buffer->GetColorSrvDesc(view.offset, view.byteSize, true);
    LUISA_ASSERT(desc && desc->Buffer.NumElements * 4ull >= view.byteSize,
                 "DX bindless buffer view needs a complete final word in the native resource.");
    return *desc;
}

void create_srv(DescriptorHeap &heap, uint index, const Update::ModifiedBuffer &modified) {
    auto view = bindless_buffer_view(modified);
    heap.CreateSRV(view.buffer->GetResource(), bindless_srv(view), index);
}

void create_srv(DescriptorHeap &heap, uint index, const Update::ModifiedTexture &modified) {
    auto tex = reinterpret_cast<const TextureBase *>(modified.handle);
    heap.CreateSRV(tex->GetResource(), tex->GetColorSrvDesc(), index);
}

}// namespace

BindlessArray::BindlessArray(Device *device, uint arraySize, BindlessSlotType type)
    : Resource(device), _type{type}, _size{arraySize},
      _pending(type == BindlessSlotType::MULTIPLE ? 3ull * arraySize : 0u),
      _recorded(_pending.size(), 0ull),
      buffer(device, type == BindlessSlotType::MULTIPLE ? arraySize * sizeof(BindlessStruct) :
                 sizeof(uint) * table_count(arraySize) * table_stride(type, arraySize),
             device->default_allocator.get()) {
    LUISA_ASSERT(device->feature_check.bindless_binding_supported(), "Current device does not support bindless.");
    if (type == BindlessSlotType::MULTIPLE) {
        _mixed.resize(arraySize);
        return;
    }
    _null_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (type == BindlessSlotType::BUFFER_ONLY) {
        _null_srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        _null_srv.Format = DXGI_FORMAT_R32_TYPELESS;
        _null_srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        _null_srv.Buffer.NumElements = 1u;
    } else {
        _null_srv.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        if (type == BindlessSlotType::TEXTURE2D_ONLY) {
            _null_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            _null_srv.Texture2D.MipLevels = 1u;
        } else {
            _null_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            _null_srv.Texture3D.MipLevels = 1u;
        }
    }
    auto count = std::min(arraySize, table_slots);
    DescriptorHeap initial{device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, count, false};
    for (auto i = 0u; i < count; ++i) { initial.CreateSRV(nullptr, _null_srv, i); }
    auto empty = _allocate_table(count);
    auto heap = device->global_heap.get();
    auto base = heap->GetSubAllocOffset(empty.get());
    device->device->CopyDescriptorsSimple(count, heap->hCPU(base), initial.hCPU(0u), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto stride = table_stride(type, arraySize);
    auto pages = table_count(arraySize);
    _host_pages.resize(pages);
    _pages = std::make_shared<Table>(pages, empty);
    _words.resize(pages * stride, 0u);
    for (auto i = 0u; i < pages; ++i) { _words[i * stride] = base; }
}

BindlessArray::HostPage &BindlessArray::_host_page(size_t index) {
    auto &page = _host_pages[index / table_slots];
    if (page.pending.empty()) {
        page.pending.resize(table_slots);
        page.recorded.resize(table_slots, 0ull);
    }
    return page;
}

BindlessArray::Page BindlessArray::_allocate_table(uint count) {
    auto heap = device->global_heap.get();
    auto node = heap->SubAllocate(count);
    LUISA_ASSERT(node, "DX bindless array of {} slots could not allocate {} contiguous descriptors in a heap of {}.", _size, count, heap->Length());
    return {node, [heap](auto ptr) { heap->DeAllocate(ptr); }};
}

BufferView BindlessArray::bind_table(CommandBufferBuilder &builder) {
    if (_type == BindlessSlotType::MULTIPLE) { return BufferView{&buffer}; }
    std::lock_guard lock{mtx};
    // The allocator retires this reference only after the submission fence.
    // This includes earlier draws recorded before a fence value even exists.
    auto alloc = builder.get_cb()->get_alloc();
    alloc->execute_after_complete([table = _pages]() mutable { table.reset(); });
    if (has_stable_table()) { return BufferView{&buffer}; }
    // A read may precede the first update on several queues. Bind immutable
    // metadata for this recording without racing an initialization copy.
    auto bytes = _words.size() * sizeof(uint);
    auto upload = alloc->get_temp_upload_buffer(bytes, 16u);
    static_cast<const UploadBuffer *>(upload.buffer)->CopyData(upload.offset, {reinterpret_cast<const uint8_t *>(_words.data()), bytes});
    return upload;
}

bool BindlessArray::changes(const Update &cmd) {
    bool dirty = false;
    cmd.visit_modifications([&](auto const &mods) {
        for (auto &&mod : mods) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mod)>, Update::Modification>) {
                dirty = mod.buffer.op != Op::NONE || mod.tex2d.op != Op::NONE || mod.tex3d.op != Op::NONE;
            } else {
                dirty = typed_resource(mod).op != Op::NONE;
            }
            if (dirty) break;
        }
    });
    return dirty;
}

BindlessArray::~BindlessArray() {

    for (auto &&slot : _mixed) {
        if (slot.buffer != BindlessStruct::n_pos) { device->global_heap->ReturnIndex(slot.buffer & BindlessStruct::mask); }
        if (slot.tex2D != BindlessStruct::n_pos) { device->global_heap->ReturnIndex(slot.tex2D & BindlessStruct::mask); }
        if (slot.tex3D != BindlessStruct::n_pos) { device->global_heap->ReturnIndex(slot.tex3D & BindlessStruct::mask); }
    }
}

void BindlessArray::_track_canonical_add(uint64_t canonical, bool is_buffer) noexcept {
    auto &canon_map = is_buffer ? _canonical_buffer_map : _canonical_texture_map;
    auto ite = canon_map.emplace(canonical, 0u);
    ite.value()++;
}
void BindlessArray::_track_canonical_remove(uint64_t canonical, bool is_buffer) noexcept {
    auto &canon_map = is_buffer ? _canonical_buffer_map : _canonical_texture_map;
    if (auto ite = canon_map.find(canonical)) {
        auto &&v = ite.value();
        LUISA_ASSERT(v > 0u, "DirectX bindless canonical reference count underflow.");
        v--;
        if (v == 0u) {
            canon_map.remove(ite);
        }
    }
}
void BindlessArray::Deref(MapIndex &index) {
    if (!index) return;
    auto &entry = index.value();
    LUISA_ASSERT(entry.ref_count > 0u, "DirectX bindless resource reference count underflow.");
    entry.ref_count--;
    if (entry.ref_count == 0u) {
        auto canonical = entry.canonical;
        auto is_buffer = entry.is_buffer;
        ptrMap.remove(index);
        _track_canonical_remove(canonical, is_buffer);
    }
    index = {};
}
BindlessArray::MapIndex BindlessArray::AddIndex(size_t ptr) {
    auto ite = ptrMap.emplace(ptr, TrackedEntry{});
    auto &entry = ite.value();
    if (entry.ref_count == 0u) {
        auto resource = reinterpret_cast<Resource const *>(ptr);
        auto tag = resource->get_tag();
        auto is_buffer =
            tag == Resource::Tag::UploadBuffer ||
            tag == Resource::Tag::ReadbackBuffer ||
            tag == Resource::Tag::DefaultBuffer ||
            tag == Resource::Tag::SparseBuffer ||
            tag == Resource::Tag::ExternalBuffer;
        auto is_texture =
            tag == Resource::Tag::RenderTexture ||
            tag == Resource::Tag::SparseTexture ||
            tag == Resource::Tag::DepthBuffer ||
            tag == Resource::Tag::ExternalTexture ||
            tag == Resource::Tag::ExternalDepth;
        LUISA_ASSERT(
            is_buffer || is_texture,
            "DirectX bindless canonical tracking received an invalid resource.");
        auto native_resource = resource->GetResource();
        LUISA_ASSERT(
            native_resource != nullptr,
            "DirectX bindless resource has no underlying ID3D12Resource.");
        entry.canonical = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(native_resource));
        entry.is_buffer = is_buffer;
        _track_canonical_add(entry.canonical, entry.is_buffer);
    }
    entry.ref_count++;
    return ite;
}

template<typename T>
void BindlessArray::_bind(vstd::span<const T> mods) {
    std::lock_guard lock{mtx};
    auto track = [&](size_t index, auto &&resource) {
        LUISA_ASSERT(lc::bindless_update_detail::valid_operation(resource.op),
                     "DX bindless update contains an invalid operation value {}.", static_cast<uint32_t>(resource.op));
        if (resource.op == Op::NONE) { return; }
        auto &ref = _type == BindlessSlotType::MULTIPLE ? _pending[index] : _host_page(index).pending[index % table_slots];
        Deref(ref);
        if (resource.op == Op::EMPLACE) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(resource)>, Update::ModifiedBuffer>) {
                static_cast<void>(bindless_buffer_view(resource));
            }
            ref = AddIndex(resource.handle);
        }
    };
    for (auto &&mod : mods) {
        LUISA_ASSERT(lc::bindless_update_detail::slot_in_bounds(mod.slot, _size),
                     "DX bindless update slot {} is outside [0, {}).", mod.slot, _size);
        if constexpr (std::is_same_v<T, Update::Modification>) {
            track(3u * mod.slot, mod.buffer);
            track(3u * mod.slot + 1u, mod.tex2d);
            track(3u * mod.slot + 2u, mod.tex3d);
        } else {
            track(mod.slot, typed_resource(mod));
        }
    }
}

void BindlessArray::Bind(vstd::span<const Update::Modification> mods) {
    LUISA_ASSERT(_type == BindlessSlotType::MULTIPLE, "DX bindless modification type mismatch.");
    _bind(mods);
}

void BindlessArray::Bind(vstd::span<const Update::BufferModification> mods) {
    LUISA_ASSERT(_type == BindlessSlotType::BUFFER_ONLY, "DX bindless modification type mismatch.");
    _bind(mods);
}

void BindlessArray::Bind(vstd::span<const Update::Texture2DModification> mods) {
    LUISA_ASSERT(_type == BindlessSlotType::TEXTURE2D_ONLY, "DX bindless modification type mismatch.");
    _bind(mods);
}

void BindlessArray::Bind(vstd::span<const Update::Texture3DModification> mods) {
    LUISA_ASSERT(_type == BindlessSlotType::TEXTURE3D_ONLY, "DX bindless modification type mismatch.");
    _bind(mods);
}

void BindlessArray::_record_reference(size_t index, uint64_t handle) {
    auto &old = _type == BindlessSlotType::MULTIPLE ? _recorded[index] : _host_page(index).recorded[index % table_slots];
    if (old == handle) { return; }
    if (old) {
        auto it = _recorded_refs.find(old);
        if (--it.value().ref_count == 0u) {
            if (auto key = it.value().canonical) {
                auto ref = _recorded_textures.find(key);
                if (--ref.value() == 0u) { _recorded_textures.remove(ref); }
            }
            _recorded_refs.remove(it);
            _depth_views.remove(old);
        }
    }
    if (handle) {
        auto &entry = _recorded_refs.emplace(handle, TrackedEntry{}).value();
        if (++entry.ref_count > 1u) { old = handle; return; }
        auto resource = reinterpret_cast<Resource const *>(handle);
        auto texture = _type == BindlessSlotType::MULTIPLE ? index % 3u != 0u : _type != BindlessSlotType::BUFFER_ONLY;
        if (texture) {
            entry.canonical = reinterpret_cast<uint64_t>(resource->GetResource());
            ++_recorded_textures.emplace(entry.canonical, 0u).value();
        }
        if (resource->get_tag() == Tag::DepthBuffer || resource->get_tag() == Tag::ExternalDepth) {
            _depth_views.emplace(handle, resource);
        }
    }
    old = handle;
}

void BindlessArray::record_reads(EnhancedBarrierTracker &tracker, EnhancedBarrierTracker::Usage usage) {
    std::lock_guard lock{mtx};
    // Depth images require an explicit SRV transition even on a fresh list.
    for (auto &&entry : _depth_views) {
        tracker.Record(entry.second, EnhancedBarrierTracker::Range{}, usage);
    }
    auto &writes = tracker.WriteStateMap();
    vstd::fixed_vector<vstd::HashMap<Resource const *, size_t>::Index, 16> pending;
    for (auto iter = writes.begin(); iter != writes.end(); ++iter) {
        if (_recorded_refs.find(reinterpret_cast<uint64_t>(iter->first)) ||
            (!_recorded_textures.empty() && _recorded_textures.find(reinterpret_cast<uint64_t>(iter->first->GetResource())))) {
            pending.emplace_back(writes.get_index(iter));
        }
    }
    for (auto &&iter : pending) {
        tracker.Record(iter.key(), EnhancedBarrierTracker::Range(0, iter.value()), usage);
        writes.remove(iter);
    }
    if (has_stable_table()) { tracker.Record(BufferView(&buffer), usage); }
}

void BindlessArray::PreProcessStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker) const {
    tracker.Record(BufferView(&buffer), _type == BindlessSlotType::MULTIPLE ?
                                           EnhancedBarrierTracker::Usage::ComputeUAV :
                                           EnhancedBarrierTracker::Usage::CopyDest);
}

void BindlessArray::UpdateStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker,
    vstd::span<const Update::Modification> mods) {
    if (mods.empty()) { return; }
    std::lock_guard lock{mtx};
    struct BindlessElement {
        uint idx;
        BindlessStruct e;
    };
    static_assert(sizeof(BindlessElement) == 16u);
    auto alloc = builder.get_cb()->get_alloc();
    auto heap = device->global_heap.get();
    auto upload = alloc->get_temp_upload_buffer(sizeof(BindlessElement) * mods.size(), 16);
    auto offset = upload.offset;
    vstd::vector<uint> retired;
    auto update = [&](size_t index, uint &descriptor, auto &&resource) {
        if (resource.op == Op::NONE) { return; }
        if (descriptor != BindlessStruct::n_pos) {
            retired.emplace_back(descriptor & BindlessStruct::mask);
            descriptor = BindlessStruct::n_pos;
        }
        _record_reference(index, resource.op == Op::EMPLACE ? resource.handle : 0ull);
        if (resource.op == Op::EMPLACE) {
            descriptor = heap->AllocateIndex();
            create_srv(*heap, descriptor, resource);
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(resource)>, Update::ModifiedTexture>) {
                descriptor |= static_cast<uint>(GlobalSamplers::GetIndex(resource.sampler)) << 28u;
            } else {
                descriptor |= ((0u - static_cast<uint>(bindless_buffer_view(resource).byteSize)) & 3u) << 30u;
            }
        }
    };
    for (auto &&mod : mods) {
        auto &slot = _mixed[mod.slot];
        update(3u * mod.slot, slot.buffer, mod.buffer);
        update(3u * mod.slot + 1u, slot.tex2D, mod.tex2d);
        update(3u * mod.slot + 2u, slot.tex3D, mod.tex3d);
        BindlessElement e{static_cast<uint>(mod.slot), slot};
        static_cast<const UploadBuffer *>(upload.buffer)->CopyData(offset, {reinterpret_cast<const uint8_t *>(&e), sizeof(e)});
        offset += sizeof(e);
    }
    auto cs = device->set_bindless_kernel.get(device);
    auto count = static_cast<uint>(mods.size());
    auto cbuffer = alloc->get_temp_upload_buffer(sizeof(uint), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    static_cast<const UploadBuffer *>(cbuffer.buffer)->CopyData(
        cbuffer.offset, {reinterpret_cast<const uint8_t *>(&count), sizeof(count)});
    BindProperty properties[]{cbuffer, upload, BufferView(&buffer)};
    builder.dispatch_compute(cs, uint3(count, 1, 1), properties);
    if (!retired.empty()) {
        alloc->execute_after_complete([indices = std::move(retired), heap] {
            for (auto i : indices) { heap->ReturnIndex(i); }
        });
    }
}

template<typename T>
void BindlessArray::_UpdateStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker,
    vstd::span<const T> mods) {
    std::lock_guard lock{mtx};
    auto alloc = builder.get_cb()->get_alloc();
    auto heap = device->global_heap.get();
    if (_pages.use_count() > 1) { _pages = std::make_shared<Table>(*_pages); }
    constexpr auto buffers = std::is_same_v<T, Update::BufferModification>;
    auto stride = static_cast<uint>(table_stride(_type, _size));
    vstd::fixed_vector<uint, 32> dirty_words;
    for (auto &&mod : mods) {
        auto &&resource = typed_resource(mod);
        if (resource.op == Op::NONE) continue;
        auto index = static_cast<uint>(mod.slot);
        auto emplace = resource.op == Op::EMPLACE;
        _record_reference(index, emplace ? resource.handle : 0ull);
        auto page = index / table_slots;
        auto first = page * table_slots;
        auto &node = (*_pages)[page];
        auto word = page * stride;
        auto count = std::min(_size - first, table_slots);
        auto &staging = _host_pages[page].staging;
        if (!staging) {
            staging = luisa::make_unique<DescriptorHeap>(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, count, false);
            for (auto i = 0u; i < count; ++i) { staging->CreateSRV(nullptr, _null_srv, i); }
        }
        if (node.use_count() > 1) {
            // Earlier command lists keep their page through fence retirement.
            node = _allocate_table(count);
            _words[word] = heap->GetSubAllocOffset(node.get());
            device->device->CopyDescriptorsSimple(count, heap->hCPU(_words[word]), staging->hCPU(0u), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            dirty_words.emplace_back(word);
        }
        if (emplace) {
            create_srv(*staging, index - first, resource);
        } else {
            staging->CreateSRV(nullptr, _null_srv, index - first);
        }
        if constexpr (buffers) {
            auto pad = emplace ? (0u - static_cast<uint>(bindless_buffer_view(resource).byteSize)) & 3u : 0u;
            auto shift = (index % 16u) * 2u;
            auto offset = word + 1u + (index - first) / 16u;
            auto &bits = _words[offset];
            auto updated = (bits & ~(3u << shift)) | (pad << shift);
            if (updated != bits) {
                bits = updated;
                dirty_words.emplace_back(offset);
            }
        }
        device->device->CopyDescriptorsSimple(1u, heap->hCPU(_words[word] + index - first), staging->hCPU(index - first), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    auto upload_range = [&](uint first, uint end) {
        auto size = (end - first) * sizeof(uint);
        auto upload = alloc->get_temp_upload_buffer(size, 16);
        static_cast<const UploadBuffer *>(upload.buffer)->CopyData(upload.offset, {reinterpret_cast<const uint8_t *>(_words.data() + first), size});
        builder.copy_buffer(upload.buffer, &buffer, upload.offset, first * sizeof(uint), size);
    };
    if (!_published) {
        upload_range(0u, static_cast<uint>(_words.size()));
        _published = true;
    } else {
        std::sort(dirty_words.begin(), dirty_words.end());
        for (size_t i = 0u; i < dirty_words.size();) {
            auto first = dirty_words[i++];
            auto last = first;
            while (i < dirty_words.size() && dirty_words[i] <= last + 1u) { last = dirty_words[i++]; }
            upload_range(first, last + 1u);
        }
    }
}

void BindlessArray::UpdateStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker,
    vstd::span<const BindlessArrayUpdateCommand::Texture2DModification> mods) {
    _UpdateStates<BindlessArrayUpdateCommand::Texture2DModification>(builder, tracker, mods);
}
void BindlessArray::UpdateStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker,
    vstd::span<const BindlessArrayUpdateCommand::Texture3DModification> mods) {
    _UpdateStates<BindlessArrayUpdateCommand::Texture3DModification>(builder, tracker, mods);
}
void BindlessArray::UpdateStates(
    CommandBufferBuilder &builder,
    EnhancedBarrierTracker &tracker,
    vstd::span<const BindlessArrayUpdateCommand::BufferModification> mods) {
    _UpdateStates<BindlessArrayUpdateCommand::BufferModification>(builder, tracker, mods);
}
}// namespace lc::dx
