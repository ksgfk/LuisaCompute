#pragma once

#include <luisa/backends/ext/raster_ext_interface.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/rhi/argument.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/runtime/raster/raster_state.h>
#include <luisa/runtime/raster/raster_shader.h>
#include <luisa/runtime/raster/depth_buffer.h>

namespace lc::validation {
class Stream;
}// namespace lc::validation

namespace luisa::compute {

// One bound vertex stream. The element stride comes from the buffer's own element
// size, and on Vulkan the stride is baked into the graphics pipeline, so every mesh
// of one draw must agree on the stream count and on each stream's stride (the backend
// asserts it).
class VertexBufferView {
    friend class lc::validation::Stream;
    uint64_t _handle{};
    uint64_t _offset{};
    uint64_t _size{};
    uint64_t _stride{};

public:
    [[nodiscard]] auto handle() const noexcept { return _handle; }
    [[nodiscard]] auto offset() const noexcept { return _offset; }
    [[nodiscard]] auto size() const noexcept { return _size; }
    [[nodiscard]] auto stride() const noexcept { return _stride; }
    template<typename T>
        requires(is_buffer_view_v<T>)
    VertexBufferView(T const &buffer_view) noexcept {
        _handle = buffer_view.handle();
        _offset = buffer_view.offset_bytes();
        _size = buffer_view.size_bytes();
        _stride = buffer_view.stride();
    }

    template<typename T>
        requires(is_buffer_v<T>)
    VertexBufferView(T const &buffer) noexcept {
        _handle = buffer.handle();
        _offset = 0;
        _size = buffer.size_bytes();
        _stride = buffer.stride();
    }
    VertexBufferView() noexcept = default;
};

// One draw: its vertex streams, its index (or vertex) range, and its instance range.
//
// DX12 and Vulkan XIR accept tightly packed uint16_t and uint index views.
// The view determines the index width, byte offset and number of indices.
// `vertex_offset` is added to each fetched index, and is simply the first
// vertex of the range when the mesh has no index buffer. `object_id` is the per-mesh
// id a shader can read - `obj_id` on the DSL path, the reserved push-constant slot on
// the native one - which is why it is per mesh and not per draw.
class RasterMesh {
    friend class lc::validation::Stream;
    luisa::fixed_vector<VertexBufferView, 4> _vertex_buffers{};
    luisa::variant<BufferView<uint>, uint, BufferView<uint16_t>> _index_buffer;
    uint _instance_count{};
    uint _base_instance{};
    uint _object_id{};
    int _vertex_offset{};
    uint64_t _counts_handle{invalid_resource_handle};
    size_t _counts_offset{};

public:
    [[nodiscard]] auto vertex_offset() const noexcept { return _vertex_offset; }

    [[nodiscard]] luisa::span<VertexBufferView const> vertex_buffers() const noexcept { return _vertex_buffers; }
    [[nodiscard]] auto const& index() const noexcept { return _index_buffer; };
    // A GPU-written uint2 supplies (vertex or index count, instance count).
    // The producer must stay within the declared mesh ranges. The mesh
    // continues to supply the vertex offset, base instance and object ID.
    void set_indirect_counts(BufferView<uint2> counts) noexcept {
        LUISA_ASSERT(counts && counts.size() == 1u && counts.stride() == sizeof(uint2),
                     "Indirect raster counts require exactly one tightly packed uint2.");
        _counts_handle = counts.handle();
        _counts_offset = counts.offset_bytes();
    }
    [[nodiscard]] bool indirect() const noexcept { return _counts_handle != invalid_resource_handle; }
    [[nodiscard]] Argument::Buffer indirect_counts() const noexcept {
        return {_counts_handle, _counts_offset, sizeof(uint2)};
    }
    [[nodiscard]] auto instance_count() const noexcept { return _instance_count; }
    [[nodiscard]] auto base_instance() const noexcept { return _base_instance; }
    [[nodiscard]] auto object_id() const noexcept { return _object_id; }
    RasterMesh(
        luisa::span<VertexBufferView const> vertex_buffers,
        BufferView<uint> index_buffer,
        uint instance_count,
        uint object_id,
        int vertex_offset = 0,
        uint base_instance = 0u) noexcept
        : RasterMesh{vertex_buffers, 0u, instance_count, object_id, vertex_offset, base_instance} {
        _index_buffer = index_buffer;
    }
    RasterMesh(
        luisa::span<VertexBufferView const> vertex_buffers,
        BufferView<uint16_t> index_buffer,
        uint instance_count,
        uint object_id,
        int vertex_offset = 0,
        uint base_instance = 0u) noexcept
        : RasterMesh{vertex_buffers, 0u, instance_count, object_id, vertex_offset, base_instance} {
        _index_buffer = index_buffer;
    }
    RasterMesh() noexcept = default;
    RasterMesh(RasterMesh &&) noexcept = default;
    RasterMesh(RasterMesh const &) noexcept = delete;
    RasterMesh &operator=(RasterMesh &&) noexcept = default;
    RasterMesh &operator=(RasterMesh const &) noexcept = delete;
    RasterMesh(
        luisa::span<VertexBufferView const> vertex_buffers,
        uint vertex_count,
        uint instance_count,
        uint object_id,
        int vertex_offset = 0,
        uint base_instance = 0u) noexcept
        : _index_buffer(vertex_count),
          _instance_count(instance_count),
          _base_instance(base_instance),
          _object_id(object_id),
          _vertex_offset(vertex_offset) {
        luisa::enlarge_by(_vertex_buffers, vertex_buffers.size());
        if (!vertex_buffers.empty()) { std::memcpy(_vertex_buffers.data(), vertex_buffers.data(), vertex_buffers.size_bytes()); }
    }
};

}// namespace luisa::compute
