#pragma once

#include "raster_plan.h"
#include "../raster_pipeline_state.h"
#include <algorithm>
#include <luisa/backends/ext/raster_cmd.h>
#include <luisa/core/logging.h>

namespace lc::raster {

[[nodiscard]] inline bool read_only_depth(const RasterState &state) noexcept {
    if (state.depth_state.enable_depth && state.depth_state.write) { return false; }
    auto &s = state.stencil_state;
    auto keep = [](const StencilFaceOp &face) noexcept {
        return face.stencil_fail_op == StencilOp::Keep && face.depth_fail_op == StencilOp::Keep &&
               face.pass_op == StencilOp::Keep;
    };
    return !s.enable_stencil || !s.write_mask || (keep(s.front_face_op) && keep(s.back_face_op));
}

// Only attachment writes are ordered by rasterization. Printer output,
// indirect-buffer initialization and arbitrary shader writes need barriers.
template<typename Arguments>
[[nodiscard]] inline bool read_only_arguments(Arguments arguments) noexcept {
    for (auto &arg : arguments) {
        if (arg.tag == Type::Tag::CUSTOM ||
            (luisa::to_underlying(arg.var_usage) & luisa::to_underlying(Usage::WRITE))) { return false; }
    }
    return true;
}

[[nodiscard]] inline const DrawRasterSceneCommand *as_draw(const Command &cmd) noexcept {
    if (cmd.tag() != Command::Tag::ECustomCommand ||
        static_cast<const CustomCommand &>(cmd).custom_cmd_uuid() != luisa::to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE)) {
        return nullptr;
    }
    auto draw = static_cast<const DrawRasterSceneCommand *>(&cmd);
    return draw->is_native_shader() ? nullptr : draw;
}

// A sampled view can reach any mip from its base. Bindless membership
// must be checked against the encoded table, not a future pending update.
template<typename Captures, typename Overlaps>
[[nodiscard]] inline bool reads_attachment(const DrawRasterSceneCommand &draw, Captures captures,
                                           Argument::Texture target, Overlaps overlaps) noexcept {
    auto reads = [&](const Argument &arg) noexcept {
        return ((arg.tag == Argument::Tag::TEXTURE && arg.texture.level <= target.level) ||
                arg.tag == Argument::Tag::BINDLESS_ARRAY) && overlaps(arg, target.handle);
    };
    return std::ranges::any_of(captures, reads) || std::ranges::any_of(draw.arguments(), reads);
}

template<typename Captures, typename Overlaps>
[[nodiscard]] inline bool attachment_feedback(const DrawRasterSceneCommand &draw, Captures captures, Overlaps overlaps) noexcept {
    for (auto target : draw.rtv_texs()) {
        if (reads_attachment(draw, captures, target, overlaps)) { return true; }
    }
    return draw.dsv_tex().handle != invalid_resource_handle && !read_only_depth(draw.raster_state()) &&
           reads_attachment(draw, captures, draw.dsv_tex(), overlaps);
}

[[nodiscard]] inline const DrawRasterSceneCommand *continuation(
    const DrawRasterSceneCommand &first, const Command &next) noexcept {
    auto draw = as_draw(next);
    auto same = [](Argument::Texture a, Argument::Texture b) noexcept {
        return a.handle == b.handle && a.level == b.level;
    };
    // Multisample scenes clear and resolve independently, even if consecutive
    // commands share a shader and the same single-sampled destination.
    // Indirect argument copies must execute outside any open render pass.
    if (!draw || first.has_indirect() || draw->has_indirect() ||
        first.raster_state().sample_count != 1u || draw->raster_state().sample_count != 1u ||
        draw->handle() != first.handle() || !same(draw->dsv_tex(), first.dsv_tex()) ||
        (first.dsv_tex().handle != invalid_resource_handle &&
         read_only_depth(first.raster_state()) != read_only_depth(draw->raster_state())) ||
        !std::ranges::equal(draw->rtv_texs(), first.rtv_texs(), same)) { return nullptr; }
    return draw;
}

// A merged run has the same shader, captures and attachments. Only a caller
// rebinding the upload separately may ignore the values of uniform arguments.
[[nodiscard]] inline bool same_resources(const DrawRasterSceneCommand &a, const DrawRasterSceneCommand &b,
                                         bool rebind_uniforms = false) noexcept {
    auto lhs = a.arguments();
    auto rhs = b.arguments();
    if (lhs.size() != rhs.size()) { return false; }
    for (auto i = 0u; i < lhs.size(); ++i) {
        auto &x = lhs[i];
        auto &y = rhs[i];
        if (x.tag != y.tag) { return false; }
        switch (x.tag) {
            case Argument::Tag::BUFFER:
                if (x.buffer.handle != y.buffer.handle || x.buffer.offset != y.buffer.offset ||
                    x.buffer.size != y.buffer.size) { return false; }
                break;
            case Argument::Tag::TEXTURE:
                if (x.texture.handle != y.texture.handle || x.texture.level != y.texture.level) { return false; }
                break;
            case Argument::Tag::BINDLESS_ARRAY:
                if (x.bindless_array.handle != y.bindless_array.handle) { return false; }
                break;
            case Argument::Tag::ACCEL:
                if (x.accel.handle != y.accel.handle) { return false; }
                break;
            case Argument::Tag::UNIFORM:
                if (!rebind_uniforms || x.uniform.size != y.uniform.size ||
                    x.uniform.alignment != y.uniform.alignment) { return false; }
                break;
        }
    }
    return true;
}

// Index width is draw state. The same pipeline can consume both widths.
struct DrawRange {
    uint32_t count{};
    uint64_t handle{invalid_resource_handle};
    uint64_t offset{};
    IndexFormat format{IndexFormat::UInt32};
    [[nodiscard]] bool indexed() const noexcept { return handle != invalid_resource_handle; }
    [[nodiscard]] uint64_t width() const noexcept { return format == IndexFormat::UInt16 ? 2u : 4u; }
    [[nodiscard]] uint64_t size_bytes() const noexcept { return count * width(); }
};

[[nodiscard]] inline DrawRange draw_range(const RasterMesh &mesh) noexcept {
    return luisa::visit([]<typename T>(const T &index) noexcept -> DrawRange {
        if constexpr (std::is_same_v<T, uint32_t>) {
            return {.count = index};
        } else {
            using Element = buffer_element_t<T>;
            LUISA_ASSERT(index && index.stride() == sizeof(Element) && index.size() <= UINT32_MAX,
                         "Raster index view requires tightly packed 16-bit or 32-bit indices and a valid count.");
            return {static_cast<uint32_t>(index.size()), index.handle(), index.offset_bytes(),
                    sizeof(Element) == 2u ? IndexFormat::UInt16 : IndexFormat::UInt32};
        }
    }, mesh.index());
}

// Draw and DrawIndexed share the two count words on DX12 and Vulkan.
// Copy those from the GPU and append the mesh offsets verbatim. Keeping the
// offsets in the mesh also keeps the draw constants in sync with the IA.
inline constexpr size_t indirect_stride = 5u * sizeof(uint32_t);

[[nodiscard]] inline std::array<uint32_t, 3u> indirect_offsets(const RasterMesh &mesh) noexcept {
    auto vertex = static_cast<uint32_t>(mesh.vertex_offset());
    if (draw_range(mesh).indexed()) { return {0u, vertex, mesh.base_instance()}; }
    return {vertex, mesh.base_instance(), 0u};
}

[[nodiscard]] inline bool has_primitives(const DrawRasterSceneCommand &draw) noexcept {
    for (auto &mesh : draw.scene()) {
        if (mesh.instance_count() && draw_range(mesh).count) { return true; }
    }
    return false;
}

struct Attachments {
    uint32_t width{};
    uint32_t height{};
    DepthFormat depth{DepthFormat::None};

    void add(uint32_t w, uint32_t h) noexcept {
        LUISA_ASSERT(w && h && (!width || (width == w && height == h)),
                     "Raster attachments must have identical nonzero mip dimensions.");
        width = w;
        height = h;
    }

    // Only selected targets require a blendable format. Check them on a
    // pipeline cache miss, after masking off unbound slots.
    static void validate_blend(uint8_t active_mask, auto &&blendable) noexcept {
        for (auto i = 0u; active_mask; ++i, active_mask >>= 1u) {
            if (!(active_mask & 1u)) { continue; }
            LUISA_ASSERT(blendable(i), "Raster color target {} does not support blending.", i);
        }
    }

    static void validate_color(const Interface &layout, uint32_t index, PixelFormat format) noexcept {
        if (index >= layout.color_count) { return; }// Attachment count is diagnosed by validate().
        LUISA_ASSERT(layout.colors[index] == color_class(format_element(format)), "Raster color output {} numeric class does not match the attachment format.", index);
    }
    // The portable color resolve is an average. Reject integer attachments
    // rather than selecting a sample on one backend.
    static void validate_resolve(PixelFormat format) noexcept {
        switch (format) {
            case PixelFormat::R8UNorm: case PixelFormat::RG8UNorm: case PixelFormat::RGBA8UNorm:
            case PixelFormat::R16UNorm: case PixelFormat::RG16UNorm: case PixelFormat::RGBA16UNorm:
            case PixelFormat::R16F: case PixelFormat::RG16F: case PixelFormat::RGBA16F:
            case PixelFormat::R32F: case PixelFormat::RG32F: case PixelFormat::RGBA32F:
            case PixelFormat::R10G10B10A2UNorm: case PixelFormat::R11G11B10F:
            case PixelFormat::RGBA8SRGB: return;
            default: LUISA_ERROR("Raster MSAA requires floating-point or normalized color targets.");
        }
    }

    void validate(const Interface &layout, const DrawRasterSceneCommand &draw) const noexcept {
        LUISA_ASSERT(!draw.is_native_shader(), "Expected an XIR raster draw.");
        LUISA_ASSERT(layout.mesh.matches(draw.mesh_format()), "Draw-time MeshFormat does not match the raster shader.");
        LUISA_ASSERT(draw.rtv_texs().size() == layout.color_count,
                     "Raster shader returns {} color targets, draw binds {}.",
                     layout.color_count, draw.rtv_texs().size());
        LUISA_ASSERT(layout.color_count || depth != DepthFormat::None,
                     "A raster draw without color outputs requires a depth/stencil attachment.");
        auto &state = draw.raster_state();
        if (auto samples = state.sample_count; samples != 1u) {
            LUISA_ASSERT(samples == 2u || samples == 4u || samples == 8u,
                         "Raster sample count must be 1, 2, 4 or 8.");
            LUISA_ASSERT(depth == DepthFormat::None && layout.depth == Depth::none && layout.color_count,
                         "Raster MSAA requires color attachments without depth or stencil.");
        }
        auto triangles = state.topology == TopologyType::Triangle;
        LUISA_ASSERT(triangles || state.fill_mode == FillMode::Solid,
                     "Wireframe fill requires triangle topology.");
        LUISA_ASSERT(!state.conservative || (triangles && state.fill_mode == FillMode::Solid),
                     "Conservative rasterization requires solid triangles.");
        LUISA_ASSERT(!state.depth_state.enable_depth || depth != DepthFormat::None,
                     "Depth testing requires a depth attachment.");
        LUISA_ASSERT(!state.stencil_state.enable_stencil ||
                         depth == DepthFormat::D24S8 || depth == DepthFormat::D32S8A24,
                     "Stencil testing requires a stencil-bearing depth attachment.");
        auto v = draw.viewport();
        LUISA_ASSERT(width && height, "Raster draw has no render target.");
        LUISA_ASSERT(v.size.x && v.size.y && v.start.x < width && v.start.y < height &&
                         v.size.x <= width - v.start.x && v.size.y <= height - v.start.y,
                     "Raster viewport must be nonempty and inside the render target.");
    }
};

template<typename BufferSize>
inline void validate_mesh(const MeshLayout &layout, const RasterMesh &mesh, BufferSize &&buffer_size) noexcept {
    auto streams = mesh.vertex_buffers();
    LUISA_ASSERT(streams.size() == layout.stream_count, "Raster vertex stream count mismatch.");
    for (auto input : layout.inputs()) {
        auto &stream = streams[input.stream];
        auto align = input.alignment();
        LUISA_ASSERT(stream.offset() % align == 0u && stream.stride() % align == 0u,
                     "Raster vertex stream {} offset and stride must be aligned to {} bytes.", input.stream, align);
    }
    auto range = draw_range(mesh);
    if (mesh.indirect()) {
        auto counts = mesh.indirect_counts();
        auto bytes = buffer_size(counts.handle);
        LUISA_ASSERT(counts.offset <= bytes && counts.size <= bytes - counts.offset,
                     "Indirect raster count view is out of bounds.");
        LUISA_ASSERT(range.count && mesh.instance_count(), "Indirect raster draws require nonzero mesh capacities.");
    }
    if (!range.indexed()) {
        LUISA_ASSERT(mesh.vertex_offset() >= 0, "Non-indexed raster draw has a negative vertex offset.");
    } else {
        auto size = buffer_size(range.handle);
        LUISA_ASSERT(range.offset <= size && range.size_bytes() <= size - range.offset &&
                         range.offset % range.width() == 0u,
                     "Raster index buffer view is out of bounds or misaligned.");
    }
    for (auto i = 0u; i < streams.size(); ++i) {
        auto &view = streams[i];
        auto required = layout.strides[i];
        LUISA_ASSERT(view.stride() >= required && view.size() >= required,
                     "Raster vertex stream {} requires at least {} bytes per vertex.", i, required);
        auto size = buffer_size(view.handle());
        LUISA_ASSERT(view.offset() <= size && view.size() <= size - view.offset(),
                     "Raster vertex buffer view {} is out of bounds.", i);
        if (!range.indexed() && range.count) {
            auto available = (view.size() - required) / view.stride() + 1u;
            auto first = static_cast<uint32_t>(mesh.vertex_offset());
            LUISA_ASSERT(first < available && range.count <= available - first,
                         "Non-indexed raster draw exceeds vertex stream {}.", i);
        }
    }
}

}// namespace lc::raster
