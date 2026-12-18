#include "ut/ut.hpp"
#include "native_xir_raster.h"
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#if __has_include(<vulkan/vulkan_core.h>)
#include <luisa/backends/ext/vk_config_ext.h>
#endif
#include <reproc++/run.hpp>
#include <string>
#include <vector>

struct DuplicateColors {
    float4 first;
    float4 second;
};
LUISA_STRUCT(DuplicateColors, first, second) {};

struct MixedBlendTargets {
    float4 color;
    uint id;
};
LUISA_STRUCT(MixedBlendTargets, color, id) {};

namespace {

int probe(Device &device, luisa::string_view test) {
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p) noexcept { return p; };
    auto compile = [&](auto &v, auto &p) {
        return device.compile(RasterKernel<std::decay_t<decltype(v)>, std::decay_t<decltype(p)>>{v, p},
                              mesh, ShaderOption{.enable_cache = false});
    };
    auto shader = compile(vertex, fragment);
    if (!shader) { return 1; }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, 8u, 8u, 1u, false, true);
    auto second = device.create_image<float>(PixelStorage::FLOAT4, 8u, test == "extents" ? 4u : 8u, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(8u));
    auto positions = device.create_buffer<float4>(3u);
    if (test == "bindless_unaligned") {
        auto heap = device.create_bindless_array(1u);
        stream << heap.emplace_on_update(0u, positions.view().as<uint8_t>().subview(4u, 4u)).update()
               << synchronize();
        return 0;
    }
    auto narrow = device.create_buffer<float2>(3u);
    auto vb = test == "stride" ? VertexBufferView{narrow} : VertexBufferView{positions};
    luisa::vector<RasterMesh> meshes;
    auto offset = test == "negative_offset" ? -1 : (test == "vertex_bounds" ? 1 : 0);
    if (test == "index_bounds" || test == "index_stride") {
        auto bad_stride = test == "index_stride";
        auto indices = BufferView<uint16_t>{positions.native_handle(), positions.handle(),
                                            bad_stride ? 4u : 2u, bad_stride ? 0u : 46u, 3u, 24u};
        meshes.emplace_back(std::array{vb}, indices, 1u, 0u);
    } else {
        meshes.emplace_back(std::array{vb}, 3u, 1u, 0u, offset);
    }
    if (test == "legacy_indirect" || test == "native_conservative") {
        RasterState state{};
        auto counts = device.create_buffer<uint2>(1u);
        if (test == "legacy_indirect") {
            meshes.front().set_indirect_counts(counts.view());
        } else {
            state.conservative = true;
        }
        auto command = shader().draw(std::move(meshes), mesh, Viewport{0u, 0u, 8u, 8u}, state, nullptr, target);
        auto draw = static_cast<DrawRasterSceneCommand *>(command.get());
        if (test == "legacy_indirect") {
            draw->validate_legacy_raster_state();
        } else {
            draw->set_native_shader({});
        }
        return 0;
    }
    if (test == "indirect_readback") {
        auto ext = device.extension<PinnedMemoryExt>();
        if (!ext) { return 1; }
        auto readback = ext->allocate_pinned_memory<uint2>(1u, {.write_combined = false});
        meshes.front().set_indirect_counts(readback.view());
        stream << shader().draw(std::move(meshes), mesh, Viewport{0u, 0u, 8u, 8u}, RasterState{}, nullptr, target)
               << synchronize();
        return 0;
    }
    if (test == "indirect_size" || test == "indirect_bounds" || test == "indirect_capacity") {
        if (test == "indirect_capacity") {
            meshes.clear();
            meshes.emplace_back(std::array{vb}, 3u, 0u, 0u);
        }
        auto counts = BufferView<uint2>{positions.native_handle(), positions.handle(), sizeof(uint2),
                                        test == "indirect_bounds" ? 48u : 0u, test == "indirect_size" ? 2u : 1u, 6u};
        meshes.front().set_indirect_counts(counts);
    }
    if (test == "mismatch") {
        mesh = MeshFormat{};
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RG32F}});
    }
    RasterState state{};
    if (test == "wire") {
        state.topology = TopologyType::Line;
        state.fill_mode = FillMode::WireFrame;
    }
    if (test == "msaa_count") { state.sample_count = 3u; }
    if (test == "msaa_depth" || test == "msaa_integer") { state.sample_count = 4u; }
    state.conservative = test == "conservative" || test == "conservative_wire" || test == "conservative_line";
    if (test == "conservative_wire") { state.fill_mode = FillMode::WireFrame; }
    if (test == "conservative_line") { state.topology = TopologyType::Line; }
    state.depth_state.enable_depth = test == "no_depth";
    state.stencil_state.enable_stencil = test == "stencil";
    Viewport vp{0u, 0u, test == "viewport" ? 9u : 8u, 8u};
    if (test == "color_class") {
        auto integer = device.create_image<uint>(PixelStorage::INT4, 8u, 8u, 1u, false, true);
        stream << shader().draw(std::move(meshes), mesh, vp, state, nullptr, integer);
    } else if (test == "duplicate_mrt") {
        RasterStageKernel pixel = [](Float4 p) noexcept {Var<DuplicateColors> result;result.first=p;result.second=p;return result; };
        auto mrt = compile(vertex, pixel);
        stream << mrt().draw(std::move(meshes), mesh, vp, state, nullptr, target, target);
    } else if (test == "integer_blend" || test == "msaa_integer") {
        RasterStageKernel pixel = [](Float4 p) noexcept { return cast<int>(p.x); };
        auto integer = device.create_image<int>(PixelStorage::INT1, 8u, 8u, 1u, false, true);
        auto draw = compile(vertex, pixel);
        if (!draw) { return 1; }
        state.blend_state.enable_blend = test == "integer_blend";
        stream << draw().draw(std::move(meshes), mesh, vp, state, nullptr, integer) << synchronize();
    } else if (test == "mixed_blend" || test == "masked_integer_blend") {
        RasterStageKernel pixel = [](Float4 p) noexcept {
            Var<MixedBlendTargets> out;
            out.color = p;
            out.id = cast<uint>(p.x);
            return out;
        };
        auto integer = device.create_image<uint>(PixelStorage::INT1, 8u, 8u, 1u, false, true);
        auto draw = compile(vertex, pixel);
        if (!draw) { return 1; }
        state.blend_state.enable_blend = true;
        if (test == "masked_integer_blend") { state.blend_state.target_mask = 0b11u; }
        stream << draw().draw(std::move(meshes), mesh, vp, state, nullptr, target, integer) << synchronize();
    } else if (test == "depth_write") {
        RasterStageKernel write = [](Float4 xyzw, ImageFloat dst) noexcept {
            dst.write(make_uint2(xyzw.xy()), xyzw);
            return xyzw;
        };
        auto writer = compile(vertex, write);
        if (!writer) { return 1; }
        stream << writer(depth.to_img()).draw(std::move(meshes), mesh, vp, state, nullptr, target);
    } else if (test == "targets" || test == "extents") {
        stream << shader().draw(std::move(meshes), mesh, vp, state, nullptr, target, second);
    } else {
        auto dsv = test == "stencil" || test == "msaa_depth" ? &depth : nullptr;
        stream << shader().draw(std::move(meshes), mesh, vp, state, dsv, target);
    }
    stream << synchronize();
    return 0;
}

}// namespace

int main(int argc, char **argv) {
    if (argc == 4 && std::strcmp(argv[2], "--probe") == 0) {
        auto test = luisa::string_view{argv[3]};
        DeviceConfig config{};
#if __has_include(<vulkan/vulkan_core.h>)
        if (test == "conservative_disabled") {
            struct Disabled final : VulkanDeviceConfigExt {
                bool enable_conservative_rasterization() const noexcept override { return false; }
            };
            config.extension = luisa::make_unique<Disabled>();
            test = "conservative";
        }
#endif
        auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
        if (!dc) { return 1; }
        if (test == "conservative" && dc->device.query("conservative_raster") == "true") { return 1; }
        return probe(dc->device, test);
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    if (!luisa::test::backend_name_from_ut(argc, argv)) { return 0; }
    auto reject = [&](const char *name, const char *reason) {
        boost::ut::test(name) = [=] {
            auto exe = luisa::test::safe_argv0();
            std::vector<std::string> command{*exe ? exe : argv[0], argv[1], "--probe", name};
            reproc::options options{};
            options.deadline = reproc::milliseconds{45000};
            std::string output;
            auto [status, error] = reproc::run(command, options, reproc::sink::string{output}, reproc::sink::string{output});
            expect(!error && status != 0 && output.find(reason) != std::string::npos &&
                   output.find("VUID-") == std::string::npos && output.find("D3D12 ERROR") == std::string::npos)
                << name << reason << status << error.message() << output;
        };
    };
    reject("depth_write", validation_enabled() ? "can not be written by a raster shader." : "Texture not allowed for Unordered-Access.");
    reject("indirect_size", "Indirect raster counts require exactly one tightly packed uint2");
    reject("indirect_bounds", "Indirect raster count view is out of bounds");
    reject("indirect_capacity", "Indirect raster draws require nonzero mesh capacities");
    reject("msaa_count", "Raster sample count must be 1, 2, 4 or 8");
    reject("msaa_depth", "Raster MSAA requires color attachments without depth or stencil");
    reject("msaa_integer", "Raster MSAA requires floating-point or normalized color targets");
    reject("integer_blend", "Raster color target 0 does not support blending");
    reject("mixed_blend", "Raster color target 1 does not support blending");
    reject("masked_integer_blend", "Raster color target 1 does not support blending");
    if (std::strcmp(argv[1], "dx") == 0) {
        reject("indirect_readback", "Only device or upload buffers are allowed as indirect draw count sources.");
        reject("bindless_unaligned", "must be 16-byte aligned for raw SRV");
    }
    reject("wire", "Wireframe fill requires triangle topology");
    reject("conservative_wire", "Conservative rasterization requires solid triangles");
    reject("conservative_line", "Conservative rasterization requires solid triangles");
    if (std::strcmp(argv[1], "vk") == 0) {
        reject("indirect_readback", "Raster indirect counts lack VK_BUFFER_USAGE_TRANSFER_SRC_BIT.");
        reject("legacy_indirect", "Indirect draws require native XIR raster shaders.");
        reject("native_conservative", "Conservative rasterization requires native XIR raster shaders.");
#if __has_include(<vulkan/vulkan_core.h>)
        reject("conservative_disabled", "Conservative rasterization is unavailable without VK_EXT_conservative_rasterization");
#endif
    }
    {
        auto dc = luisa::test::create_device_from_ut(argc, argv, nullptr, validation_enabled());
        if (!dc) { return 1; }
        if (dc->device.query("conservative_raster") != "true") {
            reject("conservative", "Conservative rasterization is unavailable");
        }
    }
    reject("no_depth", "Depth testing requires a depth attachment");
    reject("stencil", "Stencil testing requires a stencil-bearing depth attachment");
    reject("mismatch", "Draw-time MeshFormat does not match the raster shader");
    reject("color_class", "numeric class does not match");
    reject("duplicate_mrt", "Duplicate raster color subresource");
    reject("targets", "Raster shader returns 1 color targets, draw binds 2");
    reject("viewport", "Raster viewport must be nonempty");
    reject("extents", "Raster attachments must have identical nonzero mip dimensions");
    reject("negative_offset", "Non-indexed raster draw has a negative vertex offset");
    reject("vertex_bounds", "Non-indexed raster draw exceeds vertex stream");
    reject("stride", "requires at least 16 bytes per vertex");
    reject("index_bounds", "Raster index buffer view is out of bounds or misaligned");
    reject("index_stride", "Raster index view requires tightly packed");
}
