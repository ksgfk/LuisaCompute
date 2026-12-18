#include "ut/ut.hpp"
#include "native_xir_raster.h"
#include "reference_image.h"
#include <luisa/core/logging.h>
#ifdef LUISA_ENABLE_GUI
#include <luisa/core/clock.h>
#include <luisa/gui/window.h>
#include <luisa/runtime/swapchain.h>
#endif

struct RasterVaryings {
    float4 position;
    float4 color;
};
LUISA_STRUCT(RasterVaryings, position, color) {};

// Both streams use two RGBA32F attributes. AppData maps them by semantic.
struct Vertex {
    float4 position;
    float4 normal;
};
struct NormalFirstVertex {
    float4 normal;
    float4 position;
};
static_assert(sizeof(Vertex) == 32u && offsetof(Vertex, position) == 0u);
static_assert(sizeof(NormalFirstVertex) == 32u && offsetof(NormalFirstVertex, position) == 16u);
LUISA_STRUCT(Vertex, position, normal) {};
LUISA_STRUCT(NormalFirstVertex, normal, position) {};

namespace {

constexpr uint width = 1024u;
constexpr uint height = 1024u;

void test_raster(Device &device, luisa::string_view backend, MemoryBinaryIO &io, const luisa::test::ImageTestOptions &opts) {
    RasterStageKernel vertex = [](Var<AppData> v, Float time) noexcept {
        Var<RasterVaryings> out;
        out.position = make_float4(v.position, 1.f);
        $if (v.vertex_id >= 3u) {
            out.position.y += sin(time) * .1f;
            out.color = make_float4(.3f, .6f, .7f, 1.f);
        }
        $else {
            out.color = make_float4(.7f, .6f, .3f, 1.f);
        };
        return out;
    };
    RasterStageKernel pixel = [](Var<RasterVaryings> v) noexcept { return v.color; };
    RasterKernel<decltype(vertex), decltype(pixel)> kernel{vertex, pixel};
    constexpr VertexAttribute position{VertexAttributeType::Position, PixelFormat::RGBA32F};
    constexpr VertexAttribute normal{VertexAttributeType::Normal, PixelFormat::RGBA32F};
    MeshFormat format_a;
    format_a.emplace_vertex_stream(std::array{position, normal});
    auto compile_a = [&] { return device.compile(kernel, format_a); };
    auto shader_a = opts.offline ? checked_compile(backend, io, false, compile_a) : compile_a();
    LUISA_ASSERT(shader_a, "Failed to compile the position-first raster pipeline.");
    auto clear = device.compile<2>([](ImageFloat image) noexcept {
        image.write(dispatch_id().xy(), make_float4(.1f));
    });
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(width, height));
    constexpr std::array vertices{
        Vertex{make_float4(-.5f, .5f, .5f, 1.f), {}},
        Vertex{make_float4(.5f, .5f, .5f, 1.f), {}},
        Vertex{make_float4(0.f, -.5f, .5f, 1.f), {}},
        Vertex{make_float4(-.7f, .5f, .2f, 1.f), {}},
        Vertex{make_float4(.5f, .2f, .8f, 1.f), {}},
        Vertex{make_float4(.2f, -.5f, .3f, 1.f), {}}};
    constexpr std::array indices{0u, 1u, 2u};
    auto buffer_a = device.create_buffer<Vertex>(vertices.size());
    auto index_buffer = device.create_buffer<uint>(indices.size());
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream << buffer_a.copy_from(luisa::span{vertices}) << index_buffer.copy_from(luisa::span{indices});
    VertexBufferView view_a{buffer_a};
    RasterState state{
        .cull_mode = CullMode::None,
        .depth_state = {.enable_depth = true, .comparison = Comparison::Less, .write = true},
        .conservative = device.query("conservative_raster") == "true"};
    auto draw = [&](auto &shader, const MeshFormat &format, VertexBufferView view,
                    ImageView<float> target, const RasterState &pipeline, float time, bool both) {
        luisa::vector<RasterMesh> meshes;
        meshes.emplace_back(std::array{view}, index_buffer, 1u, 0u);
        if (both) { meshes.emplace_back(std::array{view}, index_buffer, 1u, 1u, 3); }
        stream << clear(target).dispatch(width, height)
               << depth.clear(1.f)
               << shader(time).draw(std::move(meshes), format, Viewport{0u, 0u, width, height}, pipeline, &depth, target);
    };

    if (!opts.offline) {
#ifdef LUISA_ENABLE_GUI
        Window window{"Test raster", width, height};
        auto swapchain = device.create_swapchain(stream, SwapchainOption{
            .display = window.native_display(),
            .window = window.native_handle(),
            .size = make_uint2(width, height),
            .wants_hdr = false,
            .wants_vsync = false,
            .back_buffer_count = 2});
        auto image = device.create_image<float>(swapchain.backend_storage(), width, height, 1u, false, true);
        Clock clock;
        clock.tic();
        while (!window.should_close()) {
            draw(shader_a, format_a, view_a, image.view(), state, static_cast<float>(clock.toc() * .001), true);
            stream << swapchain.present(image);
            window.poll_events();
        }
        stream << synchronize();
#else
        LUISA_ERROR("Interactive rasterization requires GUI support. Use --offline for the integration test.");
#endif
        return;
    }

    // Render the two indexed draws into mip 1 with a matching depth attachment.
    auto image = device.create_image<float>(PixelStorage::BYTE4, width * 2u, height * 2u, 2u, false, true);
    auto mip = image.view(1u);
    luisa::vector<uint8_t> frame(mip.size_bytes());
    draw(shader_a, format_a, view_a, mip, state, 0.f, true);
    stream << mip.copy_to(luisa::span{frame}) << synchronize();
    // Check the two distinct colors away from edges, even without a reference file.
    auto red = [&](uint x, uint y) { return frame[4u * (y * width + x)]; };
    expect(red(650u, 310u) > 170u && red(650u, 310u) < 185u) << "first indexed triangle";
    expect(red(225u, 310u) > 70u && red(225u, 310u) < 85u) << "second indexed triangle with base vertex 3";
    if (opts.compare_path) {
        auto result = luisa::test::compare_with_reference_file(frame.data(), width, height, 4, *opts.compare_path);
        LUISA_INFO("Reference comparison [test_raster] {} ({})", result.passed ? "PASSED" : "FAILED", result.message);
        expect(result.passed) << result.message;
    }

    // Probe 1. Only the attribute order changes. The second layout must miss
    // the shader cache and leave the first layout available for a cache hit.
    MeshFormat format_b;
    format_b.emplace_vertex_stream(std::array{normal, position});
    auto shader_b = checked_compile(backend, io, false, [&] { return device.compile(kernel, format_b); });
    auto cached_a = checked_compile(backend, io, true, compile_a);
    if (!shader_b || !cached_a) { return; }
    std::array<NormalFirstVertex, vertices.size()> reordered{};
    for (auto i = 0u; i < vertices.size(); ++i) {
        reordered[i] = {vertices[i].normal, vertices[i].position};
    }
    auto buffer_b = device.create_buffer<NormalFirstVertex>(reordered.size());
    stream << buffer_b.copy_from(luisa::span{reordered});
    auto make_target = [&](PixelStorage storage) {
        return device.create_image<float>(storage, width, height, 1u, false, true);
    };
    auto a = make_target(PixelStorage::BYTE4);
    auto b = make_target(PixelStorage::BYTE4);
    luisa::vector<uint8_t> pixels_a(frame.size()), pixels_b(frame.size());
    draw(cached_a, format_a, view_a, a.view(), state, 0.f, false);
    draw(shader_b, format_b, VertexBufferView{buffer_b}, b.view(), state, 0.f, false);
    stream << a.copy_to(luisa::span{pixels_a}) << b.copy_to(luisa::span{pixels_b}) << synchronize();
    auto mismatches = [&](const auto &other) {
        size_t count = 0u;
        for (size_t i = 0u; i < pixels_a.size(); ++i) { count += pixels_a[i] != other[i]; }
        return count;
    };
    auto mismatch = mismatches(pixels_b);
    expect(mismatch == 0u) << "mesh format byte mismatches" << mismatch;
    expect(pixels_a[(height / 2u * width + width / 2u) * 4u] > 170u) << "mesh probe must draw the triangle";
    if (mismatch) {
        stbi_write_png("test_raster_probe_a.png", width, height, 4, pixels_a.data(), width * 4);
        stbi_write_png("test_raster_probe_b.png", width, height, 4, pixels_b.data(), width * 4);
    }

    // Probe 2. Reuse the same shader on FLOAT4. Allow one UNORM rounding step.
    auto floating = make_target(PixelStorage::FLOAT4);
    luisa::vector<float> values(frame.size());
    draw(cached_a, format_a, view_a, floating.view(), state, 0.f, false);
    stream << floating.copy_to(luisa::span{values}) << synchronize();
    size_t float_mismatch = 0u;
    for (size_t i = 0u; i < values.size(); ++i) {
        auto v = values[i];
        pixels_b[i] = std::isfinite(v) ? static_cast<uint8_t>(std::clamp(v, 0.f, 1.f) * 255.f + .5f) : 0u;
        float_mismatch += !std::isfinite(v) || std::abs(int{pixels_b[i]} - int{pixels_a[i]}) > 1;
    }
    expect(float_mismatch == 0u) << "attachment format channel mismatches" << float_mismatch;
    if (float_mismatch) {
        stbi_write_png("test_raster_probe_float.png", width, height, 4, pixels_b.data(), width * 4);
    }

    // Probe 3. Source-only blending matches opaque output. Destination-only
    // blending must leave the entire clear color intact, including covered pixels.
    state.blend_state = {true, BlendOp::Add, BlendWeight::One, BlendWeight::Zero};
    draw(cached_a, format_a, view_a, b.view(), state, 0.f, false);
    stream << b.copy_to(luisa::span{pixels_b}) << synchronize();
    auto blend_mismatch = mismatches(pixels_b);
    expect(blend_mismatch == 0u) << "source blend byte mismatches" << blend_mismatch;
    if (blend_mismatch) {
        stbi_write_png("test_raster_probe_blend.png", width, height, 4, pixels_b.data(), width * 4);
    }
    state.blend_state = {true, BlendOp::Add, BlendWeight::Zero, BlendWeight::One};
    draw(cached_a, format_a, view_a, b.view(), state, 0.f, false);
    stream << b.copy_to(luisa::span{pixels_b}) << synchronize();
    auto preserved_mismatch = std::count_if(pixels_b.begin(), pixels_b.end(), [&](uint8_t v) { return v != pixels_a.front(); });
    expect(preserved_mismatch == 0) << "destination blend byte mismatches" << preserved_mismatch;
    LUISA_INFO("Raster conservative={} mismatches mesh={} attachment={} blend={} preserve={}",
               state.conservative, mismatch, float_mismatch, blend_mismatch, preserved_mismatch);
}

}// namespace

int main(int argc, char **argv) {
    auto opts = luisa::test::ImageTestOptions::parse(argc, argv);
    MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    auto dc = luisa::test::create_device_from_ut(argc, argv, opts.offline ? &config : nullptr, validation_enabled());
    if (!dc) { return 0; }
    if (!dc->device.extension<RasterExt>()) {
        LUISA_INFO("Skipping raster test without RasterExt.");
        return 0;
    }
    "raster"_test = [&] { test_raster(dc->device, argv[1], io, opts); };
}
