// Mirror ImGuiWindow's vertex layout, projection and pixel clipping without a swapchain.
#include "ut/ut.hpp"
#include "native_xir_raster.h"
#include <luisa/core/logging.h>

struct alignas(16u) GUIMeshVertex {
    float4 position;
    float4 normal;
    float4 tangent;
    float4 color;
#ifdef LUISA_ENABLE_XIR
    LUISA_RASTER_VERTEX_INPUT(Position, Normal, Tangent, Color)
#endif
};
static_assert(sizeof(GUIMeshVertex) == 64u);

struct GUIVarying {
    float4 position;
    float2 uv;
    float4 color;
    float2 clip_min;
    float2 clip_max;
    float tex_id;
    float2 screen;
};

LUISA_STRUCT(GUIMeshVertex, position, normal, tangent, color) {};
LUISA_STRUCT(GUIVarying, position, uv, color, clip_min, clip_max, tex_id, screen) {};

template<typename Vertex>
static void test_imgui_raster(Device &device, const char *name) {
    constexpr uint w = 64u, h = 64u;

    MeshFormat mf;
    const VertexAttribute attrs[]{
        {VertexAttributeType::Position, PixelFormat::RGBA32F},
        {VertexAttributeType::Normal, PixelFormat::RGBA32F},
        {VertexAttributeType::Tangent, PixelFormat::RGBA32F},
        {VertexAttributeType::Color, PixelFormat::RGBA32F},
    };
    mf.emplace_vertex_stream(attrs);

    RasterStageKernel vert = [](Var<Vertex> v, Float2 fb_size, Float y_flip) noexcept {
        Var<GUIVarying> o;
        auto p = v.position.xy();
        auto ndc_x = p.x / fb_size.x * 2.f - 1.f;
        auto ndc_y = y_flip * (1.f - p.y / fb_size.y * 2.f);
        o.position = make_float4(ndc_x, ndc_y, 0.f, 1.f);
        o.uv = v.tangent.xy();
        o.color = v.color;
        o.clip_min = v.normal.xy();
        o.clip_max = make_float2(v.normal.z, v.position.z);
        o.tex_id = v.tangent.z;
        o.screen = p;
        return o;
    };
    RasterStageKernel pixel = [](Var<GUIVarying> i, BindlessVar texture_array) noexcept {
        $if (any(i.screen < i.clip_min - .5f) | any(i.screen > i.clip_max - .5f)) {
            raster_discard();
        };
        auto c = i.color;
        auto tex_id = i.tex_id.cast<uint>();
        $if(tex_id != 0u) {
            c *= texture_array->tex2d(tex_id).sample(i.uv);
        };
        return make_float4(c.xyz() * c.w, c.w);
    };
    RasterKernel<decltype(vert), decltype(pixel)> kernel{vert, pixel};
    auto jit = device.query("dsl_raster_jit") == "true";
    auto shader = [&] {
        if (jit) { return device.compile(kernel, mf); }
        device.compile_to(kernel, mf, name);
        return device.load_raster_shader<float2, float, BindlessArray>(name);
    }();
    expect(static_cast<bool>(shader)) << "raster shader compiled";
    if (!shader) { return; }

    // The triangle covers all three probe pixels before clipping to 16x16.
    auto vb = device.create_buffer<GUIMeshVertex>(3);
    auto mkv = [](float x, float y) {
        auto v = GUIMeshVertex{};
        v.position = make_float4(x, y, 16.f, 0.f);
        v.normal = make_float4(0.f, 0.f, 16.f, 0.f);// clip top-left 16x16
        v.tangent = make_float4(0.f, 0.f, 0.f, 0.f); // uv 0, tex_id 0
        v.color = make_float4(1.f, 0.f, 0.f, 1.f);   // opaque red
        return v;
    };
    std::array<GUIMeshVertex, 3> verts{mkv(4.f, 4.f), mkv(60.f, 4.f), mkv(4.f, 60.f)};
    auto fb = device.create_image<float>(PixelStorage::FLOAT4, w, h, 1u, false, true);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto textures = device.create_bindless_array();
    auto clear = device.compile<2>([](ImageFloat img) noexcept {
        img.write(dispatch_id().xy(), make_float4(0.f, 0.f, 0.f, 1.f));
    });
    VertexBufferView vv{vb};
    auto fb2 = make_float2(w, h);
    RasterState state{.cull_mode = CullMode::None,
                      .blend_state = {true, BlendOp::Add, BlendWeight::One, BlendWeight::OneMinusPrimAlpha}};
    std::array<float4, w * h> pixels{};
    // Native DX12 and Vulkan both map clip-space +Y to the top row.
    auto top_flip = jit ? 1.f : -1.f;
    stream << vb.copy_from(luisa::span{verts});
    auto probe = [&](float flip) {
        auto m = luisa::vector<RasterMesh>{};
        m.emplace_back(std::array{vv}, 3u, 1u, 0u);
        stream << clear(fb).dispatch(w, h)
               << shader(fb2, flip, textures).draw(std::move(m), mf, Viewport{0u, 0u, w, h}, state, nullptr, fb)
               << fb.copy_to(luisa::span{pixels}) << synchronize();
        auto at = [&](uint x, uint y) { return pixels[y * w + x]; };
        constexpr auto red = make_float4(1.f, 0.f, 0.f, 1.f);
        constexpr auto black = make_float4(0.f, 0.f, 0.f, 1.f);
        expect(all(at(8u, 8u) == (flip == top_flip ? red : black))) << "top-left pixel" << flip;
        expect(all(at(8u, h - 1u - 8u) == (flip == top_flip ? black : red))) << "mirrored pixel" << flip;
        expect(all(at(40u, 8u) == black)) << "clip +x" << flip;
        expect(all(at(8u, 40u) == black)) << "clip +y" << flip;
        auto count = std::count_if(pixels.begin(), pixels.end(), [](float4 c) { return c.x > .5f; });
        expect(count > 0 && count < 400) << "clipped area" << flip << count;
        LUISA_INFO("ImGui raster flip={} red at (8,8)={} (40,8)={} (8,40)={} covered={}",
                   flip, at(8u, 8u).x, at(40u, 8u).x, at(8u, 40u).x, count);
    };
    probe(top_flip);
    probe(-top_flip);
}

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv, nullptr, validation_enabled());
    if (!dc) { return 0; }
    auto backend = luisa::string_view{argv[1]};
    if (!dc->device.extension<RasterExt>()) {
        LUISA_ASSERT(backend != "dx" && backend != "vk", "Native raster tests require RasterExt.");
        LUISA_INFO("Skipping ImGui raster test on '{}' without RasterExt.", backend);
        return 0;
    }
    auto &device = dc->device;
    auto jit = device.query("dsl_raster_jit");
#ifndef LUISA_ENABLE_XIR
    if (backend == "dx") {
        expect(jit == "false");
        expect(device.query("raster_custom_vertex_input") == "false");
        return 0;
    }
#endif
    if (backend == "vk" && jit == "false") {
        expect(device.query("raster_custom_vertex_input") == "false");
        if (device.query("dsl_raster_aot") != "true") {
            LUISA_INFO("Skipping ImGui raster test on Vulkan without DSL raster support.");
            return 0;
        }
    } else if (backend == "dx" || backend == "vk") {
        expect(jit == "true");
        expect(device.query("raster_custom_vertex_input") == "true");
    }
    "imgui_raster_app_data"_test = [&] { test_imgui_raster<AppData>(device, "imgui_raster_app_data"); };
#ifdef LUISA_ENABLE_XIR
    if (device.query("raster_custom_vertex_input") == "true") {
        "imgui_raster_offline"_test = [&] { test_imgui_raster<GUIMeshVertex>(device, "imgui_raster_offline"); };
    }
#endif
}
