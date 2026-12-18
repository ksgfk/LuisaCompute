#include "ut/ut.hpp"
#include "native_xir_raster.h"
#include <fstream>
#include <filesystem>

struct RasterParams {
    bool enabled;
    uint bias;
    float2 offset;
    float scale;
};
LUISA_STRUCT(RasterParams, enabled, bias, offset, scale) {};

namespace {

void run_spilled_draws(Device &device) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto data = device.create_buffer<uint>(16u);
    std::array<uint, 16u> values{};
    for (auto i = 0u; i < values.size(); ++i) { values[i] = i * 3u; }
    stream << vertices.copy_from(luisa::span{fullscreen}) << data.copy_from(luisa::span{values});

    // 32 distinct root SRVs alone cost 64 DWORDs. The draw constants,
    // sampler table and uniform SRV force a spill.
    luisa::vector<Buffer<uint>> buffers;
    std::array<uint, 32u> tags{};
    for (auto i = 0u; i < tags.size(); ++i) {
        tags[i] = i + 1u;
        auto &buffer = buffers.emplace_back(device.create_buffer<uint>(1u));
        stream << buffer.copy_from(&tags[i]);
    }
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [&](Float4 p, BufferUInt view, UInt bias) noexcept {
        UInt sum = 0u;
        for (auto &buffer : buffers) { sum += buffer->read(0u); }
        return make_float4(cast<float>(sum + view.read(0u)), cast<float>(view.size()),
                           cast<float>(bias), cast<float>(raster_object_id()));
    };
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors result{};
    // Reuse each spilled table across allocator resets, then destroy the
    // shader and build a fresh one against the same live resources.
    for (auto generation = 0u; generation < 4u; ++generation) {
        auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
        for (auto round = 2u * generation; round < 2u * generation + 2u; ++round) {
            auto list = CommandList::create();
            for (auto i = 0u; i < 8u; ++i) {
                // Adjacent pairs change only b0 and t0. Other pairs change the
                // spilled view and its size, including on allocator reuse.
                auto slot = (i / 2u + round / 2u) % 4u;
                list << shader(data.view(slot * 4u, 4u - slot), i + round * 8u)
                            .draw(triangle(vertices, 100u + i), mesh, Viewport{i * 8u, 0u, 8u, extent}, state, nullptr, target);
            }
            list << target.copy_to(luisa::span{result});
            stream << list.commit() << synchronize();
            auto errors = 0u;
            for (auto j = 0u; j < pixels; ++j) {
                auto i = j % extent / 8u;
                auto slot = (i / 2u + round / 2u) % 4u;
                auto expected = make_float4(528u + values[slot * 4u], 4u - slot, i + round * 8u, 100u + i);
                if (!all(result[j] == expected)) { ++errors; }
            }
            expect(errors == 0u) << "spilled descriptors and per-draw uniforms" << round << errors;
        }
    }
}

void run_resources(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(fullscreen.size());
    auto values = device.create_buffer<uint>(16u);
    auto replacement = device.create_buffer<uint>(16u);
    auto marks = device.create_buffer<uint>(3u);
    auto fragments = device.create_buffer<uint>(1u);
    auto written = device.create_buffer<float4>(pixels);
    auto source = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto output = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    std::array<uint, 16u> numbers{}, others{};
    for (auto i = 0u; i < numbers.size(); ++i) {
        numbers[i] = i * 2u;
        others[i] = i * 3u;
    }
    stream << vertices.copy_from(luisa::span{fullscreen}) << values.copy_from(luisa::span{numbers})
           << replacement.copy_from(luisa::span{others});
    auto setup = device.compile(Kernel2D{[](ImageFloat dst) noexcept {
        auto xy = dispatch_id().xy();
        dst.write(xy, make_float4(make_float2(xy), 12.f, 13.f));
    }});
    auto consume = device.compile(Kernel2D{[](ImageFloat image, BufferFloat4 inout) noexcept {
        auto xy = dispatch_id().xy();
        auto i = xy.x + xy.y * extent;
        inout.write(i, inout.read(i) + image.read(xy));
    }});
    auto compile = [&](Buffer<uint> &capture, bool cache) {
        auto sub = capture.view(1u, 7u);
        RasterStageKernel vertex = [&](Var<AppData> v, UInt bias, BufferUInt extra, BufferUInt out) noexcept {
            auto id = v.vertex_id;
            auto value = sub->read(id) + extra.read(id) + bias + extra.size();
            // Repeated vertex invocations write the same tag.
            out.atomic(id).exchange(value);
            Var<NativeVaryings> p;
            p.position = make_float4(v.position.xy(), 0.f, 1.f);
            p.uv = v.uv[3] + v.tangent.xy();
            p.instance = sub->read(2u) + sub->size();
            return p;
        };
        Callable mix = [](UInt x, Float4 v, Float scale) noexcept {
            return v * scale + make_float4(cast<float>(x));
        };
        RasterStageKernel fragment = [&](Var<NativeVaryings> p, Var<RasterParams> params, BufferUInt extra,
                                         ImageFloat dst, ArrayUInt<8u> table) noexcept {
            auto xy = make_uint2(p.position.xy());
            auto index = xy.x & 7u;
            table[index] += params.bias;
            auto n = table[index] + extra.read(1u) + extra.size() + p.instance;
            auto color = mix(n, source->read(xy), select(0.f, params.scale, params.enabled));
            auto delta = make_float4(p.uv, params.offset);
            fragments->atomic(0u).fetch_add(1u);
            written->write(xy.y * extent + xy.x, delta);
            dst.write(xy, color);
            return color + delta;
        };
        return device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment},
                              mesh, ShaderOption{.enable_cache = cache});
    };
    RasterState state{};
    state.cull_mode = CullMode::None;
    RasterParams params{.enabled = true, .bias = 4u, .offset = make_float2(8.f, 9.f), .scale = .5f};
    std::array<uint, 8u> table{7u, 4u, 30u, 2u, 23u, 8u, 6u, 10u};
    auto run = [&](auto &shader, uint stride) {
        Colors colors{}, consumed{};
        std::array<uint, 3u> tags{};
        uint count{};
        stream << fragments.copy_from(&count) << setup(source).dispatch(extent, extent)
               << shader(11u, values.view(3u, 8u), marks, params, values.view(7u, 6u), output, table)
                      .draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << consume(output, written).dispatch(extent, extent)
               << fragments.copy_to(&count) << written.copy_to(luisa::span{consumed}) << marks.copy_to(luisa::span{tags})
               << target.copy_to(luisa::span{colors}) << synchronize();
        expect(count == pixels) << "fragment atomic count" << count;
        for (auto i = 0u; i < 3u; ++i) {
            auto expected = (1u + i) * stride + numbers[3u + i] + 11u + 8u;
            expect(tags[i] == expected) << "vertex UAV" << i << tags[i] << expected;
        }
        auto failures = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto n = table[i & 7u] + params.bias + numbers[8u] + 6u + stride * 3u + 7u;
            auto expected = make_float4(i % extent, i / extent, 12.f, 13.f) * params.scale +
                            static_cast<float>(n) + make_float4(0.f, 0.f, params.offset);
            if (!all(abs(colors[i] - expected) < .00001f) || !all(abs(consumed[i] - expected) < .00001f)) {
                if (failures == 0u) {
                    LUISA_WARNING("Resource mismatch at pixel {}. Target {}, compute {}, expected {}.",
                                  i, colors[i], consumed[i], expected);
                }
                ++failures;
            }
        }
        expect(failures == 0u) << "captured roots, typed views and graphics/compute barriers" << failures;
    };
    auto direct = compile(values, false);
    run(direct, 2u);
    auto cached = checked_compile(backend, io, false, [&] { return compile(values, true); });
    run(cached, 2u);
    auto rebound = checked_compile(backend, io, true, [&] { return compile(replacement, true); });
    run(rebound, 3u);
}

void run_bindless_print(Device &device) {
    struct Log {
        std::mutex mutex;
        luisa::vector<luisa::string> records;
    };
    auto log = luisa::make_shared<Log>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream.set_log_callback([log](luisa::string_view message) noexcept {
        std::scoped_lock lock{log->mutex};
        log->records.emplace_back(message);
    });
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto data = device.create_buffer<uint>(9u);
    auto image = device.create_image<float>(PixelStorage::FLOAT4, 1u, 1u);
    auto volume = device.create_volume<float>(PixelStorage::FLOAT4, make_uint3(1u));
    auto heap = device.create_bindless_array(4u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    std::array values{11u, 29u, 3u, 4u, 5u, 6u, 7u, 8u, 9u};
    std::array a{make_float4(1.f, 2.f, 3.f, 4.f)};
    std::array b{make_float4(5.f, 6.f, 7.f, 8.f)};
    auto sampler = Sampler::linear_linear_repeat();
    stream << vertices.copy_from(luisa::span{fullscreen}) << data.copy_from(luisa::span{values})
           << image.copy_from(luisa::span{a}) << volume.copy_from(luisa::span{b})
           << heap.emplace_on_update(0u, data).emplace_on_update(1u, image, sampler).emplace_on_update(2u, volume, sampler).update();
    RasterStageKernel vertex = [](Var<AppData> v, BindlessVar args) noexcept {
        Var<NativeVaryings> p;
        auto value = args.buffer<uint>(0u).read(1u);
        auto length = args.buffer<uint>(0u).size();
        $if (v.vertex_id == 0u) {
            device_log("raster-vertex {} {} {}", raster_object_id(), value, length);
        };
        p.position = make_float4(v.position.xy(), 0.f, 1.f);
        p.uv = args.tex3d(2u).read(make_uint3(0u)).xy();
        p.instance = value + length;
        return p;
    };
    RasterStageKernel fragment = [](Var<NativeVaryings> p, BindlessVar args) noexcept {
        auto xy = make_uint2(p.position.xy());
        auto value = args.buffer<uint>(0u).read(0u);
        $if (all(xy == make_uint2(1u))) {
            device_log("raster-fragment {} {} {}", raster_object_id(), p.instance, value);
        };
        return args.tex2d(1u).read(make_uint2(0u)) + make_float4(p.uv, cast<float>(p.instance), cast<float>(value));
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto run = [&](auto &shader) {
        Colors colors{};
        RasterState state{};
        state.cull_mode = CullMode::None;
        stream << shader(heap, heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{colors}) << synchronize();
        expect(std::all_of(colors.begin(), colors.end(), [](float4 color) {
            return all(abs(color - make_float4(6.f, 8.f, 41.f, 15.f)) < .00001f);
        }));
        std::scoped_lock lock{log->mutex};
        auto has = [&](luisa::string_view message) {
            return std::any_of(log->records.begin(), log->records.end(), [&](auto &line) {
                return line.find(message) != luisa::string::npos;
            });
        };
        expect(has("raster-vertex 37 29 9")) << "missing vertex log";
        expect(has("raster-fragment 37 38 11")) << "missing fragment log";
        log->records.clear();
    };
    auto jit = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    run(jit);
    constexpr auto name = "raster_bindless_print.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<BindlessArray, BindlessArray>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { run(loaded); }
}

void run_print_limit(Device &device) {
    // A scalar record occupies 16 bytes. Submit more fragments than fit in
    // 1 MiB and reject duplicates, truncated fields and out-of-range records.
    constexpr auto kInstances = 17u;
    struct Log {
        std::mutex mutex;
        std::array<bool, pixels * kInstances> seen{};
        uint32_t count{};
        uint32_t errors{};
    };
    auto log = luisa::make_shared<Log>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream.set_log_callback([log](luisa::string_view line) noexcept {
        uint32_t id{};
        auto end = line.data() + line.size();
        auto [ptr, ec] = std::from_chars(line.data(), end, id);
        std::scoped_lock lock{log->mutex};
        if (ec != std::errc{} || ptr != end || id >= log->seen.size() || log->seen[id]) {
            ++log->errors;
        } else {
            log->seen[id] = true;
        }
        ++log->count;
    });
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vs = [](Var<AppData> v) noexcept {
        Var<NativeVaryings> result;
        result.position = make_float4(v.position, 1.f);
        result.uv = make_float2(0.f);
        result.instance = v.instance_id;
        return result;
    };
    RasterStageKernel ps = [](Var<NativeVaryings> v) noexcept {
        auto xy = make_uint2(v.position.xy());
        device_log("{}", xy.x + xy.y * extent + v.instance * pixels);
        return v.position;
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
    RasterState state{};
    state.cull_mode = CullMode::None;
    auto submit = [&](uint32_t count, uint32_t width = extent) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, count, object_id);
        stream << shader().draw(std::move(scene), mesh, Viewport{0u, 0u, width, extent}, state, nullptr, target)
               << synchronize();
    };
    stream << vertices.copy_from(luisa::span{fullscreen});
    submit(0u);
    {
        std::scoped_lock lock{log->mutex};
        expect(log->count == 0u);
    }
    // End inside the final quad. Helper lanes in its last column must not log.
    submit(1u, extent - 1u);
    {
        std::scoped_lock lock{log->mutex};
        expect(log->count == (extent - 1u) * extent);
        for (auto y = 0u; y < extent; ++y) { expect(!log->seen[(y + 1u) * extent - 1u]); }
        log->seen.fill(false);
        log->count = 0u;
    }
    submit(kInstances);
    std::scoped_lock lock{log->mutex};
    expect(log->count == 65536u) << log->count;
    expect(log->errors == 0u) << log->errors;
}

void run_surface_trace(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto positions = device.create_buffer<float3>(3u);
    auto indices = device.create_buffer<Triangle>(1u);
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    std::array points{make_float3(0.f, 0.f, 0.f), make_float3(1.f, 0.f, 0.f), make_float3(0.f, 1.f, 0.f)};
    std::array triangles{Triangle{0u, 1u, 2u}};
    auto geometry = device.create_mesh(positions, indices);
    auto accel = device.create_accel(AccelOption{.allow_compaction = false});
    accel.emplace_back(geometry, make_float4x4(1.f), 0x0fu, true, 73u);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v, AccelVar scene) noexcept {
        Var<NativeVaryings> out;
        out.position = make_float4(v.position.xy(), 0.f, 1.f);
        out.uv = v.position.xy();
        out.instance = scene.instance_user_id(0u);
        return out;
    };
    RasterStageKernel fragment = [](Var<NativeVaryings> p, AccelVar scene) noexcept {
        auto mask = select(0x0fu, 0xf0u, p.position.x >= 32.f);
        auto ray = make_ray(make_float3(.25f, .125f, 2.f), make_float3(0.f, 0.f, -1.f), 0.f, 10.f);
        auto hit = scene.intersect(ray, {.visibility_mask = mask});
        auto any = scene.intersect_any(ray, {.visibility_mask = mask});
        auto valid = !hit->miss() & any;
        auto result = make_float4(0.f, cast<float>(p.instance), 0.f, 0.f);
        $if (valid) {
            result = make_float4(hit->distance(), cast<float>(scene.instance_user_id(hit->inst)), hit->bary);
        };
        return result;
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto program = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    // Isolate BLAS scratch reuse from the TLAS-to-graphics dependency
    // under synchronization validation. The latter stays in one submission.
    stream << vertices.copy_from(luisa::span{fullscreen}) << positions.copy_from(luisa::span{points})
           << indices.copy_from(luisa::span{triangles}) << geometry.build() << synchronize()
           << accel.build(AccelBuildRequest::FORCE_BUILD);
    auto run = [&](auto &shader) {
        Colors colors{};
        RasterState state{};
        state.cull_mode = CullMode::None;
        stream << shader(accel, accel).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{colors}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto expected = i % extent < 32u ? make_float4(2.f, 73.f, .25f, .125f) : make_float4(0.f, 73.f, 0.f, 0.f);
            errors += !all(abs(colors[i] - expected) < .00001f);
        }
        if (errors) { LUISA_WARNING("Raster direct trace hit {}, miss {}.", colors.front(), colors.back()); }
        expect(errors == 0u) << "direct trace and acceleration structure metadata" << errors;
    };
    run(program);
    constexpr auto name = "raster_surface_trace.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<Accel, Accel>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { run(loaded); }
}

void run_texture_derivatives(Device &device, luisa::string_view backend) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto ext = device.extension<RasterExt>();
    auto source = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 4u, false, true);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto heap = device.create_bindless_array(1u);
    RasterStageKernel vertex = [](Var<AppData> v, BindlessVar heap) noexcept {
        Var<NativeVaryings> p;
        p.position = make_float4(v.position, 1.f);
        p.uv = heap.tex2d(0u).sample(make_float2(.5f)).xy();
        p.instance = 0u;
        return p;
    };
    // Each 2x2 quad takes both return paths. Implicit LOD and explicit
    // derivatives below the call require the lanes to reconverge.
    Callable adjust = [](Float x) noexcept {
        $if ((cast<uint>(x) & 1u) == 0u) { $return(x); };
        return x + .125f;
    };
    RasterStageKernel fragment = [&](Var<NativeVaryings> p, BindlessVar heap) noexcept {
        auto t = heap.tex2d(0u);
        auto uv = make_float2(adjust(p.position.x), p.position.y) * (4.f / extent);
        auto implicit = t.sample(uv).x;
        auto explicit_level = t.sample(uv, 1.f).y;
        auto gradient = t.sample(uv, make_float2(8.f / extent, 0.f), make_float2(0.f, 8.f / extent)).z;
        $if (p.position.x < 5.f) { raster_discard(); };
        return make_float4(p.uv.x, implicit, explicit_level, gradient);
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment},
                                 mesh, ShaderOption{.enable_cache = false});
    stream << vertices.copy_from(luisa::span{fullscreen});
    for (auto level = 0u; level < 4u; ++level) {
        stream << ext->clear_render_target(source.view(level), make_float4(.25f * (level + 1u)));
    }
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors pixels_out{};
    stream << heap.emplace_on_update(0u, source, Sampler::linear_point_repeat()).update()
           << ext->clear_render_target(target.view(), make_float4(0.f))
           << shader(heap, heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
           << target.copy_to(luisa::span{pixels_out}) << synchronize();
    auto failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto expected = i % extent < 5u ? make_float4(0.f) : make_float4(.25f, .75f, .5f, 1.f);
        if (!all(abs(pixels_out[i] - expected) < .00001f)) {
            if (!failures) { LUISA_WARNING("Texture sample at {} is {}, expected {}.", i, pixels_out[i], expected); }
            ++failures;
        }
    }
    expect(failures == 0u) << "implicit and explicit texture derivatives" << failures;
    RasterStageKernel varying = [&](Var<NativeVaryings> p) noexcept {
        auto x = adjust(p.position.x);
        auto y = adjust(p.position.y);
        auto dx = ddx(x);
        auto dy = ddy(y);
        $if (x < 5.f) { raster_discard(); };
        return make_float4(dx, dy, x, y);
    };
    auto derivatives = device.compile(RasterKernel<decltype(vertex), decltype(varying)>{vertex, varying},
                                      mesh, ShaderOption{.enable_cache = false});
    stream << ext->clear_render_target(target.view(), make_float4(0.f))
           << derivatives(heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
           << target.copy_to(luisa::span{pixels_out}) << synchronize();
    failures = 0u;
    auto coordinate = [](uint32_t x) { return static_cast<float>(x) + .5f + (x & 1u) * .125f; };
    for (auto i = 0u; i < pixels; ++i) {
        auto x = coordinate(i % extent);
        auto y = coordinate(i / extent);
        auto expected = x < 5.f ? make_float4(0.f) : make_float4(1.125f, 1.125f, x, y);
        if (!all(abs(pixels_out[i] - expected) < .00001f)) { ++failures; }
    }
    expect(failures == 0u) << "quad reconvergence after an early return" << failures;
    if (backend == "vk" && !supported(device, "shader_demote_to_helper_invocation")) { return; }

    // Both neighbours of every surviving pixel are discarded. The helper lanes
    // must still evaluate the inputs to both derivatives and the implicit LOD.
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto depths = device.create_buffer<float>(pixels);
    auto read_depth = device.compile(Kernel2D{[](ImageFloat z, BufferFloat dst) noexcept {
        auto xy = dispatch_id().xy();
        dst.write(xy.y * extent + xy.x, z.read(xy).x);
    }});
    auto stores = device.query("fragment_stores_and_atomics") == "true";
    auto atomics = device.create_buffer<uint>(pixels);
    std::array<uint, pixels> hits{};
    Callable keep = [](UInt2 xy) noexcept {
        $if (((xy.x ^ xy.y) & 1u) == 0u) {
            $if (xy.x == 0u) { raster_discard(); };
            raster_discard();
        };
        return xy.x;
    };
    auto written = device.create_buffer<float4>(pixels);
    auto image = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel checkerboard = [&](Var<NativeVaryings> p, BindlessVar heap) noexcept {
        auto xy = make_uint2(p.position.xy());
        auto x = keep(xy);
        auto dx = ddx(p.position.x * 2.f + p.position.y);
        auto dy = ddy(p.position.y * 3.f - p.position.x);
        auto level = heap.tex2d(0u).sample(p.position.xy() * (4.f / extent)).x;
        auto result = make_float4(dx, dy, level, 1.f);
        raster_set_z_depth(.375f);
        if (stores) {
            atomics->atomic(xy.y * extent + x).fetch_add(1u);
            written->write(xy.y * extent + xy.x, result);
            image->write(xy, result);
        }
        return result;
    };
    auto discard = device.compile(RasterKernel<decltype(vertex), decltype(checkerboard)>{vertex, checkerboard},
                                  mesh, ShaderOption{.enable_cache = false});
    Depths z{};
    Colors buffer_out{}, image_out{};
    buffer_out.fill(make_float4(-1.f));
    stream << atomics.copy_from(luisa::span{hits}) << depth.clear(1.f) << ext->clear_render_target(target.view(), make_float4(-1.f))
           << ext->clear_render_target(image.view(), make_float4(-1.f)) << written.copy_from(luisa::span{buffer_out})
           << discard(heap, heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, depth_state(), &depth, target)
           << read_depth(depth.to_img(), depths).dispatch(extent, extent)
           << atomics.copy_to(luisa::span{hits}) << depths.copy_to(luisa::span{z}) << written.copy_to(luisa::span{buffer_out})
           << image.copy_to(luisa::span{image_out}) << target.copy_to(luisa::span{pixels_out}) << synchronize();
    failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto discarded = (((i % extent) ^ (i / extent)) & 1u) == 0u;
        auto expected = discarded ? make_float4(-1.f) : make_float4(2.f, 3.f, .75f, 1.f);
        if (!all(pixels_out[i] == expected) || z[i] != (discarded ? 1.f : .375f) ||
            (stores && (hits[i] != (discarded ? 0u : 1u) || !all(buffer_out[i] == expected) || !all(image_out[i] == expected)))) {
            if (!failures) {
                LUISA_WARNING("Post-discard pixel {} is {}, depth {}, buffer {}, image {}, expected {}.",
                              i, pixels_out[i], z[i], buffer_out[i], image_out[i], expected);
            }
            ++failures;
        }
    }
    expect(failures == 0u) << "quad derivatives and mip level after divergent discard" << failures;
}

void run_indirect_records(Device &device) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        return make_float4(v.position, 1.f);
    };
    RasterStageKernel fragment = [](Float4 p, Var<IndirectDispatchBuffer> commands, UInt count) noexcept {
        // Two overlapping triangles. Each keeps its own half of the target
        // and authors one record with a different logical size and kernel ID.
        auto primitive = kernel_id();
        auto xy = make_uint2(p.xy());
        $if (xy.x / (extent / 2u) != primitive) { raster_discard(); };
        $if ((xy.y == 0u) & (xy.x % (extent / 2u) == 0u)) {
            $if (primitive == 0u) { commands->set_dispatch_count(2u); };
            commands->set_kernel(primitive, make_uint3(32u, 1u, 1u),
                                 make_uint3(count + primitive * 5u, 1u, 1u), primitive + 1u);
        };
        return cast<float>(primitive + 1u);
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    Kernel1D consume = [](BufferUInt results) noexcept {
        set_block_size(32u, 1u, 1u);
        auto lane = kernel_id();
        results.atomic(lane).fetch_add(1u);
        $if (dispatch_x() == 0u) { results.write(lane + 3u, dispatch_size().x); };
    };
    auto launch = device.compile(consume);
    auto commands = device.create_indirect_dispatch_buffer(2u);
    auto results = device.create_buffer<uint>(6u);
    auto vertices = device.create_buffer<float4>(6u);
    std::array points{fullscreen[0], fullscreen[1], fullscreen[2], fullscreen[0], fullscreen[1], fullscreen[2]};
    auto target = device.create_image<float>(PixelStorage::FLOAT1, extent, extent, 1u, false, true);
    stream << vertices.copy_from(luisa::span{points});
    auto draw = [&](auto &shader, uint count) {
        RasterState state{};
        state.cull_mode = CullMode::None;
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{vertices}}, 6u, 1u, object_id);
        std::array<uint, 6u> values{};
        Depths image{};
        stream << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f))
               << results.copy_from(luisa::span{values})
               << shader(commands, count).draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << launch(results).dispatch(commands)
               << results.copy_to(luisa::span{values}) << target.copy_to(luisa::span{image}) << synchronize();
        expect(values == std::array{0u, count, count + 5u, 0u, count, count + 5u});
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            if (std::abs(image[i] - (i % extent < extent / 2u ? 1.f : 2.f)) > .00001f) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect primitive IDs";
    };
    auto shader = device.compile(kernel, mesh);
    draw(shader, 31u);
    constexpr auto name = "raster_indirect_records.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<IndirectDispatchBuffer, uint>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { draw(loaded, 67u); }
}

void run_helper_loops(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto bytes = device.create_buffer<uint8_t>(pixels);
    auto raw = device.create_byte_buffer(pixels);
    auto sums = device.create_buffer<float>(pixels);
    auto ext = device.extension<RasterExt>();
    RasterState state{};
    state.cull_mode = CullMode::None;
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    for (bool discard : {true, false}) {
        // A diagonal edge cuts 2x2 quads. The second shader has no
        // discard instruction, so only natural helpers can take the bypass.
        auto points = fullscreen;
        if (!discard) { points[1].x = points[2].y = 1.f; }
        RasterStageKernel ps = [discard](Float4 p, BufferVar<uint8_t> b, ByteBufferVar r, BufferFloat f) noexcept {
            auto xy = make_uint2(p.xy());
            if (discard) {
                $if (((xy.x ^ xy.y) & 1u) == 0u) { raster_discard(); };
            }
            auto dx = ddx(p.x * 2.f + p.y);
            auto dy = ddy(p.y * 3.f - p.x);
            auto i = xy.y * extent + xy.x;
            b.write(i, static_cast<uint8_t>(0x5a));
            r.write(i, static_cast<uint8_t>(0x5a));
            auto old = f.atomic(i).fetch_add(1.25f);
            return make_float4(dx, dy, old, 1.f);
        };
        auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
        std::array<uint8_t, pixels> zero{}, written{}, masked{};
        Depths values{};
        values.fill(.5f);
        Colors colors{};
        stream << vertices.copy_from(luisa::span{points}) << bytes.copy_from(luisa::span{zero})
               << raw.copy_from(zero.data()) << sums.copy_from(luisa::span{values})
               << ext->clear_render_target(target.view(), make_float4(-1.f))
               << shader(bytes, raw, sums).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << bytes.copy_to(luisa::span{written}) << raw.copy_to(masked.data())
               << sums.copy_to(luisa::span{values}) << target.copy_to(luisa::span{colors}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto x = i % extent, y = i / extent;
            auto active = discard ? ((x ^ y) & 1u) != 0u : x < y;
            auto expected = active ? make_float4(2.f, 3.f, .5f, 1.f) : make_float4(-1.f);
            if (!all(colors[i] == expected) || written[i] != (active ? 0x5a : 0) ||
                masked[i] != (active ? 0x5a : 0) || values[i] != (active ? 1.75f : .5f)) {
                if (!errors) { LUISA_WARNING("Helper case ({}, {}) read {}, {}, {}, {}.", x, y, colors[i], written[i], masked[i], values[i]); }
                ++errors;
            }
        }
        expect(errors == 0u) << (discard ? "demoted" : "edge") << "helper lanes" << errors;
    }
}

void run_captured_views(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto source = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 5u, false, true);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto vertices = device.create_buffer<float4>(3u);
    auto buffer = device.create_buffer<uint>(4u);
    auto out = device.create_buffer<float4>(1u);
    auto mesh = position_mesh();
    auto ext = device.extension<RasterExt>();
    stream << vertices.copy_from(luisa::span{fullscreen});
    for (auto i = 0u; i < 5u; ++i) {
        stream << ext->clear_render_target(source.view(i), make_float4(static_cast<float>(i + 1u)));
    }
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    auto check = [&](uint level, uint count, bool cache) {
        auto texture = source.view(level);
        auto view = buffer.view(0u, count);
        auto sample = [&] {
            return texture->sample(make_float2(.5f), make_float2(4.f / extent, 0.f), make_float2(0.f, 4.f / extent),
                                   SamplerFilter::LINEAR_POINT, SamplerAddress::EDGE);
        };
        Kernel1D compute = [&](BufferFloat4 dst) noexcept {
            dst.write(0u, make_float4(sample().xyz(), cast<float>(view->size())));
        };
        RasterStageKernel ps = [&](Float4 p) noexcept {
            return make_float4(sample().xyz(), cast<float>(view->size()));
        };
        ShaderOption option{.enable_cache = cache};
        auto dispatch = device.compile(compute, option);
        auto draw = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh, option);
        float4 result{};
        Colors colors{};
        stream << dispatch(out).dispatch(1u) << out.copy_to(luisa::span{&result, 1u})
               << draw().draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent},
                              RasterState{.cull_mode = CullMode::None}, nullptr, target)
               << target.copy_to(luisa::span{colors}) << synchronize();
        auto expected = static_cast<float>(3u + level);
        auto reference = make_float4(expected, expected, expected, static_cast<float>(count));
        expect(all(result == reference)) << level << count << cache;
        expect(std::ranges::all_of(colors, [&](float4 v) { return all(v == reference); })) << level << count << cache;
    };
    for (auto cache : {false, true}) {
        check(0u, 2u, cache);
        check(1u, 2u, cache);
        check(1u, 4u, cache);
        check(0u, 2u, cache);
    }
}

void run_bindless_updates(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto a = device.create_buffer<uint>(4u);
    auto b = device.create_buffer<uint>(2u);
    auto result = device.create_buffer<uint2>(2u);
    auto first = device.create_image<uint>(PixelStorage::INT2, extent, extent, 1u, false, true);
    auto second = device.create_image<uint>(PixelStorage::INT2, extent, extent, 1u, false, true);
    std::array data_a{7u, 8u, 9u, 10u};
    std::array data_b{10u, 11u};
    stream << vertices.copy_from(luisa::span{fullscreen}) << a.copy_from(luisa::span{data_a})
           << b.copy_from(luisa::span{data_b}) << synchronize();
    RasterState state{.cull_mode = CullMode::None};
    auto vp = Viewport{0u, 0u, extent, extent};
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    for (bool typed : {false, true}) {
        auto heap = device.create_bindless_array(4u, typed ? BindlessSlotType::BUFFER_ONLY : BindlessSlotType::MULTIPLE);
        auto read = [typed](BindlessVar &h) {
            auto buf = h.buffer<uint>(1u, typed);
            return make_uint2(buf.size(), buf.read(0u));
        };
        auto dispatch = device.compile(Kernel1D{[&](BindlessVar h, BufferUInt2 out, UInt index) noexcept {
            out.write(index, read(h));
        }});
        RasterStageKernel ps = [&](Float4 p, BindlessVar h) noexcept { return read(h); };
        auto draw = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
        for (bool split : {false, true}) {
            std::array<uint2, 2u> values{};
            std::array<uint2, pixels> x{}, y{};
            auto list = CommandList::create();
            list << heap.emplace_on_update(1u, a).update() << dispatch(heap, result, 0u).dispatch(1u)
                 << draw(heap).draw(triangle(vertices), mesh, vp, state, nullptr, first);
            if (split) { stream << list.commit(); }
            auto tail = CommandList::create();
            tail << heap.emplace_on_update(1u, b).update() << dispatch(heap, result, 1u).dispatch(1u)
                 << draw(heap).draw(triangle(vertices), mesh, vp, state, nullptr, second)
                 << result.copy_to(luisa::span{values}) << first.copy_to(luisa::span{x}) << second.copy_to(luisa::span{y});
            if (split) {
                stream << tail.commit();
            } else {
                list << std::move(tail);
                stream << list.commit();
            }
            stream << synchronize();
            expect(all(values[0] == make_uint2(4u, 7u)) && all(values[1] == make_uint2(2u, 10u))) << typed << split;
            expect(std::ranges::all_of(x, [](uint2 v) { return all(v == make_uint2(4u, 7u)); })) << typed << split;
            expect(std::ranges::all_of(y, [](uint2 v) { return all(v == make_uint2(2u, 10u)); })) << typed << split;
        }
    }
}

void run_bindless_tails(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<uint>(PixelStorage::INT4, extent, extent, 1u, false, true);
    auto three = device.create_buffer<uint8_t>(3u);
    auto six = device.create_buffer<uint8_t>(6u);
    auto source = device.create_buffer<uint>(6u);
    auto results = device.create_buffer<uint4>(4u);
    std::array<uint8_t, 3u> a{2u, 5u, 93u};
    std::array<uint8_t, 6u> b{8u, 1u, 9u, 2u, 7u, 107u};
    std::array words{0u, 0u, 0u, 0u, 0x0c0b0a09u, 0x100f0e0du};
    stream << vertices.copy_from(luisa::span{fullscreen}) << three.copy_from(luisa::span{a})
           << six.copy_from(luisa::span{b}) << source.copy_from(luisa::span{words}) << synchronize();
    auto bytes = source.view().as<uint8_t>();
    RasterState state{};
    state.cull_mode = CullMode::None;
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    for (bool typed : {false, true}) {
        auto heap = device.create_bindless_array(4u, typed ? BindlessSlotType::BUFFER_ONLY : BindlessSlotType::MULTIPLE);
        auto read = [typed](BindlessVar &h, UInt slot) {
            auto buf = h.buffer<uint8_t>(slot, typed);
            auto raw = h.byte_buffer(slot, typed);
            auto n = buf.size();
            return make_uint4(raw.size(), n, cast<uint>(buf.read(n - 1u)), cast<uint>(raw.read<uint8_t>(raw.size() - 1u)));
        };
        RasterStageKernel ps = [&](Float4 p, BindlessVar h) noexcept { return read(h, cast<uint>(p.x) % 4u); };
        auto draw = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
        auto dispatch = device.compile(Kernel1D{[&](BindlessVar h, BufferUInt4 out) noexcept {
            out.write(dispatch_x(), read(h, dispatch_x()));
        }});
        heap.emplace_on_update(0u, three).emplace_on_update(1u, six)
            .emplace_on_update(2u, bytes.subview(16u, 6u)).emplace_on_update(3u, bytes.subview(16u, 8u));
        std::array expected{make_uint4(3u, 3u, 93u, 93u), make_uint4(6u, 6u, 107u, 107u),
                            make_uint4(6u, 6u, 14u, 14u), make_uint4(8u, 8u, 16u, 16u)};
        for (bool update : {false, true}) {
            if (update) {
                heap.emplace_on_update(1u, three);
                expected[1] = expected[0];
            }
            std::array<uint4, 4u> values{};
            std::array<uint4, pixels> colors{};
            stream << heap.update() << dispatch(heap, results).dispatch(4u)
                   << draw(heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
                   << results.copy_to(luisa::span{values}) << target.copy_to(luisa::span{colors}) << synchronize();
            for (auto i = 0u; i < 4u; ++i) { expect(all(values[i] == expected[i])) << "compute tail" << typed << i << values[i].x << values[i].z; }
            auto errors = 0u;
            for (auto i = 0u; i < pixels; ++i) { errors += !all(colors[i] == expected[i % 4u]); }
            expect(errors == 0u) << "raster tails" << typed << errors;
        }
    }
}

void run_raster_contracts(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto v = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto source = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 2u, false, true);
    auto ext = device.extension<RasterExt>();
    stream << v.copy_from(luisa::span{fullscreen}) << synchronize();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterState state{.cull_mode = CullMode::None};
    auto vp = Viewport{0u, 0u, extent, extent};
    Colors result{}, other{};
    for (bool rw : {false, true}) {
        RasterStageKernel fs = [rw](Float4 p, ImageFloat img) noexcept {
            if (rw) {
                auto xy = make_uint2(p.xy());
                img.write(xy, img.read(xy) + 1.f);
            }
            return make_float4(1.f);
        };
        RasterKernel<decltype(vs), decltype(fs)> kernel{vs, fs};
        auto name = rw ? "raster_rw.bin" : "raster_unused.bin";
        auto compiled = device.compile(kernel, mesh, ShaderOption{.enable_cache = false, .name = name});
        expect(bool(compiled) && bool(io.read_shader_bytecode(name)));
        auto loaded = device.load_raster_shader<Image<float>>(name);
        expect(bool(loaded));
        if (!loaded) return;
        stream << ext->clear_render_target(source.view(), make_float4(.5f))
               << loaded(source).draw(triangle(v), mesh, vp, state, nullptr, target)
               << source.copy_to(luisa::span{result}) << synchronize();
        expect(std::ranges::all_of(result, [&](auto c) { return all(c == make_float4(rw ? 1.5f : .5f)); })) << rw;
    }
    auto heap = device.create_bindless_array(1u);
    RasterStageKernel read = [](Float4 p, BindlessVar h) noexcept { return h.tex2d(0u).read(make_uint2(p.xy())); };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(read)>{vs, read}, mesh);
    stream << ext->clear_render_target(source.view(1u), make_float4(.125f))
           << heap.emplace_on_update(0u, source, Sampler::point_edge()).update() << synchronize();
    auto list = CommandList::create();
    list << ext->clear_render_target(source.view(), make_float4(.5f)) << source.view(1u).copy_to(other.data())
         << shader(heap).draw(triangle(v), mesh, vp, state, nullptr, target) << target.copy_to(luisa::span{result});
    stream << list.commit() << synchronize();
    expect(all(result.front() == make_float4(.5f)) && all(other.front() == make_float4(.125f)));

    RasterStageKernel simple = [](Float4 p) noexcept { return p * .75f; };
    RasterKernel<decltype(vs), decltype(simple)> pair{vs, simple};
    auto writes = io.cache_write_count;
    device.compile_to(pair, mesh, "");
    expect(io.cache_write_count == writes && !io.read_shader_bytecode(""));
    for (auto phase : {"cold", "warm"}) {
        auto path = luisa::format("raster_stats_{}_{}.json", backend, phase);
        std::error_code ec;
        std::filesystem::remove(path.c_str(), ec);
        auto compiled = device.compile(pair, mesh, ShaderOption{.stats_file_path = path});
        std::ifstream file{path.c_str()};
        std::string json{std::istreambuf_iterator<char>{file}, {}};
        expect(bool(compiled) && file.is_open());
        auto split = json.find("\"fragment\"");
        expect(json.starts_with("{\"vertex\"") && split != std::string::npos);
        if (split == std::string::npos) continue;
        for (auto part : {json.substr(0, split), json.substr(split)}) {
            for (auto key : {"xir_initial", "xir_post_opt", "_pre_opt", "_post_opt", "pass_trace"}) {
                expect(part.find(key) != std::string::npos) << phase << key;
            }
        }
        file.close();
        std::filesystem::remove(path.c_str(), ec);
    }
}

void run_indirect_print(Device &device) {
    auto mesh = position_mesh();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto v = device.create_buffer<float4>(3u);
    auto counts = device.create_buffer<uint2>(1u);
    auto n = make_uint2(3u, 1u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel ps = [](Float4 p) noexcept {
        $if (all(make_uint2(p.xy()) == make_uint2(1u))) { device_log("indirect {}", cast<uint>(p.x)); };
        return p;
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
    auto scene = triangle(v);
    scene.front().set_indirect_counts(counts.view());
    auto records = luisa::make_shared<std::atomic_uint>(0u);
    stream.set_log_callback([records](luisa::string_view s) noexcept {
        if (s.find("indirect 1") != luisa::string_view::npos) { ++*records; }
    });
    stream << v.copy_from(luisa::span{fullscreen}) << counts.copy_from(&n)
           << shader().draw(std::move(scene), mesh, {0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, target) << synchronize();
    expect(records->load() == 1u);
}

void run_bindless_views(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<uint>(PixelStorage::INT4, extent, extent, 1u, false, true);
    std::array<uint, 72u> words{};
    for (auto i = 0u; i < words.size(); ++i) { words[i] = (i + 1u) * 0x87654321u; }
    auto input = device.create_buffer<uint>(words.size());
    auto heap = device.create_bindless_array(2u);
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p, BindlessVar b) noexcept {
        auto xy = make_uint2(p.xy());
        auto i = xy.y * extent + xy.x;
        auto group = b.buffer<uint4>(0u).read(i % 16u);
        auto byte = b.buffer<uint8_t>(1u).read(i % 260u);
        auto high = b.byte_buffer(1u).read<uint16_t>((i % 130u) * 2u);
        auto pair = b.byte_buffer(0u).read<uint64_t>((i % 32u) * 8u);
        auto sizes = b.byte_buffer(1u).size() + b.buffer<uint4>(0u).size();
        // Exercise all four byte lanes, including the final legal offset.
        auto half_word = b.byte_buffer(1u).read<uint16_t>(i % 259u);
        auto word = b.byte_buffer(1u).read<uint>(i % 257u);
        auto wide = b.byte_buffer(1u).read<uint64_t>(i % 253u);
        return make_uint4((group.x ^ group.z) + cast<uint>(half_word), (group.y + group.w) ^ word,
                          (cast<uint>(byte) + (cast<uint>(high) << 8u)) ^ cast<uint>(wide),
                          (cast<uint>(pair >> 32u) + sizes) ^ cast<uint>(wide >> 32u));
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    RasterState state{};
    state.cull_mode = CullMode::None;
    std::array<uint4, pixels> output{};
    stream << vertices.copy_from(luisa::span{fullscreen}) << input.copy_from(luisa::span{words})
           << heap.emplace_on_update(0u, input.view(4u, 64u)).emplace_on_update(1u, input.view(4u, 65u)).update()
           << shader(heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
           << target.copy_to(luisa::span{output}) << synchronize();
    auto errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto j = 4u + (i % 16u) * 4u;
        auto b = (words[4u + i % 260u / 4u] >> (8u * (i % 4u))) & 255u;
        auto h = (words[4u + i % 130u / 2u] >> (16u * (i % 2u))) & 65535u;
        auto bytes = reinterpret_cast<const std::byte *>(words.data() + 4u);
        uint16_t half_word{};
        uint word{};
        uint64_t wide{};
        std::memcpy(&half_word, bytes + i % 259u, sizeof(half_word));
        std::memcpy(&word, bytes + i % 257u, sizeof(word));
        std::memcpy(&wide, bytes + i % 253u, sizeof(wide));
        auto expected = make_uint4((words[j] ^ words[j + 2u]) + half_word, (words[j + 1u] + words[j + 3u]) ^ word,
                                   (b + (h << 8u)) ^ static_cast<uint>(wide),
                                   (words[5u + (i % 32u) * 2u] + 260u + 16u) ^ static_cast<uint>(wide >> 32u));
        if (!all(output[i] == expected)) {
            if (!errors) { LUISA_WARNING("Bindless pixel {} is {}, expected {}.", i, output[i], expected); }
            ++errors;
        }
    }
    expect(errors == 0u) << errors << "incorrect bindless view pixels";
}

void run_half_derivatives(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p) noexcept {
        auto dx = ddx(cast<half2>(p.xy() * .25f));
        auto dy = ddy(cast<half>(p.y * -.5f));
        return make_float4(cast<float2>(dx), cast<float>(dy), p.x);
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors result{};
    stream << vertices.copy_from(luisa::span{fullscreen})
           << shader().draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
           << target.copy_to(luisa::span{result}) << synchronize();
    auto errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto expected = make_float4(.25f, 0.f, -.5f, (i % extent) + .5f);
        if (!all(abs(result[i] - expected) < .00001f)) { ++errors; }
    }
    expect(errors == 0u) << errors << "incorrect scalar or vector half derivatives";
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }
    MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
    if (!dc) { return 1; }
    auto &device = dc->device;
    "raster_disjoint_mip_views"_test = [&] {
        auto stream = device.create_stream(StreamTag::GRAPHICS);
        auto vertices = device.create_buffer<float4>(3u);
        auto mesh = position_mesh();
        auto image = device.create_image<float>(PixelStorage::FLOAT4, 2u * extent, 2u * extent, 2u, false, true);
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, ImageFloat src) noexcept { return src.read(make_uint2(p.xy()) * 2u) + .25f; };
        auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
        Colors result{};
        stream << vertices.copy_from(luisa::span{fullscreen})
               << device.extension<RasterExt>()->clear_render_target(image.view(), make_float4(.5f))
               << shader(image.view()).draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, image.view(1u))
               << image.view(1u).copy_to(luisa::span{result}) << synchronize();
        expect(std::ranges::all_of(result, [](float4 c) { return all(c == make_float4(.75f)); }));
    };
    "raster_half_derivatives"_test = [&] {
        if (supported(device, "shader_float16")) { run_half_derivatives(device); }
    };
    "raster_helper_loops"_test = [&] {
        if (supported(device, "fragment_stores_and_atomics")) { run_helper_loops(device); }
    };
    "dx_captured_views"_test = [&] {
        if (*backend == "dx") { run_captured_views(device); }
    };
    "raster_contracts"_test = [&] {
        if (supported(device, "fragment_stores_and_atomics")) { run_raster_contracts(device, io, *backend); }
    };
    "raster_indirect_print"_test = [&] {
        if (supported(device, "fragment_stores_and_atomics")) { run_indirect_print(device); }
    };
    "dx_large_bindless_updates"_test = [&] {
        if (*backend != "dx") return;
        auto stream = device.create_stream();
        auto a = device.create_buffer<uint>(4u);
        auto b = device.create_buffer<uint>(8u);
        auto heap = device.create_bindless_array(524288u, BindlessSlotType::BUFFER_ONLY);
        auto result = device.create_buffer<uint>(3u);
        auto read = device.compile(Kernel1D{[](BindlessVar h, BufferUInt r, UInt i) noexcept { r.write(i, h.buffer<uint>(524287u, true).size()); }});
        auto probe = device.compile(Kernel1D{[](BindlessVar h, BufferUInt r) noexcept {
            r.write(0u, h.buffer<uint>(0u, true).read(0u));
            r.write(1u, h.buffer<uint>(524287u, true).read(0u));
        }});
        std::array<uint, 3u> n{1u, 1u, 1u};
        stream << probe(heap, result).dispatch(1u) << result.copy_to(n.data()) << synchronize();
        expect(n[0] == 0u && n[1] == 0u) << "typed null pages before any update";
        CommandList list;
        auto i = 0u;
        for (auto buf : {a.view(), b.view(), a.view()}) {
            list << heap.emplace_on_update(524287u, buf).update() << read(heap, result, i++).dispatch(1u);
        }
        list << result.copy_to(n.data());
        stream << list.commit() << synchronize();
        expect(n[0] == 4u && n[1] == 8u && n[2] == 4u) << n[0] << n[1] << n[2];
    };
    "raster_bindless_updates"_test = [&] { run_bindless_updates(device); };
    "raster_bindless_tails"_test = [&] { run_bindless_tails(device); };
    "raster_bindless_views"_test = [&] { run_bindless_views(device); };
    "raster_spilled_draws"_test = [&] {
        if (*backend == "dx") { run_spilled_draws(device); }
    };
    "raster_indirect_records"_test = [&] {
        if (supported(device, "geometry_shader") && supported(device, "fragment_stores_and_atomics")) { run_indirect_records(device); }
    };
    "texture_derivatives"_test = [&] { run_texture_derivatives(device, *backend); };
    "surface_trace"_test = [&] {
        if (supported(device, "ray_query")) { run_surface_trace(device); }
    };
    "raster_print_limit"_test = [&] {
        if (supported(device, "fragment_stores_and_atomics")) { run_print_limit(device); }
    };
    "bindless_print_and_archive"_test = [&] {
        if (supported(device, "vertex_pipeline_stores_and_atomics") && supported(device, "fragment_stores_and_atomics")) { run_bindless_print(device); }
    };
    "captured_and_dynamic_resources"_test = [&] {
        if (supported(device, "vertex_pipeline_stores_and_atomics") && supported(device, "fragment_stores_and_atomics")) { run_resources(device, io, *backend); }
    };
}
