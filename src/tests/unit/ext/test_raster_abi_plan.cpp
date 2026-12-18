#include "ut/ut.hpp"
#include <cstring>
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>

#include <luisa/xir/translators/ast2xir.h>
#include <shader_abi/raster_draw.h>
#include <xir/raster_stage.h>

using namespace boost::ut;
using namespace luisa;
using namespace luisa::compute;

struct CustomPosition {
    float4 xyzw;
    LUISA_RASTER_VERTEX_INPUT(Position)
};
LUISA_STRUCT(CustomPosition, xyzw) {};

struct DuplicatePosition {
    float4 a, b;
    LUISA_RASTER_VERTEX_INPUT(Position, Position)
};
LUISA_STRUCT(DuplicatePosition, a, b) {};

struct BadVertexID {
    float4 xyzw;
    float id;
    LUISA_RASTER_VERTEX_INPUT(Position, VertexID)
};
LUISA_STRUCT(BadVertexID, xyzw, id) {};

struct NonFlatInteger {
    float4 position;
    uint tag;
    LUISA_RASTER_VARYING_INTERPOLATION(CENTER_PERSPECTIVE)
};
LUISA_STRUCT(NonFlatInteger, position, tag) {};

struct NineColors {
    float x0, x1, x2, x3, x4, x5, x6, x7, x8;
};
LUISA_STRUCT(NineColors, x0, x1, x2, x3, x4, x5, x6, x7, x8) {};

static_assert(luisa::compute::detail::valid_raster_semantic("InstanceID"));
static_assert(!luisa::compute::detail::valid_raster_semantic("Postion"));
namespace {

luisa::string rejection(luisa::string_view test) {
    MeshFormat mesh;
    auto pos = VertexAttributeType::Position;
    auto format = PixelFormat::RGBA32F;
    if (test == "compressed") { format = PixelFormat::BC1UNorm; }
    if (test == "packed_int") { format = PixelFormat::R10G10B10A2UInt; }
    if (test == "srgb") { format = PixelFormat::RGBA8SRGB; }
    if (test == "r11") { format = PixelFormat::R11G11B10F; }
    if (test != "empty" && test != "custom_absent") { mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, format}}); }
    if (test == "custom_subset" || test == "custom_absent") { mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Color, format}}); }
    if (test == "empty_stream") { mesh.emplace_vertex_stream({}); }
    if (test == "duplicate") { mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, format}}); }
    if (test == "five_streams") {
        for (auto attr : {VertexAttributeType::Normal, VertexAttributeType::Tangent,
                          VertexAttributeType::Color, VertexAttributeType::UV0}) {
            mesh.emplace_vertex_stream(std::array{VertexAttribute{attr, format}});
        }
    }
    ShaderOption option{.enable_cache = false};
    if (test == "native_include") { option.native_include = "unsupported"; }
    auto compile = [&](auto &v, auto &p) -> luisa::string {
        RasterKernel<std::decay_t<decltype(v)>, std::decay_t<decltype(p)>> kernel{v, p};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
        if (!plan.diagnostic.empty()) { return plan.diagnostic; }
        for (auto role : {lc::raster::Stage::vertex, lc::raster::Stage::fragment}) {
            auto stage = role == lc::raster::Stage::vertex ? xir::RasterStage::VERTEX : xir::RasterStage::FRAGMENT;
            auto module = xir::ast_to_xir_translate(plan.function(role), {.raster_stage = stage});
            auto info = lc::raster::analyze_stage(plan, role, *module);
            if (!info.diagnostic.empty()) { return info.diagnostic; }
        }
        return {};
    };
    RasterStageKernel vertex = [test](Var<AppData> v) noexcept {
        Float w = 1.f;
        if (test == "vertex_front") { w = select(0.f, 1.f, raster_is_front_face()); }
        if (test == "vertex_bary") { w = raster_barycentrics().x; }
        if (test == "vertex_ddx") { w = ddx(v.position.x); }
        if (test == "vertex_discard") {
            $if (v.position.x < 0.f) { raster_discard(); };
        }
        return make_float4(v.position, w);
    };
    if (test == "custom" || test == "custom_subset" || test == "custom_absent" || test == "custom_wrong_type") {
        if (test == "custom_wrong_type") {
            mesh = MeshFormat{};
            mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, PixelFormat::RGBA32UInt}});
        }
        RasterStageKernel v = [](Var<CustomPosition> input) noexcept { return input.xyzw; };
        RasterStageKernel p = [](Float4 value) noexcept { return value; };
        return compile(v, p);
    }
    if (test == "custom_duplicate") {
        RasterStageKernel v = [](Var<DuplicatePosition> input) noexcept { return input.a + input.b; };
        RasterStageKernel p = [](Float4 value) noexcept { return value; };
        return compile(v, p);
    }
    if (test == "custom_id") {
        RasterStageKernel v = [](Var<BadVertexID> input) noexcept { return input.xyzw; };
        RasterStageKernel p = [](Float4 value) noexcept { return value; };
        return compile(v, p);
    }
    if (test == "no_output") {
        RasterStageKernel p = [](Float4) noexcept {};
        return compile(vertex, p);
    }
    if (test == "interpolation") {
        RasterStageKernel v = [](Var<AppData> input) noexcept {
            Var<NonFlatInteger> out;
            out.position = make_float4(input.position, 1.f);
            out.tag = input.vertex_id;
            return out;
        };
        RasterStageKernel p = [](Var<NonFlatInteger> v) noexcept { return cast<float>(v.tag); };
        return compile(v, p);
    }
    if (test == "too_many") {
        RasterStageKernel p = [](Float4 position) noexcept {
            Var<NineColors> value;
            value.x0 = position.x;
            return value;
        };
        return compile(vertex, p);
    }
    if (test == "root_limit") {
        RasterStageKernel p = [](Float4, ArrayUInt<16384u> table, UInt index) noexcept { return table[index]; };
        return compile(vertex, p);
    }
    if (test == "split_limit") {
        RasterStageKernel v = [](Var<AppData> input, Float w) noexcept {
            return make_float4(input.position, w);
        };
        RasterStageKernel p = [](Float4 pos, ArrayFloat<16384u> values) noexcept {
            return values[cast<uint>(pos.x)];
        };
        return compile(v, p);
    }
    if (test == "ray_query") {
        RasterStageKernel p = [](Float4 position, AccelVar scene) noexcept {
            auto ray = make_ray(position.xyz(), make_float3(0.f, 0.f, -1.f), 0.f, 10.f);
            auto query = scene.query(ray, {});
            UInt count = 0u;
            $while (query.proceed()) { count += 1u; };
            return count;
        };
        return compile(vertex, p);
    }
    RasterStageKernel fragment = [test](Float4 p) noexcept {
        if (test == "partial_depth") {
            $if (p.x < 4.f) { raster_set_z_depth(.4f); };
        }
        if (test == "partial_switch") {
            $switch (cast<uint>(p.x)) {
                $case (0u) { raster_set_z_depth(.1f); };
                $case (1u) { raster_discard(); };
            };
        }
        if (test == "zero_trip") {
            $for (i, cast<uint>(p.x)) { raster_set_z_depth(cast<float>(i)); };
        }
        if (test == "nested_depth") {
            $while (p.y > 1.f) { p.y -= 1.f; };
            $if (p.x < 2.f) {
                $if (p.y > .5f) { raster_discard(); };
                raster_set_z_depth(.2f);
            }
            $else { raster_set_z_depth(.4f); };
        }
        if (test == "mixed_depth") {
            $if (p.x < 4.f) { raster_set_z_depth(.4f); }
            $else { raster_set_z_depth_less_equal(.3f); };
        }
        if (test == "dispatch") { p.x = cast<float>(dispatch_x()); }
        if (test == "fragment_base") { p.y = cast<float>(raster_base_instance()); }
        return p;
    };
    return compile(vertex, fragment);
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto reject = [](const char *name, const char *reason) {
        boost::ut::test(name) = [=] {
            auto diagnostic = rejection(name);
            expect(diagnostic.find(reason) != luisa::string::npos) << name << diagnostic;
        };
    };
    "dead_switch_discard_prefers_inner_loop_exit"_test = [] {
        for (bool repeat : {false, true}) {
            xir::Module module;
            xir::XIRBuilder b;
            auto *f = module.create_raster_stage(nullptr, xir::RasterStage::FRAGMENT);
            auto *value = f->create_value_argument(Type::of<float>());
            auto *index = f->create_value_argument(Type::of<uint>());
            auto *cond = f->create_value_argument(Type::of<bool>());
            b.set_insertion_point(f->create_body_block());
            auto *loop = b.simple_loop();
            auto *done = loop->create_merge_block();
            auto *body = loop->create_body_block();
            b.set_insertion_point(body);
            auto *outer = b.if_(cond);
            auto *join = outer->create_merge_block();
            outer->set_false_target(join);
            b.set_insertion_point(outer->create_true_block());
            auto *inner = b.switch_(index);
            inner->create_merge_block();
            auto *kill = inner->create_case_block(0u);
            b.set_insertion_point(kill);
            b.raster_discard();
            b.set_insertion_point(inner->create_default_block());
            auto *exit = f->create_basic_block();
            b.br(exit);
            b.set_insertion_point(exit);
            if (repeat) { b.continue_(body); } else { b.break_(done); }
            b.set_insertion_point(join);
            b.break_(done);
            b.set_insertion_point(done);
            b.call(Type::of<float>(), xir::ThreadGroupOp::RASTER_QUAD_DDX, {value});
            b.return_void();
            auto quads = lc::raster::prepare_fragment_quads(module);
            expect(quads.protect && quads.discard && !quads.invalid_discard);
            auto *term = kill->terminator();
            if (repeat) {
                expect(term->isa<xir::ContinueInst>() && static_cast<xir::ContinueInst *>(term)->target_block() == body);
            } else {
                expect(term->isa<xir::BreakInst>() && static_cast<xir::BreakInst *>(term)->target_block() == done);
            }
        }
    };
    "nonvoid_discard_without_quad_continuation"_test = [] {
        xir::Module module;
        xir::XIRBuilder b;
        auto *type = Type::of<float>();
        auto *callee = module.create_callable(type);
        b.set_insertion_point(callee->create_body_block());
        b.raster_discard();
        auto *f = module.create_raster_stage(nullptr, xir::RasterStage::FRAGMENT);
        b.set_insertion_point(f->create_body_block());
        auto *value = b.call(type, callee, {});
        b.call(type, xir::ThreadGroupOp::RASTER_QUAD_DDX, {value});
        b.return_void();
        expect(lc::raster::prepare_fragment_quads(module).invalid_discard);
    };
    "raster_packed_uint_color"_test = [] {
        expect(lc::raster::format_element(PixelFormat::R10G10B10A2UInt) == Type::of<uint32_t>());
        expect(lc::raster::format_element(PixelFormat::R10G10B10A2UNorm) == Type::of<float>());
    };
    "raster_blend_pipeline_key"_test = [] {
        RasterState state{};
        state.blend_state = {true, BlendOp::Max, BlendWeight::One, BlendWeight::Zero};
        expect(state.blend_state.target_mask == 0xffu);
        auto check = [&](uint8_t mask, uint32_t count, uint8_t expected) {
            state.blend_state.target_mask = mask;
            auto key = lc::raster::pipeline_state(state, count);
            auto blend = key.blend_state;
            expect(blend.enable_blend == (expected != 0u));
            if (expected) {
                expect(blend.target_mask == expected);
                expect(blend.op == BlendOp::Max);
            } else {
                auto disabled = RasterState{};
                expect(std::memcmp(&key, &disabled, sizeof(key)) == 0);
            }
        };
        check(0xffu, 8u, 0xffu);
        check(0xffu, 0u, 0u);
        check(0xfdu, 2u, 1u);
        check(0xfcu, 2u, 0u);
        check(0u, 8u, 0u);
        state.blend_state.enable_blend = false;
        check(0xffu, 2u, 0u);
    };
    "custom_vertex_input"_test = [] {
        auto error = rejection("custom");
        expect(error.empty()) << error;
    };
    reject("custom_duplicate", "Duplicate raster vertex input semantic");
    reject("custom_wrong_type", "does not match the format's numeric type");
    "custom_mesh_superset"_test = [] { expect(rejection("custom_subset").empty()); };
    reject("custom_absent", "semantic is absent from MeshFormat");
    reject("custom_id", "Raster system IDs must be unique uint fields");
    reject("empty", "Raster meshes require 1 to 4 vertex streams");
    reject("empty_stream", "Raster vertex streams cannot be empty");
    reject("five_streams", "Raster meshes require 1 to 4 vertex streams");
    reject("duplicate", "Invalid or duplicated raster vertex attribute semantic");
    reject("compressed", "Unsupported raster vertex format");
    reject("packed_int", "Unsupported raster vertex format");
    reject("srgb", "Unsupported raster vertex format");
    reject("r11", "Unsupported raster vertex format");
    reject("interpolation", "Integer raster varyings require flat interpolation");
    "interpolated_depth_only"_test = [] { expect(rejection("no_output").empty()); };
    reject("too_many", "Raster output requires 1 to 8 color targets");
    reject("partial_depth", "Every non-discard fragment return must write depth");
    reject("partial_switch", "Every non-discard fragment return must write depth");
    reject("zero_trip", "Every non-discard fragment return must write depth");
    "nested_depth"_test = [] {
        auto diagnostic = rejection("nested_depth");
        expect(diagnostic.empty()) << diagnostic;
    };
    reject("mixed_depth", "Raster fragment depth qualifiers must match");
    reject("vertex_bary", "Raster barycentrics are fragment-only");
    reject("vertex_front", "Raster front facing is fragment-only");
    reject("vertex_ddx", "Invalid thread-group operation in raster stage");
    reject("vertex_discard", "Raster discard is fragment-only");
    reject("fragment_base", "Raster base instance is vertex-only");
    reject("dispatch", "Invalid raster special register");
    reject("ray_query", "Stateful ray queries are invalid in raster stages");
    reject("root_limit", "Raster root arguments exceed 64 KiB");
    reject("split_limit", "Raster root arguments exceed 64 KiB");
    reject("native_include", "Native XIR raster stages do not support native_include");
    "raster_aot_rejects_implicit_bindings"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        auto capture = BufferView<float4>{nullptr, 1u, 16u, 0u, 4u, 4u};
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [&](Float4 p) noexcept { return p + capture->read(0u); };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto jit = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        expect(jit.diagnostic.empty() && jit.bindings.size() == 1u) << jit.diagnostic;
        ShaderOption aot{};
        aot.compile_only = true;
        aot.name = "captured.bin";
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), aot);
        expect(plan.diagnostic_stage == lc::raster::Stage::fragment);
        expect(plan.diagnostic == "Raster AOT cannot contain implicit bindings.") << plan.diagnostic;
        expect(jit.validate(aot).message == plan.diagnostic);
    };
    "raster_packed_attribute_alignment"_test = [] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept { return p; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        for (auto format : {PixelFormat::R8UInt, PixelFormat::R16UInt, PixelFormat::RGBA8UInt}) {
            MeshFormat mesh;
            mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Color, format},
                                                  VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
            auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
            if (format != PixelFormat::RGBA8UInt) {
                expect(plan.diagnostic.find("Misaligned") != luisa::string::npos) << plan.diagnostic;
                continue;
            }
            expect(plan.diagnostic.empty()) << plan.diagnostic;
            expect(plan.mesh.valid() && plan.mesh.matches(mesh));
            expect(plan.mesh.attributes[1].offset == 4u && plan.mesh.strides[0] == 20u);
            plan.mesh.attributes[0].storage = static_cast<uint8_t>(PixelFormat::R8UInt);
            plan.mesh.attributes[1].offset = 1u;
            plan.mesh.strides[0] = 17u;
            expect(!plan.mesh.valid());
        }
    };
    "raster_attachment_and_mesh_boundaries"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, ArrayFloat<16384u> values) noexcept { return values[cast<uint>(p.x)]; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        expect(plan.diagnostic.empty() && plan.validate({}).message.empty()) << plan.diagnostic;
        lc::raster::Interface layout{plan.mesh, 1u, lc::raster::Depth::none};
        expect(layout.valid());
        if (!layout.valid()) { return; }
        auto view = VertexBufferView{BufferView<float4>{nullptr, 1u, 16u, 16u, 4u, 5u}};
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{view}, 3u, 1u, 0u, 1);
        scene.emplace_back(std::array{view}, BufferView<uint>{nullptr, 2u, 4u, 4u, 3u, 4u}, 1u, 0u);
        scene.emplace_back(std::array{view}, BufferView<uint16_t>{nullptr, 3u, 2u, 2u, 3u, 4u}, 1u, 0u, -1);
        auto direct = lc::raster::draw_range(scene[0]);
        auto wide = lc::raster::draw_range(scene[1]);
        auto narrow = lc::raster::draw_range(scene[2]);
        expect(!direct.indexed() && direct.count == 3u);
        expect(wide.indexed() && wide.format == IndexFormat::UInt32 && wide.size_bytes() == 12u);
        expect(narrow.indexed() && narrow.format == IndexFormat::UInt16 && narrow.offset == 2u &&
               narrow.size_bytes() == 6u && narrow.count == 3u);
        auto visits = 0u;
        for (auto &item : scene) {
            lc::raster::validate_mesh(plan.mesh, item, [&](uint64_t handle) {
                ++visits;
                return handle == 1u ? 80u : (handle == 2u ? 16u : 8u);
            });
        }
        expect(visits == 5u);
        RasterState state{};
        state.depth_state.enable_depth = true;
        state.stencil_state.enable_stencil = true;
        DrawRasterSceneCommand draw{0u, {}, 0u, {}, 1u, {}, std::move(scene), {1u, 1u, 7u, 7u}, state, &mesh};
        lc::raster::Attachments attachments{.depth = DepthFormat::D24S8};
        attachments.add(8u, 8u);
        attachments.add(8u, 8u);
        attachments.validate(layout, draw);
        expect(lc::raster::has_primitives(draw));
    };
    "raster_draw_attachment_feedback"_test = [] {
        std::array<Argument::Texture, 8u> targets{};
        targets[0] = {11u, 1u};
        auto draw = [&](Argument arg, bool write_depth) {
            luisa::vector<std::byte> bytes(sizeof(Argument));
            std::memcpy(bytes.data(), &arg, sizeof(arg));
            RasterState state{};
            state.depth_state.enable_depth = true;
            state.depth_state.write = write_depth;
            return DrawRasterSceneCommand{1u, std::move(bytes), 1u, targets, 1u, {22u, 0u}, {}, {0u, 0u, 1u, 1u}, state, nullptr};
        };
        auto overlaps = [](const Argument &a, uint64_t target) {
            return a.tag == Argument::Tag::TEXTURE ? a.texture.handle == target :
                   a.bindless_array.handle == 33u && target == 11u;
        };
        auto tex = [](uint64_t handle, uint32_t mip) { return Argument{.tag = Argument::Tag::TEXTURE, .texture = {handle, mip}}; };
        auto first = draw(tex(44u, 0u), true);
        auto direct = draw(tex(11u, 0u), true);
        auto heap = draw({.tag = Argument::Tag::BINDLESS_ARRAY, .bindless_array = {33u}}, true);
        auto reads = [&](const auto &next) {
            return lc::raster::attachment_feedback(next, luisa::span<const Argument>{}, overlaps);
        };
        expect(lc::raster::continuation(first, direct) == &direct && reads(direct));
        expect(lc::raster::continuation(first, heap) == &heap && reads(heap));
        expect(!reads(first) && !reads(draw(tex(11u, 2u), true)));
        expect(reads(draw(tex(22u, 0u), true)) && !reads(draw(tex(22u, 0u), false)));
        expect(lc::raster::attachment_feedback(first, std::array{tex(11u, 1u)}, overlaps));
    };
}
