#pragma once

#include <luisa/ast/function.h>
#include <luisa/dsl/raster/raster_func.h>
#include <luisa/dsl/raster/raster_interpolation.h>
#include <luisa/dsl/struct.h>
#include <luisa/runtime/raster/app_data.h>
#include <luisa/runtime/raster/vertex_attribute.h>
LUISA_STRUCT(luisa::compute::AppData, position, normal, tangent, color, uv, vertex_id, instance_id) {};

/// Match a reflected vertex input to a subset of the mesh by semantic, in field order.
/// Use Position, Normal, Tangent, Color, UV0 through UV3, and optional
/// uint VertexID and InstanceID fields. Normalized and float formats are
/// read as float, signed and unsigned formats as int and uint respectively.
#define LUISA_RASTER_VERTEX_INPUT_ATTRIBUTE(semantic) \
    [] { \
        static_assert(::luisa::compute::detail::valid_raster_semantic(#semantic), "Unknown raster vertex semantic: " #semantic); \
        return ::luisa::compute::Attribute{::luisa::string{"raster_vertex"}, ::luisa::string{#semantic}}; \
    }()

#define LUISA_RASTER_VERTEX_INPUT(...)                                                   \
    [[nodiscard]] static auto luisa_compute_member_attributes() noexcept {                \
        return std::array{LUISA_MAP_LIST(LUISA_RASTER_VERTEX_INPUT_ATTRIBUTE, __VA_ARGS__)}; \
    }

namespace luisa::compute {
/// A void fragment stage requires a depth/stencil attachment. With no explicit
/// depth output it uses interpolated depth. An explicit depth output must be
/// written on every non-discard return.
template<typename VertCallable, typename PixelCallable>
class RasterKernel;
LUISA_DSL_API void check_vert_ret_type(Type const *type);
template<typename VertRet, typename MeshInput, typename... VertArgs, typename PixelRet, typename... PixelArgs>
class RasterKernel<RasterStageKernel<VertRet(MeshInput, VertArgs...)>, RasterStageKernel<PixelRet(VertRet, PixelArgs...)>> {

public:
    using VertexKernel = RasterStageKernel<VertRet(MeshInput, VertArgs...)>;
    using PixelKernel = RasterStageKernel<PixelRet(VertRet, PixelArgs...)>;
    using RasterShaderType = RasterShader<VertArgs..., PixelArgs...>;

private:
    luisa::shared_ptr<const detail::FunctionBuilder> _vert;
    luisa::shared_ptr<const detail::FunctionBuilder> _pixel;

public:
    RasterKernel(VertexKernel const &vert, PixelKernel const &pixel) noexcept
        : _vert{vert.function_builder()},
          _pixel{pixel.function_builder()} {
        // Structure's first element must be float4 as position
        check_vert_ret_type(Type::template of<VertRet>());
    }
    RasterKernel(RasterKernel const &) = default;
    RasterKernel(RasterKernel &&) = default;
    RasterKernel &operator=(RasterKernel const &) = default;
    RasterKernel &operator=(RasterKernel &&) = default;
    [[nodiscard]] auto vert() const noexcept { return Function{_vert.get()}; }
    [[nodiscard]] auto pixel() const noexcept { return Function{_pixel.get()}; }
};

}// namespace luisa::compute
