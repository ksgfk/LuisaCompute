#pragma once

#include <array>
#include <luisa/core/stl/string.h>
#include <luisa/ast/type.h>
#include <luisa/runtime/rhi/pixel.h>
#include <luisa/core/stl/vector.h>

namespace luisa::compute {

enum class VertexAttributeType : uint8_t {
    Position,
    Normal,
    Tangent,
    Color,
    UV0,
    UV1,
    UV2,
    UV3
};

constexpr size_t kVertexAttributeCount = static_cast<size_t>(VertexAttributeType::UV3) + 1;
namespace detail {
inline constexpr std::array<luisa::string_view, kVertexAttributeCount> raster_attribute_names{
    "Position", "Normal", "Tangent", "Color", "UV0", "UV1", "UV2", "UV3"};
[[nodiscard]] consteval bool valid_raster_semantic(luisa::string_view name) noexcept {
    for (auto attribute : raster_attribute_names) {
        if (attribute == name) { return true; }
    }
    return name == "VertexID" || name == "InstanceID";
}
}// namespace detail

struct VertexAttribute {
    VertexAttributeType type;
    PixelFormat format;
};

}// namespace luisa::compute

