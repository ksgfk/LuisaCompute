#pragma once

#include <cstdint>

namespace lc::dxil {

struct DxBindlessPage {
    static constexpr uint32_t shift = 8u;
    static constexpr uint32_t slots = 1u << shift;
    static constexpr uint32_t buffer_words = 1u + slots / 16u;
};

namespace texture_access {
inline constexpr uint8_t full_chain = 1u;
inline constexpr uint8_t base_only = 2u;
inline constexpr uint8_t sampling_mask = full_chain | base_only;
inline constexpr uint8_t typed_load = 4u;
[[nodiscard]] constexpr bool valid(uint8_t value) noexcept {
    return !(value & ~(sampling_mask | typed_load)) && (value & sampling_mask) != sampling_mask;
}
}// namespace texture_access
}// namespace lc::dxil
