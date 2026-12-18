#pragma once
#include <Resource/Resource.h>
#include <memory>
#include <atomic>
#include <Resource/DefaultBuffer.h>
#include <luisa/vstl/lockfree_array_queue.h>
#include <DXRuntime/EnhancedBarrierTracker.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/core/first_fit.h>
namespace lc::dx {
using namespace luisa::compute;
class DescriptorHeap;
class TextureBase;
class CommandBufferBuilder;
class EnhancedBarrierTracker;
class BindlessArray final : public Resource {
public:
    struct TrackedEntry {
        size_t ref_count{0u};
        uint64_t canonical{0u};
        bool is_buffer{false};
    };
    using Map = vstd::HashMap<size_t, TrackedEntry>;
    using CanonicalMap = vstd::HashMap<uint64_t, size_t>;
    using MapIndex = typename Map::Index;
    struct BindlessStruct {
        static constexpr auto n_pos = std::numeric_limits<uint>::max();
        static constexpr auto mask = (1u << 28u) - 1;
        uint buffer = n_pos;
        uint tex2D = n_pos;
        uint tex3D = n_pos;
    };

    static_assert(sizeof(BindlessStruct) == 12u);

private:
    BindlessSlotType _type;
    uint _size;
    // Reordering can run ahead of recording by a whole command list. Each
    // mixed slot has three references, each typed slot has one.
    vstd::vector<MapIndex> _pending;
    vstd::vector<uint64_t> _recorded;
    Map _recorded_refs;
    CanonicalMap _recorded_textures;
    vstd::HashMap<uint64_t, Resource const *> _depth_views;
    vstd::vector<BindlessStruct> _mixed;
    struct HostPage {
        luisa::unique_ptr<DescriptorHeap> staging;
        vstd::vector<MapIndex> pending;
        vstd::vector<uint64_t> recorded;
    };
    vstd::vector<HostPage> _host_pages;
    [[nodiscard]] HostPage &_host_page(size_t index);
    D3D12_SHADER_RESOURCE_VIEW_DESC _null_srv{};
    Map ptrMap;
    CanonicalMap _canonical_buffer_map;
    CanonicalMap _canonical_texture_map;
    mutable std::mutex mtx;
    DefaultBuffer buffer;
    using Page = std::shared_ptr<luisa::FirstFit::Node>;
    using Table = vstd::vector<Page>;
    std::shared_ptr<Table> _pages;
    vstd::vector<uint> _words;
    [[nodiscard]] Page _allocate_table(uint count);
    void _track_canonical_add(uint64_t canonical, bool is_buffer) noexcept;
    void _track_canonical_remove(uint64_t canonical, bool is_buffer) noexcept;
    void Deref(MapIndex &index);
    MapIndex AddIndex(size_t ptr);
    void _record_reference(size_t index, uint64_t handle);
    template<typename T>
    void _bind(vstd::span<const T> mods);
    std::atomic_bool _published{false};

public:
    void Lock() const {
        mtx.lock();
    }
    void Unlock() const {
        mtx.unlock();
    }
    [[nodiscard]] bool contains_recorded_texture(ID3D12Resource *texture) const noexcept {
        std::lock_guard lock{mtx};
        return static_cast<bool>(_recorded_textures.find(reinterpret_cast<uint64_t>(texture)));
    }
    void record_reads(EnhancedBarrierTracker &tracker, EnhancedBarrierTracker::Usage usage);
    // Caller must hold the bindless lock.
    [[nodiscard]] bool ContainsPendingCanonical(uint64_t canonical_handle, bool is_buffer) const noexcept {
        return is_buffer ?
                   static_cast<bool>(_canonical_buffer_map.find(canonical_handle)) :
                   static_cast<bool>(_canonical_texture_map.find(canonical_handle));
    }
    [[nodiscard]] size_t PendingResourceCount() const noexcept {
        return ptrMap.size();
    }
    [[nodiscard]] bool HasPendingBuffers() const noexcept {
        return !_canonical_buffer_map.empty();
    }
    [[nodiscard]] bool HasPendingTextures() const noexcept {
        return !_canonical_texture_map.empty();
    }
    // Caller must hold the bindless lock. Bind() updates this map in command
    // order, so it is the dispatch-time resource snapshot for reordering.
    template<typename F>
    void TraversePendingResources(F &&visitor) const noexcept {
        for (auto iter = ptrMap.begin(); iter != ptrMap.end(); ++iter) {
            visitor(static_cast<uint64_t>(iter->first));
        }
    }
    using Property = vstd::variant<
        BufferView,
        std::pair<TextureBase const *, Sampler>>;
    void Bind(vstd::span<const BindlessArrayUpdateCommand::Modification> mods);
    void Bind(vstd::span<const BindlessArrayUpdateCommand::BufferModification> mods);
    void Bind(vstd::span<const BindlessArrayUpdateCommand::Texture2DModification> mods);
    void Bind(vstd::span<const BindlessArrayUpdateCommand::Texture3DModification> mods);
    [[nodiscard]] BufferView bind_table(CommandBufferBuilder &builder);
    [[nodiscard]] bool has_stable_table() const noexcept {
        return _type == BindlessSlotType::MULTIPLE || _published.load(std::memory_order_acquire);
    }
    static bool changes(const BindlessArrayUpdateCommand &cmd);
    void PreProcessStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker) const;
    void UpdateStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker,
        vstd::span<const BindlessArrayUpdateCommand::Modification> mods);
    template<typename T>
    void _UpdateStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker,
        vstd::span<const T> mods);
    void UpdateStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker,
        vstd::span<const BindlessArrayUpdateCommand::BufferModification> mods);
    void UpdateStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker,
        vstd::span<const BindlessArrayUpdateCommand::Texture2DModification> mods);
    void UpdateStates(
        CommandBufferBuilder &builder,
        EnhancedBarrierTracker &tracker,
        vstd::span<const BindlessArrayUpdateCommand::Texture3DModification> mods);

    DefaultBuffer const *BindlessBuffer() const { return &buffer; }
    [[nodiscard]] uint size() const { return _size; }
    Tag get_tag() const override { return Tag::BindlessArray; }
    BindlessArray(
        Device *device,
        uint arraySize,
        BindlessSlotType type);
    ~BindlessArray();
    ID3D12Resource *GetResource() const override {
        return buffer.GetResource();
    }
};
}// namespace lc::dx
