#pragma once

#include <gufo/ext/speculative_verifier.hpp>
#include <memory>

#include "src/models/ling32_air/ling_gpu.hpp"

namespace gufo::models::ling32_air {

#if defined(ENGINE_ENABLE_HIP)

/// Binds the Ling GPU model to the core-neutral speculative verifier through
/// the `ISpeculativeTargetExecutor` contract. The verifier owns the adapter
/// for its lifetime. KDA recurrent state snapshots/restores through
/// `LingGpuModel::SaveState`/`RestoreState`; the MLA KV cache suffix is
/// truncated on restore. `session` selects the target model's independent
/// recurrent/KV state slot.
[[nodiscard]] std::unique_ptr<speculative::SpeculativeVerifier>
CreateLingSpeculativeVerifier(LingGpuModel& target,
                              std::unique_ptr<speculative::IDraftBackend> draft,
                              speculative::SpeculativeOptions options = {},
                              std::uint32_t session = 0);

/// Component-cache slots own the draft backend and outlive the verifier.
[[nodiscard]] std::unique_ptr<speculative::SpeculativeVerifier>
CreateLingSpeculativeVerifier(LingGpuModel& target,
                              speculative::IDraftBackend& draft,
                              speculative::SpeculativeOptions options = {},
                              std::uint32_t session = 0);

#endif  // defined(ENGINE_ENABLE_HIP)

}  // namespace gufo::models::ling32_air
