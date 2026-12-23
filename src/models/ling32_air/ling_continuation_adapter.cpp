#include "src/models/ling32_air/ling_continuation_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace gufo::models::ling32_air {
namespace {

using cache::Rows;
using cache::TransferResult;

// Position followed by temporal, height and width axes. No struct padding.
using DraftHeader = std::array<std::uint32_t, 4>;

// Pieces can arrive out of order. A byte count alone can hide a gap behind
// a duplicate piece. Track ranges, not a bitmap the size of the KDA state.
using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;

bool Complete(Coverage& ranges, std::size_t total) {
  std::ranges::sort(ranges);
  std::size_t next = 0;
  for (const auto& [first, end] : ranges) {
    if (first != next) {
      return false;
    }
    next = end;
  }
  return next == total;
}

void CheckPiece(const cache::ComponentDescriptor& d, std::size_t offset,
                std::size_t size) {
  if (d.kind != cache::ComponentKind::kPrivateState || !size ||
      offset > d.state_bytes || size > d.state_bytes - offset) {
    throw std::invalid_argument("invalid Ling private byte range");
  }
}

// Split at the header/hidden boundary even for unaligned byte offsets.
template<class Header, class Hidden, class Copy>
void DraftPiece(std::size_t offset, std::size_t size, Header header,
                Hidden hidden, Copy copy) {
  const auto n =
      offset < header.size() ? std::min(size, header.size() - offset) : 0;
  if (n) {
    copy(0, header.subspan(offset, n));
  }
  if (n < size) {
    copy(n, hidden.subspan(offset + n - header.size(), size - n));
  }
}

// Append rows share chunks of 2048 rows.
constexpr Rows kChunkRows = 2048;
// RAM cache backing: payloads take whole 64 KiB pages, each page has its own
// block metadata, a fixed header, and a tenth of the budget beyond a fixed
// reserve is left to the cache's other memory (same arithmetic as other
// model adapters).
constexpr std::size_t kBackingPage = 65536;
constexpr std::size_t kBackingBlockMetadata = 1024;
constexpr std::size_t kBackingHeader = 4096;
constexpr std::size_t kBackingReserve = 4ULL << 20;

// A private payload needs one contiguous run within a backing segment. The
// ~92 MiB KDA image fits only once in a typical segment sized just below
// twice that, stranding nearly half the pool. Keep the same byte stream in
// page-aligned shards so only the last one can incur rounding. For kKda the
// component's layer field indexes shards, not individual model layers.
constexpr std::size_t kKdaShardBytes = 8ULL << 20;
static_assert(kKdaShardBytes % kBackingPage == 0);

class DoneSignal final : public cache::CompletionSignal {
public:
  bool Ready() const noexcept override { return true; }
  TransferResult Wait() noexcept override { return TransferResult::kSucceeded; }
};

cache::Completion Done() {
  return cache::Completion(std::make_unique<DoneSignal>());
}

}  // namespace

// === LingSession ===

LingSession::LingSession(LingGpuModel* model, std::uint32_t session,
                         std::uint32_t max_context)
    : model_(model), session_(session), max_context_(max_context) {}

void LingSession::Reset() {
  model_->Reset(session_, /*synchronize=*/true);
  live_draft_ = false;
  position_ = 0;
  tokens_.clear();
  logits_.clear();
  draft_hidden_.clear();
}

void LingSession::OnRestored(std::uint32_t position,
                             std::vector<std::uint32_t> tokens,
                             std::vector<float> logits,
                             std::vector<float> draft_hidden) {
  draft_hidden_ = std::move(draft_hidden);
  live_draft_ = false;
  position_ = position;
  tokens_ = std::move(tokens);
  logits_ = std::move(logits);
}

void LingSession::SetEvaluatedState(std::vector<std::uint32_t> tokens,
                                    std::vector<float> logits) {
  position_ = static_cast<std::uint32_t>(tokens.size());
  tokens_ = std::move(tokens);
  logits_ = std::move(logits);
}

void LingSession::AppendEvaluatedTokens(std::span<const std::uint32_t> tokens,
                                        std::vector<float> logits) {
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  position_ = static_cast<std::uint32_t>(tokens_.size());
  logits_ = std::move(logits);
}

bool LingSession::Sync(std::span<const std::uint32_t> tokens,
                       std::size_t offset, std::size_t end,
                       std::string* error) {
  if (position_ != offset || end < offset || end > tokens.size()) {
    if (error != nullptr) {
      *error = "Ling prefill position mismatch";
    }
    return false;
  }
  if (end == offset) {
    return true;  // Nothing to evaluate.
  }
  const auto span = tokens.subspan(offset, end - offset);
  if (write_hook_) {
    write_hook_(offset, end);
  }
  try {
    model_->ForwardRows(span, static_cast<std::uint32_t>(offset), &logits_,
                        nullptr, false, session_, /*record=*/false,
                        /*argmax=*/nullptr, LingForwardPhase::kPrefill);
  } catch (const std::exception& ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return false;
  }
  tokens_.insert(tokens_.end(), span.begin(), span.end());
  position_ = static_cast<std::uint32_t>(end);
  return true;
}

bool LingSession::Evaluate(std::uint32_t token, std::string* error) {
  if (position_ >= max_context_) {
    if (error != nullptr) {
      *error = "Ling context exceeded";
    }
    return false;
  }
  if (write_hook_) {
    write_hook_(position_, position_ + 1);
  }
  try {
    model_->ForwardTokenWithHidden(token, position_, &logits_, nullptr,
                                   session_);
  } catch (const std::exception& ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return false;
  }
  tokens_.push_back(token);
  ++position_;
  return true;
}

// === Layout ===

namespace {

std::vector<LingContinuationComponent> LayoutComponents(LingGpuModel* model,
                                                        std::size_t vocab,
                                                        bool mtp) {
  std::vector<LingContinuationComponent> components;
  const auto add = [&](LingContinuationPart part, std::uint32_t layer,
                       cache::ComponentDescriptor d) {
    d.id = {static_cast<std::uint32_t>(components.size() + 1)};
    d.layout_version = 1;
    components.push_back({d, part, layer});
  };
  add(LingContinuationPart::kTokens, 0,
      {.kind = cache::ComponentKind::kAppendRows,
       .row_bytes = sizeof(std::uint32_t),
       .rows_per_chunk = kChunkRows});
  const std::size_t kv_row = model->KvRowBytes();
  const auto& config = model->config();
  for (std::uint32_t il = 0; il < config.n_layer; ++il) {
    if (!config.IsMla(il)) {
      continue;
    }
    add(LingContinuationPart::kKv, il,
        {.kind = cache::ComponentKind::kAppendRows,
         .row_bytes = kv_row,
         .rows_per_chunk = kChunkRows});
  }
  std::size_t remaining = model->KdaStateBytes();
  for (std::uint32_t shard = 0; remaining; ++shard) {
    const auto bytes = std::min(remaining, kKdaShardBytes);
    add(LingContinuationPart::kKda, shard,
        {.kind = cache::ComponentKind::kPrivateState, .state_bytes = bytes});
    remaining -= bytes;
  }
  add(LingContinuationPart::kLogits, 0,
      {.kind = cache::ComponentKind::kPrivateState,
       .state_bytes = vocab * sizeof(float)});
  if (mtp) {
    if (model->KvSlotForLayer(config.n_layer) < 0) {
      throw std::invalid_argument("Ling draft has no KV slot");
    }
    add(LingContinuationPart::kKv, config.n_layer,
        {.kind = cache::ComponentKind::kAppendRows,
         .row_bytes = kv_row,
         .rows_per_chunk = kChunkRows});
    add(LingContinuationPart::kDraft, 0,
        {.kind = cache::ComponentKind::kPrivateState,
         .state_bytes =
             sizeof(DraftHeader) + config.hidden_size * sizeof(float)});
  }
  return components;
}

}  // namespace

// === Adapter State (Slot) ===

class LingContinuationAdapter::State final : public cache::Slot {
public:
  State(LingContinuationAdapter& adapter, cache::MutationGuard& guard,
        std::unique_ptr<LingSession> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->SetWriteHook([this](std::uint64_t first, std::uint64_t end) {
      BeforeWrite(first, end);
    });
  }
  ~State() override {
    BeforeRelease();
    if (session) {
      session->SetWriteHook({});
    }
  }

  bool IsValid() const noexcept override { return !restoring && !failed; }

  [[nodiscard]] Rows Tokens() const noexcept { return session->Position(); }

  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed) {
      throw std::logic_error("Ling slot is not ready for mutation");
    }
    for (const auto& component : adapter.components_) {
      if (!cache::HasRows(component.descriptor.kind)) {
        continue;
      }
      if (first < end) {
        guard.BeforeOverwrite(component.descriptor.id, first, end);
      }
    }
  }
  void GuardAll() {
    for (const auto& component : adapter.components_) {
      if (cache::HasRows(component.descriptor.kind)) {
        guard.BeforeOverwrite(component.descriptor.id, 0,
                              adapter.Capacity(component));
      }
    }
  }
  void BeforeRelease() noexcept {
    for (const auto& component : adapter.components_) {
      if (cache::HasRows(component.descriptor.kind)) {
        guard.BeforeRelease(component.descriptor.id, 0,
                            adapter.Capacity(component));
      }
    }
  }

  LingContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<LingSession> session;
  bool restoring{false};
  bool failed{false};
  // During a restore: expected positions and loaded byte coverage per
  // component.
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> covered;
  std::vector<std::uint32_t> restore_tokens;
  std::vector<float> restore_logits;
  DraftHeader restore_header{};
  std::vector<float> restore_hidden;
};

// === Adapter ===

LingContinuationAdapter::LingContinuationAdapter(LingGpuModel* model,
                                                 std::uint32_t context,
                                                 cache::Identity identity,
                                                 bool mtp,
                                                 bool persistent_identity)
    : model_(model),
      context_(context),
      identity_(std::move(identity)),
      persistent_identity_(persistent_identity) {
  if (!model_ || identity_.empty() || context < 2 ||
      context > model_->MaxContext()) {
    throw std::invalid_argument("invalid Ling adapter configuration");
  }
  components_ = LayoutComponents(model_, model_->config().vocab_size, mtp);
  for (const auto& component : components_) {
    descriptors_.push_back(component.descriptor);
  }
  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
      identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  put(mtp ? 2 : 1);  // Never restore a trunk-only snapshot into a draft.
  put(context);
  put(kKdaShardBytes);  // Sharding changes the persistent component IDs.
}

LingContinuationAdapter::~LingContinuationAdapter() = default;

LingContinuationAdapter::State& LingContinuationAdapter::As(
    cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) {
    throw std::invalid_argument("slot belongs to another Ling adapter");
  }
  return state;
}
const LingContinuationAdapter::State& LingContinuationAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const LingContinuationComponent& LingContinuationAdapter::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) {
    throw std::invalid_argument("invalid Ling component ID");
  }
  return components_[id.value - 1];
}

LingSession& LingContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("Ling slot is not ready for execution");
  }
  return *state.session;
}

std::uint32_t LingContinuationAdapter::SessionIndex(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  return state.session->SessionIndex();
}

std::vector<cache::ComponentPosition> LingContinuationAdapter::PositionsAt(
    cache::Rows tokens) const {
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& c : components_) {
    positions.push_back({c.descriptor.id, tokens});
  }
  return positions;
}

cache::Rows LingContinuationAdapter::Capacity(
    const LingContinuationComponent& c) const {
  return c.descriptor.kind == cache::ComponentKind::kAppendRows ? context_
                                                                : context_;
}

std::vector<cache::BackingClass> LingContinuationAdapter::BackingPlan(
    std::size_t ram) const {
  const auto budget =
      ram > kBackingReserve ? (ram - kBackingReserve) / 10 * 9 : std::size_t{0};
  const std::size_t blocks =
      budget > kBackingHeader
          ? (budget - kBackingHeader) / (kBackingPage + kBackingBlockMetadata)
          : 0;
  if (!blocks) {
    return {};
  }
  return {
      {kBackingPage, blocks, kBackingHeader + blocks * kBackingBlockMetadata}};
}

cache::Capabilities LingContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = persistent_identity_};
}

std::span<const cache::ComponentDescriptor>
LingContinuationAdapter::Components() const {
  return descriptors_;
}

cache::Identity LingContinuationAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> LingContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  if (next_session_ >= model_->SessionCount()) {
    throw std::runtime_error("Ling adapter ran out of model sessions");
  }
  auto session =
      std::make_unique<LingSession>(model_, next_session_++, context_);
  return std::make_unique<State>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> LingContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid Ling slot");
  }
  return PositionsAt(state.Tokens());
}

std::vector<cache::Rows> LingContinuationAdapter::PlanPrefill(
    const cache::Slot& slot, cache::Rows first, cache::Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) {
    throw std::invalid_argument("invalid Ling prefill plan");
  }
  // The runner evaluates any remaining token span in one pass (batch
  // prefill), so a single boundary at `end` is the whole plan; an empty
  // remainder (a fully reused prefix) has no passes.
  if (first == end) {
    return {};
  }
  return {end};
}

void LingContinuationAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (state.restoring || state.failed) {
    throw std::logic_error("Ling restore requires an idle slot");
  }
  if (positions.size() != descriptors_.size()) {
    throw std::invalid_argument("incomplete Ling restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) !=
        1) {
      throw std::invalid_argument("missing or duplicate Ling frontier");
    }
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto n = ordered.front().valid_rows;
  if (!n || n >= context_ || ordered != PositionsAt(n)) {
    throw std::invalid_argument("inconsistent Ling component frontiers");
  }
  // Prepare all host destinations while the old slot is still readable.
  state.covered.assign(descriptors_.size(), {});
  state.restore_tokens.resize(n);
  state.restore_logits.resize(model_->config().vocab_size);
  if (components_.back().part == LingContinuationPart::kDraft) {
    state.restore_hidden.resize(model_->config().hidden_size);
  }
  state.GuardAll();
  state.expected = std::move(ordered);
  state.restoring = true;
  try {
    state.session->Reset();
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion LingContinuationAdapter::CopyRowsOut(
    const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
    cache::Rows end, std::span<std::byte> bytes, cache::Stream&) {
  const auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Component(id);
  if (!state.IsValid()) {
    throw std::logic_error("cannot read an invalid Ling slot");
  }
  const auto row = c.descriptor.row_bytes;
  if (!cache::HasRows(c.descriptor.kind) || first > end ||
      end > state.Tokens() || bytes.size() != (end - first) * row) {
    throw std::invalid_argument("invalid Ling row capture");
  }
  if (bytes.empty()) {
    return Done();
  }
  switch (c.part) {
    case LingContinuationPart::kTokens: {
      const auto& tokens = state.session->Tokens();
      std::memcpy(bytes.data(), tokens.data() + first, bytes.size());
      break;
    }
    case LingContinuationPart::kKv: {
      const std::int32_t slot_idx =
          state.session->Model().KvSlotForLayer(c.layer);
      if (slot_idx < 0) {
        throw std::logic_error("Ling KV component has no device slot");
      }
      if (c.layer == state.session->Model().config().n_layer) {
        state.session->FlushDraft();
      }
      state.session->Model().CopyKvRowsOut(
          state.session->SessionIndex(), static_cast<std::uint32_t>(slot_idx),
          static_cast<std::uint32_t>(first), bytes);
      break;
    }
    default:
      throw std::invalid_argument("component has no rows");
  }
  return Done();
}

cache::Completion LingContinuationAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, cache::Rows first,
    cache::Rows end, std::span<const std::byte> bytes, cache::Stream&) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Ling load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto row = c.descriptor.row_bytes;
    if (!cache::HasRows(c.descriptor.kind) || first > end ||
        end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row) {
      throw std::invalid_argument("invalid Ling row restore");
    }
    if (bytes.empty()) {
      return Done();
    }
    state.covered[id.value - 1].emplace_back(first * row, end * row);
    switch (c.part) {
      case LingContinuationPart::kTokens: {
        std::memcpy(state.restore_tokens.data() + first, bytes.data(),
                    bytes.size());
        break;
      }
      case LingContinuationPart::kKv: {
        const std::int32_t slot_idx =
            state.session->Model().KvSlotForLayer(c.layer);
        if (slot_idx < 0) {
          throw std::logic_error("Ling KV component has no device slot");
        }
        state.session->Model().CopyKvRowsIn(
            state.session->SessionIndex(), static_cast<std::uint32_t>(slot_idx),
            static_cast<std::uint32_t>(first), bytes);
        break;
      }
      default:
        throw std::invalid_argument("component has no rows");
    }
    return Done();
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion LingContinuationAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("invalid Ling private capture size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion LingContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& state = As(slot);
  if (!state.IsValid() || state.Tokens() == 0) {
    throw std::logic_error("cannot capture an empty or invalid Ling slot");
  }
  const auto& c = Component(id);
  CheckPiece(c.descriptor, offset, bytes.size());
  switch (c.part) {
    case LingContinuationPart::kKda:
      model_->CopyKdaStateOut(state.session->SessionIndex(),
                              c.layer * kKdaShardBytes + offset, bytes);
      break;
    case LingContinuationPart::kDraft: {
      state.session->FlushDraft();
      const auto hidden = state.session->DraftHidden();
      if (sizeof(DraftHeader) + hidden.size_bytes() !=
          c.descriptor.state_bytes) {
        throw std::logic_error("Ling draft hidden size mismatch");
      }
      const auto axis = model_->DraftAxis(state.session->SessionIndex());
      const DraftHeader header{state.session->Position(), axis.temporal,
                               axis.height, axis.width};
      DraftPiece(offset, bytes.size(), std::as_bytes(std::span(header)),
                 std::as_bytes(hidden), [&](std::size_t at, auto src) {
                   std::memcpy(bytes.data() + at, src.data(), src.size());
                 });
      break;
    }
    case LingContinuationPart::kLogits: {
      const auto logits = std::as_bytes(std::span(state.session->Logits()));
      if (logits.size() != c.descriptor.state_bytes) {
        throw std::logic_error("Ling logits size mismatch");
      }
      std::memcpy(bytes.data(), logits.data() + offset, bytes.size());
      break;
    }
    default:
      throw std::invalid_argument("component is not private state");
  }
  return Done();
}

cache::Completion LingContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Ling load requires an unfailed restore");
  }
  try {
    if (bytes.size() != Component(id).descriptor.state_bytes) {
      throw std::invalid_argument("invalid Ling private restore size");
    }
  } catch (...) {
    state.failed = true;
    throw;
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion LingContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Ling load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    CheckPiece(c.descriptor, offset, bytes.size());
    state.covered[id.value - 1].emplace_back(offset, offset + bytes.size());
    switch (c.part) {
      case LingContinuationPart::kKda:
        model_->CopyKdaStateIn(state.session->SessionIndex(),
                               c.layer * kKdaShardBytes + offset, bytes);
        break;
      case LingContinuationPart::kDraft:
        DraftPiece(offset, bytes.size(),
                   std::as_writable_bytes(std::span(state.restore_header)),
                   std::as_writable_bytes(std::span(state.restore_hidden)),
                   [&](std::size_t at, auto dst) {
                     std::memcpy(dst.data(), bytes.data() + at, dst.size());
                   });
        break;
      case LingContinuationPart::kLogits:
        std::memcpy(
            std::as_writable_bytes(std::span(state.restore_logits)).data() +
                offset,
            bytes.data(), bytes.size());
        break;
      default:
        throw std::invalid_argument("component is not private state");
    }
    return Done();
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool LingContinuationAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error("Ling validation requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& expected = state.expected[i];
    if (std::ranges::count(positions, expected) != 1) {
      return refuse();
    }
    const auto& descriptor = descriptors_[i];
    const std::uint64_t total = descriptor.row_bytes
                                    ? expected.valid_rows * descriptor.row_bytes
                                    : descriptor.state_bytes;
    if (!Complete(state.covered[i], total)) {
      return refuse();
    }
  }
  const auto n = state.expected.front().valid_rows;
  const auto finite = [](float v) { return std::isfinite(v); };
  if (!std::ranges::all_of(state.restore_logits, finite) ||
      std::ranges::any_of(state.restore_tokens, [&](auto token) {
        return token >= model_->config().vocab_size;
      })) {
    return refuse();
  }
  if (!state.restore_hidden.empty()) {
    const auto& header = state.restore_header;
    if (header[0] != n || header[1] >= context_ || header[2] >= context_ ||
        header[3] >= context_ ||
        !std::ranges::all_of(state.restore_hidden, finite)) {
      return refuse();
    }
    try {
      model_->RestoreDraftAxis(state.session->SessionIndex(),
                               {header[1], header[2], header[3]});
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  state.session->OnRestored(
      static_cast<std::uint32_t>(n), std::move(state.restore_tokens),
      std::move(state.restore_logits), std::move(state.restore_hidden));
  state.restoring = false;
  state.covered.clear();
  state.expected.clear();
  return true;
}

bool LingContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  State* resetting = nullptr;
  try {
    auto& state = As(slot);
    resetting = &state;
    state.BeforeRelease();
    state.session->Reset();
    state.failed = false;
    state.restoring = false;
    state.restore_tokens.clear();
    state.restore_logits.clear();
    state.restore_hidden.clear();
    state.expected.clear();
    state.covered.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting) {
      resetting->failed = true;
    }
    return false;
  }
}

}  // namespace gufo::models::ling32_air
