#include "src/models/ling32_air/ling_runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/host.hpp"
#include "gufo/ext/host_budget.hpp"
#include "gufo/ext/json.hpp"
#include "gufo/ext/speculative_verifier.hpp"
#include "gufo/ext/text.hpp"
#include "src/models/ling32_air/ling_chat.hpp"
#include "src/models/ling32_air/ling_config.hpp"
#include "src/models/ling32_air/ling_continuation_adapter.hpp"
#include "src/models/ling32_air/ling_gpu.hpp"
#include "src/models/ling32_air/ling_mtp_backend.hpp"
#include "src/models/ling32_air/ling_probe.hpp"
#include "src/models/ling32_air/ling_spec_verifier.hpp"
#include "src/models/ling32_air/ling_tokenizer.hpp"
#include "src/models/ling32_air/ling_vision.hpp"
#include "src/models/ling32_air/ling_vision_hip.hpp"
#include "src/models/ling32_air/ling_vision_prompt.hpp"
#include "src/models/ling32_air/ling_weights.hpp"

namespace gufo::models::ling32_air {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "ling-3.2-air-gfx1151-state-v1";
// A pass of one prompt token is cheap enough that prefill boundaries are
// arbitrary; the prompt cache may checkpoint at any token.
constexpr std::size_t kMaxPrefillLayerGroups = 1;

std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context,
                                          const LingPrecisionPolicy& policy) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n';
  if (!policy.IsExact()) {
    // Exact keeps the Phase-4 identity byte-for-byte; experimental policies
    // never share continuation state with Exact or each other.
    identity << "precision=" << policy.Canonical() << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view fingerprint, std::uint32_t max_context,
    const LingPrecisionPolicy& policy) {
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=ling32-air\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':' << fingerprint
           << '\n'
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=ling32-rocm-v2\n"
           << "context_tokens=" << max_context << '\n';
  if (!policy.IsExact()) {
    identity << "precision=" << policy.Canonical() << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

bool ParseLingPrecisionOptions(const ext::ParsedOptions& options,
                               LingPrecisionPolicy* policy,
                               std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  LingPrecisionPolicy parsed;
  if (const auto* preset =
          ext::FindOption<std::string>(options, "--ling-precision")) {
    auto result = ParseLingPrecisionPolicy(*preset, error);
    if (!result)
      return false;
    parsed = *result;
  }
  if (const auto* dense =
          ext::FindOption<std::string>(options, "--ling-dense-prefill")) {
    auto result = ParseLingPrecisionChoice(*dense);
    if (!result) {
      return fail("unknown --ling-dense-prefill '" + *dense +
                  "' (expected exact, wmma-int8, wmma-fp16 or selective)");
    }
    parsed.dense_projections = *result;
  }
  if (const auto* down =
          ext::FindOption<std::string>(options, "--ling-expert-down")) {
    if (*down == "selective-fp16") {
      parsed.expert_down = LingPrecisionChoice::kSelective;
      parsed.expert_down_selective_fp16 = true;
    } else {
      auto choice = ParseLingPrecisionChoice(*down);
      if (!choice) {
        return fail("unknown --ling-expert-down '" + *down +
                    "' (expected exact, wmma-int8, wmma-fp16, selective or "
                    "selective-fp16)");
      }
      parsed.expert_down = *choice;
    }
  }
  if (ext::FindOption<bool>(options, "--ling-expert-down-selective-fp16") !=
      nullptr) {
    parsed.expert_down_selective_fp16 = true;
  }
  if (const auto* classes =
          ext::FindOption<std::string>(options, "--ling-exact-classes")) {
    std::string why;
    if (!ParseLingExactClasses(*classes, &parsed.dense_exact_class_mask,
                               &why)) {
      return fail(why);
    }
  }
  if (const auto* layers =
          ext::FindOption<std::string>(options, "--ling-exact-layers")) {
    std::string why;
    if (!ParseLingLayerSelector(*layers, &parsed.dense_exact_layers, &why)) {
      return fail(why);
    }
  }
  if (const auto* layers =
          ext::FindOption<std::string>(options, "--ling-expert-exact-layers")) {
    std::string why;
    if (!ParseLingLayerSelector(*layers, &parsed.expert_exact_layers, &why)) {
      return fail(why);
    }
  }
  if (const auto* rows =
          ext::FindOption<std::string>(options, "--ling-selective-min-rows")) {
    try {
      parsed.selective_min_rows = static_cast<std::uint32_t>(std::stoul(*rows));
    } catch (...) {
      return fail("invalid --ling-selective-min-rows '" + *rows + "'");
    }
  }
  if (const auto* rows =
          ext::FindOption<std::string>(options, "--ling-expert-min-rows")) {
    try {
      parsed.expert_selective_min_rows =
          static_cast<std::uint32_t>(std::stoul(*rows));
    } catch (...) {
      return fail("invalid --ling-expert-min-rows '" + *rows + "'");
    }
  }
  *policy = parsed;
  return true;
}

std::string DescribePrecisionPolicy(const LingPrecisionPolicy& policy) {
  return policy.Canonical();
}

std::string ResolveMmprojPath(const std::string& model_path,
                              const std::string& explicit_path) {
  if (!explicit_path.empty()) {
    return explicit_path;
  }
  const std::filesystem::path dir =
      std::filesystem::path(model_path).parent_path();
  const std::filesystem::path names[] = {
      "mmproj-Ling-3.2-air-BF16.gguf",
      "mmproj-BF16.gguf",
  };
  for (const auto& base : {dir, dir.parent_path()}) {
    if (base.empty()) {
      continue;
    }
    for (const auto& name : names) {
      const auto candidate = base / name;
      if (std::filesystem::is_regular_file(candidate)) {
        return candidate.string();
      }
    }
  }
  return {};
}

std::string ResolveTokenizerPath(const std::string& model_path) {
  if (const char* env = std::getenv("GUFO_LING32_TOKENIZER");
      env != nullptr && *env != '\0') {
    return env;
  }
  const std::filesystem::path model(model_path);
  const std::filesystem::path dir = model.parent_path();
  const std::filesystem::path candidates[] = {
      dir / "tokenizer.json",
      dir / "../Ling-3.2-air/tokenizer.json",
  };
  for (const auto& candidate : candidates) {
    if (std::filesystem::is_regular_file(candidate)) {
      return candidate.string();
    }
  }
  return {};
}

std::vector<TextRunnerToken> AsTokens(
    const std::vector<std::uint32_t>& tokens) {
  return {tokens.begin(), tokens.end()};
}

struct LingImageContext final : TextPromptContext {
  explicit LingImageContext(
      std::shared_ptr<const LingVisionPrompt> vision_prompt)
      : prompt(std::move(vision_prompt)) {
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.grid.offset);
      cache_prefixes.push_back(
          {image.grid.offset, {identity.begin(), identity.end()}});
    }
  }
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved =
        RealignLingVisionPrompt(*prompt, tokens, common, seam, aligned_seam);
    if (!moved) {
      return nullptr;
    }
    return std::make_shared<LingImageContext>(
        std::make_shared<const LingVisionPrompt>(std::move(*moved)));
  }
  std::shared_ptr<const LingVisionPrompt> prompt;
};

// === STATE ===

class LingTextRunnerState final : public TextRunnerState {
public:
  LingTextRunnerState(
      LingSession& session, LingContinuationAdapter& adapter, cache::Slot& slot,
      const std::optional<speculative::SpeculativeOptions>& speculative,
      std::uint32_t neural_draft_tokens)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        neural_draft_tokens_(neural_draft_tokens) {
    if (speculative.has_value()) {
      spec_options_ = *speculative;
      ConfigureVerifier(true);
    }
  }

  ~LingTextRunnerState() override {
    if (session_ != nullptr) {
      session_->SetDraftFlushHook({});
    }
  }

  void Invalidate() noexcept override {
    // The adapter must drain readers before resetting any device rows (also
    // MTP). It latches reset failures on the slot. Prime/ResumeDraft rebind
    // the verifier on the next request.
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    clear_spec_sequence();
  }

  [[nodiscard]] LingSession& session() const { return *session_; }
  [[nodiscard]] LingContinuationAdapter& adapter() const { return *adapter_; }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }
  [[nodiscard]] speculative::SpeculativeVerifier& verifier() {
    if (verifier_ == nullptr) {
      throw std::logic_error("Ling state has no speculative verifier");
    }
    return *verifier_;
  }
  [[nodiscard]] std::vector<std::uint32_t>& sequence() noexcept {
    return sequence_;
  }
  [[nodiscard]] const std::vector<std::uint32_t>& sequence() const noexcept {
    return sequence_;
  }
  [[nodiscard]] bool spec_primed() const noexcept { return spec_primed_; }
  void set_spec_primed(bool value) noexcept { spec_primed_ = value; }
  void SaveDraft() {
    session_->SetDraftHidden(draft_->Frontier(session_->Position()));
  }
  bool ResumeDraft() {
    if (!draft_ || session_->DraftHidden().empty() || !position_ ||
        position_ != session_->Position())
      return false;
    session_->FlushDraft();
    draft_->RestoreFrontier(session_->Position(), session_->DraftHidden());
    sequence_ = session_->Tokens();
    spec_primed_ = true;
    return true;
  }
  void clear_spec_sequence() {
    sequence_.clear();
    spec_primed_ = false;
  }
  void announce_write(std::uint64_t first, std::uint64_t end) {
    session_->AnnounceWrite(first, end);
  }
  void set_image_context(std::shared_ptr<const LingImageContext> context) {
    // Short greedy image answers often reject the first proposal. Use the
    // sequential verifier's early exit rather than evaluating unused rows.
    // Sampled verification still uses the runtime's full distribution path.
    if (spec_options_ && spec_options_->use_batched_verification != !context) {
      session_->FlushDraft();
      ConfigureVerifier(!context);
    }
    image_context_ = std::move(context);
    encoded_images_.clear();
  }
  [[nodiscard]] const std::shared_ptr<const LingImageContext>& image_context()
      const noexcept {
    return image_context_;
  }
  [[nodiscard]] std::vector<std::shared_ptr<const LingVisionEncoded>>&
  encoded_images() noexcept {
    return encoded_images_;
  }

private:
  void ConfigureVerifier(bool batched) {
    auto options = *spec_options_;
    options.use_batched_verification = batched;
    auto draft = std::make_unique<LingMtpDraftBackend>(
        &session_->Model(), neural_draft_tokens_, session_->SessionIndex(),
        batched);
    auto* backend = draft.get();
    verifier_ = CreateLingSpeculativeVerifier(
        session_->Model(), std::move(draft), options, session_->SessionIndex());
    draft_ = backend;
    session_->SetDraftFlushHook([this] {
      if (draft_ != nullptr && !draft_->FlushPending()) {
        throw std::runtime_error("Ling MTP lazy catch-up failed: " +
                                 draft_->LastError());
      }
    });
    spec_options_ = options;
    clear_spec_sequence();
  }

  LingSession* session_;
  LingContinuationAdapter* adapter_;
  cache::Slot* slot_;
  std::size_t position_{0};
  std::optional<speculative::SpeculativeOptions> spec_options_;
  std::uint32_t neural_draft_tokens_{4};
  std::unique_ptr<speculative::SpeculativeVerifier> verifier_;
  LingMtpDraftBackend* draft_ = nullptr;  // Owned by verifier_.
  std::vector<std::uint32_t> sequence_;
  bool spec_primed_{false};
  std::shared_ptr<const LingImageContext> image_context_;
  std::vector<std::shared_ptr<const LingVisionEncoded>> encoded_images_;
};

LingTextRunnerState& RequireLingState(TextRunnerState& state) {
  auto* ling = dynamic_cast<LingTextRunnerState*>(&state);
  if (ling == nullptr) {
    throw std::logic_error("text runner state is not Ling");
  }
  return *ling;
}

const LingTextRunnerState& RequireLingState(const TextRunnerState& state) {
  return RequireLingState(const_cast<TextRunnerState&>(state));
}

// === RUNNER ===

class LingTextRunner final : public HipTextModelRunner {
public:
  LingTextRunner(
      std::shared_ptr<LingGpuModel> model,
      std::unique_ptr<LingTokenizer> tokenizer, std::uint32_t max_context,
      std::optional<sampling::TextSamplingDefaults> sampling_defaults,
      cache::Identity component_identity, bool persistent_identity,
      std::optional<speculative::SpeculativeOptions> speculative_options,
      std::uint32_t neural_draft_tokens,
      std::shared_ptr<LingHipVisionEncoder> vision)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        max_context_(max_context),
        sampling_defaults_(std::move(sampling_defaults)),
        component_identity_(std::move(component_identity)),
        persistent_identity_(persistent_identity),
        speculative_options_(std::move(speculative_options)),
        neural_draft_tokens_(neural_draft_tokens),
        vision_(std::move(vision)) {}

  [[nodiscard]] std::string ToolDialectId() const override { return "ling3"; }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<LingContinuationAdapter>(
        model_.get(), max_context_, component_identity_,
        speculative_options_.has_value(), persistent_identity_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return HostSnapshotCeilingBytes(); },
         [](std::string_view message) {
           server::Logger::Warn("cache", message);
         },
         [](std::string_view message) {
           server::Logger::Info("cache", message);
         }});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& ling = dynamic_cast<LingContinuationAdapter&>(adapter);
    return std::make_unique<LingTextRunnerState>(ling.GetSession(slot), ling,
                                                 slot, speculative_options_,
                                                 neural_draft_tokens_);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& ling = RequireLingState(state);
    if (ling.session().Position() != position) {
      throw std::logic_error("Ling component state position differs");
    }
    ling.set_position(position);
    ling.clear_spec_sequence();
    if (position && !ling.speculative()) {
      // A full hit skips Prefill. Decode needs only the text tail shift,
      // never embeddings (or axes) left by the slot's previous request.
      // Partial hits install the complete suffix layout in Prefill.
      const auto& context = ling.image_context();
      model_->SetSessionPromptInputs(
          ling.session().SessionIndex(), {},
          context ? context->prompt->rope.Delta() : 0, {});
    }
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    (void)prefix;
    auto& ling = RequireLingState(state);
    if (ling.speculative()) {
      ling.verifier().BeginRequest();
    }
    ling.clear_spec_sequence();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative = speculative_options_.has_value();
    return {
        .model_id = "ling32-air-q4",
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = !speculative,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative,
                .prefix_reuse = true,
            },
        .sampling_defaults = sampling_defaults_,
        .scheduling = {.pass_tokens = max_context_,
                       .max_layer_groups = kMaxPrefillLayerGroups,
                       .max_yield_decode_width = 1},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::optional<std::size_t> capacity;
    std::size_t free = 0;
    std::size_t total = 0;
    if (hipMemGetInfo(&free, &total) == hipSuccess) {
      capacity = free;
    }
    const std::size_t kv_sessions = model_->KvSlotCount() *
                                    model_->KvRowBytes() *
                                    static_cast<std::size_t>(max_context_);
    return {
        .resident_weights_bytes =
            model_->UploadedBytes() +
            (vision_ ? vision_->ResidentBytes() : std::size_t{0}),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->KdaStateBytes() + kv_sessions,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token =
            model_->KvSlotCount() * model_->KvRowBytes(),
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeToken(id), tokenizer_->IsStop(id)};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->VocabSize());
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return AsTokens(tokenizer_->Encode(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      const auto context = PrepareImageContext(request);
      return AsTokens(context->prompt->tokens);
    }
    const auto rendered = Render(request);
    if (!rendered) {
      return std::nullopt;
    }
    return AsTokens(tokenizer_->Encode(*rendered));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      auto context = PrepareImageContext(request);
      auto tokens = AsTokens(context->prompt->tokens);
      if (tokens.empty()) {
        return std::nullopt;
      }
      const auto stable = context->prompt->stable_prefix_tokens;
      const auto shared = context->prompt->shared_prefix_tokens;
      return TextPreparedPrompt{std::move(tokens), std::move(context), stable,
                                shared};
    }
    LingChatBoundaries boundaries;
    const auto rendered = Render(request, &boundaries);
    if (!rendered) {
      return std::nullopt;
    }
    auto tokens = AsTokens(tokenizer_->Encode(*rendered));
    if (tokens.empty()) {
      return std::nullopt;
    }
    // The leading system/tools turn repeats across conversations; expose its
    // exact token prefix so the cache keeps a reusable branch checkpoint.
    const auto shared =
        SharedPrefixTokens(tokens, *rendered, boundaries.shared_prefix_bytes);
    // A long tool turn can fork again at the live frontier. Request the
    // runner's fallback capture there before appending to it. Keep the full
    // prompt as the retry boundary: splitting off the assistant marker would
    // otherwise require a second ~97 MB KDA checkpoint. Short edits keep
    // the usual grid. When the system/tools boundary is long enough for a
    // learned checkpoint, treat the complete prompt as an optional retry too:
    // under pressure it must not evict the branch just captured for the next
    // user.
    constexpr std::size_t kLongPrompt = 8192;
    constexpr std::size_t kLearnedPrefix = 512;
    std::size_t stable =
        tokens.size() >= kLongPrompt || shared >= kLearnedPrefix ? tokens.size()
                                                                 : 0;
    // A learned system prefix alone cannot resume a substantial first user
    // turn. Without an earlier assistant there is no generated frontier to
    // freeze. Admit the complete turn as a continuation, not a low-priority
    // retry that cannot displace old histories even for its first disk write.
    // Keep nearby framing-only retries optional, as in the runner's fallback.
    constexpr std::size_t kNearbyTokens = 64;
    if (shared >= kLearnedPrefix && tokens.size() - shared > kNearbyTokens &&
        std::ranges::none_of(request.messages, [](const auto& message) {
          return message.role == ChatRole::kAssistant;
        })) {
      stable = 0;
    }
    // A sub-chunk conversation has neither a grid nor a learned fallback.
    // On cancellation the next user message may replace the entire assistant
    // turn, including its generation marker. Keep the last complete message.
    if (tokens.size() < kLearnedPrefix && request.cache_capture &&
        boundaries.prompt_bytes && boundaries.prompt_bytes < rendered->size()) {
      const auto prefix = tokenizer_->Encode(
          std::string_view(*rendered).substr(0, boundaries.prompt_bytes));
      stable = std::ranges::mismatch(prefix, tokens).in2 - tokens.begin();
    }
    return TextPreparedPrompt{std::move(tokens), {}, stable, shared};
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& ling = RequireLingState(state);
    if (context == nullptr) {
      ling.set_image_context(nullptr);
      return;
    }
    const auto* image = dynamic_cast<const LingImageContext*>(context.get());
    if (image == nullptr) {
      throw std::invalid_argument("invalid Ling prompt context");
    }
    ling.set_image_context(
        std::shared_ptr<const LingImageContext>(context, image));
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return Render(request);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return request.reasoning.enabled.value_or(true)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
    return tokenizer_->Decode(ids);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& ling = RequireLingState(state);
    if (offset != ling.session().Position()) {
      throw std::logic_error(
          "Ling prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Ling prefill has no remaining input");
    }
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset,
         static_cast<std::size_t>(max_context_) - offset});
    const std::size_t next = offset + consumed;
    const bool decode_ready = next == prompt.size();
    const bool spec_replay =
        ling.speculative() &&
        (!ling.spec_primed() || ling.sequence().size() != offset) &&
        !ling.ResumeDraft();
    InstallPromptInputs(ling, next, spec_replay ? 0 : offset);
    if (ling.speculative()) {
      return PrefillSpeculative(ling, prompt, offset, consumed, decode_ready);
    }
    std::vector<std::uint32_t> ids(prompt.begin(), prompt.end());
    std::string error;
    if (!ling.session().Sync(ids, offset, next, &error)) {
      throw std::runtime_error("Ling prefill failed: " + error);
    }
    ling.set_position(next);
    return {.consumed_tokens = consumed, .decode_ready = decode_ready};
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& ling = RequireLingState(state);
    if (!ling.speculative()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      return {};
    }
    if (ling.position() >= max_context_) {
      TextDecodeStep stopped;
      stopped.stop = true;
      return stopped;
    }
    return DecodeSpeculative(ling, max_tokens, sampler);
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& ling = RequireLingState(state);
    if (ling.session().Position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = ling.session().CopyLogits();
    if (logits.empty()) {
      throw std::runtime_error("Ling token selection has no frontier logits");
    }
    const auto token = sampler.Sample(logits);
    const bool stop = state.stop_at_eos() && tokenizer_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : tokenizer_->DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& ling = RequireLingState(state);
    if (ling.speculative()) {
      const auto pos = ling.position();
      if (pos >= max_context_) {
        throw std::runtime_error("Ling decode failed: context exceeded");
      }
      if (ling.sequence().size() != pos || !ling.spec_primed()) {
        EnsureSpeculativePrefix(ling);
      }
      if (ling.sequence().size() != pos) {
        throw std::logic_error(
            "Ling speculative sequence does not match position");
      }
      ling.announce_write(pos, pos + 1);
      (void)ling.verifier().AdvanceCommittedToken(
          token, static_cast<std::uint32_t>(pos));
      const auto logits = ling.verifier().CopyLastTargetLogits();
      if (logits.empty()) {
        throw std::runtime_error("Ling speculative advance produced no logits");
      }
      ling.sequence().push_back(token);
      const std::uint32_t one = token;
      ling.session().AppendEvaluatedTokens(
          std::span<const std::uint32_t>(&one, 1),
          std::vector<float>(logits.begin(), logits.end()));
      ling.SaveDraft();
      ling.set_position(pos + 1);
      return;
    }
    std::string error;
    if (!ling.session().Evaluate(token, &error)) {
      throw std::runtime_error("Ling decode failed: " + error);
    }
    ling.set_position(ling.session().Position());
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireLingState(state).session().Position();
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      return PrepareImageContext(request)->prompt->tokens.size();
    }
    const auto rendered = Render(request);
    if (!rendered) {
      return std::nullopt;
    }
    return tokenizer_->Encode(*rendered).size();
  }

private:
  [[nodiscard]] static bool HasImages(const ChatRequest& request) {
    return std::any_of(
        request.messages.begin(), request.messages.end(),
        [](const ChatMessage& message) { return !message.images.empty(); });
  }

  struct ConvertedChat {
    std::vector<LingChatMessage> messages;
    LingChatOptions options;
  };

  [[nodiscard]] ConvertedChat BuildChat(const ChatRequest& request) const {
    ConvertedChat converted;
    converted.messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      LingChatMessage item{
          .role = RoleName(message.role),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
      };
      if (!message.images.empty()) {
        const std::string& content = item.content;
        std::size_t cursor = 0;
        for (const auto& image : message.images) {
          if (!image.bytes) {
            throw std::invalid_argument("image input has no encoded bytes");
          }
          if (image.offset < cursor || image.offset > message.content.size()) {
            throw std::invalid_argument("invalid image content offset");
          }
          if (image.offset > cursor) {
            item.parts.push_back(
                {LingContentPart::Kind::kText,
                 content.substr(cursor, image.offset - cursor)});
          }
          item.parts.push_back({LingContentPart::Kind::kImage, {}});
          cursor = image.offset;
        }
        if (cursor < content.size()) {
          item.parts.push_back(
              {LingContentPart::Kind::kText, content.substr(cursor)});
        }
      }
      item.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        LingChatToolCall tool_call{.name = call.name};
        tool_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          tool_call.arguments.push_back({.name = argument.name,
                                         .value = argument.value,
                                         .is_string = argument.is_string});
        }
        item.tool_calls.push_back(std::move(tool_call));
      }
      converted.messages.push_back(std::move(item));
    }
    converted.options.enable_thinking =
        request.reasoning.enabled.value_or(true);
    converted.options.add_vision_id = request.add_vision_id;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools) {
        json::Value definition = json::Value::object();
        definition["type"] = "function";
        json::Value function = json::Value::object();
        function["name"] = tool.name;
        function["description"] = tool.description;
        function["parameters"] = json::parse(
            tool.parameters_json.empty() ? "{}" : tool.parameters_json);
        definition["function"] = std::move(function);
        converted.options.tools_json.push_back(definition.tojson());
      }
    }
    return converted;
  }

  [[nodiscard]] std::string RenderWithOffsets(
      const ChatRequest& request, std::vector<std::size_t>* image_pad_offsets,
      LingChatBoundaries* boundaries = nullptr) const {
    auto converted = BuildChat(request);
    return RenderLingChat(converted.messages, converted.options,
                          image_pad_offsets, boundaries);
  }

  /// Token count of the rendered system prefix that is an exact token prefix
  /// of `tokens`. Returns zero for prefixes too short to retain or whose
  /// tokenization does not match the full prompt.
  [[nodiscard]] std::size_t SharedPrefixTokens(
      std::span<const TextRunnerToken> tokens, std::string_view rendered,
      std::size_t prefix_bytes) const {
    if (prefix_bytes == 0 || prefix_bytes >= rendered.size() ||
        prefix_bytes < 512)
      return 0;
    const auto prefix = tokenizer_->Encode(rendered.substr(0, prefix_bytes));
    const std::size_t limit = std::min(prefix.size(), tokens.size());
    std::size_t common = 0;
    while (common < limit && prefix[common] == tokens[common])
      ++common;
    if (common < 192 || common >= tokens.size())
      return 0;
    return common;
  }

  [[nodiscard]] std::shared_ptr<const LingImageContext> PrepareImageContext(
      const ChatRequest& request) const {
    if (vision_ == nullptr) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    std::vector<std::size_t> offsets;
    LingChatBoundaries boundaries;
    const std::string rendered =
        RenderWithOffsets(request, &offsets, &boundaries);
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> bytes;
    std::vector<ChatMessage::ImageDetail> details;
    for (const auto& message : request.messages) {
      for (const auto& image : message.images) {
        if (!image.bytes || image.bytes->empty()) {
          throw std::invalid_argument("empty image input");
        }
        bytes.push_back(image.bytes);
        details.push_back(image.detail);
      }
    }
    if (bytes.size() != offsets.size()) {
      throw std::logic_error("Ling image rendering lost a placeholder");
    }
    auto prompt = PrepareLingVisionPrompt(*tokenizer_, rendered, offsets, bytes,
                                          details, vision_->config(),
                                          vision_->identity(), max_context_);
    prompt.shared_prefix_tokens = SharedPrefixTokens(
        prompt.tokens, rendered, boundaries.shared_prefix_bytes);
    // Discarding a cancelled assistant also replaces the generation marker.
    // The byte offsets refer to the unexpanded template, so compare only
    // the text after the last pad against the already expanded token tail.
    if (request.cache_capture && !offsets.empty() &&
        boundaries.prompt_bytes < rendered.size()) {
      const auto tail = offsets.back() + kLingImagePadText.size();
      if (tail <= boundaries.prompt_bytes) {
        const auto complete =
            tokenizer_->Encode(std::string_view(rendered).substr(
                tail, boundaries.prompt_bytes - tail));
        const auto rows = prompt.rope.PrefixLength();
        const auto tokens = std::span(prompt.tokens).subspan(rows);
        prompt.stable_prefix_tokens =
            rows +
            (std::ranges::mismatch(complete, tokens).in2 - tokens.begin());
      }
    }
    return std::make_shared<LingImageContext>(
        std::make_shared<const LingVisionPrompt>(std::move(prompt)));
  }

  void InstallPromptInputs(LingTextRunnerState& ling, std::size_t end,
                           std::size_t forward_start) const {
    auto& session = ling.session();
    const auto& context = ling.image_context();
    if (!context || context->prompt->images.empty()) {
      model_->SetSessionPromptInputs(session.SessionIndex(), {}, 0, {});
      return;
    }
    const auto& prompt = *context->prompt;
    std::vector<LingPromptAxis> axes;
    axes.reserve(end);
    for (std::size_t position = 0; position < end; ++position) {
      const auto axis =
          prompt.rope.Position(static_cast<std::uint32_t>(position));
      if (axis[0] < 0 || axis[1] < 0 || axis[2] < 0) {
        throw std::logic_error("negative Ling M-RoPE position");
      }
      axes.push_back({static_cast<std::uint32_t>(axis[0]),
                      static_cast<std::uint32_t>(axis[1]),
                      static_cast<std::uint32_t>(axis[2])});
    }
    auto& encoded = ling.encoded_images();
    if (encoded.size() < prompt.images.size()) {
      encoded.resize(prompt.images.size());
    }
    std::vector<LingImageEmbeddingInput> images;
    for (std::size_t index = 0; index < prompt.images.size(); ++index) {
      const auto& image = prompt.images[index];
      const std::size_t count =
          static_cast<std::size_t>(image.grid.height) * image.grid.width;
      const std::size_t begin =
          std::max<std::size_t>(image.grid.offset, forward_start);
      const std::size_t finish =
          std::min<std::size_t>(end, image.grid.offset + count);
      if (begin >= finish) {
        continue;
      }
      if (!encoded[index]) {
        if (vision_ == nullptr) {
          throw std::invalid_argument(
              "image input requires a matching --mmproj BF16 sidecar");
        }
        encoded[index] = vision_->Encode(*image.pixels, {}, {});
      }
      const auto& values = *encoded[index];
      if (values.rows != count ||
          values.width != model_->config().hidden_size) {
        throw std::logic_error(
            "Ling vision embedding does not match the language model");
      }
      for (std::size_t position = begin; position < finish; ++position) {
        const auto row = position - image.grid.offset;
        images.push_back(
            {.position = static_cast<std::uint32_t>(position),
             .embedding = std::span<const float>(
                 values.values.data() + row * values.width, values.width)});
      }
    }
    model_->SetSessionPromptInputs(session.SessionIndex(), axes,
                                   prompt.rope.Delta(), images);
  }
  /// Full hits have no prefill to bind the draft or install the image layout.
  void EnsureSpeculativePrefix(LingTextRunnerState& ling) const {
    const std::size_t position = ling.position();
    const auto& tokens = ling.session().Tokens();
    if (tokens.size() != position || position == 0) {
      throw std::logic_error(
          "Ling speculative sequence does not match position");
    }
    if (ling.ResumeDraft()) {
      InstallPromptInputs(ling, position, position);
      return;
    }
    InstallPromptInputs(ling, position, 0);
    ling.announce_write(0, position);
    auto& verifier = ling.verifier();
    (void)verifier.Prime(tokens, true);
    ling.sequence().assign(tokens.begin(), tokens.end());
    ling.set_spec_primed(true);
    const auto logits = verifier.CopyLastTargetLogits();
    if (logits.empty()) {
      throw std::runtime_error(
          "Ling speculative prefix replay produced no logits");
    }
    ling.session().SetEvaluatedState(
        std::vector<std::uint32_t>(tokens.begin(), tokens.end()),
        std::vector<float>(logits.begin(), logits.end()));
    ling.SaveDraft();
  }

  [[nodiscard]] TextPrefillStep PrefillSpeculative(
      LingTextRunnerState& ling, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t consumed, bool decode_ready) const {
    const std::size_t next = offset + consumed;
    auto& verifier = ling.verifier();
    const auto as_tokens = [](std::span<const TextRunnerToken> tokens) {
      return std::vector<std::uint32_t>(tokens.begin(), tokens.end());
    };
    // Every pass boundary can become a complete checkpoint, including a
    // shared prefix that is a later request's entire prompt. Retain its logits.
    if (!ling.spec_primed() || ling.sequence().size() != offset) {
      if (offset == 0) {
        ling.announce_write(0, next);
        (void)verifier.Prime(prompt.first(consumed), true);
      } else {
        // A live prefix without a draft frontier still needs priming.
        ling.announce_write(0, next);
        (void)verifier.Prime(prompt.first(offset), true);
        (void)verifier.ExtendPrompt(prompt.subspan(offset, consumed),
                                    static_cast<std::uint32_t>(offset), true);
      }
      ling.sequence().assign(prompt.begin(), prompt.begin() + next);
      ling.set_spec_primed(true);
    } else {
      ling.announce_write(offset, next);
      (void)verifier.ExtendPrompt(prompt.subspan(offset, consumed),
                                  static_cast<std::uint32_t>(offset), true);
      ling.sequence().insert(ling.sequence().end(), prompt.begin() + offset,
                             prompt.begin() + next);
    }
    const auto row = verifier.CopyLastTargetLogits();
    if (row.size() != model_->config().vocab_size) {
      throw std::runtime_error(
          "Ling speculative prefill has no frontier logits");
    }
    ling.session().SetEvaluatedState(
        as_tokens(prompt.first(next)),
        std::vector<float>(row.begin(), row.end()));
    ling.SaveDraft();
    ling.set_position(next);
    return {.consumed_tokens = consumed, .decode_ready = decode_ready};
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      LingTextRunnerState& ling, std::size_t max_tokens,
      sampling::SamplerState& sampler) const {
    TextDecodeStep result;
    auto& session = ling.session();
    if (!ling.spec_primed() || ling.sequence().size() != ling.position()) {
      EnsureSpeculativePrefix(ling);
    }
    const auto frontier_logits = session.CopyLogits();
    if (frontier_logits.empty()) {
      throw std::runtime_error(
          "Ling speculative decode has no frontier logits");
    }
    sampling::SamplerState working_sampler = sampler;
    const auto first = working_sampler.Sample(frontier_logits);
    std::optional<sampling::TokenLogprobs> first_logprobs;
    if (sampler.config().logprobs) {
      first_logprobs = sampling::CollectLogprobs(frontier_logits, first,
                                                 sampler.config().logprobs);
    }
    const auto is_stop = [&](TextRunnerToken token) {
      return ling.stop_at_eos() && tokenizer_->IsStop(token);
    };
    if (is_stop(first)) {
      result.stop = true;
      result.terminal_logprobs = std::move(first_logprobs);
      return result;
    }
    result.selections.push_back({
        .stop = false,
        .token = first,
        .piece = tokenizer_->DecodeToken(first),
        .logprobs = std::move(first_logprobs),
    });
    working_sampler.Accept(first);
    const auto pos = static_cast<std::uint32_t>(ling.position());
    if (ling.sequence().size() != pos) {
      throw std::logic_error(
          "Ling speculative sequence does not match position");
    }
    const std::size_t available = std::min<std::size_t>(
        max_tokens, static_cast<std::size_t>(max_context_) - pos);
    if (available == 0) {
      throw std::runtime_error("Ling speculative context exceeded");
    }
    ling.sequence().push_back(first);
    std::vector<std::uint32_t> committed{first};
    std::vector<float> last_logits;
    if (available == 1) {
      ling.announce_write(pos, pos + 1);
      (void)ling.verifier().AdvanceCommittedToken(first, pos);
      const auto row = ling.verifier().CopyLastTargetLogits();
      if (row.empty()) {
        throw std::runtime_error("Ling speculative decode produced no logits");
      }
      last_logits.assign(row.begin(), row.end());
    } else {
      ling.announce_write(pos, pos + available);
      constexpr std::uint32_t kLingEosToken = 156892;
      auto step = ling.verifier().VerifyStep(
          ling.sequence(), pos, static_cast<sampling::TokenId>(first),
          kLingEosToken, static_cast<std::uint32_t>(available - 1),
          working_sampler);
      result.draft_rounds = step.draft_count > 0 ? 1 : 0;
      result.draft_tokens = step.draft_count;
      result.draft_accepted_tokens = step.accepted_count;
      result.lookup_tokens = step.lookup_tokens;
      result.lookup_accepted_tokens = step.lookup_accepted_tokens;
      bool stopped = false;
      for (std::size_t index = 0; index < step.emitted_tokens.size(); ++index) {
        const auto token = step.emitted_tokens[index];
        std::optional<sampling::TokenLogprobs> logprobs;
        if (sampler.config().logprobs && index < step.logprobs.size()) {
          logprobs = step.logprobs[index];
        }
        if (is_stop(token)) {
          result.stop = true;
          result.terminal_logprobs = std::move(logprobs);
          stopped = true;
          break;
        }
        result.selections.push_back({
            .stop = false,
            .token = token,
            .piece = tokenizer_->DecodeToken(token),
            .logprobs = std::move(logprobs),
        });
        ling.sequence().push_back(token);
        committed.push_back(token);
        working_sampler.Accept(token);
      }
      if (!stopped && !step.emitted_tokens.empty()) {
        const auto correction = step.emitted_tokens.back();
        const auto correction_pos =
            pos + 1 + static_cast<std::uint32_t>(step.accepted_count);
        (void)ling.verifier().AdvanceCommittedToken(correction, correction_pos);
      }
      const auto row = ling.verifier().CopyLastTargetLogits();
      if (row.empty()) {
        throw std::runtime_error("Ling speculative decode produced no logits");
      }
      last_logits.assign(row.begin(), row.end());
    }
    ling.set_position(pos + committed.size());
    if (ling.sequence().size() != ling.position()) {
      throw std::logic_error(
          "Ling speculative sequence length changed unexpectedly");
    }
    session.AppendEvaluatedTokens(committed, std::move(last_logits));
    ling.SaveDraft();
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  /// Renders the chat request with the pinned Bailing V3 template.
  [[nodiscard]] std::optional<std::string> Render(
      const ChatRequest& request,
      LingChatBoundaries* boundaries = nullptr) const {
    try {
      auto converted = BuildChat(request);
      return RenderLingChat(converted.messages, converted.options, nullptr,
                            boundaries);
    } catch (const std::invalid_argument&) {
      throw;
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }

  [[nodiscard]] static std::string RoleName(ChatRole role) {
    switch (role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        return "system";
      case ChatRole::kUser:
        return "user";
      case ChatRole::kAssistant:
        return "assistant";
      case ChatRole::kTool:
        return "tool";
    }
    return "user";
  }

  std::shared_ptr<LingGpuModel> model_;
  std::unique_ptr<LingTokenizer> tokenizer_;
  std::uint32_t max_context_;
  std::optional<sampling::TextSamplingDefaults> sampling_defaults_;
  cache::Identity component_identity_;
  bool persistent_identity_;
  std::optional<speculative::SpeculativeOptions> speculative_options_;
  std::uint32_t neural_draft_tokens_{4};
  std::shared_ptr<LingHipVisionEncoder> vision_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateLingTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
  };
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto owner = core::GgufReader::OpenFile(options.model_path, &load_error,
                                            {.allow_unsized_tensors = true});
    if (!owner) {
      set_error("Failed to open GGUF: " + load_error);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      options.speculative.backend != ext::TextSpeculativeBackend::kMtp) {
    set_error("Ling-3.2-air supports only the MTP speculative backend");
    return nullptr;
  }
  LingPrecisionPolicy precision_policy;
  if (!ParseLingPrecisionOptions(options.provider_options, &precision_policy,
                                 error)) {
    return nullptr;
  }
  const bool profile_dispatch =
      ext::FindOption<bool>(options.provider_options,
                            "--ling-profile-dispatch") != nullptr &&
      *ext::FindOption<bool>(options.provider_options,
                             "--ling-profile-dispatch");
  const bool speculative =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  if (speculative && !options.speculative.draft_model_path.empty() &&
      options.speculative.draft_model_path != options.model_path) {
    std::error_code ec;
    const bool same =
        std::filesystem::exists(options.model_path, ec) &&
        std::filesystem::exists(options.speculative.draft_model_path, ec) &&
        std::filesystem::equivalent(options.model_path,
                                    options.speculative.draft_model_path, ec);
    if (!same) {
      set_error(
          "Ling-3.2-air MTP drafts from its own GGUF; separate --mtp-model "
          "paths are not supported");
      return nullptr;
    }
  }

  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    const std::uint64_t native =
        reader->GetMetadataUint64("bailingmoe3.context_length").value_or(0);
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      set_error("GGUF has no valid native context length; specify --context");
      return nullptr;
    }
    max_context = static_cast<std::uint32_t>(native);
  }

  std::string reason;
  if (!ProbeLingGguf(*reader, &reason)) {
    set_error("Unsupported Ling-3.2-air GGUF: " + reason);
    return nullptr;
  }
  const auto sampling_defaults = LingSamplingDefaults(*reader);

  const std::string tokenizer_path = ResolveTokenizerPath(options.model_path);
  if (tokenizer_path.empty()) {
    set_error(
        "tokenizer.json not found; set GUFO_LING32_TOKENIZER or place "
        "tokenizer.json beside the model");
    return nullptr;
  }
  std::string tokenizer_error;
  auto tokenizer = LingTokenizer::CreateFromTokenizerJsonFile(tokenizer_path,
                                                              &tokenizer_error);
  if (!tokenizer) {
    set_error("Failed to load tokenizer " + tokenizer_path + ": " +
              tokenizer_error);
    return nullptr;
  }

  std::string bind_error;
  const auto host_weights = LingWeights::Bind(*reader, &bind_error);
  if (!host_weights.has_value()) {
    set_error("Failed to bind Ling-3.2-air weights: " + bind_error);
    return nullptr;
  }
  if (speculative && host_weights->config.n_nextn == 0) {
    set_error(
        "Ling-3.2-air MTP speculative decoding requires a GGUF with an MTP "
        "layer");
    return nullptr;
  }

  std::optional<speculative::SpeculativeOptions> speculative_options;
  std::uint32_t neural_draft_tokens = 4;
  if (speculative) {
    neural_draft_tokens =
        std::max<std::uint32_t>(1, options.speculative.max_draft_tokens);
    speculative::SpeculativeOptions spec;
    // The verifier admits lookup copies up to the model's wide chunk; the
    // Ling draft backend caps neural MTP proposals to neural_draft_tokens.
    spec.max_draft_tokens = 63;
    spec.min_draft_tokens = 1;
    spec.initial_draft_tokens = spec.max_draft_tokens;
    spec.enable_adaptive_draft_length = false;
    spec.use_batched_verification = true;
    speculative_options = spec;
  }

  std::shared_ptr<LingHipVisionEncoder> vision;
  const std::string mmproj_path =
      ResolveMmprojPath(options.model_path, options.vision_model_path);
  if (!mmproj_path.empty()) {
    std::string vision_error;
    vision = LingHipVisionEncoder::Open(
        mmproj_path, host_weights->config.hidden_size, &vision_error);
    if (!vision) {
      set_error("Failed to load Ling-3.2-air mmproj " + mmproj_path + ": " +
                vision_error);
      return nullptr;
    }
  }

  std::string model_error;
  auto model =
      LingGpuModel::Load(*reader, *host_weights, max_context, &model_error,
                         /*stream_experts=*/false,
                         /*prefetch_experts=*/true, options.session_count,
                         LingQuantExperiment::kExact, /*chunk_rows=*/0,
                         precision_policy, profile_dispatch);
  if (!model) {
    set_error("Failed to create Ling-3.2-air model: " + model_error);
    return nullptr;
  }
  server::Logger::Info(
      "ling32-air",
      "event=precision_policy requested=" + precision_policy.Canonical() +
          " actual=" + model->PrecisionPolicy().Canonical() + " " +
          DescribePrecisionPolicy(model->PrecisionPolicy()) +
          " profile_dispatch=" + (profile_dispatch ? "true" : "false"));

  cache::Identity identity;
  const bool persistent_identity = !options.disk_cache.directory.empty();
  if (persistent_identity) {
    const std::string fingerprint =
        options.disk_cache.model_artifact_fingerprint.empty()
            ? core::GgufIdentityHex(*reader)
            : options.disk_cache.model_artifact_fingerprint;
    if (fingerprint.empty()) {
      set_error("Ling disk cache requires a stable artifact fingerprint");
      return nullptr;
    }
    identity =
        CompatibilityIdentity(fingerprint, max_context, precision_policy);
  } else {
    identity = ProcessIdentity(model.get(), max_context, precision_policy);
  }

  return std::make_shared<LingTextRunner>(
      std::move(model), std::move(tokenizer), max_context, sampling_defaults,
      std::move(identity), persistent_identity, std::move(speculative_options),
      neural_draft_tokens, std::move(vision));
}

}  // namespace gufo::models::ling32_air
#endif  // defined(ENGINE_ENABLE_HIP)
