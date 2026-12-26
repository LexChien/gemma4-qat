// SPDX-License-Identifier: Apache-2.0
#include "executor.h"
#include <filesystem>
#include <sys/resource.h>
#include "gemma/gemma.h"
#include "gemma/tokenizer.h"

namespace native {
namespace {
using Clock = std::chrono::steady_clock;
double Millis(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
gcpp::ThreadingArgs Threads(const Config& c) {
  gcpp::ThreadingArgs a; a.max_threads = c.threads;
  a.max_clusters = 1; a.max_lps = c.threads;
  a.pin = a.spin = a.bind = gcpp::Tristate::kFalse; return a;
}
gcpp::InferenceArgs Inference(const Config& c) {
  gcpp::InferenceArgs a; a.seq_len = c.context; a.max_generated_tokens = c.output;
  a.prefill_tbatch_size = c.prefill; a.decode_qbatch_size = 1; a.verbosity = 0;
  a.temperature = 0; a.top_k = 1; return a;
}
gcpp::GemmaArgs ModelArgs(const Config& c) {
  gcpp::LoaderArgs a("", c.weights); a.map = gcpp::Tristate::kTrue; a.to_bf16 = gcpp::Tristate::kFalse;
  a.sfp_embedding = gcpp::Tristate::kFalse;
  return gcpp::GemmaArgs(a, Threads(c), Inference(c));
}
gcpp::RuntimeConfig Runtime(const Config& c) {
  gcpp::RuntimeConfig r{}; r.max_generated_tokens = c.output; r.prefill_tbatch_size = c.prefill;
  r.decode_qbatch_size = 1; r.top_k = 1; r.temperature = 0; r.verbosity = 0;
  r.use_spinning = gcpp::Tristate::kFalse;
  r.skip_shared_prefill = true; r.trim_prefill_ple = true;
  r.fixed_matmul_tiling = true; r.fixed_matmul_tasks = c.tasks;
  r.fuse_fixed_q4 = c.packed_q4;
  r.greedy_without_probability = true; return r;
}
std::string Identity(const Config& c) {
  const std::filesystem::path p = std::filesystem::canonical(c.weights);
  Require(p.extension() == ".sbs" && std::filesystem::is_regular_file(p), "model", "Only isolated SBS model data is supported");
  return Json({{"path",p.string()},{"bytes",std::filesystem::file_size(p)},
      {"mtime",std::filesystem::last_write_time(p).time_since_epoch().count()},
      {"template","official-e2b-v1"},{"numeric","fixed-kc-v1"},{"tasks",c.tasks},
      {"clusters",1},{"packed_q4",c.packed_q4},
      {"driver",c.driver},
      {"context",c.context},{"prefill",c.prefill}}).dump();
}
size_t PeakRSS() {
  struct rusage r {}; getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
  return r.ru_maxrss;
#else
  return r.ru_maxrss * 1024;
#endif
}
}
struct Executor::Impl {
  Config config;
  std::string identity;
  gcpp::ThreadingContext ctx;
  gcpp::MatMulEnv env;
  gcpp::Gemma model;
  gcpp::KVCache kv;
  Store store;
  CacheLedger cache;
  Impl(Config c) : config(std::move(c)), identity(Identity(config)), ctx(Threads(config)), env(ctx),
      model(ModelArgs(config), ctx), kv(model.Config(), Inference(config), Runtime(config), ctx.allocator), store(config, identity) {
    Require((model.Config().model == gcpp::Model::GEMMA4_2B_LM ||
             model.Config().model == gcpp::Model::GEMMA4_NEO_LM) &&
                model.Config().weight == gcpp::Type::kQ4_0,
            "model", "This executor requires Gemma 4 E2B / Gemma4-Neo Q4_0 SBS");
    Require(model.Config().num_layers == 35 && model.Config().vocab_size > 4368 && model.Config().vocab_size <= 262144 &&
            model.Config().model_dim == 1536, "model", "Unexpected Gemma4 execution graph");
    kv.ZeroInit();
  }
};
Executor::Executor(Config c) { c.Validate(); Require(!c.weights.empty(), "config", "--weights is required"); impl_ = std::make_unique<Impl>(std::move(c)); }
Executor::~Executor() = default;
Json Executor::Info() const {
  const auto& p = *impl_;
  const size_t persistent = 2 * p.config.context * p.kv.k_v_cols * sizeof(gcpp::KV_t);
  const size_t scratch = p.kv.kv_cache.Rows() * p.kv.kv_cache.Cols() * sizeof(gcpp::KV_t);
  return {{"engine","gemma-neo"},{"version","2.0.0-neo"},{"model_display",p.model.Config().display_name},
      {"ple_dim",p.model.Config().ple_dim},{"final_cap",p.model.Config().final_cap},
      {"vocab_size",p.model.Config().vocab_size},{"backend","highway-cpu"},{"driver",p.config.driver},
      {"target","xsoin-510805/xsoin-web-1"},{"threads",p.config.threads},{"context",p.config.context},
      {"clusters",p.ctx.pools.NumClusters()},{"compute_worker_bound",p.ctx.pools.MaxWorkers()},
      {"packed_q4",p.config.packed_q4},
      {"tasks",p.config.tasks},{"prefill",p.config.prefill},
      {"model_bytes",std::filesystem::file_size(p.config.weights)},{"kv_persistent_payload_bytes",persistent},
      {"kv_projection_payload_bytes",scratch},{"kv_slots",1},{"durable",!p.config.state.empty()},
      {"retention_days",p.config.retention_days},{"quota_bytes",p.config.quota},{"state_disk_bytes",p.store.DiskBytes()},
      {"mtp",false},{"gpu",false},{"weights_trained",false},{"peak_rss_bytes",PeakRSS()}};
}
Json Executor::Generate(const Request& request, const std::function<bool(const Json&)>& emit) {
  auto& p = *impl_;
  Identifier(request.id); Identifier(request.session); Text(request.prompt);
  const auto start = request.admitted.value_or(Clock::now());
  const double queue_ms = Millis(start);
  const size_t output = request.output ? request.output : p.config.output;
  Require(output >= 1 && output < p.config.context, "input", "Invalid output reserve");
  const int deadline = request.deadline_ms ? request.deadline_ms : p.config.deadline_ms;
  Require(deadline >= 1 && deadline <= 3600000, "input", "Invalid deadline");
  const auto expired = [&] { return Millis(start) >= deadline; };
  const auto stopped = [&] { return request.cancelled->load() || expired(); };
  if (stopped()) return {{"event","done"},{"id",request.id},{"session",request.session},
      {"status",expired() ? "deadline" : "cancelled"},{"committed",false},{"queue_ms",queue_ms}};
  const std::string signature = Json({{"prompt",request.prompt},{"output",output},{"identity",p.identity}}).dump();
  auto before = p.store.Read(request.session);
  if (auto replay = p.store.Find(request.session, request.id, signature)) {
    return {{"event","done"},{"id",request.id},{"session",request.session},{"status","complete"},
        {"text",replay->text},{"revision",replay->revision},{"current_revision",before.revision},{"replay",true}};
  }
  if (request.expected_revision) Require(*request.expected_revision == before.revision, "revision_conflict", "Expected revision differs from stored conversation");
  auto tokens = before.tokens;
  const auto current = gcpp::WrapAndTokenize(p.model.Tokenizer(), p.model.ChatTemplate(), p.model.Config().wrapping,
                                           tokens.size(), request.prompt);
  tokens.insert(tokens.end(), current.begin(), current.end());
  Budget(tokens.size(), output, p.config.context);
  const auto cache_identity = p.identity + ":" + request.session;
  const size_t prefix = p.config.cache ? p.cache.Prefix(cache_identity, tokens) : 0;
  if (!prefix) { p.cache.Invalidate(); p.kv.ZeroInit(); }
  std::vector<int> sampled, answer_tokens;
  std::vector<double> token_times;
  std::string published;
  bool eos = false;
  double first_text = -1;
  auto runtime = Runtime(p.config); runtime.max_generated_tokens = output;
  runtime.cancellation_requested = stopped;
  if(p.config.driver=="native")runtime.sample_func=[vocab=size_t{p.model.Config().vocab_size}](size_t,size_t,gcpp::Logits logits,size_t) {
    Require(logits.size()==vocab,"logits","Unexpected vocabulary");
    return gcpp::TokenAndProb{static_cast<int>(Argmax(std::span<const float>(logits.data(),logits.size()))),0.0f};
  };
  auto publish = [&](bool final) {
    std::string decoded;
    Require(p.model.Tokenizer().DecodeStreaming(answer_tokens, final, &decoded), "decode", "Tokenizer streaming decode failed");
    Require(decoded.compare(0, published.size(), published) == 0, "decode", "Decoder changed an already published prefix");
    if (decoded.size() > published.size()) {
      const std::string delta = decoded.substr(published.size());
      if (first_text < 0) first_text = Millis(start);
      if (!emit({{"event","delta"},{"id",request.id},{"session",request.session},{"text",delta}})) {
        request.cancelled->store(true); throw gcpp::GenerationCancelled();
      }
      published = std::move(decoded);
    }
  };
  size_t prompt_end=tokens.size();
  runtime.batch_stream_token = [&](size_t, size_t pos, int token, float) {
    if (pos < prompt_end) return true;
    sampled.push_back(token);
    token_times.push_back(Millis(start));
    if (p.model.Config().IsEOS(token)) eos = true;
    else { answer_tokens.push_back(token); publish(false); }
    return !stopped();
  };
  gcpp::TimingInfo timing{};
  try {
    if(p.config.driver=="reference") {
      p.model.Generate(runtime,gcpp::PromptTokens(tokens.data()+prefix,tokens.size()-prefix),prefix,p.kv,p.env,timing);
    } else {
      runtime.max_generated_tokens=1;
      gcpp::PromptTokens input(tokens.data()+prefix,tokens.size()-prefix);
      size_t position=prefix;
      int previous=0;
      for(size_t step=0;step<output && !eos;++step) {
        if(stopped())throw gcpp::GenerationCancelled();
        prompt_end=position+input.size();
        const size_t count=sampled.size();
        gcpp::TimingInfo single{};
        // The library supplies one compatible forward; this driver owns decode.
        p.model.Generate(runtime,input,position,p.kv,p.env,single);
        Require(sampled.size()==count+1,"driver","A forward primitive must sample exactly one token");
        if(step==0)timing.prefill_duration=single.prefill_duration;
        timing.generate_duration+=single.generate_duration;
        timing.tokens_generated+=single.tokens_generated;
        position=prompt_end;
        previous=sampled.back();
        input=gcpp::PromptTokens(&previous,1);
      }
    }
    if (stopped()) throw gcpp::GenerationCancelled();
    publish(true);
    int64_t revision = before.revision;
    if (eos) {
      Require(!published.empty(),"empty_response","Model returned EOS without visible text");
      if(stopped())throw gcpp::GenerationCancelled();
      auto committed = tokens; committed.insert(committed.end(), answer_tokens.begin(), answer_tokens.end());
      revision = p.store.Commit(request.session, request.id, signature, before, committed, request.prompt, published);
      if (p.config.cache) p.cache.Commit(cache_identity, tokens, sampled);
    } else p.cache.Invalidate();
    return {{"event","done"},{"id",request.id},{"session",request.session},{"status",eos ? "complete" : "length"},
        {"text",published},{"revision",revision},{"replay",false},{"input_tokens",tokens.size()},
        {"cached_tokens",prefix},{"output_tokens",sampled.size()},{"first_text_ms",first_text},
        {"queue_ms",queue_ms},{"token_ms",token_times},{"decode_ms",timing.generate_duration*1000},
        {"decode_tps",timing.generate_duration>0 ? timing.tokens_generated/timing.generate_duration : 0},
        {"total_ms",Millis(start)},{"prefill_ms",timing.prefill_duration*1000},
        {"peak_rss_bytes",PeakRSS()},{"state_disk_bytes",p.store.DiskBytes()}};
  } catch (const gcpp::GenerationCancelled&) {
    p.cache.Invalidate();
    return {{"event","done"},{"id",request.id},{"session",request.session},{"status",expired() ? "deadline" : "cancelled"},
        {"text",published},{"revision",before.revision},{"total_ms",Millis(start)}};
  } catch (...) { p.cache.Invalidate(); throw; }
}
Json Executor::History(const std::string& session) { return impl_->store.History(session); }
Json Executor::Reset(const std::string& session) { impl_->cache.Invalidate(); impl_->kv.ZeroInit(); return {{"revision",impl_->store.Reset(session)}}; }
}  // namespace native
