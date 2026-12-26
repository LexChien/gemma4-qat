// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace native {
using Json = nlohmann::json;
struct Error : std::runtime_error {
  std::string code;
  Error(std::string c, std::string message) : std::runtime_error(message), code(std::move(c)) {}
};
inline void Require(bool valid, const std::string& code, const std::string& message) {
  if (!valid) throw Error(code, message);
}
struct Config {
  std::string weights, state;
  size_t threads = 2, context = 2048, output = 256, prefill = 32;
  size_t queue = 8, stream_bytes = 65536, quota = 100000000;
  int retention_days = 0, deadline_ms = 30000;
  bool cache = true;
  bool packed_q4 = false;
  size_t tasks = 2;
  std::string driver = "native";
  void Validate() const {
    Require(threads >= 1 && threads <= 2, "config", "Target profile permits 1 or 2 inference threads");
    Require(context >= 128 && context <= 8192 && context % 32 == 0, "config", "Context must be a multiple of 32 in [128,8192]");
    Require(output >= 1 && output < context, "config", "Invalid output reserve");
    Require(prefill >= 1 && prefill <= 128, "config", "Prefill must be in [1,128]");
    Require(tasks==1 || tasks==2 || tasks==4,"config","Task granularity must be 1, 2 or 4");
    Require(driver=="native" || driver=="reference","config","Unknown generation driver");
    Require(queue >= 1 && queue <= 32 && stream_bytes >= 4096 && stream_bytes <= 1048576, "config", "Invalid bounded queue");
    Require(quota >= 65536 && quota <= 100000000, "config", "State quota must be in [65536,100000000] bytes");
    Require(deadline_ms >= 1 && deadline_ms <= 3600000, "config", "Invalid deadline");
    Require(state.empty() ? retention_days == 0 : retention_days >= 1 && retention_days <= 3650,
            "config", "Durable state requires explicit --retention-days [1,3650]");
  }
};
inline void Identifier(const std::string& value) {
  Require(!value.empty() && value.size() <= 128, "input", "Identifier must contain 1..128 safe ASCII characters");
  for (unsigned char c : value) Require((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
      (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.', "input", "Unsafe identifier");
}
inline void Text(const std::string& value) {
  Require(!value.empty() && value.size() <= 65536, "input", "Prompt must contain 1..65536 bytes");
  for (const char* marker : {"<bos>", "<eos>", "<|turn>", "<turn|>", "<start_of_turn>", "<end_of_turn>"})
    Require(value.find(marker) == std::string::npos, "input", "Reserved chat marker in user text");
  try { (void)Json(value).dump(); } catch (...) { throw Error("input", "Prompt is not valid UTF-8"); }
}
inline std::string ValidateMessage(const Json& j) {
  Require(j.is_object(), "input", "Expected a request object");
  Require(j.contains("id") && j["id"].is_string(), "input", "Request id must be a string");
  Identifier(j["id"].get<std::string>());
  Require(!j.contains("op") || j["op"].is_string(), "input", "Operation must be a string");
  const std::string op = j.value("op", "generate");
  Require(op=="generate" || op=="reset" || op=="history" || op=="info" || op=="cancel" || op=="shutdown", "input", "Unknown operation");
  for (auto it=j.begin(); it!=j.end(); ++it) {
    const auto& key=it.key();
    const bool allowed=key=="op" || key=="id" ||
        ((op=="generate" || op=="reset" || op=="history") && key=="session") ||
        (op=="generate" && (key=="prompt" || key=="output" || key=="deadline_ms" || key=="revision")) ||
        (op=="cancel" && key=="target");
    Require(allowed, "unsupported", "Unknown/unsupported request field: "+key);
  }
  if (op=="generate" || op=="reset" || op=="history") {
    Require(j.contains("session") && j["session"].is_string(), "input", "Session must be a string");
    Identifier(j["session"].get<std::string>());
  }
  if (op=="generate") {
    Require(j.contains("prompt") && j["prompt"].is_string(), "input", "Prompt must be a string");
    Text(j["prompt"].get<std::string>());
  }
  if (op=="cancel") {
    Require(j.contains("target") && j["target"].is_string(), "input", "Cancel target must be a string");
    Identifier(j["target"].get<std::string>());
  }
  for (const char* key : {"output", "deadline_ms", "revision"}) if (j.contains(key))
    Require(j[key].is_number_integer() && j[key].get<int64_t>()>=0 && j[key].get<uint64_t>()<=2147483647,
            "input", "Numeric field out of range");
  return op;
}
inline void Budget(size_t input, size_t output, size_t context) {
  Require(input > 0 && input <= context && output > 0 && output <= context - input,
          "context_limit", "Full history plus output reserve exceeds context; nothing was discarded");
}
inline size_t Argmax(std::span<const float> logits) {
  Require(!logits.empty(),"logits","Empty logits");
  size_t best=0;
  for(size_t i=0;i<logits.size();++i) {
    if(!std::isfinite(logits[i]))throw Error("logits","Non-finite logits; generation rejected");
    if(logits[i]>logits[best])best=i;
  }
  return best;
}

// The validity ledger is append-only. Divergence rebuilds rather than rewinds.
class CacheLedger {
 public:
  size_t Prefix(const std::string& identity, const std::vector<int>& input) const {
    if (identity != identity_ || valid_.empty() || valid_.size() >= input.size()) return 0;
    return std::equal(valid_.begin(), valid_.end(), input.begin()) ? valid_.size() : 0;
  }
  void Commit(std::string identity, const std::vector<int>& prompt, const std::vector<int>& sampled) {
    identity_ = std::move(identity); valid_ = prompt;
    valid_.insert(valid_.end(), sampled.begin(), sampled.end());
    // The last sampled token has not been forwarded through the transformer.
    if (!valid_.empty()) valid_.pop_back();
  }
  void Invalidate() { identity_.clear(); valid_.clear(); }
 private:
  std::string identity_;
  std::vector<int> valid_;
};

template<class T> class BoundedQueue {
 public:
  explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}
  bool Push(T value) {
    std::lock_guard lock(mutex_);
    if (closed_ || items_.size() >= capacity_) return false;
    items_.push_back(std::move(value)); cv_.notify_one(); return true;
  }
  std::optional<T> Pop() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return closed_ || !items_.empty(); });
    if (items_.empty()) return {};
    T value = std::move(items_.front()); items_.pop_front(); return value;
  }
  void Close() { std::lock_guard lock(mutex_); closed_ = true; cv_.notify_all(); }
 private:
  size_t capacity_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<T> items_;
  bool closed_ = false;
};

struct Snapshot {
  int64_t revision = 0;
  std::vector<int> tokens;
};
struct Replay { std::string text; int64_t revision; };
class Store {
 public:
  Store(const Config& config, std::string identity, std::function<int64_t()> now = {});
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;
  Snapshot Read(const std::string& session);
  std::optional<Replay> Find(const std::string& session, const std::string& request, const std::string& signature);
  int64_t Commit(const std::string& session, const std::string& request, const std::string& signature,
                 const Snapshot& before, const std::vector<int>& tokens,
                 const std::string& prompt, const std::string& text);
  int64_t Reset(const std::string& session);
  Json History(const std::string& session);
  size_t DiskBytes() const;
 private:
  struct Impl;
  Impl* impl_ = nullptr;
};
}  // namespace native
