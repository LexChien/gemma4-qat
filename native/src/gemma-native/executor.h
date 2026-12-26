// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "native.h"
#include <memory>
namespace native {
struct Request {
  std::string id, session, prompt;
  size_t output = 0;
  int deadline_ms = 0;
  std::optional<int64_t> expected_revision;
  std::optional<std::chrono::steady_clock::time_point> admitted;
  std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
};
class Executor {
 public:
  explicit Executor(Config config);
  ~Executor();
  Json Info() const;
  Json Generate(const Request& request, const std::function<bool(const Json&)>& emit);
  Json History(const std::string& session);
  Json Reset(const std::string& session);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace native
