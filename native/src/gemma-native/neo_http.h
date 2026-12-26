// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Lex Chien / XsOin
// Unified HTTP/REST + SSE API Server for Gemma4-Neo (Web & App integration).
#pragma once

#undef CPPHTTPLIB_OPENSSL_SUPPORT
#undef CPPHTTPLIB_ZLIB_SUPPORT
#include "httplib.h"
#include "executor.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace native {

struct ServeOptions {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string api_key_env;
  std::string cors_origin = "*";
  std::string model_id = "gemma4-neo-2b";
};

inline bool ConstantTimeEqual(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

inline std::string BuildPromptFromOpenAIMessages(const Json& messages) {
  Require(messages.is_array() && !messages.empty(), "input", "messages must be a non-empty array");
  std::string sys_prefix;
  std::string prompt;
  for (const auto& m : messages) {
    Require(m.is_object(), "input", "Each message must be an object");
    const std::string role = m.value("role", "user");
    const std::string content = m.value("content", "");
    if (content.empty()) continue;
    if (role == "system") {
      if (!sys_prefix.empty()) sys_prefix += "\n";
      sys_prefix += content;
    } else if (role == "user") {
      if (!prompt.empty()) prompt += "\n";
      if (!sys_prefix.empty()) {
        prompt += sys_prefix + "\n\n" + content;
        sys_prefix.clear();
      } else {
        prompt += content;
      }
    } else if (role == "assistant") {
      if (!prompt.empty()) prompt += "\n";
      prompt += "Assistant: " + content;
    }
  }
  Require(!prompt.empty(), "input", "No non-empty user content in messages");
  return prompt;
}

inline int RunHttpServer(Executor& engine, const ServeOptions& opts, std::atomic<bool>& interrupted) {
  std::string expected_key;
  if (!opts.api_key_env.empty()) {
    if (const char* v = std::getenv(opts.api_key_env.c_str())) expected_key = v;
    if (expected_key.empty()) {
      std::cerr << "[gemma_neo] Warning: --api-key-env " << opts.api_key_env << " is unset; auth disabled.\n";
    }
  }

  httplib::Server svr;
  svr.set_payload_max_length(128 * 1024);
  svr.set_write_timeout(5, 0);

  std::mutex exec_mu;
  std::mutex active_mu;
  std::map<std::string, std::shared_ptr<std::atomic<bool>>> active_cancels;
  std::atomic<uint64_t> req_seq{0};

  auto add_cors = [&](httplib::Response& res) {
    if (!opts.cors_origin.empty()) {
      res.set_header("Access-Control-Allow-Origin", opts.cors_origin);
      res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
      res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    }
  };

  auto check_auth = [&](const httplib::Request& req, httplib::Response& res) -> bool {
    add_cors(res);
    if (expected_key.empty()) return true;
    const auto auth = req.get_header_value("Authorization");
    const std::string prefix = "Bearer ";
    if (auth.size() <= prefix.size() || auth.compare(0, prefix.size(), prefix) != 0 ||
        !ConstantTimeEqual(auth.substr(prefix.size()), expected_key)) {
      res.status = 401;
      res.set_content(Json({{"error", {{"message", "Unauthorized"}, {"type", "authentication_error"}}}}).dump(),
                      "application/json");
      return false;
    }
    return true;
  };

  svr.Options(R"(/.*)", [&](const httplib::Request&, httplib::Response& res) {
    add_cors(res);
    res.status = 204;
  });

  auto health_handler = [&](const httplib::Request& req, httplib::Response& res) {
    add_cors(res);
    (void)req;
    Json info = engine.Info();
    info["ok"] = true;
    info["api_modes"] = Json::array({"openai-v1", "sessions-v1", "ndjson-stdio"});
    res.set_content(info.dump(), "application/json");
  };
  svr.Get("/v1/health", health_handler);
  svr.Get("/health", health_handler);

  svr.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    Json info = engine.Info();
    res.set_content(Json({
      {"object", "list"},
      {"data", Json::array({
        {{"id", opts.model_id}, {"object", "model"}, {"owned_by", "gemma4-qat"},
         {"meta", {{"ple_dim", info.value("ple_dim", 192)}, {"vocab_size", info.value("vocab_size", 262144)},
                   {"model_bytes", info.value("model_bytes", uint64_t{0})}}}}
      })}
    }).dump(), "application/json");
  });

  // OpenAI-compatible POST /v1/chat/completions (JSON + SSE streaming)
  svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    try {
      const Json body = Json::parse(req.body);
      const bool stream = body.value("stream", false);
      const size_t max_tokens = body.value("max_tokens", size_t{0});
      const Json xg = body.contains("x_gemma") && body["x_gemma"].is_object() ? body["x_gemma"] : Json::object();
      const std::string req_id = "chatcmpl-" + std::to_string(++req_seq);
      const std::string session_id = xg.value("session_id", "stateless-" + req_id);
      const int deadline_ms = xg.value("deadline_ms", 0);
      const std::string prompt = BuildPromptFromOpenAIMessages(body.at("messages"));
      const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch()).count();

      auto cancel = std::make_shared<std::atomic<bool>>(false);
      { std::lock_guard lk(active_mu); active_cancels[req_id] = cancel; }

      if (!stream) {
        Json result;
        {
          std::lock_guard elk(exec_mu);
          Request r;
          r.id = req_id; r.session = session_id; r.prompt = prompt;
          r.output = max_tokens; r.deadline_ms = deadline_ms; r.cancelled = cancel;
          result = engine.Generate(r, [](const Json&) { return true; });
        }
        { std::lock_guard lk(active_mu); active_cancels.erase(req_id); }
        const std::string status = result.value("status", "complete");
        const std::string finish_reason = (status == "complete") ? "stop" : "length";
        Json out = {
          {"id", req_id}, {"object", "chat.completion"}, {"created", created}, {"model", opts.model_id},
          {"choices", Json::array({
            {{"index", 0}, {"message", {{"role", "assistant"}, {"content", result.value("text", "")}}},
             {"finish_reason", finish_reason}}
          })},
          {"usage", {
            {"prompt_tokens", result.value("input_tokens", 0)},
            {"cached_tokens", result.value("cached_tokens", 0)},
            {"completion_tokens", result.value("output_tokens", 0)},
            {"total_tokens", result.value("input_tokens", 0) + result.value("output_tokens", 0)},
            {"first_text_ms", result.value("first_text_ms", 0.0)},
            {"decode_tps", result.value("decode_tps", 0.0)}
          }}
        };
        res.set_content(out.dump(), "application/json");
        return;
      }

      // SSE Streaming mode
      res.set_header("Cache-Control", "no-cache");
      res.set_header("Connection", "keep-alive");
      res.set_chunked_content_provider("text/event-stream", [&, req_id, session_id, prompt, max_tokens, deadline_ms, created, cancel](size_t, httplib::DataSink& sink) {
        try {
          std::lock_guard elk(exec_mu);
          Request r;
          r.id = req_id; r.session = session_id; r.prompt = prompt;
          r.output = max_tokens; r.deadline_ms = deadline_ms; r.cancelled = cancel;
          Json result = engine.Generate(r, [&](const Json& ev) {
            if (interrupted.load() || !sink.is_writable()) { cancel->store(true); return false; }
            if (ev.value("event", "") == "delta") {
              Json chunk = {
                {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", opts.model_id},
                {"choices", Json::array({
                  {{"index", 0}, {"delta", {{"content", ev.value("text", "")}}}, {"finish_reason", nullptr}}
                })}
              };
              const std::string frame = "data: " + chunk.dump() + "\n\n";
              return sink.write(frame.data(), frame.size());
            }
            return true;
          });
          const std::string status = result.value("status", "complete");
          Json final_chunk = {
            {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", opts.model_id},
            {"choices", Json::array({{{"index", 0}, {"delta", Json::object()}, {"finish_reason", status == "complete" ? "stop" : "length"}}})},
            {"usage", {{"prompt_tokens", result.value("input_tokens", 0)}, {"cached_tokens", result.value("cached_tokens", 0)},
                       {"completion_tokens", result.value("output_tokens", 0)}, {"first_text_ms", result.value("first_text_ms", 0.0)},
                       {"decode_tps", result.value("decode_tps", 0.0)}}}
          };
          const std::string tail = "data: " + final_chunk.dump() + "\n\ndata: [DONE]\n\n";
          sink.write(tail.data(), tail.size());
        } catch (const std::exception& e) {
          const std::string err = "data: " + Json({{"error", {{"message", e.what()}}}}).dump() + "\n\n";
          sink.write(err.data(), err.size());
        }
        { std::lock_guard lk(active_mu); active_cancels.erase(req_id); }
        sink.done();
        return true;
      });
    } catch (const Error& e) {
      res.status = 400;
      res.set_content(Json({{"error", {{"code", e.code}, {"message", e.what()}}}}).dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(Json({{"error", {{"code", "input"}, {"message", e.what()}}}}).dump(), "application/json");
    }
  });

  // Stateful Session API: POST /v1/sessions/:id/chat
  svr.Post(R"(/v1/sessions/([A-Za-z0-9_.\-]+)/chat)", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    try {
      const std::string sid = req.matches[1];
      const Json body = Json::parse(req.body);
      const std::string req_id = body.value("id", "ses-" + std::to_string(++req_seq));
      auto cancel = std::make_shared<std::atomic<bool>>(false);
      { std::lock_guard lk(active_mu); active_cancels[req_id] = cancel; }
      Json result;
      {
        std::lock_guard elk(exec_mu);
        Request r;
        r.id = req_id; r.session = sid; r.prompt = body.at("prompt").get<std::string>();
        r.output = body.value("max_tokens", size_t{0});
        r.deadline_ms = body.value("deadline_ms", 0);
        if (body.contains("expected_revision")) r.expected_revision = body.at("expected_revision").get<int64_t>();
        r.cancelled = cancel;
        result = engine.Generate(r, [](const Json&) { return true; });
      }
      { std::lock_guard lk(active_mu); active_cancels.erase(req_id); }
      res.set_content(result.dump(), "application/json");
    } catch (const Error& e) {
      res.status = (e.code == "revision_conflict") ? 409 : 400;
      res.set_content(Json({{"error", {{"code", e.code}, {"message", e.what()}}}}).dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(Json({{"error", {{"code", "input"}, {"message", e.what()}}}}).dump(), "application/json");
    }
  });

  svr.Get(R"(/v1/sessions/([A-Za-z0-9_.\-]+)/history)", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    try {
      std::lock_guard elk(exec_mu);
      res.set_content(engine.History(req.matches[1]).dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(Json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
    }
  });

  svr.Post(R"(/v1/sessions/([A-Za-z0-9_.\-]+)/reset)", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    try {
      std::lock_guard elk(exec_mu);
      res.set_content(engine.Reset(req.matches[1]).dump(), "application/json");
    } catch (const std::exception& e) {
      res.status = 400;
      res.set_content(Json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
    }
  });

  svr.Post(R"(/v1/sessions/([A-Za-z0-9_.\-]+)/cancel)", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res)) return;
    const auto body = Json::parse(req.body, nullptr, false);
    const std::string target = (!body.is_discarded() && body.contains("id")) ? body.value("id", "") : "";
    bool found = false;
    {
      std::lock_guard lk(active_mu);
      if (!target.empty()) {
        auto it = active_cancels.find(target);
        if (it != active_cancels.end()) { it->second->store(true); found = true; }
      } else {
        for (auto& [k, tok] : active_cancels) { tok->store(true); found = true; }
      }
    }
    res.set_content(Json({{"ok", true}, {"found", found}}).dump(), "application/json");
  });

  std::cerr << "[gemma_neo] API server listening on http://" << opts.host << ":" << opts.port << "\n"
            << "  POST /v1/chat/completions (OpenAI JSON & SSE)\n"
            << "  GET  /v1/models\n"
            << "  POST /v1/sessions/{id}/chat|reset|cancel & GET /history\n"
            << "  GET  /v1/health\n" << std::flush;

  if (!svr.bind_to_port(opts.host, opts.port)) {
    std::cerr << "[gemma_neo] Failed to bind " << opts.host << ":" << opts.port << "\n";
    return 1;
  }
  std::thread sig_watch([&] {
    while (!interrupted.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    svr.stop();
  });
  svr.listen_after_bind();
  interrupted.store(true);
  sig_watch.join();
  return 0;
}

}  // namespace native
