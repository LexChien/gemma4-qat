// SPDX-License-Identifier: Apache-2.0
#include "executor.h"
#include "neo_http.h"
#include <csignal>
#include <iostream>
#include <map>
#include <thread>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include "io/io.h"

namespace {
std::atomic<bool> interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void Signal(int) { interrupted.store(true); }
class Output {
 public:
  explicit Output(size_t capacity) : capacity_(capacity) {
    original_flags_=fcntl(STDOUT_FILENO,F_GETFL);
    native::Require(original_flags_>=0 && fcntl(STDOUT_FILENO,F_SETFL,original_flags_|O_NONBLOCK)==0,"output","Cannot configure bounded stdout writer");
    writer_=std::thread([this] { Write(); });
  }
  ~Output() { Close(); fcntl(STDOUT_FILENO,F_SETFL,original_flags_); }
  bool Emit(const native::Json& value) {
    std::string line = value.dump() + "\n";
    std::lock_guard lock(mutex_);
    if (failed_ || closed_ || line.size() > capacity_ - bytes_) return false;
    bytes_ += line.size(); lines_.push_back(std::move(line)); cv_.notify_one(); return true;
  }
  bool Failed() const { return failed_.load(); }
  void Close() {
    { std::lock_guard lock(mutex_); closed_ = true; cv_.notify_all(); }
    if (writer_.joinable()) writer_.join();
  }
 private:
  void Write() {
    while (true) {
      std::string line;
      { std::unique_lock lock(mutex_); cv_.wait(lock, [&] { return closed_ || !lines_.empty(); });
        if (lines_.empty()) return;
        line = std::move(lines_.front()); lines_.pop_front(); bytes_ -= line.size(); }
      size_t offset=0;
      const auto start=std::chrono::steady_clock::now();
      while (offset<line.size()) {
        struct pollfd fd {STDOUT_FILENO,POLLOUT,0};
        if (poll(&fd,1,20)>0 && (fd.revents&POLLOUT)) {
          const auto count=write(STDOUT_FILENO,line.data()+offset,line.size()-offset);
          if (count>0) offset+=count;
          else if (errno!=EAGAIN && errno!=EINTR) { failed_.store(true); return; }
        }
        if ((fd.revents&(POLLERR|POLLHUP|POLLNVAL)) ||
            std::chrono::steady_clock::now()-start>std::chrono::milliseconds(500)) {
          failed_.store(true); return;
        }
      }
    }
  }
  size_t capacity_, bytes_ = 0;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::string> lines_;
  bool closed_ = false;
  std::atomic<bool> failed_{false};
  std::thread writer_;
  int original_flags_ = 0;
};
size_t Number(const std::string& text) {
  native::Require(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos, "config", "Expected an unsigned integer");
  return std::stoull(text);
}
int Integer(const std::string& text) {
  const auto n=Number(text); native::Require(n<=2147483647,"config","Integer value exceeds supported range"); return static_cast<int>(n);
}
}
int main(int argc, char** argv) {
  try {
    native::Config c;
    std::string prompt, session = "default", request_id, operation = "generate";
    bool ndjson = false;
    bool serve = false;
    native::ServeOptions serve_opts;
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key == "--help") {
        std::cout << "gemma_neo 2.0.0: Gemma4-Neo & E2B unified native engine + Web/App API server\n"
            "--weights FILE.sbs --prompt TEXT --session ID --request ID\n"
            "--state PRIVATE_DIR --retention-days N (required together)\n"
            "--threads 2 --context 2048 --output 256 --prefill 32\n"
            "--deadline-ms 30000 --quota-bytes 100000000 --cache 0|1\n"
            "--packed-q4 0|1 --tasks 1|2|4 --driver native|reference\n"
            "--ndjson (Website stdio NDJSON IPC, backward compatible)\n"
            "--serve HOST:PORT (OpenAI /v1/chat/completions SSE + /v1/sessions/* HTTP API)\n"
            "--api-key-env ENV_VAR --cors-origin ORIGIN --model-id NAME\n"
            "--operation generate|history|reset|info\n"; return 0;
      }
      if (key == "--ndjson") { ndjson = true; continue; }
      native::Require(i + 1 < argc, "config", "Missing value for " + key);
      const std::string value = argv[++i];
      if (key == "--weights") c.weights = value;
      else if (key == "--serve") {
        serve = true;
        auto colon = value.rfind(':');
        if (colon != std::string::npos) {
          serve_opts.host = value.substr(0, colon);
          serve_opts.port = Integer(value.substr(colon + 1));
        } else {
          serve_opts.port = Integer(value);
        }
      }
      else if (key == "--api-key-env") serve_opts.api_key_env = value;
      else if (key == "--cors-origin") serve_opts.cors_origin = value;
      else if (key == "--model-id") serve_opts.model_id = value;
      else if (key == "--state") c.state = value;
      else if (key == "--retention-days") c.retention_days = Integer(value);
      else if (key == "--threads") c.threads = Number(value);
      else if (key == "--context") c.context = Number(value);
      else if (key == "--output") c.output = Number(value);
      else if (key == "--prefill") c.prefill = Number(value);
      else if (key == "--tasks") c.tasks = Number(value);
      else if (key == "--driver") c.driver = value;
      else if (key == "--quota-bytes") c.quota = Number(value);
      else if (key == "--deadline-ms") c.deadline_ms = Integer(value);
      else if (key == "--cache") { native::Require(value == "0" || value == "1", "config", "Cache must be 0 or 1"); c.cache = value == "1"; }
      else if (key == "--packed-q4") { native::Require(value == "0" || value == "1", "config", "Packed Q4 must be 0 or 1"); c.packed_q4 = value == "1"; }
      else if (key == "--prompt") prompt = value;
      else if (key == "--session") session = value;
      else if (key == "--request") request_id = value;
      else if (key == "--operation") operation = value;
      else throw native::Error("unsupported", "Unknown/unsupported option: " + key);
    }
    c.Validate();
    if(request_id.empty())request_id="cli-"+std::to_string(getpid())+"-"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    native::Require(operation == "generate" || operation == "history" || operation == "reset" || operation == "info", "config", "Unknown operation");
    if (!ndjson && !serve && operation == "generate") native::Text(prompt);
    gcpp::InternalInit();
    std::signal(SIGINT, Signal); std::signal(SIGTERM, Signal); std::signal(SIGPIPE, SIG_IGN);
    const auto load_start = std::chrono::steady_clock::now();
    native::Executor engine(c);
    if (serve) {
      return native::RunHttpServer(engine, serve_opts, interrupted);
    }
    Output output(c.stream_bytes);
    auto info = engine.Info(); info["event"] = "ready";
    info["load_ms"] = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-load_start).count();
    native::Require(output.Emit(info), "output", "Cannot write ready event");
    if (!ndjson) {
      auto cancelled = std::make_shared<std::atomic<bool>>(false);
      std::atomic<bool> finished{false};
      std::thread monitor([&] { while (!finished.load()) { if (interrupted.load() || output.Failed()) cancelled->store(true); std::this_thread::sleep_for(std::chrono::milliseconds(5)); } });
      native::Json result;
      try {
        if (operation == "generate") {
          native::Request r; r.id=request_id; r.session=session; r.prompt=prompt; r.cancelled=cancelled;
          result = engine.Generate(r, [&](const auto& j) { return output.Emit(j); });
        } else if (operation == "info") result = engine.Info();
        else if (operation == "history") result = engine.History(session);
        else result = engine.Reset(session);
      } catch (...) { finished.store(true); monitor.join(); throw; }
      finished.store(true); monitor.join();
      native::Require(output.Emit(result), "output", "Output queue overflow"); output.Close();
      native::Require(!output.Failed(), "output", "Stdout consumer failed or stalled");
      return result.value("status", "complete") == "complete" ? 0 : 2;
    }
    struct Job { native::Json message; std::chrono::steady_clock::time_point admitted; };
    native::BoundedQueue<Job> jobs(c.queue);
    std::mutex requests_mutex;
    std::map<std::string,std::shared_ptr<std::atomic<bool>>> requests;
    std::map<std::string,std::string> request_sessions;
    auto error = [&](const std::string& id, const std::string& code, const std::string& message) {
      if (!output.Emit({{"event","error"},{"id",id},{"code",code},{"message",message}})) interrupted.store(true);
    };
    std::thread monitor([&] { while (!interrupted.load()) {
      if (output.Failed()) interrupted.store(true);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } std::lock_guard lock(requests_mutex); for (auto& [id, token] : requests) token->store(true); });
    std::thread worker([&] {
      while (auto job = jobs.Pop()) {
        const auto& j = job->message;
        std::string id = j.value("id", "");
        try {
          const auto op = j.value("op", "generate");
          native::Json result;
          if (op == "generate") {
            native::Request r; r.id=id; r.session=j.at("session"); r.prompt=j.at("prompt");
            r.admitted=job->admitted;
            r.output=j.value("output", size_t{0}); r.deadline_ms=j.value("deadline_ms",0);
            if (j.contains("revision")) r.expected_revision=j.at("revision").get<int64_t>();
            { std::lock_guard lock(requests_mutex); r.cancelled=requests.at(id); }
            result=engine.Generate(r,[&](const auto& value) { return output.Emit(value); });
          } else if (op == "reset") result=engine.Reset(j.at("session"));
          else if (op == "history") result=engine.History(j.at("session"));
          else if (op == "info") result=engine.Info();
          else throw native::Error("input","Unknown operation");
          if (!result.contains("event")) { result["event"]=op; result["id"]=id; }
          native::Require(output.Emit(result),"output","Output queue overflow");
        } catch (const native::Error& e) { error(id,e.code,e.what()); }
          catch (const std::exception& e) { error(id,"input",e.what()); }
        { std::lock_guard lock(requests_mutex); requests.erase(id); request_sessions.erase(id); }
      }
    });
    // A fixed-size line reader bounds input before JSON parsing.
    std::string line;
    bool too_long = false;
    bool shutdown = false;
    while (!interrupted.load() && !shutdown) {
      struct pollfd fd {STDIN_FILENO,POLLIN,0};
      const int ready=poll(&fd,1,50);
      if (ready<0 && errno==EINTR) continue;
      if (ready<0 || (fd.revents&POLLNVAL)) break;
      if (!ready) continue;
      char buffer[4096];
      const auto count=read(STDIN_FILENO,buffer,sizeof(buffer));
      if (count<=0) break;
      for (ssize_t index=0; index<count; ++index) {
      const char ch=buffer[index];
      if (ch != '\n') { if (line.size() < 131072) line.push_back(ch); else too_long=true; continue; }
      if (too_long) { error("","input","Input frame exceeds 128 KiB"); line.clear(); too_long=false; continue; }
      std::string id;
      try {
        auto j=native::Json::parse(line);
        if (j.is_object() && j.contains("id") && j["id"].is_string()) id=j["id"].get<std::string>();
        const auto op=native::ValidateMessage(j);
        if (op == "shutdown") { shutdown=true; break; }
        if (op == "cancel") {
          const std::string target=j.at("target"); std::lock_guard lock(requests_mutex);
          auto it=requests.find(target); if (it != requests.end()) it->second->store(true);
          native::Require(output.Emit({{"event","cancel"},{"id",id},{"found",it != requests.end()}}),"output","Cannot write cancel acknowledgment");
        } else {
          std::lock_guard lock(requests_mutex);
          native::Require(!requests.contains(id),"request_busy","Request id already active");
          if (op=="reset") {
            const std::string resetting=j.at("session");
            for(const auto& [active_id,active_session] : request_sessions)
              if(active_session==resetting)requests.at(active_id)->store(true);
          }
          requests[id]=std::make_shared<std::atomic<bool>>(false);
          request_sessions[id]=j.value("session","");
          if (!jobs.Push(Job{std::move(j),std::chrono::steady_clock::now()})) { requests.erase(id); request_sessions.erase(id); throw native::Error("queue_full","Bounded request queue is full"); }
        }
      } catch (const native::Error& e) { error(id,e.code,e.what()); }
        catch (const std::exception& e) { error(id,"input",e.what()); }
      line.clear();
      }
    }
    if (!shutdown && !interrupted.load() && (!line.empty() || too_long)) error("","input","Incomplete input frame at EOF");
    jobs.Close(); worker.join(); interrupted.store(true); monitor.join(); output.Close(); return output.Failed() ? 1 : 0;
  } catch (const native::Error& e) {
    std::cerr << native::Json({{"event","error"},{"code",e.code},{"message",e.what()}}).dump() << '\n'; return 1;
  } catch (const std::exception& e) {
    std::cerr << native::Json({{"event","error"},{"code","fatal"},{"message",e.what()}}).dump() << '\n'; return 1;
  }
}
