// SPDX-License-Identifier: Apache-2.0
#include "native.h"
#include <sqlite3.h>
#include <filesystem>
#include <memory>
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace native {
namespace {
void Check(int rc, sqlite3* db) {
  if (rc != SQLITE_OK && rc != SQLITE_ROW && rc != SQLITE_DONE)
    throw Error(rc == SQLITE_FULL ? "storage_quota" : "storage", sqlite3_errmsg(db));
}
class Statement {
 public:
  Statement(sqlite3* db, const char* sql) : db_(db) { Check(sqlite3_prepare_v2(db, sql, -1, &s_, nullptr), db); }
  ~Statement() { sqlite3_finalize(s_); }
  void Bind(int i, const std::string& v) { Check(sqlite3_bind_text(s_, i, v.data(), static_cast<int>(v.size()), SQLITE_TRANSIENT), db_); }
  void Bind(int i, int64_t v) { Check(sqlite3_bind_int64(s_, i, v), db_); }
  int Step() { int rc = sqlite3_step(s_); Check(rc, db_); return rc; }
  std::string String(int i) const {
    const auto* p = sqlite3_column_text(s_, i);
    return p ? std::string(reinterpret_cast<const char*>(p), sqlite3_column_bytes(s_, i)) : std::string();
  }
  int64_t Int(int i) const { return sqlite3_column_int64(s_, i); }
 private:
  sqlite3* db_;
  sqlite3_stmt* s_ = nullptr;
};
void Exec(sqlite3* db, const std::string& sql) { Check(sqlite3_exec(db, sql.c_str(), nullptr, nullptr, nullptr), db); }
class Transaction {
 public:
  explicit Transaction(sqlite3* db) : db_(db) { Exec(db_, "BEGIN IMMEDIATE"); }
  ~Transaction() { if (!done_) sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr); }
  void Commit() { Exec(db_, "COMMIT"); done_ = true; }
 private:
  sqlite3* db_;
  bool done_ = false;
};
void PrivatePath(const std::filesystem::path& path, bool directory) {
  struct stat s {};
  Require(lstat(path.c_str(), &s) == 0 && !S_ISLNK(s.st_mode) && s.st_uid == getuid() &&
          (s.st_mode & 0077) == 0 && (directory ? S_ISDIR(s.st_mode) : S_ISREG(s.st_mode)),
          "state_permissions", "State must be owner-only, non-symlink local files/directories");
}
}
struct Store::Impl {
  sqlite3* db = nullptr;
  int lock = -1;
  std::string directory, identity;
  size_t quota;
  int64_t ttl;
  std::function<int64_t()> now;
  ~Impl() { if (db) sqlite3_close(db); if (lock >= 0) close(lock); }
  Snapshot Read(const std::string& session) {
    Identifier(session);
    Statement q(db, "SELECT revision,tokens,updated FROM sessions WHERE id=?"); q.Bind(1, session);
    if (q.Step() == SQLITE_DONE) return {};
    if (now() - q.Int(2) >= ttl) {
      const bool own_transaction=sqlite3_get_autocommit(db)!=0;
      if (own_transaction) Exec(db,"BEGIN IMMEDIATE");
      try {
        Statement erase(db,"DELETE FROM turns WHERE session=?"); erase.Bind(1,session); erase.Step();
        Statement clear(db,"UPDATE sessions SET tokens='[]' WHERE id=?"); clear.Bind(1,session); clear.Step();
        if (own_transaction) Exec(db,"COMMIT");
      } catch (...) { if (own_transaction) sqlite3_exec(db,"ROLLBACK",nullptr,nullptr,nullptr); throw; }
      throw Error("session_expired", "Session expired and payload erased; explicit reset is required");
    }
    return {q.Int(0), Json::parse(q.String(1)).get<std::vector<int>>()};
  }
};
Store::Store(const Config& c, std::string identity, std::function<int64_t()> now) {
  c.Validate();
  auto p = std::make_unique<Impl>();
  p->identity = std::move(identity); p->quota = c.quota; p->ttl = int64_t(c.retention_days) * 86400;
  p->now = now ? std::move(now) : [] { return std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::system_clock::now().time_since_epoch()).count(); };
  if (c.state.empty()) { p->ttl = INT64_MAX; Check(sqlite3_open(":memory:", &p->db), p->db); }
  else {
    p->directory = c.state;
    if (mkdir(c.state.c_str(), 0700) != 0 && errno != EEXIST) throw Error("storage", "Cannot create private state directory");
    PrivatePath(c.state, true);
    const auto lockpath = std::filesystem::path(c.state) / "engine.lock";
    p->lock = open(lockpath.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
    Require(p->lock >= 0, "storage", "Cannot open state lock"); PrivatePath(lockpath, false);
    Require(flock(p->lock, LOCK_EX | LOCK_NB) == 0, "state_busy", "Another engine owns this state directory");
    const auto dbpath = std::filesystem::path(c.state) / "memory.sqlite";
    int fd = open(dbpath.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
    Require(fd >= 0, "storage", "Cannot open private database"); close(fd); PrivatePath(dbpath, false);
    for (const auto& entry : std::filesystem::directory_iterator(c.state)) {
      PrivatePath(entry.path(), false);
      const auto name = entry.path().filename().string();
      Require(name == "engine.lock" || name == "memory.sqlite" || name == "memory.sqlite-journal",
              "storage", "State directory contains unmanaged files");
    }
    Check(sqlite3_open_v2(dbpath.c_str(), &p->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW, nullptr), p->db);
  }
  sqlite3_busy_timeout(p->db, 1000);
  Exec(p->db, "PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; PRAGMA temp_store=MEMORY; PRAGMA trusted_schema=OFF; PRAGMA secure_delete=ON;");
  Statement page_size(p->db,"PRAGMA page_size"); page_size.Step();
  Require(page_size.Int(0)==4096,"storage","Only a 4096-byte-page state database is supported");
  Statement page_count(p->db,"PRAGMA page_count"); page_count.Step();
  Require(page_count.Int(0)<=static_cast<int64_t>(c.quota/(3*4096)-2),"storage_quota","Existing database exceeds journal-reserved budget");
  // Three-way reservation bounds the main DB, rollback journal and overhead.
  Exec(p->db, "PRAGMA max_page_count=" + std::to_string(c.quota / (3 * 4096) - 2));
  Exec(p->db, "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,revision INTEGER NOT NULL,tokens TEXT NOT NULL,updated INTEGER NOT NULL);"
      "CREATE TABLE IF NOT EXISTS turns(session TEXT NOT NULL,request TEXT NOT NULL,signature TEXT NOT NULL,prompt TEXT NOT NULL,text TEXT NOT NULL,revision INTEGER NOT NULL,PRIMARY KEY(session,request));");
  Statement metadata(p->db, "SELECT value FROM meta WHERE key='identity'");
  if (metadata.Step() == SQLITE_ROW) Require(metadata.String(0) == p->identity, "model_identity", "State belongs to a different model/template/configuration");
  else { Statement insert(p->db, "INSERT INTO meta VALUES('identity',?)"); insert.Bind(1, p->identity); insert.Step(); }
  Statement schema(p->db, "SELECT value FROM meta WHERE key='schema'");
  if (schema.Step() == SQLITE_ROW) Require(schema.String(0) == "1", "schema", "Unsupported state schema");
  else Exec(p->db, "INSERT INTO meta VALUES('schema','1')");
  impl_ = p.release();
  try { Require(DiskBytes() <= c.quota, "storage_quota", "Existing state exceeds configured quota"); }
  catch (...) { delete impl_; impl_ = nullptr; throw; }
}
Store::~Store() { delete impl_; }
Snapshot Store::Read(const std::string& s) { return impl_->Read(s); }
std::optional<Replay> Store::Find(const std::string& s, const std::string& r, const std::string& signature) {
  Identifier(r); (void)Read(s);
  Statement q(impl_->db, "SELECT signature,text,revision FROM turns WHERE session=? AND request=?"); q.Bind(1, s); q.Bind(2, r);
  if (q.Step() == SQLITE_DONE) return {};
  Require(q.String(0) == signature, "request_conflict", "Request id reused with different input/settings");
  return Replay{q.String(1), q.Int(2)};
}
int64_t Store::Commit(const std::string& s, const std::string& r, const std::string& signature,
                      const Snapshot& before, const std::vector<int>& tokens,
                      const std::string& prompt, const std::string& text) {
  Identifier(s); Identifier(r);
  Transaction transaction(impl_->db);
  Require(Read(s).revision == before.revision, "revision_conflict", "Conversation changed during inference");
  Require(!Find(s, r, signature).has_value(), "request_conflict", "Duplicate commit");
  const int64_t next = before.revision + 1;
  Statement q(impl_->db, "INSERT INTO sessions VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,tokens=excluded.tokens,updated=excluded.updated");
  q.Bind(1, s); q.Bind(2, next); q.Bind(3, Json(tokens).dump()); q.Bind(4, impl_->now()); q.Step();
  Statement turn(impl_->db, "INSERT INTO turns VALUES(?,?,?,?,?,?)");
  turn.Bind(1, s); turn.Bind(2, r); turn.Bind(3, signature); turn.Bind(4, prompt); turn.Bind(5, text); turn.Bind(6, next); turn.Step();
  Require(DiskBytes() <= impl_->quota, "storage_quota", "State quota exhausted; no turn committed");
  transaction.Commit(); return next;
}
int64_t Store::Reset(const std::string& s) {
  Identifier(s); Transaction tx(impl_->db);
  Statement revision(impl_->db, "SELECT revision FROM sessions WHERE id=?"); revision.Bind(1, s);
  const auto next = revision.Step() == SQLITE_ROW ? revision.Int(0) + 1 : 1;
  Statement erase(impl_->db, "DELETE FROM turns WHERE session=?"); erase.Bind(1, s); erase.Step();
  Statement replace(impl_->db, "INSERT INTO sessions VALUES(?,?,'[]',?) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,tokens='[]',updated=excluded.updated");
  replace.Bind(1, s); replace.Bind(2, next); replace.Bind(3, impl_->now()); replace.Step();
  tx.Commit(); return next;
}
Json Store::History(const std::string& s) {
  const auto snapshot = Read(s);
  Statement q(impl_->db, "SELECT request,prompt,text,revision FROM turns WHERE session=? ORDER BY revision"); q.Bind(1, s);
  Json turns = Json::array();
  while (q.Step() == SQLITE_ROW) turns.push_back({{"request",q.String(0)},{"prompt",q.String(1)},{"text",q.String(2)},{"revision",q.Int(3)}});
  return {{"revision",snapshot.revision},{"tokens",snapshot.tokens.size()},{"turns",turns}};
}
size_t Store::DiskBytes() const {
  if (impl_->directory.empty()) return 0;
  size_t bytes = 0;
  for (const auto& e : std::filesystem::directory_iterator(impl_->directory)) bytes += e.file_size();
  return bytes;
}
}  // namespace native
