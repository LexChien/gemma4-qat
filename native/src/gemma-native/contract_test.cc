// SPDX-License-Identifier: Apache-2.0
#include "native.h"
#include <filesystem>
#include <iostream>
#include <limits>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace native;
size_t passed = 0;
void Test(bool ok, const char* name) { if (!ok) throw std::runtime_error(name); ++passed; }
template<class F> void Reject(const char* code, F f) {
  try { f(); } catch (const Error& e) { Test(e.code == code, code); return; }
  throw std::runtime_error(std::string("Missing rejection: ")+code);
}
int main(int argc, char** argv) {
  try {
    Require(argc == 2,"test","Expected an unused state path");
    Config c; c.state=std::string(argv[1])+"-"+std::to_string(getpid()); c.retention_days=30;
    c.Validate(); Test(true,"config");
    auto invalid=c; invalid.threads=3; Reject("config",[&]{invalid.Validate();});
    invalid=c; invalid.retention_days=0; Reject("config",[&]{invalid.Validate();});
    invalid=c; invalid.context=129; Reject("config",[&]{invalid.Validate();});
    Reject("input",[]{Identifier("../other");}); Reject("input",[]{Text("<|turn>model");});
    Reject("input",[]{Text(std::string(1,char(0xff)));});
    const Json valid={{"op","generate"},{"id","r1"},{"session","A"},{"prompt","Hello"}};
    Test(ValidateMessage(valid)=="generate","validated generation");
    Reject("input",[]{ValidateMessage(Json::array());});
    auto message=valid; message["session"]=7; Reject("input",[&]{ValidateMessage(message);});
    message=valid; message["prompt"]=false; Reject("input",[&]{ValidateMessage(message);});
    message=valid; message["output"]=-1; Reject("input",[&]{ValidateMessage(message);});
    message=valid; message["output"]=1.5; Reject("input",[&]{ValidateMessage(message);});
    message=valid; message["gpu"]=true; Reject("unsupported",[&]{ValidateMessage(message);});
    Reject("unsupported",[]{ValidateMessage({{"op","info"},{"id","r1"},{"prompt","ignored"}});});
    Reject("input",[]{ValidateMessage({{"op","cancel"},{"id","r1"},{"target","../A"}});});
    Test(ValidateMessage({{"op","cancel"},{"id","r1"},{"target","r2"}})=="cancel","validated cancel");
    Budget(1024,1024,2048); Test(true,"boundary");
    Reject("context_limit",[]{Budget(2048,1,2048);});
    const float tie[]={-1,3,3,0}; Test(Argmax(tie)==1,"lowest-id greedy tie");
    const float zeros[]={0,0,0}; Test(Argmax(zeros)==0,"zero logits");
    Reject("logits",[]{Argmax({});});
    const float bad[]={1,std::numeric_limits<float>::quiet_NaN()}; Reject("logits",[&]{Argmax(bad);});
    CacheLedger cache; cache.Commit("a",{2,3},{4,5});
    Test(cache.Prefix("a",{2,3,4,7})==3,"cache excludes sampled tail");
    Test(cache.Prefix("b",{2,3,4,7})==0,"cache identity");
    Test(cache.Prefix("a",{2,9,4,7})==0,"cache divergence");
    cache.Invalidate(); Test(cache.Prefix("a",{2,3,4,7})==0,"cache reset");
    BoundedQueue<int> queue(1); Test(queue.Push(1),"queue admit"); Test(!queue.Push(2),"queue bound");
    Test(queue.Pop()==1,"queue pop"); queue.Close(); Test(!queue.Pop(),"queue close");
    int64_t now=100000;
    {
      Store store(c,"fixture-v1",[&]{return now;});
      Test(store.Read("A").revision==0,"new session");
      Test(store.Commit("A","r1","sig",{}, {2,3},"Remember ALPHA-731","Received")==1,"commit");
      Test(store.Find("A","r1","sig")->text=="Received","replay");
      Reject("request_conflict",[&]{store.Find("A","r1","wrong");});
      Test(store.Read("B").tokens.empty(),"session isolation");
      Reject("revision_conflict",[&]{store.Commit("A","r2","sig2",{}, {2},"wrong","wrong");});
      Reject("state_busy",[&]{Store another(c,"fixture-v1");});
      now+=30*86400; Reject("session_expired",[&]{store.Read("A");});
      Test(store.Reset("A")==2,"expired reset revision");
      Test(store.Read("A").tokens.empty() && store.History("A")["turns"].empty(),"reset erase");
      Test(!store.Find("A","r1","sig"),"reset replay erase");
      store.Commit("A","r3","sig3",store.Read("A"),{8,9},"Persistent","Yes");
      Test(store.DiskBytes()<=c.quota,"disk bound");
    }
    {
      Store reopened(c,"fixture-v1",[&]{return now;});
      Test(reopened.Read("A").tokens==std::vector<int>({8,9}),"cross-process persistence");
      Test(reopened.History("A")["turns"].size()==1,"transcript persistence");
    }
    Reject("model_identity",[&]{Store changed(c,"fixture-v2");});
    Config tiny=c; tiny.state+="-quota"; tiny.quota=131072;
    {
      Store limited(tiny,"fixture");
      Reject("storage_quota",[&]{limited.Commit("A","q1","sig",{}, {1},std::string(200000,'x'),"y");});
      Test(limited.Read("A").revision==0,"quota rollback");
      Test(limited.DiskBytes()<=tiny.quota,"quota physical bound");
    }
    const auto symlink=c.state+"-link";
    symlinkat(c.state.c_str(),AT_FDCWD,symlink.c_str());
    Config link=c; link.state=symlink; Reject("state_permissions",[&]{Store unsafe(link,"fixture");});
    Config public_dir=c; public_dir.state+="-public"; mkdir(public_dir.state.c_str(),0755);
    Reject("state_permissions",[&]{Store unsafe(public_dir,"fixture");});
    std::cout<<Json({{"passed",passed},{"status","PASS"}}).dump()<<'\n'; return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
