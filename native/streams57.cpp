#include "llama.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using T=llama_token;
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Case {std::string id;std::vector<T> prompt,answer;double ff=0,done=0;};
std::vector<T> tok(const llama_vocab*v,const std::string&s,bool sp=false,bool parse=true){
 std::vector<T>o(s.size()+64);
 int n=llama_tokenize(v,s.data(),s.size(),o.data(),o.size(),sp,parse);
 if(n<1)throw std::runtime_error("tokenize");o.resize(n);return o;
}
struct Batch{
 llama_batch b;
 Batch():b(llama_batch_init(512,0,1)){}
 ~Batch(){llama_batch_free(b);}
 void add(T t,int pos,int seq,bool out){
  int i=b.n_tokens++;if(i>=512)throw std::runtime_error("batch limit");
  b.token[i]=t;b.pos[i]=pos;b.n_seq_id[i]=1;b.seq_id[i][0]=seq;b.logits[i]=out;
 }
 void clear(){b.n_tokens=0;}
};
T choose(llama_context*c,const llama_vocab*v,int from){
 auto p=llama_get_logits_ith(c,from);
 if(!p)throw std::runtime_error("no logits for row "+std::to_string(from));
 return std::max_element(p,p+llama_vocab_n_tokens(v))-p;
}
void eval(llama_context*c,Batch& b){
 int x=llama_decode(c,b.b);
 if(x)throw std::runtime_error("decode returned "+std::to_string(x));
 llama_synchronize(c);
}
struct R{int width,calls;double wall;std::vector<Case>rows;};
R make(llama_context*c,const llama_vocab*v,std::vector<Case>x,int w,int budget){
 Batch b;int calls=0;double start=now();
 for(int st=0;st<int(x.size());st+=w){
  int end=std::min(st+w,int(x.size()));
  llama_memory_clear(llama_get_memory(c),true);b.clear();
  std::vector<int> active;std::vector<int> logits(x.size(),-1);
  for(int j=st;j<end;++j){
   auto& r=x[j];active.push_back(j);
   for(size_t i=0;i<r.prompt.size();++i){
    if(i+1==r.prompt.size())logits[j]=b.b.n_tokens;
    b.add(r.prompt[i],i,j-st,i+1==r.prompt.size());
   }
  }
  eval(c,b);++calls;
  for(int step=0;step<budget;++step){
   b.clear();std::vector<int> newactive;
   for(int j:active){
    auto&r=x[j];auto next=choose(c,v,logits[j]);
    if(step==0)r.ff=now()-start;
    if(llama_vocab_is_eog(v,next)){r.done=now()-start;continue;}
    r.answer.push_back(next);
    if(step+1==budget){r.done=now()-start;continue;}
    logits[j]=b.b.n_tokens;
    b.add(next,int(r.prompt.size())+step,j-st,true);
    newactive.push_back(j);
   }
   if(newactive.empty())break;
   eval(c,b);++calls;active=std::move(newactive);
  }
 }
 return {w,calls,now()-start,std::move(x)};
}
void show(int r,const R &x){
 std::cout<<"{\"rep\":"<<r<<",\"width\":"<<x.width<<",\"calls\":"<<x.calls<<",\"wall_s\":"<<x.wall<<",\"rows\":[";
 for(size_t j=0;j<x.rows.size();++j){
  const auto& c=x.rows[j];
  std::cout<<(j?",":"")<<"{\"id\":\""<<c.id<<"\",\"ttft_s\":"<<c.ff<<",\"done_s\":"<<c.done<<",\"tokens\":[";
  for(size_t k=0;k<c.answer.size();++k)std::cout<<(k?",":"")<<c.answer[k];
  std::cout<<"]}";
 }
 std::cout<<"]}"<<std::endl;
}
int main(int argc,char **argv){
 if(argc!=4)return 1;
 ggml_backend_load_all_from_path("prebuilt");llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto m=llama_model_load_from_file(argv[1],mp);if(!m)return 2;
 auto cp=llama_context_default_params();
 cp.n_ctx=4096;cp.n_seq_max=8;cp.n_batch=512;cp.n_ubatch=512;cp.n_threads=3;cp.n_threads_batch=3;
 auto c=llama_init_from_model(m,cp);if(!c)return 3;auto v=llama_model_get_vocab(m);
 try{
  std::vector<Case> xs;std::ifstream in(argv[2]);if(!in)return 4;
  std::string l;size_t mx=0;
  auto pre=tok(v,"<|im_start|>user\n",true);
  auto post=tok(v,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
  auto pad=tok(v,"\n",false,false);if(pad.size()!=1)return 5;
  while(std::getline(in,l)){
   auto s=l.find('\t');if(s==std::string::npos)return 6;
   auto p=tok(v,l.substr(s+1),false,false);mx=std::max(mx,p.size());xs.push_back(Case{l.substr(0,s),p});
  }
  if(xs.size()!=8)return 7;
  for(auto& d:xs){
   d.prompt.resize(mx,pad[0]);d.prompt.insert(d.prompt.begin(),pre.begin(),pre.end());d.prompt.insert(d.prompt.end(),post.begin(),post.end());
  }
  if(xs[0].prompt.size()*8>512)return 8;
  int n=std::stoi(argv[3]);
  make(c,v,xs,8,2);
  for(int r:{0,1}){
   std::vector<int> order{1,2,4,8};if(r)std::reverse(order.begin(),order.end());
   for(int w:order)show(r,make(c,v,xs,w,n));
  }
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 9;}
 llama_free(c);llama_model_free(m);llama_backend_free();
}
