#include "fork72_copy80.cpp"
#include <map>
#include <array>
struct Rq80{std::string t,id,key,doc,q;};
struct Seat80{std::string key,doc;int t=-1,n=0;uint64_t sz=0;};
void clear80(llama_memory_t mem,int s){
 if(!llama_memory_seq_rm(mem,s,-1,-1))throw std::runtime_error("remove sequence "+std::to_string(s));
}
std::vector<std::string> split80(const std::string&l){
 std::vector<std::string> z;size_t a=0;
 for(size_t b;(b=l.find('\t',a))!=std::string::npos;a=b+1)z.push_back(l.substr(a,b-a));
 z.push_back(l.substr(a));return z;
}
int main(int argc,char **argv){
 if(argc!=3)return 1;
 ggml_backend_load_all_from_path("prebuilt");llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto m=llama_model_load_from_file(argv[1],mp);if(!m)return 2;
 auto cp=llama_context_default_params();
 cp.n_ctx=4096;cp.n_seq_max=8;cp.n_batch=512;cp.n_ubatch=512;cp.n_threads=3;cp.n_threads_batch=3;
 auto c=llama_init_from_model(m,cp);if(!c)return 3;auto v=llama_model_get_vocab(m);
 try{
  std::ifstream in(argv[2]);if(!in)return 4;std::string l;
  std::map<std::string,std::vector<Rq80>> req;
  while(std::getline(in,l)){auto f=split80(l);if(f.size()!=5)return 5;req[f[0]].push_back({f[0],f[1],f[2],f[3],f[4]});}
  auto head=tok(v,"<|im_start|>user\n",true);
  auto tail=tok(v,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
  auto mem=llama_get_memory(c);
  { Batch warm;auto t=tok(v,"Simple warmup: answer ready.",false,false);
    for(int i=0;i<int(t.size());++i)warm.add(t[i],i,7,i+1==int(t.size()));
    eval(c,warm);auto x=choose(c,v,-1);warm.clear();
    warm.add(x,int(t.size()),7,true);eval(c,warm);clear80(mem,7);
  }

  int suite=0;
  for(const auto &[name,test]:req){
   std::array<int,3> order=(suite++%2==0?std::array<int,3>{1,2,4}:std::array<int,3>{4,2,1});
   for(int cap:order){
    llama_memory_clear(mem,true);std::vector<Seat80> cache(cap);Batch b;int j=0;
    for(const auto &q:test){
     const double start=now();double prefix=0,copy=0;
     int pos=-1;
     for(int i=0;i<cap;++i)if(cache[i].key==q.key && cache[i].doc==q.doc)pos=i;
     const bool hit=pos>=0;
     if(!hit){
      pos=int(std::min_element(cache.begin(),cache.end(),[](auto &x,auto &y){return x.t<y.t;})-cache.begin());
      if(cache[pos].t>=0)clear80(mem,pos);
      auto p=head;auto body=tok(v,"Passage: "+q.doc+"\n\n",false,false);p.insert(p.end(),body.begin(),body.end());
      double t=now();
      b.clear();for(int i=0;i<int(p.size());++i)b.add(p[i],i,pos,false);
      eval(c,b);prefix=now()-t;
      cache[pos]={q.key,q.doc,j,int(p.size()),llama_state_seq_get_size(c,pos)};
     }
     cache[pos].t=j++;
     const int slot=7;
     auto t=now();llama_memory_seq_cp(mem,pos,slot,-1,-1);
     if(llama_memory_seq_pos_max(mem,slot)!=cache[pos].n-1)throw std::runtime_error("unexpected state length");
     copy=now()-t;
     auto suffix=tok(v,"Question: "+q.q+"\nReturn only the shortest exact answer span from the passage.",false,false);
     suffix.insert(suffix.end(),tail.begin(),tail.end());
     const int n=cache[pos].n;
     b.clear();for(int i=0;i<int(suffix.size());++i)b.add(suffix[i],n+i,slot,i+1==int(suffix.size()));
     eval(c,b);
     double ff=0;std::vector<T> out;bool stopped=false;
     for(int s=0;s<32;++s){
      T x=choose(c,v,-1);
      if(ff==0)ff=now()-start;
      if(llama_vocab_is_eog(v,x)){stopped=true;break;}
      out.push_back(x);
      if(s+1<32){b.clear();b.add(x,n+int(suffix.size())+s,slot,true);eval(c,b);}
     }
     clear80(mem,slot);
     uint64_t active=0;for(auto &u:cache)if(u.t>=0)active+=u.sz;
     double wall=now()-start;
     std::cout<<"{\"suite\":\""<<name<<"\",\"id\":\""<<q.id<<"\",\"cap\":"<<cap<<",\"hit\":"<<(hit?"true":"false")
         <<",\"prefix_s\":"<<prefix<<",\"copy_s\":"<<copy<<",\"ttft_s\":"<<ff<<",\"wall_s\":"<<wall
         <<",\"reserved_state_serialized_bytes\":"<<active<<",\"stopped\":"<<(stopped?"true":"false")
         <<",\"answer\":\""<<enc72(pieces72(v,out))<<"\",\"tokens\":[";
     for(size_t k=0;k<out.size();++k)std::cout<<(k?",":"")<<out[k];
     std::cout<<"]}"<<std::endl;
    }
   }
  }
 }catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 9;}
 llama_free(c);llama_model_free(m);llama_backend_free();
}
