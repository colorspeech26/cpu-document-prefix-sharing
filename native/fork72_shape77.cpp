#define main batch57_unused_main
#include "streams57.cpp"
#undef main
#include <cstdio>

std::string enc72(const std::string&s){
 std::string a;
 for(unsigned char c:s){
  if(c=='"'||c=='\\'){a+='\\';a+=char(c);}
  else if(c<32 || c>126){char b[8];std::snprintf(b,sizeof(b),"\\u%04x",int(c));a+=b;}
  else a+=char(c);
 }
 return a;
}
std::string pieces72(const llama_vocab*v,const std::vector<T>&s){
 std::string a;
 for(auto t:s){char b[80];int n=llama_token_to_piece(v,t,b,sizeof b,0,false);
  if(n>=0)a.append(b,n);else{std::vector<char> bb(-n);n=llama_token_to_piece(v,t,bb.data(),bb.size(),0,false);if(n>=0)a.append(bb.data(),n);}
 }
 return a;
}
struct E { double total=0,prefill=0,fork_s=0,decode=0; int calls=0; std::vector<Case>rows; };
E multi(llama_context*c,const llama_vocab*v,const std::vector<T>& prefix,std::vector<Case> xs,int mode,int cap){
 E e;auto mem=llama_get_memory(c);Batch b;
 llama_memory_clear(mem,true);double start=now();int nx=int(prefix.size()),N=int(xs.size());
 if(mode==0){
  auto& r=xs[0];b.clear();
  for(int j=0;j<nx;++j)b.add(prefix[j],j,0,false);
  for(int j=0;j<int(r.prompt.size());++j)b.add(r.prompt[j],nx+j,0,j+1==int(r.prompt.size()));
  eval(c,b);++e.calls;e.prefill=now()-start;double t=now();
  for(int j=0;j<cap;++j){
   T token=choose(c,v,-1);
   if(j==0)r.ff=now()-start;
   if(llama_vocab_is_eog(v,token))break;
   r.answer.push_back(token);
   if(j+1<cap){b.clear();b.add(token,nx+int(r.prompt.size())+j,0,true);eval(c,b);++e.calls;}
  }
  r.done=now()-start;e.decode=now()-t;
 }else{
  if(mode==2||mode==3){
   b.clear();
   for(int j=0;j<nx;++j)b.add(prefix[j],j,0,false);
   eval(c,b);++e.calls;
   double t=now();
   if(mode==2){
    for(int i=1;i<N;++i){
     llama_memory_seq_cp(mem,0,i,-1,-1);
     if(llama_memory_seq_pos_max(mem,i)!=nx-1)throw std::runtime_error("forked prefix is inconsistent");
    }
   }else{
    size_t n=llama_state_seq_get_size(c,0);
    std::vector<uint8_t> snapshot(n);
    if(!n||llama_state_seq_get_data(c,snapshot.data(),n,0)!=n)throw std::runtime_error("could not save prefix state");
    for(int i=1;i<N;++i){
     if(llama_state_seq_set_data(c,snapshot.data(),n,i)!=n||llama_memory_seq_pos_max(mem,i)!=nx-1)
      throw std::runtime_error("restored prefix is inconsistent");
    }
   }
   e.fork_s=now()-t;
  }else if(mode==4){
   for(int i=0;i<N;++i){
    b.clear();for(int j=0;j<nx;++j)b.add(prefix[j],j,i,false);
    eval(c,b);++e.calls;
   }
  }else{
   // Symmetric trajectories via a single engine batch. Prefix evaluated for each branch.
   b.clear();
   for(int i=0;i<N;++i)for(int j=0;j<nx;++j)b.add(prefix[j],j,i,false);
   eval(c,b);++e.calls;
  }
  std::vector<int> active;std::vector<int> ids(N,-1);
  // Construct all suffixes with the same token count for recurrent model batching.
  b.clear();
  for(int i=0;i<N;++i){
   auto&r=xs[i];active.push_back(i);
   for(int j=0;j<int(r.prompt.size());++j){
    bool end=j+1==int(r.prompt.size());
    if(end)ids[i]=b.b.n_tokens;
    b.add(r.prompt[j],nx+j,i,end);
   }
  }
  eval(c,b);++e.calls;e.prefill=now()-start;double t=now();
  for(int k=0;k<cap;++k){
   b.clear();std::vector<int> alive;
   for(int i:active){
    auto&r=xs[i];T token=choose(c,v,ids[i]);
    if(k==0)r.ff=now()-start;
    if(llama_vocab_is_eog(v,token)){r.done=now()-start;continue;}
    r.answer.push_back(token);
    if(k+1==cap){r.done=now()-start;continue;}
    ids[i]=b.b.n_tokens;
    b.add(token,nx+int(r.prompt.size())+k,i,true);alive.push_back(i);
   }
   if(alive.empty())break;
   eval(c,b);++e.calls;active=std::move(alive);
  }
  e.decode=now()-t;
 }
 e.total=now()-start;e.rows=std::move(xs);return e;
}
int stage77_disabled_referenced_main(int argc,char **argv){
 if(argc!=3)return 1;
 ggml_backend_load_all_from_path("prebuilt");llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto m=llama_model_load_from_file(argv[1],mp);if(!m)return 2;
 auto cp=llama_context_default_params();
 cp.n_ctx=4096;cp.n_seq_max=8;cp.n_batch=512;cp.n_ubatch=512;cp.n_threads=3;cp.n_threads_batch=3;
 auto c=llama_init_from_model(m,cp);if(!c)return 3;auto v=llama_model_get_vocab(m);
 try{
  std::ifstream in(argv[2]);if(!in)return 4;
  std::string l;int j=0;
  auto pre=tok(v,"<|im_start|>user\n",true);
  auto post=tok(v,"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
  auto pad=tok(v,"\n",false,false);if(pad.size()!=1)return 5;
  for(;std::getline(in,l);++j){
   auto s=l.find('\t'),u=l.find('\t',s+1);if(s==std::string::npos||u==std::string::npos)return 6;
   auto id=l.substr(0,s),gold=l.substr(s+1,u-s-1),body=l.substr(u+1);
   auto p=pre;auto x=tok(v,body+"\n\n",false,false);p.insert(p.end(),x.begin(),x.end());
   if(p.size()*4>500)return 7;
   auto whole=tok(v,"Return only a compact JSON object mapping red, blue, amber, grey to three code strings each in record order. No commentary.",false,false);
   whole.insert(whole.end(),post.begin(),post.end());
   std::vector<Case> mon{Case{"whole",whole}}, fork;
   size_t mx=0;
   for(std::string color: {"red","blue","amber","grey"}){
    auto z=tok(v,"Return only the three "+color+" codes, in record order, as a compact JSON array of strings.",false,false);
    mx=std::max(mx,z.size());fork.push_back(Case{color,z});
   }
   for(auto&r:fork){r.prompt.resize(mx,pad[0]);r.prompt.insert(r.prompt.end(),post.begin(),post.end());}
   std::vector<int> order{0,1,2,3};std::rotate(order.begin(),order.begin()+j%4,order.end());
   for(int a:order){
    E y;
    try{y=multi(c,v,p,a==0?mon:fork,a,a==0?176:54);}
    catch(const std::exception &err){
     std::cout<<"{\"id\":\""<<enc72(id)<<"\",\"mode\":"<<a<<",\"error\":\""<<enc72(err.what())<<"\"}"<<std::endl;
     continue;
    }
    std::cout<<"{\"id\":\""<<enc72(id)<<"\",\"mode\":"<<a<<",\"gold\":\""<<enc72(gold)<<"\",\"wall_s\":"<<y.total
     <<",\"prefill_s\":"<<y.prefill<<",\"fork_s\":"<<y.fork_s<<",\"decode_s\":"<<y.decode<<",\"calls\":"<<y.calls<<",\"prefix_n\":"<<p.size()<<",\"rows\":[";
    for(size_t z=0;z<y.rows.size();++z){
     auto&r=y.rows[z];std::cout<<(z?",":"")<<"{\"kind\":\""<<r.id<<"\",\"answer\":\""<<enc72(pieces72(v,r.answer))
      <<"\",\"out_n\":"<<r.answer.size()<<",\"tokens\":[";
     for(size_t k=0;k<r.answer.size();++k)std::cout<<(k?",":"")<<r.answer[k];std::cout<<"]}";
    }
    std::cout<<"]}"<<std::endl;
   }
  }
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 9;}
 llama_free(c);llama_model_free(m);llama_backend_free();
}
