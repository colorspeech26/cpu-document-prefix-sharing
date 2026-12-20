#include "fork72_shape77.cpp"
int main(int argc,char **argv){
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
   std::vector<std::string> files;size_t a=0;
   for(size_t b;(b=l.find('\t',a))!=std::string::npos;a=b+1)files.push_back(l.substr(a,b-a));
   files.push_back(l.substr(a));if(files.size()!=5)return 6;
   auto prefix=pre;auto p=tok(v,"Passage: "+files[1]+"\n\n",false,false);prefix.insert(prefix.end(),p.begin(),p.end());
   if(prefix.size()*3>512)throw std::runtime_error("prefix outside test bound");
   std::vector<Case> fork;
   size_t mx=0;
   for(int f=2;f<5;++f){
    auto z=tok(v,"Question: "+files[f]+"\nReturn only the shortest exact answer span from the passage.",false,false);
    mx=std::max(mx,z.size());fork.push_back(Case{std::to_string(f-2),z});
   }
   for(auto&r:fork){r.prompt.resize(mx,pad[0]);r.prompt.insert(r.prompt.end(),post.begin(),post.end());}
   std::vector<int> order{1,2,4};std::rotate(order.begin(),order.begin()+j%3,order.end());
   for(int mode:order){
    E y;
    try{y=multi(c,v,prefix,fork,mode,32);}
    catch(const std::exception &err){std::cout<<"{\"id\":\""<<files[0]<<"\",\"mode\":"<<mode<<",\"error\":\""<<enc72(err.what())<<"\"}"<<std::endl;continue;}
    std::cout<<"{\"id\":\""<<files[0]<<"\",\"mode\":"<<mode<<",\"wall_s\":"<<y.total<<",\"prefill_s\":"<<y.prefill<<",\"decode_s\":"<<y.decode<<",\"calls\":"<<y.calls<<",\"prefix_n\":"<<prefix.size()<<",\"rows\":[";
    for(size_t z=0;z<y.rows.size();++z){
     auto&r=y.rows[z];std::cout<<(z?",":"")<<"{\"kind\":\""<<r.id<<"\",\"answer\":\""<<enc72(pieces72(v,r.answer))<<"\",\"tokens\":[";
     for(size_t k=0;k<r.answer.size();++k)std::cout<<(k?",":"")<<r.answer[k];std::cout<<"]}";
    }
    std::cout<<"]}"<<std::endl;
   }
  }
 }catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 7;}
 llama_free(c);llama_model_free(m);llama_backend_free();
}
