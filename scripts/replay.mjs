function experiment(){
const caps=[2048,8192,32768], names=["grouped","hot80","uniform","scan"];
const records=[];
for(let seed=1;seed<=25;seed++)for(const type of names){
let s=seed; const rand=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296};
const perm=Array.from({length:16},(_,i)=>i);
for(let i=15;i>0;i--){const j=Math.floor(rand()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]];}
const len=id=>512+256*(id%8);
const seq=Array.from({length:512},(_,t)=>{
 const u=rand(),v=rand(),q=64+32*Math.floor(rand()*5);
 const id=type==="grouped"?perm[Math.floor(t/32)]:type==="hot80"?perm[u<.8?Math.floor(v*4):4+Math.floor(v*12)]:type==="uniform"?perm[Math.floor(u*16)]:perm[t%16];
 return {id,p:len(id),q};
});
const base=seq.reduce((a,x)=>a+x.p+x.q,0);
for(const cap of caps){
 const c=new Map();let used=0,peak=0,hit=0,saved=0,evict=0;
 for(const {id,p,q} of seq){
  if(c.has(id)){if(c.get(id)!==p)throw Error("bad key");c.delete(id);c.set(id,p);hit++;saved+=p;}
  else if(p<=cap){while(used+p>cap){const oldest=c.keys().next().value;used-=c.get(oldest);c.delete(oldest);evict++;}c.set(id,p);used+=p;}
  if(used<0||used>cap||used!==[...c.values()].reduce((a,b)=>a+b,0))throw Error("bad usage");
  peak=Math.max(peak,used);
 }
 if(hit>496||saved>base)throw Error("invariant");
 records.push({seed,type,cap,base,hit,saved,evict,peak});
}}
return records;
}
console.log(JSON.stringify(experiment()));
