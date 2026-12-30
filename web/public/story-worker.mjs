import * as ort from './vendor/ort.wasm.min.mjs';
import { Tokenizer } from './vendor/tokenizers.min.mjs';
ort.env.wasm.wasmPaths=new URL('./vendor/',import.meta.url).href;
ort.env.wasm.numThreads=self.crossOriginIsolated? Math.min(4,navigator.hardwareConcurrency||2):1;
let session,tokenizer;
const common=new Set('A An The Once One It I He She They We You His Her Their When In On After Before At This That Then But And So Suddenly Dad Mom Mum Well What Why How Yes No Look Come Thank Please Mr Mrs Miss Dr Little Happy Today Yesterday Tomorrow Monday Sunday Some Every Many There Here Two Three All If And Then While As For'.split(' '));
const namesFor=p=>[...new Set((p.match(/\b[A-Z][a-z]{1,19}\b/g)||[]).filter(w=>!common.has(w)))];
function tokens(t){return tokenizer.encode(t).ids;}
function decode(ids){return tokenizer.decode(ids.filter(x=>x>3));}
function cleanEnd(text, prompt) {
 const body=text.slice(prompt.length); if(/[.!?]["'”’]?\s*$/.test(body))return text.trimEnd();
 let end=-1;for(const m of body.matchAll(/[.!?]["'”’]?(?=\s|$)/g))end=m.index+m[0].length;
 return end>=35?prompt+body.slice(0,end):text.trimEnd();
}
function score(text,prompt,names){
 const body=text.slice(prompt.length);
 let score=0;
 for(const n of names){const count=(body.match(new RegExp('\\b'+n+'\\b','g'))||[]).length; if(count)score+=2.5; if(count>6)score-=.12*(count-6);}
 score+=/[.!?]["'”’]?\s*$/.test(body)?1.2:0;
 const words=body.toLowerCase().match(/\b\w+\b/g)||[];
 const triples=words.slice(0,-2).map((w,i)=>words.slice(i,i+3).join(' '));
 score-=3*(triples.length?1-new Set(triples).size/triples.length:0);
 for(const n of names){if(new RegExp('\\b'+n+'\\s+and\\s+'+n+'\\b','i').test(body))score-=2; if(new RegExp('["“][^"”]{0,80}\\b'+n+'[,!?][^"”]{0,80}["”]\\s*,?\\s*(?:said|asked)\\s+'+n+'\\b','i').test(body))score-=1.5;}
 return score;
}
function rng(seed){let a=seed>>>0;return()=>{a+=0x6D2B79F5;let t=a;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;}}
function sample(logits,temperature,random){
 let top=[];for(let i=0;i<logits.length;i++){let v=logits[i]; if(!Number.isFinite(v))continue; if(top.length<25||v>top[top.length-1][1]){top.push([i,v]);top.sort((a,b)=>b[1]-a[1]);if(top.length>25)top.pop();}}
 if(!top.length)throw new Error('No valid token');
 let weight=top.map(x=>Math.exp((x[1]-top[0][1])/temperature)),target=random()*weight.reduce((a,b)=>a+b,0);
 for(let i=0;i<top.length;i++){target-=weight[i];if(target<=0)return top[i][0];}return top.at(-1)[0];
}
async function run(prompt, maxTokens, temperature, seed, anchor){
 const ids=[1,...tokens(prompt)],start=ids.length; if(start>240)throw new Error('Please use a shorter story opening.');
 const random=rng(seed),names=namesFor(prompt),nominal=new Set(names.flatMap(n=>[...tokens(n),...tokens(' '+n)]));
 const one=names.map(n=>({name:n,ids:tokens(' '+n)})).filter(x=>x.ids.length===1);
 for(let i=0;i<maxTokens;i++){
   const ctx=ids.slice(-256),input=new ort.Tensor('int64',BigInt64Array.from(ctx,BigInt),[1,ctx.length]);
   const result=await session.run({ids:input}),logits=Float32Array.from(result.logits.data);
   for(const j of new Set(ids.slice(-96)))if(!(anchor&&nominal.has(j)))logits[j]=logits[j]<0?logits[j]*1.1:logits[j]/1.1;
   if(anchor&&i>30)for(const n of one){const id=n.ids[0]; if(!ids.slice(Math.max(start,ids.length-45)).includes(id))logits[id]+=.9;}
   logits[0]=logits[1]=logits[3]=-Infinity;
   if(ids.length-start<35)logits[2]=-Infinity;
   if(ids.length>=4){const a=ids.length-3;for(let j=0;j<ids.length-3;j++)if(ids[j]===ids[a]&&ids[j+1]===ids[a+1]&&ids[j+2]===ids[a+2])logits[ids[j+3]]=-Infinity;}
   const nxt=sample(logits,temperature,random); if(nxt===2)break;ids.push(nxt);
   if(i%20===0)postMessage({type:'progress',text:'Growing your story…'});
 }
 const whole=decode(ids).replace(/\uFFFD/g,'');
 const result=whole.startsWith(prompt)?whole:prompt+decode(ids.slice(start)).replace(/\uFFFD/g,'');
 return cleanEnd(result,prompt);
}
async function init(){
 if(session)return;
 postMessage({type:'progress',text:'Loading model… (first use only)'});
 const json=await fetch('./tokenizer.json').then(r=>{if(!r.ok)throw new Error('Tokenizer unavailable');return r.json()});
 tokenizer=new Tokenizer(json,{bos_token:'[BOS]',eos_token:'[EOS]',pad_token:'[PAD]',unk_token:'[UNK]'});
 session=await ort.InferenceSession.create('./model.onnx',{executionProviders:['wasm'],graphOptimizationLevel:'all'});
}
self.onmessage=async e=>{
 try{await init();const {prompt,max_tokens=160,temperature=.72,seed}=e.data;
 if(e.data.type==='tokens'){postMessage({type:'tokens',ids:tokens(prompt),decoded:decode(tokens(prompt))});return;}
 const start=Date.now(),s=seed??crypto.getRandomValues(new Uint32Array(1))[0], names=namesFor(prompt);
 const first=await run(prompt,max_tokens,temperature,s,false);
 let story=first;
 if(names.length>0 && score(first,prompt,names)<2.5*names.length+1){postMessage({type:'progress',text:'Checking character continuity.'});const second=await run(prompt,max_tokens,Math.max(.57,temperature-.04),(s+100)>>>0,true);if(score(second,prompt,names)>score(first,prompt,names))story=second;}
 postMessage({type:'story',story,elapsed:Date.now()-start});
 }catch(err){postMessage({type:'error',error:String(err.message||err)})}
};
