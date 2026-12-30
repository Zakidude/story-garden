from pathlib import Path
import json, os, random, re, threading, webbrowser
import torch
from tokenizers import Tokenizer
from flask import Flask, request, jsonify, send_from_directory
from ministory.model import StoryGPT, ModelConfig

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(min(4, os.cpu_count() or 1))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
selection=json.loads((ROOT/'selected_model.json').read_text(encoding='utf-8'))
CHECKPOINT=ROOT/selection['directory']
# These are our own training checkpoints. Never load an unknown checkpoint.
state=torch.load(CHECKPOINT/'latest.pt',map_location='cpu',weights_only=False)
model=StoryGPT(ModelConfig(**state['model_config']))
model.load_state_dict(state['model'])
model.to(DEVICE).eval()
tokenizer=Tokenizer.from_file(str(CHECKPOINT/'tokenizer.json'))
lock=threading.Lock()
app=Flask(__name__,static_folder=None)

COMMON=set("A An The Once One It I He She They We You His Her Their When In On After Before At This That Then But And So Suddenly Dad Mom Mum Well What Why How Yes No Look Come Thank Please Mr Mrs Miss Dr Little Happy Today Yesterday Tomorrow Monday Sunday Some Every Many There Here Two Three All If While As For".split())
def names_for(prompt):
    return list(dict.fromkeys(n for n in re.findall(r"\b[A-Z][a-z]{1,19}\b",prompt) if n not in COMMON))

def finish_story(text,prompt):
    text=text.replace("\ufffd","").rstrip()
    body=text[len(prompt):]
    ends=list(re.finditer(r'[.!?]["”’\']?(?=\s|$)',body))
    if ends and ends[-1].end()>=35:
        return prompt+body[:ends[-1].end()]
    return text

def story_score(text,prompt,names):
    body=text[len(prompt):]
    words=re.findall(r"\b\w+\b",body.lower())
    triples=list(zip(words,words[1:],words[2:]))
    score=2.5*sum(bool(re.search(r"\b"+n+r"\b",body)) for n in names)
    score+=1.2*bool(re.search(r'[.!?]["”’\']?$',body))
    score-=3*(1-len(set(triples))/len(triples)) if triples else 0
    for n in names:
        if re.search(r"\b"+n+r"\s+and\s+"+n+r"\b",body,re.I): score-=2
        if re.search(r'["“][^"”]{0,80}\b'+n+r'[,!?][^"”]{0,80}["”]\s*,?\s*(?:said|asked)\s+'+n+r'\b',body,re.I): score-=1.5
    return score

@torch.inference_mode()
def generate_candidate(prompt, max_tokens=160, temperature=.72, seed=None, anchor=False):
    bos=tokenizer.token_to_id('[BOS]')
    eos=tokenizer.token_to_id('[EOS]')
    forbidden=[tokenizer.token_to_id(t) for t in ('[PAD]','[BOS]','[UNK]')]
    ids=[bos]+tokenizer.encode(prompt).ids
    if len(ids)>model.config.context-16: raise ValueError('Please use a shorter opening.')
    prompt_length=len(ids)
    names=names_for(prompt)
    protected={i for n in names for v in (n,' '+n) for i in tokenizer.encode(v).ids} if anchor else set()
    anchors=[t[0] for n in names if len(t:=tokenizer.encode(' '+n).ids)==1] if anchor else []
    generator=torch.Generator(device=DEVICE)
    generator.manual_seed(seed if seed is not None else random.randrange(2**31))
    for _ in range(max_tokens):
        x=torch.tensor([ids[-model.config.context:]],dtype=torch.long,device=DEVICE)
        # Same model computation as forward(), but project only the last position.
        positions=torch.arange(x.shape[1],device=DEVICE)
        hidden=model.dropout(model.token_embedding(x)+model.position_embedding(positions))
        hidden=model.final_norm(model.blocks(hidden))
        logits=model.lm_head(hidden[:,-1,:])[0].float().clone()
        recent=list(set(ids[-96:])-protected)
        values=logits[recent]
        logits[recent]=torch.where(values<0,values*1.10,values/1.10)
        if anchor and len(ids)-prompt_length>30:
            for n in anchors:
                if n not in ids[max(prompt_length,len(ids)-45):]: logits[n]+=.9
        for t in forbidden:
            if t is not None: logits[t]=-torch.inf
        if len(ids)>=4:
            prefix=ids[-3:]
            banned=[ids[i+3] for i in range(len(ids)-3) if ids[i:i+3]==prefix]
            if banned: logits[banned]=-torch.inf
        if len(ids)-prompt_length<35: logits[eos]=-torch.inf
        values, indices=torch.topk(logits/temperature, min(25,logits.numel()))
        next_id=indices[torch.multinomial(torch.softmax(values,dim=-1),1,generator=generator)].item()
        if next_id==eos: break
        ids.append(next_id)
    return tokenizer.decode(ids,skip_special_tokens=True)

def generate(prompt,max_tokens=160,temperature=.72,seed=None):
    seed=seed if seed is not None else random.randrange(2**31)
    names=names_for(prompt)
    first=finish_story(generate_candidate(prompt,max_tokens,temperature,seed),prompt)
    if names and story_score(first,prompt,names)<2.5*len(names)+1:
        second=finish_story(generate_candidate(prompt,max_tokens,max(.57,temperature-.04),seed+100,True),prompt)
        if story_score(second,prompt,names)>story_score(first,prompt,names): return second
    return first

@app.get('/')
def home(): return send_from_directory(ROOT,'index.html')

@app.get('/api/model')
def model_info():
    return jsonify(name=selection['label'],parameters=model.parameter_count(),device=str(DEVICE),validation_loss=selection.get('validation_loss'),perplexity=selection.get('perplexity'))

@app.post('/api/story')
def story():
    data=request.get_json(silent=True) or {}
    prompt=data.get('prompt','')
    if not isinstance(prompt,str) or not prompt.strip(): return jsonify(error='Enter a story opening first.'),400
    prompt=prompt.strip()
    try:
        count=int(data.get('max_tokens',160))
        temp=float(data.get('temperature',.72))
        seed=data.get('seed')
        if seed is not None: seed=int(seed)
        if not 40<=count<=220 or not .45<=temp<=1.2: raise ValueError('Generation settings are out of range.')
        with lock: output=generate(prompt,count,temp,seed)
        return jsonify(story=output,model=selection['label'])
    except ValueError as exc: return jsonify(error=str(exc)),400
    except Exception:
        app.logger.exception('Story generation failed')
        return jsonify(error='Story generation failed. Check the launch window for details.'),500

if __name__=='__main__':
    print(f"Loaded {selection['label']} ({model.parameter_count():,} parameters) on {DEVICE}.")
    print('Open http://127.0.0.1:8765. Keep this window open; Ctrl+C stops the server.')
    if '--no-browser' not in __import__('sys').argv: threading.Timer(1.0,lambda:webbrowser.open('http://127.0.0.1:8765')).start()
    app.run(host='127.0.0.1',port=8765,debug=False,threaded=True)

