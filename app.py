from pathlib import Path
import json, os, random, threading, webbrowser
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

@torch.inference_mode()
def generate(prompt, max_tokens=160, temperature=.72, seed=None):
    bos=tokenizer.token_to_id('[BOS]')
    eos=tokenizer.token_to_id('[EOS]')
    forbidden=[tokenizer.token_to_id(t) for t in ('[PAD]','[BOS]','[UNK]')]
    ids=[bos]+tokenizer.encode(prompt).ids
    if len(ids)>model.config.context-16: raise ValueError('Please use a shorter opening.')
    prompt_length=len(ids)
    generator=torch.Generator(device=DEVICE)
    generator.manual_seed(seed if seed is not None else random.randrange(2**31))
    for _ in range(max_tokens):
        x=torch.tensor([ids[-model.config.context:]],dtype=torch.long,device=DEVICE)
        # Same model computation as forward(), but project only the last position.
        positions=torch.arange(x.shape[1],device=DEVICE)
        hidden=model.dropout(model.token_embedding(x)+model.position_embedding(positions))
        hidden=model.final_norm(model.blocks(hidden))
        logits=model.lm_head(hidden[:,-1,:])[0].float().clone()
        recent=list(set(ids[-96:]))
        values=logits[recent]
        logits[recent]=torch.where(values<0,values*1.10,values/1.10)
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

