from pathlib import Path
import torch, onnx, onnxruntime as ort, numpy as np
from app import model, tokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType
root=Path(__file__).resolve().parent
out=root/'web'; out.mkdir(exist_ok=True)
class NextToken(torch.nn.Module):
    def __init__(self,m): super().__init__(); self.m=m
    def forward(self,ids):
        m=self.m
        pos=torch.arange(ids.shape[1],device=ids.device)
        h=m.dropout(m.token_embedding(ids)+m.position_embedding(pos))
        return m.lm_head(m.final_norm(m.blocks(h))[:,-1,:])
wrapper=NextToken(model.cpu()).eval()
sample=torch.tensor([[1]+tokenizer.encode('Lily found a key.').ids],dtype=torch.long)
with torch.no_grad():
    torch.onnx.export(wrapper,(sample,),str(out/'model-fp32.onnx'),input_names=['ids'],output_names=['logits'],dynamic_axes={'ids':{1:'seq'}},opset_version=17,dynamo=False)
onnx.checker.check_model(str(out/'model-fp32.onnx'))
quantize_dynamic(str(out/'model-fp32.onnx'),str(out/'model.onnx'),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gather'])
so=ort.SessionOptions();so.intra_op_num_threads=2
session=ort.InferenceSession(str(out/'model.onnx'),sess_options=so,providers=['CPUExecutionProvider'])
for text in ['A curious rabbit found a key.','Lily found a lost puppy named Max.','Omar and Sara built a small boat.']:
    ids=np.array([[1]+tokenizer.encode(text).ids],dtype=np.int64)
    with torch.no_grad(): expected=wrapper(torch.from_numpy(ids)).numpy()[0]
    actual=session.run(None,{'ids':ids})[0][0]
    topa=set(np.argsort(actual)[-20:]); tope=set(np.argsort(expected)[-20:])
    print(text,'top20 overlap',len(topa&tope),'mean absolute logit delta',float(np.abs(actual-expected).mean()),flush=True)
    assert len(topa&tope)>=14
print('ONNX verified', (out/'model.onnx').stat().st_size,flush=True)

