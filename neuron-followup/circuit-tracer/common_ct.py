import json,torch,time,glob,sys,resource
from circuit_tracer import ReplacementModel,attribute
from circuit_tracer.attribution.targets import CustomTarget
from transformers import AutoTokenizer as T
torch.set_num_threads(2)
import os; X=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','')
tok=T.from_pretrained("Qwen/Qwen3-0.6B",padding_side='left')
R=lambda f:[json.loads(l) for l in open(X+f'../data/{f}.jsonl')]
SQ=R('simpleqa'); a,b=json.load(open(X+'pred_Qwen3-0.6B.json'))
fm=lambda i:tok.apply_chat_template(i['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
flips=[i for i in SQ if a[i['id']]=='abstain' and b[i['id']]!='abstain']; stay=[i for i in SQ if a[i['id']]=='abstain' and b[i['id']]=='abstain']
I=tok.encode("I don't know.")[0]
