import torch
import tqdm
import random
from model import CNNSCA, DiffusionSCA
from utils import evaluate_ge_sr, SBOX

true_key = random.randint(0, 255)

trace_len = 300
t_step = 50

SBOX = SBOX.cuda()

model = DiffusionSCA(t_step=t_step, trace_len=trace_len)
model.load_state_dict(torch.load("./diffusionsca_classes_model.pth"))
model.cuda()

cnn_model = CNNSCA(256)
cnn_model.load_state_dict(torch.load("./cnnsca_model.pth"))
cnn_model.cuda()

trace_n = [10, 50, 100, 300, 500]
num_mc = 30
num_batch = 100
sample_size = 1000

with torch.no_grad():
    plaintext_sample = torch.randint(low=0, high=256, size=(sample_size,)).long().cuda()
    traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
    sbox_output = SBOX[plaintext_sample ^ true_key]
    for i in range(0, sample_size, num_batch):
        traces_sample[i:i+num_batch] = model.sample(sbox_output[i:i+num_batch], sample_size=num_batch)

prog = tqdm.tqdm(range(256))

for keys in range(256):
    metrics = evaluate_ge_sr(
        sbox=SBOX,
        model=cnn_model,
        traces_test=traces_sample,
        plaintext_test=plaintext_sample,
        true_key=keys,
        trace_n_list=trace_n,
        num_mc=num_mc,
        output_is_logits=True,
    )


    sr_score = metrics[500]["SR"]
    prog.set_description(f"[+] Trying Key={keys}")
    prog.update()
    if sr_score >= 0.95 and keys == true_key:
        prog.set_description(f"[+] Founded Key={keys} Success Recovery Rate={sr_score * 100.0}%")
        break
prog.close()