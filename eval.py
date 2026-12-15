import torch
from model import CNNSCA, DiffusionSCA, GANSCAG, VAESCA
from utils import generate_sca_batch, evaluate_ge_sr, SBOX

true_key = 0x35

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
num_mc = 100
num_batch = 100
sample_size = 1000

with torch.no_grad():
    plaintext_sample = torch.randint(low=0, high=256, size=(sample_size,)).long().cuda()
    traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
    sbox_output = SBOX[plaintext_sample ^ true_key]
    for i in range(0, sample_size, num_batch):
        traces_sample[i:i+num_batch] = model.sample(sbox_output[i:i+num_batch], sample_size=num_batch)


metrics = evaluate_ge_sr(
    sbox=SBOX,
    model=cnn_model,
    traces_test=traces_sample,
    plaintext_test=plaintext_sample,
    true_key=true_key,
    trace_n_list=trace_n,
    num_mc=num_mc,
    output_is_logits=True,
)

for n in metrics.keys():
    print(f"Traces: {n:4d} | GE: {metrics[n]["GE"]:6.2f} | SR: {metrics[n]["SR"] * 100:6.2f}%")