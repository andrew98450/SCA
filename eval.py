import torch
from model import CNNSCA
from utils import generate_sca_batch, evaluate_ge_sr, SBOX

true_key = 0x35
traces_test, plaintext_test, keys_test, labels_test = generate_sca_batch(
    batch_size=20000,
    trace_len=300,
    noise_std=1.5,
    leakage_scale=1.0,
    leakage_idx=150,
    jitter=2,
    fixed_key=true_key,
    seed=1042,
)


trace_len = 300

model = CNNSCA(256)
model.load_state_dict(torch.load("./cnnsca_model.pth"))
model.cuda()

trace_n = [10, 50, 100, 300, 500, 1000]
num_mc = 50

metrics = evaluate_ge_sr(
    sbox=SBOX,
    model=model,
    traces_test=traces_test,
    plaintext_test=plaintext_test,
    true_key=true_key,
    trace_n_list=trace_n,
    num_mc=num_mc,
    output_is_logits=True,
)

for n in metrics.keys():
    print(f"Traces: {n:4d} | GE: {metrics[n]["GE"]:6.2f} | SR: {metrics[n]["SR"] * 100:6.2f}%")