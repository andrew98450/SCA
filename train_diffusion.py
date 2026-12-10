import torch
from torch.utils.data import TensorDataset, DataLoader
from model import CNNSCA
from utils import generate_sca_batch, evaluate_ge_sr, SBOX

traces_train, plaintext_train, keys_train, labels_train = generate_sca_batch(
    batch_size=100000,
    trace_len=300,
    noise_std=1.5,
    leakage_scale=1.0,
    leakage_idx=150,
    jitter=2,
    fixed_key=None,
    seed=42,
)

true_key = 0x2A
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
epochs = 20
dataset = TensorDataset(traces_train, plaintext_train, keys_train, labels_train)
dataloader = DataLoader(dataset, batch_size=128, drop_last=True, shuffle=True)

model = CNNSCA(256)
model.cuda()
optim = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(epochs):
    for iters, (traces, plaintext, keys, labels) in enumerate(dataloader, 0):
        traces = traces.cuda()
        keys = keys.cuda()
        plaintext = plaintext.cuda()
        labels = labels.cuda()
        
        predict = model(traces)
        loss = loss_fn(predict, labels)

        optim.zero_grad()
        loss.backward()
        optim.step()

        if iters % 800 == 0:
            print(f"[+] Epoch: [{epoch+1}/{epochs}] Loss: {loss.item()}")
            trace_n = [10, 50, 100]
            true_key = 0x2A
            num_mc = 10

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


model.cpu().eval()
torch.save(model.state_dict(), "./cnnsca_model.pth")
