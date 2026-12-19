import torch
from torch.utils.data import TensorDataset, DataLoader
from model import CNNSCA, VAESCA
from utils import generate_sca_batch, evaluate_ge_sr, SBOX
trace_len = 800

traces_train, plaintext_train, keys_train, labels_train = generate_sca_batch(
    batch_size=100000,
    trace_len=trace_len,
    noise_std=2.0,
    leakage_scale=1.0,
    leakage_idx=150,
    jitter=2,
    fixed_key=None,
    seed=42,
)

true_key = 0x2A
traces_test, plaintext_test, keys_test, labels_test = generate_sca_batch(
    batch_size=20000,
    trace_len=trace_len,
    noise_std=2.0,
    leakage_scale=1.0,
    leakage_idx=150,
    jitter=2,
    fixed_key=true_key,
    seed=1042,
)


epochs = 30
sample_size = 25
batch_size = 128

dataset = TensorDataset(traces_train, plaintext_train, keys_train, labels_train)
dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True, shuffle=True)

cnn_model = CNNSCA(256)
cnn_model.load_state_dict(torch.load("./cnnsca_model.pth"))
cnn_model.cuda()

model = VAESCA(trace_len=trace_len, num_classes=256)
model.cuda()

optim = torch.optim.AdamW(model.parameters(), lr=0.0002)
loss_fn = torch.nn.MSELoss()

for epoch in range(epochs):
    for iters, (traces, plaintext, keys, labels) in enumerate(dataloader, 0):
        traces = traces.cuda()
        plaintext = plaintext.cuda()
        c = labels.cuda()
        keys = keys.cuda()

        outputs, (mu, std) = model(traces, c)
        loss = loss_fn(outputs, traces) + -0.5 * torch.sum(1 + torch.log(std ** 2) - mu ** 2 - std ** 2)

        optim.zero_grad()
        loss.backward()
        optim.step()

        if iters % 800 == 0:
            print(f"[+] Epoch: [{epoch+1}/{epochs}] Loss: {loss.item()}")

    if (epoch+1) % 10 == 0:
        trace_n = [10, 30, 50, 100, 300, 500]
        sample_size = 1000
        num_batch = 100
        num_mc = 300
        with torch.no_grad():
            traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
            for i in range(0, sample_size, num_batch):
                z = torch.randn(num_batch, 128).cuda()
                c = labels_test[i:i+num_batch].cuda()
                traces_sample[i:i+num_batch] = model.decoder(z, c)

            metrics = evaluate_ge_sr(
                sbox=SBOX,
                model=cnn_model,
                traces_test=traces_sample,
                plaintext_test=plaintext_test[:sample_size],
                true_key=true_key,
                trace_n_list=trace_n,
                num_mc=num_mc,
                output_is_logits=True,
            )
            for n in metrics.keys():
                print(f"Traces: {n:4d} | GE: {metrics[n]["GE"]:6.2f} | SR: {metrics[n]["SR"] * 100:6.2f}%")


model.cpu().eval()
torch.save(model.state_dict(), "./vaesca_model.pth")
