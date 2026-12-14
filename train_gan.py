import torch
from torch.utils.data import TensorDataset, DataLoader
from model import CNNSCA, GANSCAG, GANSCAD
from utils import generate_sca_batch, evaluate_ge_sr, SBOX

traces_train, plaintext_train, keys_train, labels_train = generate_sca_batch(
    batch_size=80000,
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
epochs = 200
sample_size = 25
batch_size = 128

dataset = TensorDataset(traces_train, plaintext_train, keys_train, labels_train)
dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True, shuffle=True)

cnn_model = CNNSCA(256)
cnn_model.load_state_dict(torch.load("./cnnsca_model.pth"))
cnn_model.cuda()

g_model = GANSCAG(trace_len=trace_len, num_classes=256)
g_model.cuda()

d_model = GANSCAD(trace_len=trace_len, num_classes=256)
d_model.cuda()

g_optim = torch.optim.Adam(g_model.parameters(), lr=0.0002, betas=(0.5, 0.999))
d_optim = torch.optim.Adam(d_model.parameters(), lr=0.0002, betas=(0.5, 0.999))

loss_fn = torch.nn.BCELoss()

for epoch in range(epochs):
    for iters, (traces, plaintext, keys, labels) in enumerate(dataloader, 0):
        traces = traces.cuda()
        plaintext = plaintext.cuda()
        c = labels.cuda()
        keys = keys.cuda()

        with torch.no_grad():
            z = torch.randn(batch_size, 128).cuda()
            gen_traces = g_model(z, c)

        d_real = d_model(traces, c)
        d_gen = d_model(gen_traces, c)
        d_loss = loss_fn(d_real, torch.ones_like(d_real)) + loss_fn(d_gen, torch.zeros_like(d_gen))

        d_optim.zero_grad()
        d_loss.backward()
        d_optim.step()

        z = torch.randn(batch_size, 128).cuda()
        gen_traces = g_model(z, c)
        d_gen = d_model(gen_traces, c)

        g_loss = loss_fn(d_gen, torch.ones_like(d_gen)) 

        g_optim.zero_grad()
        g_loss.backward()
        g_optim.step()

        if iters % 800 == 0:
            print(f"[+] Epoch: [{epoch+1}/{epochs}] G_Loss: {g_loss.item()} D_Loss: {d_loss.item()}")

    if (epoch+1) % 10 == 0:
        trace_n = [10, 30, 50, 100, 300, 500]
        sample_size = 1000
        num_batch = 100
        num_mc = 100
        with torch.no_grad():
            traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
            for i in range(0, sample_size, num_batch):
                z = torch.randn(num_batch, 128).cuda()
                c = labels_test[i:i+num_batch].cuda()
                traces_sample[i:i+num_batch] = g_model(z, c)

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


g_model.cpu().eval()
d_model.cpu().eval()

torch.save(g_model.state_dict(), "./gansca_modelG.pth")
torch.save(d_model.state_dict(), "./gansca_modelD.pth")
