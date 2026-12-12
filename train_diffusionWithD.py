import torch
from torch.utils.data import TensorDataset, DataLoader
from model import CNNSCA, DiffusionSCA, DiscSCA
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
epochs = 30
t_step = 50
sample_size = 25
batch_size = 128

betas = torch.linspace(0.0001, 0.2, steps=t_step).float().cuda()
alpha = 1 - betas
alpha_hat = torch.cumprod(alpha, dim=0)

dataset = TensorDataset(traces_train, plaintext_train, keys_train, labels_train)
dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True, shuffle=True)

cnn_model = CNNSCA(256)
cnn_model.load_state_dict(torch.load("./cnnsca_model.pth"))
cnn_model.cuda()

g_model = DiffusionSCA(t_step=t_step, trace_len=trace_len)
g_model.cuda()

d_model = DiscSCA(256)
d_model.cuda()

g_optim = torch.optim.AdamW(g_model.parameters(), lr=0.001)
d_optim = torch.optim.AdamW(d_model.parameters(), lr=0.0001)

mse_loss = torch.nn.MSELoss()
bce_loss = torch.nn.BCELoss()
ce_loss = torch.nn.CrossEntropyLoss()

for epoch in range(epochs):
    for iters, (traces, plaintext, keys, labels) in enumerate(dataloader, 0):
        real_sample = traces.cuda()
        plaintext = plaintext.cuda()
        c = labels.cuda()
        keys = keys.cuda()
        
        eps = torch.randn(batch_size, trace_len).float().cuda()
        
        t = torch.zeros(size=(batch_size,)).long().cuda()
        
        alpha_hats = alpha_hat[t].reshape((-1, 1))

        xt = real_sample * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
        with torch.no_grad():
            lambdas = (1 - alpha[0]) / torch.sqrt(1 - alpha_hat[0])
            gen_sample = (1 / torch.sqrt(alpha[0])) * (xt - (lambdas * g_model(xt, t, c)))
        d_real, c_real = d_model(real_sample)
        d_gen, c_gen = d_model(gen_sample)

        d_loss = bce_loss(d_real, torch.ones_like(d_real)) + bce_loss(d_gen, torch.zeros_like(d_gen)) + ce_loss(c_real, c) + ce_loss(c_gen, c)
        d_optim.zero_grad()
        d_loss.backward()
        d_optim.step()

        eps = torch.randn(batch_size, trace_len).float().cuda()

        t = torch.randint(low=0, high=t_step, size=(batch_size,)).long().cuda()
        
        alpha_hats = alpha_hat[t].reshape((-1, 1))

        xt = real_sample * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
        predict_eps = g_model(xt, t, c)

        t = torch.zeros(size=(batch_size,)).long().cuda()
        
        alpha_hats = alpha_hat[t].reshape((-1, 1))

        xt = real_sample * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
        lambdas = (1 - alpha[0]) / torch.sqrt(1 - alpha_hat[0])
        gen_sample = (1 / torch.sqrt(alpha[0])) * (xt - (lambdas * g_model(xt, t, c)))
        d_gen, c_gen = d_model(gen_sample)

        g_loss = mse_loss(predict_eps, eps) + bce_loss(d_gen, torch.ones_like(d_gen)) + ce_loss(c_gen, c) 
        g_optim.zero_grad()
        g_loss.backward()
        g_optim.step()

        if iters % 200 == 0:
            print(f"[+] Epoch: [{epoch+1}/{epochs}] G_Loss: {g_loss.item()} D_Loss: {d_loss.item()}")

    if (epoch + 1) % 5 == 0:
        trace_n = [10, 30, 50, 100, 300, 500]
        sample_size = 1000
        num_batch = 100
        num_mc = 100
        with torch.no_grad():
            traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
            for i in range(0, sample_size, num_batch):
                traces_sample[i:i+num_batch] = g_model.sample(labels_test[i:i+num_batch], sample_size=num_batch)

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
                print(f"[+] Traces: {n:4d} | GE: {metrics[n]["GE"]:6.2f} | SR: {metrics[n]["SR"] * 100:6.2f}%")


g_model.cpu().eval()
d_model.cpu().eval()
torch.save(g_model.state_dict(), "./sca_diffusion_modelG.pth")
torch.save(d_model.state_dict(), "./sca_diffusion_modelD.pth")
