import torch
from torch.utils.data import TensorDataset, DataLoader
from model import CNNSCA, DiffusionSCA, DiscriminatorSCA
from utils import generate_sca_batch, evaluate_ge_sr, SBOX
trace_len = 500

traces_train, plaintext_train, keys_train, labels_train = generate_sca_batch(
    batch_size=100000,
    trace_len=trace_len,
    noise_std=1.5,
    leakage_scale=1.0,
    leakage_idx=350,
    jitter=0,
    fixed_key=None
)

true_key = 0x2A
traces_test, plaintext_test, keys_test, labels_test = generate_sca_batch(
    batch_size=20000,
    trace_len=trace_len,
    noise_std=1.5,
    leakage_scale=1.0,
    leakage_idx=350,
    jitter=0,
    fixed_key=true_key
)

epochs = 60
t_step = 50
sample_size = 25
batch_size = 64

betas = torch.linspace(0.0001, 0.2, steps=t_step).float().cuda()
alpha = 1 - betas
alpha_hat = torch.cumprod(alpha, dim=0)

dataset = TensorDataset(traces_train, labels_train)
dataloader = DataLoader(dataset, batch_size=batch_size, drop_last=True, shuffle=True)

cnn_model = CNNSCA(256)
cnn_model.load_state_dict(torch.load("./cnnsca_model.pth"))
cnn_model.cuda()

g_model = DiffusionSCA(t_step=t_step, trace_len=trace_len)
g_model.cuda()

d_model = DiscriminatorSCA()
d_model.cuda()

g_optim = torch.optim.Adam(g_model.parameters(), lr=0.001)
d_optim = torch.optim.Adam(d_model.parameters(), lr=0.0001, betas=(0.5, 0.999))

mse_loss = torch.nn.MSELoss()
bce_loss = torch.nn.BCELoss()

for epoch in range(epochs):
    for iters, (traces, labels) in enumerate(dataloader, 0):
        real_data = traces.cuda()
        c = labels.cuda()

        eps = torch.normal(mean=0.0, std=1.0, size=(batch_size, trace_len)).float().cuda()

        t = torch.randint(low=0, high=t_step, size=(batch_size,)).long().cuda()
        
        alpha_hats = alpha_hat[t].reshape((-1, 1))

        xt = real_data * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
        predict_eps = g_model(xt, t, c)

        t = torch.zeros(size=(batch_size,)).long().cuda()
                
        alpha_hats = alpha_hat[t].reshape((-1, 1))
        
        xt = real_data * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
        d_gen = d_model(xt - g_model(xt, t, c))

        g_loss = mse_loss(predict_eps, eps) + bce_loss(d_gen, torch.ones_like(d_gen))

        g_optim.zero_grad()
        g_loss.backward()
        g_optim.step()

        with torch.no_grad():
            eps = torch.normal(mean=0.0, std=1.0, size=(batch_size, trace_len)).float().cuda()

            t = torch.zeros(size=(batch_size,)).long().cuda()
                            
            alpha_hats = alpha_hat[t].reshape((-1, 1))
                    
            xt = real_data * torch.sqrt(alpha_hats) + eps * torch.sqrt(1 - alpha_hats)
            gen_data = xt - g_model(xt, t, c)

        d_real = d_model(real_data)
        d_gen = d_model(gen_data)

        d_loss = bce_loss(d_real, torch.ones_like(d_real)) + bce_loss(d_gen, torch.zeros_like(d_gen))

        d_optim.zero_grad()
        d_loss.backward()
        d_optim.step()
        
        if iters % 600 == 0:
            print(f"[+] Epoch: [{epoch+1}/{epochs}] G_Loss: {g_loss.item()} D_Loss: {d_loss.item()}")

    if (epoch+1) % 5 == 0:
        trace_n = [10, 30, 50, 100, 300, 500]
        sample_size = 1000
        num_batch = 100
        num_mc = 50
        with torch.no_grad():
            SBOX = SBOX.cuda()
            plaintext_sample = torch.randint(low=0, high=256, size=(sample_size,)).long().cuda()
            traces_sample = torch.zeros(sample_size, trace_len).float().cuda()
            c = SBOX[plaintext_sample ^ true_key]
            for i in range(0, sample_size, num_batch):
                traces_sample[i:i+num_batch] = g_model.sample(c[i:i+num_batch], sample_size=num_batch)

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


g_model.cpu().eval()
d_model.cpu().eval()
torch.save(g_model.state_dict(), "./diffusionsca_modelG.pth")
torch.save(d_model.state_dict(), "./diffusionsca_modelD.pth")
