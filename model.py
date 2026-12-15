import torch

class CNNSCA(torch.nn.Module):
    def __init__(self, num_classes):
        super(CNNSCA, self).__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(1, 64, 3, padding=1),
            torch.nn.GroupNorm(8, 64),
            torch.nn.SiLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(64, 128, 3, padding=1),
            torch.nn.GroupNorm(8, 128),
            torch.nn.SiLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(128, 256, 3, padding=1),
            torch.nn.GroupNorm(8, 256),
            torch.nn.SiLU(),
            torch.nn.MaxPool1d(2))
        self.fc = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.LazyLinear(num_classes))
  
    def forward(self, x):
        x = torch.unsqueeze(x, 1)
        x = self.conv(x)
        x = torch.squeeze(x, 1)
        x = self.fc(x)
        return x
    
class DiffusionSCA(torch.nn.Module):
    def __init__(self, t_step = 50, num_classes = 256, trace_len = 300) -> None:
        super(DiffusionSCA, self).__init__()
        self.t_step = t_step
        self.trace_len = trace_len
        self.time_embedding = torch.nn.Embedding(t_step, 1024)
        self.cond_embedding = torch.nn.Embedding(num_classes, 1024)
        self.noise_predictor = torch.nn.Sequential(
            torch.nn.Linear(trace_len + (1024 * 2), 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.LayerNorm(512),
            torch.nn.GELU(),
            torch.nn.Linear(512, trace_len))

    def forward(self, xt, t, c):
        t = self.time_embedding(t)
        c = self.cond_embedding(c)
        x = torch.cat([xt, t, c], dim=-1)
        x = self.noise_predictor(x)
        return x
    
    def sample(self, labels, sample_size = 25, use_cuda = True):
        xt = torch.randn(sample_size, self.trace_len).float()
        betas = torch.linspace(0.0001, 0.2, steps=self.t_step).float()
        c = labels.clone()
        if use_cuda:
            xt = xt.cuda()
            c = c.cuda()
            betas = betas.cuda()

        alpha = 1 - betas
        alpha_hat = torch.cumprod(alpha, dim=0)
        sigma = betas.sqrt()
        for i in reversed(range(self.t_step)):
            z = torch.randn_like(xt) if i > 0 else torch.zeros_like(xt)
            t = torch.full((sample_size,), i).long()
            if use_cuda:
                t = t.cuda()

            lambdas = (1 - alpha[i]) / torch.sqrt(1 - alpha_hat[i])
            xt = (1 / torch.sqrt(alpha[i])) * (xt - (lambdas * self(xt, t, c))) + (z * sigma[i])

        return xt

class GANSCAG(torch.nn.Module):
    def __init__(self, trace_len, num_classes = 256) -> None:
        super(GANSCAG, self).__init__()
        self.cond_embedding = torch.nn.Embedding(num_classes, 1024)
        self.latent = torch.nn.Sequential(
            torch.nn.Linear(128, 1024))
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(1024 + 1024, 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.LayerNorm(512),
            torch.nn.GELU(),
            torch.nn.Linear(512, trace_len))

    def forward(self, z, c):
        z = self.latent(z)
        c = self.cond_embedding(c)
        x = torch.cat([z, c], dim=-1)
        x = self.fc(x)
        return x

class GANSCAD(torch.nn.Module):
    def __init__(self, trace_len, num_classes = 256) -> None:
        super(GANSCAD, self).__init__()
        self.trace_len = trace_len
        self.cond_embedding = torch.nn.Embedding(num_classes, 1024)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(trace_len + 1024, 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.LayerNorm(512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 1),
            torch.nn.Sigmoid())

    def forward(self, x, c):
        c = self.cond_embedding(c)
        x = torch.cat([x, c], dim=-1)
        x = self.fc(x)
        return x

class VAESCAEncoder(torch.nn.Module):
    def __init__(self, trace_len, num_classes = 256) -> None:
        super(VAESCAEncoder, self).__init__()
        self.cond_embedding = torch.nn.Embedding(num_classes, 1024)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(trace_len + 1024, 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.LayerNorm(512),
            torch.nn.GELU())
        self.fc_mu = torch.nn.Linear(512, 128)
        self.fc_std = torch.nn.Linear(512, 128)


    def forward(self, x, c):
        c = self.cond_embedding(c)
        x = torch.cat([x, c], dim=-1)
        x = self.fc(x)
        mu = self.fc_mu(x)
        std = torch.exp(self.fc_std(x))
        eps = torch.randn_like(mu)
        z = mu + (std * eps)
        return z, (mu, std)

class VAESCADecoder(torch.nn.Module):
    def __init__(self, trace_len, num_classes = 256) -> None:
        super(VAESCADecoder, self).__init__()
        self.trace_len = trace_len
        self.cond_embedding = torch.nn.Embedding(num_classes, 1024)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(128 + 1024, 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Linear(1024, 512),
            torch.nn.LayerNorm(512),
            torch.nn.GELU(),
            torch.nn.Linear(512, trace_len))

    def forward(self, z, c):
        c = self.cond_embedding(c)
        x = torch.cat([z, c], dim=-1)
        x = self.fc(x)
        return x

class VAESCA(torch.nn.Module):
    def __init__(self, trace_len, num_classes = 256) -> None:
        super(VAESCA, self).__init__()
        self.encoder = VAESCAEncoder(trace_len, num_classes)
        self.decoder = VAESCADecoder(trace_len, num_classes)

    def forward(self, x, c):
        z, (mu, std) = self.encoder(x, c)
        x = self.decoder(z, c)
        return x, (mu, std)