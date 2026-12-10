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
    def __init__(self, t = 50, trace_len = 300) -> None:
        super(DiffusionSCA, self).__init__()
        self.t = t
        self.trace_len = trace_len


    def forward(self, x, t):
        outputs = self.unet_layer(x, t).sample
        return outputs
    
    
    def sample(self, sample_size = 25, use_cuda = True):
        xt = torch.randn(sample_size, self.trace_len).float()
        betas = torch.linspace(0.0001, 0.2, steps=self.t).float()

        if use_cuda:
            xt = xt.cuda()
            betas = betas.cuda()

        alpha = 1 - betas
        alpha_hat = torch.cumprod(alpha, dim=0)
        sigma = betas.sqrt()
        for i in reversed(range(self.t)):
            z = torch.randn_like(xt) if i > 0 else torch.zeros_like(xt)
            t = torch.full((sample_size,), i).long()
            if use_cuda:
                t = t.cuda()

            lambdas = (1 - alpha[i]) / torch.sqrt(1 - alpha_hat[i])
            xt = (1 / torch.sqrt(alpha[i])) * (xt - (lambdas * self(xt, t))) + (z * sigma[i])

        xt = self.decoder(xt)
        return xt