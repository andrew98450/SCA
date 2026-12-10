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

class SCACGAN(torch.nn.Module):
    def __init__(self, num_classes):        
        super(SCACGAN, self).__init__()
