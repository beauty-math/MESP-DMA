import torch
from torch import nn
from torch.nn import functional as F


class CrossNet(nn.Module):
    def __init__(self, dim, layers=2):
        super().__init__()
        self.ws = nn.ParameterList([nn.Parameter(torch.randn(dim) * 0.01) for _ in range(layers)])
        self.bs = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(layers)])

    def forward(self, x0):
        x = x0
        for w, b in zip(self.ws, self.bs):
            x = x0 * (x @ w).unsqueeze(1) + b + x
        return x


class DeepFMHead(nn.Module):
    def __init__(self, hidden, rank=96, drop=0.25):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(hidden, rank, bias=False) for _ in range(4)])
        self.linear = nn.Linear(hidden * 4, 1)
        self.deep = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, hd, hm):
        fields = [hd, hm, hd * hm, torch.abs(hd - hm)]
        v = [p(f) for p, f in zip(self.proj, fields)]
        summed = torch.stack(v, 0).sum(0)
        fm = 0.5 * ((summed * summed) - torch.stack([x * x for x in v], 0).sum(0)).sum(
            1, keepdim=True
        )
        x = torch.cat(fields, 1)
        return (self.linear(x) + fm + self.deep(x)).squeeze(1)


class DCNHead(nn.Module):
    def __init__(self, hidden, drop=0.25):
        super().__init__()
        dim = hidden * 4
        self.cross = CrossNet(dim, 2)
        self.deep = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.out = nn.Linear(dim + hidden // 2, 1)

    def forward(self, hd, hm):
        x = torch.cat([hd, hm, hd * hm, torch.abs(hd - hm)], 1)
        return self.out(torch.cat([self.cross(x), self.deep(x)], 1)).squeeze(1)


class MESPDMA(nn.Module):
    """Preserve the server checkpoint keys and initialization order.

    All eight configurations use the MLP. Low-rank, DCN and DeepFM modules
    remain registered for exact parameter accounting (Supplement S3).
    """

    def __init__(self, dd, md, hidden=320, drop=0.30, rank=96, scorer="mlp"):
        super().__init__()
        self.d0 = nn.Linear(dd, hidden)
        self.m0 = nn.Linear(md, hidden)
        self.lstm = nn.LSTM(hidden, hidden // 2, bidirectional=True, batch_first=True)
        self.att = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(hidden)
        self.scorer = scorer
        self.d_lr = nn.Linear(hidden, rank, bias=False)
        self.m_lr = nn.Linear(hidden, rank, bias=False)
        self.out = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.deepfm = DeepFMHead(hidden, rank, drop)
        self.dcn = DCNHead(hidden, drop)

    def enc_one(self, X, A, lin):
        h0 = F.relu(lin(X))
        h1 = A @ h0
        h2 = A @ h1
        seq = torch.stack([h0, h1, h2], 1)
        o, _ = self.lstm(seq)
        w = torch.softmax(self.att(o), 1)
        h = (w * o).sum(1)
        return self.norm(self.drop(h) + h0)

    def encode(self, dx, mx, da, ma):
        return self.enc_one(dx, da, self.d0), self.enc_one(mx, ma, self.m0)

    def forward(self, d, m, p):
        hd, hm = d[p[:, 0]], m[p[:, 1]]
        if self.scorer == "deepfm":
            return self.deepfm(hd, hm)
        if self.scorer == "dcn":
            return self.dcn(hd, hm)
        mlp = self.out(torch.cat([hd, hm, hd * hm, torch.abs(hd - hm)], 1)).squeeze(1)
        if self.scorer == "mlp":
            return mlp
        bil = (self.d_lr(hd) * self.m_lr(hm)).sum(1) / (self.d_lr.out_features**0.5)
        return mlp + bil
