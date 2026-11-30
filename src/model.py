import torch.nn as nn
import torch
import torch.nn.functional as F


class SiameseVerifier(nn.Module):
    def __init__(self, input_dimension, embedding_dimension=32):
        super().__init__()
        self.encoder = SequenceEncoder(input_dimension, embedding_dimension=128)
        self.projection = nn.Linear(128, embedding_dimension)

    def embed(self, features_in):
        embedding = self.projection(self.encoder(**features_in))
        return F.normalize(embedding, p=2, dim=1)

    def forward(self, features_1, features_2):
        return F.pairwise_distance(self.embed(features_1), self.embed(features_2), eps=1e-8)


class TemporalConvBlock(nn.Module):
    def __init__(self, dim, dilation, dropout=0.1):
        super().__init__()
        self.norm_1 = nn.LayerNorm(dim)
        self.conv_1 = nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm_2 = nn.LayerNorm(dim)
        self.conv_2 = nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = self.dropout(F.relu(self.norm_1(x))) * mask
        y = self.conv_1(y.transpose(1, 2)).transpose(1, 2) * mask
        y = self.dropout(F.relu(self.norm_2(y))) * mask
        y = self.conv_2(y.transpose(1, 2)).transpose(1, 2) * mask
        return (x + y) * mask


def masked_mean_std(x, mask, n):
    mean = x.sum(dim=1) / n
    var = (((x - mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / n
    return mean, torch.sqrt(var + 1e-6)


class SequenceEncoder(nn.Module):
    def __init__(self, input_dimension, embedding_dimension, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.conv_1d = nn.Conv1d(input_dimension, embedding_dimension, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([TemporalConvBlock(embedding_dimension, d) for d in dilations])
        self.final_norm = nn.LayerNorm(embedding_dimension)
        self.pool_proj = nn.Linear(2 * embedding_dimension, embedding_dimension)

    def forward(self, local_in, valid_lengths):
        max_length = local_in.size(1)
        safe_lengths = valid_lengths.clamp(min=1)
        mask = (torch.arange(max_length, device=local_in.device)[None, :] < safe_lengths[:, None]).unsqueeze(-1).float()

        local_in = local_in * mask
        x = self.conv_1d(local_in.transpose(1, 2)).transpose(1, 2) * mask

        for block in self.blocks:
            x = block(x, mask)

        x = self.final_norm(x) * mask
        mean, std = masked_mean_std(x, mask, safe_lengths.unsqueeze(-1).float())
        return self.pool_proj(torch.cat([mean, std], dim=-1))
    

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, distance, label):
        loss_genuine = label * torch.pow(distance, 2)
        loss_forgery = (1.0 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        
        return torch.mean(loss_genuine + loss_forgery) * 0.5
