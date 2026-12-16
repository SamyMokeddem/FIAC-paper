import torch
import torch.nn as nn


class TupleDiscreteEncoder(nn.Module):
    def __init__(self, subspace_sizes, embedding_dim):
        super().__init__()
        self.subspace_sizes = list(subspace_sizes)
        self.embeddings = nn.ModuleList([nn.Embedding(n, embedding_dim) for n in self.subspace_sizes])

    @property
    def output_size(self):
        return len(self.subspace_sizes) * self.embeddings[0].embedding_dim

    def forward(self, batch):
        batch = batch.long()
        return torch.cat([emb(batch[..., i]) for i, emb in enumerate(self.embeddings)], dim=-1)
