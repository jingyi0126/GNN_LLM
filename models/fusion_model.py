import torch
import torch.nn as nn

class FusionLayer(nn.Module):
    def __init__(self, config):
        """
        Multimodal fusion layer using cross-modal attention.
        Config keys:
            gnn_embed_dim: Dimension of GNN embedding
            text_embed_dim: Dimension of text embedding
            hidden_dim: Unified projected dimension (default 256)
            num_heads: Number of attention heads (default 4)
        """
        super().__init__()
        gnn_dim = config['model']['gnn_embed_dim']
        text_dim = config['model']['text_embed_dim']
        hidden_dim = config['model'].get('fusion_hidden_dim', 256)
        num_heads = config['model'].get('fusion_num_heads', 4)

        self.gnn_proj = nn.Linear(gnn_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=False
        )

        self._init_weights()

    def _init_weights(self):
        for proj in [self.gnn_proj, self.text_proj]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, gnn_emb, text_emb):
            # gnn_emb: [batch_size, gnn_dim]
            # text_emb: [batch_size, text_dim]
            return torch.cat([gnn_emb, text_emb], dim=1)  # [batch_size, gnn_dim + text_dim]