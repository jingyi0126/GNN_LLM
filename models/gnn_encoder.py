import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATConv, SAGEConv, global_mean_pool
from torch_geometric.utils import scatter
from collections import defaultdict
import numpy as np

# class EnhancedActivityGNN(torch.nn.Module):
#     def __init__(self, num_activities, embedding_dim=128):
#         super().__init__()
#         # Basic module
#         self.node_embedding = torch.nn.Embedding(num_activities, embedding_dim)
        
#         # Innovation 1: Multi-head gated GAT (replace original GAT)
#         self.conv1 = MultiHeadGatedGAT(
#             in_dim=embedding_dim,
#             out_dim=embedding_dim,
#             heads=3,
#             gate_fn='sigmoid'  # Options: sigmoid/softmax/learnable
#         )
        
#         # Innovation 2: Dynamic GraphSAGE with edge attention
#         self.conv2 = EdgeAttentionSAGEConv(
#             in_channels=embedding_dim*3,
#             out_channels=embedding_dim,
#             neighbor_mlp_layers=2  # Depth of dynamic weight MLP
#         )
        
#         # Innovation 3: Adaptive feature fusion
#         self.fusion = AdaptiveFeatureFusion(
#             feature_dims=[embedding_dim*3, embedding_dim],
#             output_dim=embedding_dim,
#             fusion_type='gated'  # Options: concat/gated/attention
#         )
        
#         # Sequence processing module (keep original structure)
#         self.seq_attention = torch.nn.MultiheadAttention(embedding_dim, num_heads=2)
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#     def forward(self, graph_data, sequences):
#         """Input and output are fully compatible with the original version"""
#         # 1. Node embedding
#         x = self.node_embedding(torch.arange(graph_data.num_nodes, device=self.device))
        
#         # 2. First layer: multi-head gated GAT
#         x1 = self.conv1(x, graph_data.edge_index)  # [num_nodes, embed_dim*3]
        
#         # 3. Second layer: dynamic GraphSAGE
#         x2 = self.conv2(x1, graph_data.edge_index)  # [num_nodes, embed_dim]
        
#         # 4. Adaptive feature fusion
#         x_fused = self.fusion([x1, x2])  # [num_nodes, embed_dim]
        
#         # 5. Sequence attention processing
#         batch_embeddings = []
#         for seq in sequences:
#             seq_embed = x_fused[seq].unsqueeze(1)  # [seq_len, 1, embed_dim]
#             attn_output, _ = self.seq_attention(seq_embed, seq_embed, seq_embed)
#             batch_embeddings.append(attn_output.mean(dim=0).squeeze())
        
#         if (len(sequences) == 1) and (sequences[0] == list(range(graph_data.num_nodes))):
#             # Return full-graph node embeddings
#             return x_fused  # shape: [num_nodes, embed_dim]
        
#         return torch.stack(batch_embeddings)  # [batch_size, embed_dim]
    
#     def embedding_to_text(self, graph_data, x_fused, sequences, topk_neighbors=3):
#         """
#         Convert GNN node-level embeddings + graph structure into textual descriptions.
#         Args:
#             graph_data: The graph object with edge_index etc.
#             x_fused: Node embeddings [num_nodes, embed_dim]
#             sequences: List of sequences (each is a list of node indices)
#         Returns:
#             List[str]: Description for each input sequence.
#         """
#         edge_index = graph_data.edge_index.cpu().numpy()

#         # Build node -> neighbor map
#         neighbors = defaultdict(set)
#         for src, dst in zip(*edge_index):
#             neighbors[src].add(dst)

#         descriptions = []
#         for seq in sequences:
#             desc_parts = []
#             for node in seq:
#                 node = int(node)
#                 neigh = list(neighbors[node])[:topk_neighbors]
#                 neigh_str = ", ".join([f"Node {n}" for n in neigh]) if neigh else "no neighbors"
#                 embedding = x_fused[node].detach().cpu().numpy()
#                 mean_value = embedding.mean()
#                 desc_parts.append(f"Node {node} has neighbors: {neigh_str}. Embedding avg: {mean_value:.2f}.")
#             descriptions.append(" ".join(desc_parts))
        
#         return descriptions

# # ============== Innovation Modules Implementation ==============

# class MultiHeadGatedGAT(torch.nn.Module):
#     """Innovation 1: Multi-head GAT with gating mechanism"""
#     def __init__(self, in_dim, out_dim, heads=3, gate_fn='sigmoid'):
#         super().__init__()
#         self.gat = GATConv(in_dim, out_dim, heads=heads)
#         self.gate_type = gate_fn
        
#         # Different types of gating mechanisms
#         if gate_fn == 'learnable':
#             self.gate = torch.nn.Parameter(torch.rand(1))
#         elif gate_fn == 'mlp':
#             self.gate_mlp = torch.nn.Sequential(
#                 torch.nn.Linear(out_dim*heads, 1),
#                 torch.nn.Sigmoid()
#             )
    
#     def forward(self, x, edge_index):
#         base_out = self.gat(x, edge_index)
        
#         if self.gate_type == 'sigmoid':
#             gate = torch.sigmoid(base_out.mean(dim=-1, keepdim=True))
#         elif self.gate_type == 'learnable':
#             gate = self.gate
#         elif self.gate_type == 'mlp':
#             gate = self.gate_mlp(base_out)
        
#         return base_out * gate + x.repeat(1, base_out.size(-1)//x.size(-1)) * (1 - gate)

# class EdgeAttentionSAGEConv(torch.nn.Module):
#     def __init__(self, in_channels, out_channels, neighbor_mlp_layers=2):
#         super().__init__()
#         self.sage = SAGEConv(in_channels, out_channels, aggr='mean')  # Basic aggregator
        
#         # Attention weight calculation MLP
#         self.attn_mlp = torch.nn.Sequential(
#             torch.nn.Linear(2 * out_channels, out_channels),
#             torch.nn.ReLU(),
#             torch.nn.Linear(out_channels, 1)
#         )
    
#     def forward(self, x, edge_index):
#         h = self.sage(x, edge_index)  # Get basic representation first
        
#         # Calculate edge attention weights
#         src, dst = edge_index
#         src_feat, dst_feat = h[src], h[dst]
#         edge_energy = torch.cat([src_feat, dst_feat], dim=-1)
#         attn_logits = self.attn_mlp(edge_energy).squeeze()  # [num_edges]
#         attn_weights = torch.sigmoid(attn_logits)
        
#         # Weighted aggregation
#         weighted_out = scatter(src_feat * attn_weights.unsqueeze(-1), dst, 
#                              dim_size=h.size(0), reduce='sum')
#         return F.elu(weighted_out)
    
# class AdaptiveFeatureFusion(torch.nn.Module):
#     """Innovation 3: Adaptive feature fusion"""
#     def __init__(self, feature_dims, output_dim, fusion_type='gated'):
#         super().__init__()
#         self.fusion_type = fusion_type
        
#         if fusion_type == 'concat':
#             self.fc = torch.nn.Linear(sum(feature_dims), output_dim)
#         elif fusion_type == 'gated':
#             self.gate = torch.nn.Sequential(
#                 torch.nn.Linear(sum(feature_dims), len(feature_dims)),
#                 torch.nn.Softmax(dim=-1)
#             )
#             self.fc = torch.nn.Linear(sum(feature_dims), output_dim)
#         elif fusion_type == 'attention':
#             self.attn = torch.nn.MultiheadAttention(output_dim, num_heads=2)
#             self.fc = torch.nn.Linear(sum(feature_dims), output_dim)
    
#     def forward(self, features):
#         if self.fusion_type == 'concat':
#             fused = torch.cat(features, dim=-1)
#             return self.fc(fused)
        
#         elif self.fusion_type == 'gated':
#             concated = torch.cat(features, dim=-1)
#             gates = self.gate(concated)  # [..., num_features]
            
#             weighted_features = []
#             for i, feat in enumerate(features):
#                 weighted_features.append(feat * gates[..., i:i+1])
#             return self.fc(torch.cat(weighted_features, dim=-1))
        
#         elif self.fusion_type == 'attention':
#             # Project features to the same dimension
#             projected = [self.fc(torch.cat(features, dim=-1))] * len(features)
#             attn_out, _ = self.attn(projected, projected, projected)
#             return attn_out.mean(dim=0)
        



class TimeEncoding(nn.Module):
    def __init__(self, time_dim):
        super().__init__()
        self.linear = nn.Linear(1, time_dim)
        self.activation = nn.ReLU()

    def forward(self, time_deltas):
        return self.activation(self.linear(time_deltas.unsqueeze(-1)))
    

class TimeAwareGAT(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_channels = config['model']['gnn_embed_dim']
        out_channels = config['model']['gnn_embed_dim']
        self.time_dim = config.get('model', {}).get('time_dim', 16)  # Store time_dim in the class
        self.time_encoder = TimeEncoding(self.time_dim)
        self.gat = GATConv(
            in_channels + self.time_dim, 
            out_channels,
            edge_dim=1,  # New: support edge weights
            add_self_loops=False  # It is recommended to disable self-loops to avoid interference
        )

    def forward(self, data):
        x, edge_index, edge_time = data.x, data.edge_index, data.edge_attr
        edge_weight = getattr(data, 'edge_weight', None)
        
        # Fix: use feature dimensions that match GATConv input dimensions
        in_channels = self.gat.in_channels - self.time_dim  
        
        if x is None:
            x = torch.ones((data.num_nodes, in_channels), device=edge_index.device)
        elif x.size(1) != in_channels:
            # Handle dimension mismatch
            x = torch.ones((data.num_nodes, in_channels), device=edge_index.device)
    
        # Time embedding
        time_emb = self.time_encoder(edge_time)
        
        # Handle dimension issues
        if time_emb.dim() > 2:
            time_emb = time_emb.view(time_emb.size(0), -1)
    
        # The remaining code remains unchanged
        src_nodes = edge_index[0]
        x_time = torch.cat([x[src_nodes], time_emb], dim=1)
        x_extended = torch.zeros((x.size(0), x_time.size(1)), device=x.device)
        x_extended[src_nodes] = x_time
        
        # Use edge weights as edge attributes
        if edge_weight is not None:
            node_embeddings = self.gat(x_extended, edge_index, edge_attr=edge_weight)  # Use edge weights as edge attributes
        else:
            node_embeddings = self.gat(x_extended, edge_index, edge_attr=edge_time)
        
        return node_embeddings  # [num_nodes, out_channels]



