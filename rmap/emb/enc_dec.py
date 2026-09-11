import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class AgentEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        device: str = 'cuda'
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.w1 = nn.Linear(hidden_dim, hidden_dim).to(device)
        self.w2 = nn.Linear(hidden_dim, hidden_dim).to(device)
        self.w3 = nn.Linear(hidden_dim, hidden_dim).to(device)

        self.ln1 = nn.LayerNorm(hidden_dim).to(device)
        self.ln2 = nn.LayerNorm(hidden_dim).to(device)
        self.ln3 = nn.LayerNorm(hidden_dim).to(device)

        self.gate = nn.Linear(hidden_dim * 3, 3).to(device)

    def forward(
        self,
        desc_emb: torch.Tensor,
        topo_emb: Optional[torch.Tensor] = None,
        output_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        h1 = self.w1(self.ln1(desc_emb))

        if topo_emb is None:
            h2 = torch.zeros_like(h1)
        else:
            h2 = self.w2(self.ln2(topo_emb))

        if output_emb is None:
            h3 = torch.zeros_like(h1)
        else:
            h3 = self.w3(self.ln3(output_emb))

        gate_input = torch.cat([h1, h2, h3], dim=-1)     

        weight = torch.softmax(
            self.gate(gate_input),
            dim=-1
        )                                              

        out = (
            weight[..., 0:1] * h1 +
            weight[..., 1:2] * h2 +
            weight[..., 2:3] * h3
        )

        return out

class AgentEncoder_(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        device: str = 'cuda'
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.w1 = nn.Linear(hidden_dim, hidden_dim).to(device)
        self.w2 = nn.Linear(hidden_dim, hidden_dim).to(device)

        self.ln1 = nn.LayerNorm(hidden_dim).to(device)
        self.ln2 = nn.LayerNorm(hidden_dim).to(device)

        self.gate = nn.Linear(hidden_dim * 2, 2).to(device)

    def forward(
        self,
        desc_emb: torch.Tensor,
        topo_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        h1 = self.w1(self.ln1(desc_emb))

        if topo_emb is None:
            h2 = torch.zeros_like(h1)
        else:
            h2 = self.w2(self.ln2(topo_emb))
            
        gate_input = torch.cat([h1, h2], dim=-1)     
        weight = torch.softmax(
            self.gate(gate_input),
            dim=-1
        )                                              

        out = (
            weight[..., 0:1] * h1 +
            weight[..., 1:2] * h2 
        )

        return out

class LeafPredictor(nn.Module):
    def __init__(
        self,
        hidden_dim: int,  
        device: str = 'cuda'
    ):
        super().__init__()
        concat_dim = hidden_dim * 2
        self.w1 = nn.Linear(concat_dim, hidden_dim).to(device) 
        self.w2 = nn.Linear(hidden_dim, 1).to(device)  

    def forward(
        self, 
        src_emb: torch.Tensor, 
        dst_emb: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        # src_emb (src_nnodes, hidden_dim)
        # dst_emb (dst_nnodes, hidden_dim)
        # return (src_nnodes * dst_nnodes)

        """
        if len(src_emb.shape) == 1:
            src_emb = src_emb.unsqueeze(0)
        if len(dst_emb.shape) == 1:
            dst_emb = dst_emb.unsqueeze(0)
        """

        N, D = src_emb.shape
        M, _ = dst_emb.shape

        src_exp = src_emb.unsqueeze(1).expand(-1, M, -1) 
        dst_exp = dst_emb.unsqueeze(0).expand(N, -1, -1)  

        concat_emb = torch.cat([src_exp, dst_exp], dim=-1)
        concat_emb = concat_emb.reshape(N * M, -1)

        hl = self.w1(concat_emb)
        hl = self.w2(hl)
        hl = torch.sigmoid(hl/temperature)
        return hl.squeeze(-1)

class LinkPredictor(nn.Module):
    def __init__(
        self,
        hidden_dim: int,  
        device: str = 'cuda'
    ):
        super().__init__()
        concat_dim = hidden_dim * 2
        self.w1 = nn.Linear(concat_dim, hidden_dim).to(device) 
        self.w2 = nn.Linear(hidden_dim, 1).to(device)  

    def forward(
        self, 
        src_emb: torch.Tensor, 
        dst_emb: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        # src_emb (src_nnodes, hidden_dim)
        # dst_emb (dst_nnodes, hidden_dim)
        # return (src_nnodes * dst_nnodes)
        N, D = src_emb.shape
        M, _ = dst_emb.shape

        src_exp = src_emb.unsqueeze(1).expand(-1, M, -1) 
        dst_exp = dst_emb.unsqueeze(0).expand(N, -1, -1)  

        concat_emb = torch.cat([src_exp, dst_exp], dim=-1)
        concat_emb = concat_emb.reshape(N * M, -1)

        hl = self.w1(concat_emb)
        hl = self.w2(hl)
        hl = torch.sigmoid(hl/temperature)
        return hl.squeeze(-1)