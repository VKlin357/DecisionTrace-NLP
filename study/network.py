"""One node per link. Neighbours are other links touching the same chat unit."""
import torch
from torch import nn
from transformers import AutoModel


class TraceNet(nn.Module):
    def __init__(self, backbone, revision, n_meta, classes, graph=True):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(backbone,revision=revision,
                    trust_remote_code=False,weights_only=True,use_safetensors=False if
                    backbone.startswith("microsoft/") else True)
        size=self.encoder.config.hidden_size
        self.graph=graph
        self.variant="full"
        self.project=nn.Sequential(nn.LayerNorm(2*size),nn.Dropout(.12),nn.Linear(2*size,256),
                                   nn.GELU(),nn.LayerNorm(256))
        self.meta=nn.Sequential(nn.Linear(n_meta,64),nn.GELU(),nn.LayerNorm(64))
        self.local=nn.Sequential(nn.Linear(320,192),nn.GELU(),nn.LayerNorm(192))
        self.classify=nn.Sequential(nn.Dropout(.15),nn.Linear(192,classes))
        if graph:
            self.values=nn.Linear(192,64,bias=False)
            self.gate=nn.Linear(192+4*65,192)
            self.update=nn.Sequential(nn.Linear(192+4*65,192),nn.GELU(),nn.Dropout(.15))
            self.norm=nn.LayerNorm(192)

    def forward(self, token_batch, meta, adjacency):
        h=self.encoder(**token_batch).last_hidden_state
        mask=token_batch['attention_mask'].unsqueeze(2)
        text=self.project(torch.cat([h[:,0],(h*mask).sum(1)/mask.sum(1)],dim=1))
        if self.variant=='no_meta':
            meta=torch.zeros_like(meta)
        z=self.local(torch.cat([text,self.meta(meta)],dim=1))
        local=self.classify(z)
        if not self.graph:
            return local,local
        # A[r,i,j] is one if edge i can receive a message from j in role r.
        if self.variant=='no_links':
            adjacency=torch.zeros_like(adjacency)
        elif self.variant.startswith('no_role'):
            adjacency=adjacency.clone()
            adjacency[int(self.variant[-1])]=0
        degree=adjacency.sum(-1,keepdim=True)
        means=(adjacency@self.values(z))/degree.clamp_min(1)
        messages=torch.cat([means,degree.log1p()],dim=2).transpose(0,1).flatten(1)
        joined=torch.cat([z,messages],dim=1)
        gate=1.0 if self.variant=='no_gate' else torch.sigmoid(self.gate(joined))
        updated=self.norm(z+gate*self.update(joined))
        return self.classify(updated),local
