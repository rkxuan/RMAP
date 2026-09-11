import os
import torch
import torch.nn as nn
import asyncio
import numpy as np
from tqdm import tqdm
from transformers import PreTrainedModel, AutoTokenizer, AutoModel, AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import TokenClassifierOutput
from typing import Dict, Any, List, Union, Tuple, Optional

from rmap.utils.const import MODEL_PATHs, SELF_ROOT

def mean_pooling(model_output, attention_mask):
    # from Sentence-Transformers official code "https://huggingface.co/sentence-transformers/all-mpnet-base-v2"
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def mean_pooling_llm(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


class Language_Model(nn.Module):
    def __init__(
        self, 
        model_name: Optional[str] = None, 
        device='cuda'
    ):
        super(Language_Model, self).__init__()
        model_name = model_name if model_name else "SentenceBert"
        lm_path = MODEL_PATHs[model_name]
        self.tokenizer = AutoTokenizer.from_pretrained(lm_path, cache_dir=os.path.join(SELF_ROOT, 'model', 'lm', model_name))
        self.model = AutoModel.from_pretrained(lm_path, cache_dir=os.path.join(SELF_ROOT, 'model', 'lm', model_name)).to(device)
        self.config = AutoConfig.from_pretrained(lm_path, cache_dir=os.path.join(SELF_ROOT, 'model', 'lm', model_name))
        self.hidden_dim = self.config.hidden_size 
        self.device = device

    def token_embedding(
            self,
            texts: Union[str, List[str]],
            max_length: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        texts = [texts] if isinstance(texts, str) else texts
        texts = ["Empty text" if len(text) == 0 else text for text in texts]
        with torch.no_grad():
            encoded_input = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True,
                                           max_length=max_length).to(self.device)
            input_ids = encoded_input['input_ids']
            if self.tokenizer_name in ["SentenceBert", "roberta"]:
                x = self.model.embeddings(input_ids)
            else:
                token_type_ids = encoded_input.get('token_type_ids', torch.zeros_like(input_ids))
                x = self.model.embeddings(input_ids, token_type_ids=token_type_ids)
        return x, encoded_input["attention_mask"]

    def forward(
        self,
        token_embed: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        pass

    def embedding(
        self,
        texts: Union[str, List[str]],
        max_length: int = 512,
    ) -> torch.Tensor:
        # trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        # print(f"[{model_name}] Number of parameters {trainable_params}")
        texts = [texts] if type(texts) is str else texts
        texts = ["Empty text" if len(text) == 0 else text for text in texts]
        with torch.no_grad():
            encoded_input = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True,
                                           max_length=max_length).to(self.device)
            output = self.model(**encoded_input)
            # text_emb = output.last_hidden_state[:, 0, :]  # the embedding of [cls]
            text_emb = mean_pooling(output, encoded_input["attention_mask"])
        return text_emb

    async def aembedding(
        self,
        texts: Union[str, List[str]],
        max_length: int = 512,
    ) -> torch.Tensor:
        return