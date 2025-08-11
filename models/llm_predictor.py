import torch.nn as nn
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, DistilBertModel
from typing import List, Union
import numpy as np
import os

# class LLMPredictor(nn.Module):
#     def __init__(self, input_dim, num_labels):
#         super().__init__()
#         self.classifier = nn.Sequential(
#             nn.Linear(input_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, num_labels)
#         )
#     def _load_model(self):
#         """Load DistilBERT model and tokenizer for classification"""
#         self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
#         self.model = DistilBertForSequenceClassification.from_pretrained(
#             self.model_name,
#             num_labels=self.num_labels
#         ).to(self.device)
#         self.model.train()

#     def forward(self, embeddings, labels=None):
#         logits = self.classifier(embeddings)
#         if labels is not None:
#             loss = nn.CrossEntropyLoss()(logits, labels)
#             preds = logits.argmax(dim=1)
#             acc = (preds == labels).float().mean().item()
#             return loss, acc
#         return logits

#     def generate_texts(self, 
#                       fused_emb: torch.Tensor,
#                       sequence_indices,
#                       act_to_text,
#                       act_to_idx=None) -> list:
#         """
#         Generate input texts for BERT classifier.
#         Args:
#             fused_emb: [bs, fusion_dim] fused feature vectors (not used directly)
#             sequence_indices: historical activity index sequences [[0, 1, 2], ...] 
#             act_to_text: mapping from activity to text
#             act_to_idx: optional, mapping from activity to index
#         Returns:
#             List of formatted text strings
#         """
#         texts = []
#         for i, sequence in enumerate(sequence_indices):
#             try:
#                 activity_names = []
#                 for idx in sequence:
#                     if isinstance(idx, (int, np.integer)):
#                         if act_to_idx:
#                             idx_to_act = {v: k for k, v in act_to_idx.items()}
#                             activity_name = idx_to_act.get(idx, f"Activity_{idx}")
#                         else:
#                             activity_name = f"Activity_{idx}"
#                     else:
#                         activity_name = idx
#                     activity_names.append(activity_name)
#                 seq_text = " ".join([act_to_text.get(act, act) for act in activity_names])
#                 texts.append(seq_text)
#             except Exception as e:
#                 print(f"Error processing sequence {i}: {e}")
#                 texts.append(f"Error processing sequence: {str(e)}")
#         return texts

#     @torch.no_grad()
#     def predict(self,
#                fused_embeddings: Union[torch.Tensor, List[torch.Tensor]],
#                sequences: List[List[str]],
#                act_to_text: dict,
#                act_to_idx: dict,
#                max_length: int = 256) -> List[str]:
#         """
#         Perform prediction using the BERT classifier
#         Args:
#             fused_embeddings: [bs, fusion_dim] fused features (not used directly)
#             sequences: list of historical activity sequences
#             act_to_text: mapping from activity to text
#             act_to_idx: mapping from activity to index
#             max_length: max token length
#         Returns:
#             List of predicted activity names
#         """
#         texts = self.generate_texts(fused_embeddings, sequences, act_to_text, act_to_idx)
#         inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
#         inputs = {k: v.to(self.device) for k, v in inputs.items()}
#         outputs = self.model(**inputs)
#         preds = outputs.logits.argmax(dim=1).cpu().tolist()
#         idx_to_act = {v: k for k, v in act_to_idx.items()}
#         return [act_to_text.get(idx_to_act[p], str(idx_to_act[p])) for p in preds]
    

    
class FusionLLMClassifier(nn.Module):
    def __init__(self, llm_model, gnn_emb_dim, llm_embed_dim, num_labels, dropout=0.1):
        super().__init__()
        self.llm = llm_model  # e.g., DistilBertModel
        self.project_gnn = nn.Linear(gnn_emb_dim, llm_embed_dim)  # Map GNN embeddings to the same dimension as LLM embeddings
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),  # Add dropout layer
            nn.Linear(llm_embed_dim, num_labels)
        )

    def forward(self, input_ids, attention_mask, gnn_emb):
        """
        input_ids: [bs, seq_len] Text token IDs
        attention_mask: [bs, seq_len] Attention mask
        gnn_emb: [bs, gnn_emb_dim] Structural information vector

        Processing steps:
        1) Use the LLM embedding layer to convert input_ids into token embeddings
        2) Map gnn_emb to llm_embed_dim using a linear layer, turning it into a "special token embedding"
        3) Concatenate gnn_emb to the front of the token embedding sequence
        4) Generate a new attention_mask, adding 1 for the special token gnn_emb
        5) Call the LLM encoder with the embedding sequence
        6) Use the embedding of the [CLS] token or the first token for classification
        """

        bs, seq_len = input_ids.size()
        device = input_ids.device

        # 1. LLM token embedding
        token_embeds = self.llm.embeddings(input_ids)  # [bs, seq_len, llm_embed_dim]

        # 2. Map gnn_emb
        gnn_token_emb = self.project_gnn(gnn_emb).unsqueeze(1)  # [bs, 1, llm_embed_dim]

        # 3. Concatenate
        fused_embeds = torch.cat([gnn_token_emb, token_embeds], dim=1)  # [bs, seq_len+1, llm_embed_dim]

        # 4. New attention_mask
        extended_attention_mask = torch.cat(
            [torch.ones((bs, 1), device=device, dtype=attention_mask.dtype), attention_mask], dim=1
        )  # [bs, seq_len+1]

        # 5. Call LLM encoder
        outputs = self.llm.encoder(
            inputs_embeds=fused_embeds,
            attention_mask=extended_attention_mask,
            return_dict=True,
        )
        last_hidden_state = outputs.last_hidden_state  # [bs, seq_len+1, llm_embed_dim]

        # 6. Classification (use the output corresponding to the first token, i.e., gnn_token_emb)
        cls_token_state = last_hidden_state[:, 0, :]  # [bs, llm_embed_dim]
        logits = self.classifier(cls_token_state)  # [bs, num_labels]

        return logits