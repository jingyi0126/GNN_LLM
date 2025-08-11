import torch
from torch.utils.data import DataLoader
from myutils.dataset import ActivityDataset, collate_fn
from myutils.text_processing import TextProcessor
#from models.gnn_encoder import EnhancedActivityGNN
from models.gnn_encoder import TimeAwareGAT
from models.fusion_model import FusionLayer
from models.llm_predictor import FusionLLMClassifier
import torch.nn.functional as F

#from models.llm_predictor import LLMPredictor
import gc
from torch.utils.tensorboard import SummaryWriter
from itertools import chain
from datetime import datetime
import os
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


# Main program usage
import pandas as pd
from myutils.dataset import load_and_split_data, ActivityDataset
from myutils.build_graph import build_activity_graph
from myutils.config_loader import load_config

# Load configuration
config = load_config(path = "configs/BPIC2012.yaml")
device = config['device']

# Load data
df = pd.read_csv(config['data']['path'])
# Handle mixed timestamp formats
try:
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
except ValueError:
    # If ISO8601 fails, try mixed format inference
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')

data_path = config['data']['path'].lower()
if 'helpdesk' in data_path:
    source = 'helpdesk'
elif 'bpic2020' in data_path:
    source = 'bpic2020'
elif 'bpic2017' in data_path:
    source = 'bpic2017'
elif 'bpic2012' in data_path:
    source = 'bpic2012'
elif 'sepsis' in data_path:
    source = 'sepsis'
else:
    source = 'default'

# Data splitting
datasets = load_and_split_data(df, window_size=config['data']['window_size'])
config['model']['num_labels'] = len(datasets['act_to_idx'])  # Set number of labels

# Build graph
graph_data = build_activity_graph(df, datasets['act_to_idx'],config=config).to(device)

# Text preprocessing
text_processor = TextProcessor(source=source)
act_to_text = text_processor.clean_activity_names(list(datasets['act_to_idx'].keys()))

# DataLoader
train_set = datasets['train']
train_loader = DataLoader(train_set, batch_size=config['data']['batch_size'], shuffle=True, collate_fn=collate_fn)

# Initialize GNN model
gnn = TimeAwareGAT(config=config).to(device)

# Initialize LLM (base model + classification head)
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
llm_backbone = AutoModel.from_pretrained(config['model']['model_name'])

# Get dimension configurations
gnn_dim = config['model']['gnn_embed_dim']
llm_embed_dim = llm_backbone.config.hidden_size
num_labels = config['model']['num_labels']

# Fusion + classification model
llm = FusionLLMClassifier(
    llm_model=llm_backbone,
    gnn_emb_dim=gnn_dim,
    llm_embed_dim=llm_embed_dim,
    num_labels=num_labels,
    dropout=0.3  # Add dropout
).to(device)

# Optimizer
trainable_params = [
    {'params': gnn.parameters(), 'lr': float(config['training']['gnn_learning_rate'])},
    {'params': llm.parameters(), 'lr': float(config['training']['llm_learning_rate'])}
]
optimizer = torch.optim.Adam(trainable_params, weight_decay=1e-5)

# TensorBoard logging setup
exp_id = 1
log_base = config['logging']['log_base']
while os.path.exists(f"{log_base}_{exp_id}"):
    exp_id += 1
log_dir = f"{log_base}_{exp_id}"
writer = SummaryWriter(log_dir=log_dir)
global_step = 0

# Create complete activity mapping, using only label activities
idx_to_act_all = {}
for act, idx in datasets['act_to_idx'].items():
    idx_to_act_all[idx] = act

for epoch in range(config['training']['num_epochs']): 
    gnn.train()
    llm.train()

    total_loss = 0
    total_acc = 0
    total_batches = 0
    sample_logged = False

    for batch_idx, (seqs, labels, timestamps) in enumerate(train_loader):
        seqs, labels = seqs.to(device), labels.to(device)

        # GNN embedding
        gnn_emb = gnn(graph_data)  # shape: [num_nodes, gnn_dim]

        # Construct text input
        seq_texts = []
        for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
            acts = [idx_to_act_all.get(i, f"Unknown_Activity_{i}") for i in seq]
            ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
            sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
            seq_texts.append(sentence)

        # Tokenizer encoding into token ids
        inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

        input_ids, attention_mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

        # Get token embeddings
        with torch.no_grad():
            token_embs = llm.llm.embeddings(input_ids)  # [bs, seq_len, emb_dim]

        # Average pooling for GNN structure embeddings
        batch_gnn_emb = []
        for seq in seqs:
            act_embs = gnn_emb[seq]  # [seq_len, gnn_dim]
            mean_emb = act_embs.mean(dim=0)  # [gnn_dim]
            batch_gnn_emb.append(mean_emb)
        batch_gnn_emb = torch.stack(batch_gnn_emb, dim=0)  # [bs, gnn_dim]

        # Map to the same dimension and insert as [CLS] token
        gnn_as_cls = llm.project_gnn(batch_gnn_emb).unsqueeze(1)  # [bs, 1, emb_dim]
        fused_embeds = torch.cat([gnn_as_cls, token_embs[:, 1:, :]], dim=1)  # Replace CLS

        # Pass into Transformer model (with mask)
        outputs = llm.llm(inputs_embeds=fused_embeds, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0]  # Take the first token output as sentence vector
        logits = llm.classifier(cls_output)
        loss = F.cross_entropy(logits, labels)
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group['params']], max_norm=1.0
        )
        optimizer.step()
        total_loss += loss.item()
        total_acc += acc
        total_batches += 1

        writer.add_scalar('Loss/iteration', loss.item(), global_step)
        writer.add_scalar('Acc/iteration', acc, global_step)
        global_step += 1

    avg_loss = total_loss / total_batches
    avg_acc = total_acc / total_batches
    writer.add_scalar('Loss/train', avg_loss, epoch)
    writer.add_scalar('Acc/train', avg_acc, epoch)
    print(f"Epoch {epoch+1}/{config['training']['num_epochs']} Loss: {avg_loss:.4f} Acc: {avg_acc:.4f}")

    # Add validation set evaluation
    gnn.eval()
    llm.eval()
    val_loss = 0
    val_acc = 0
    val_batches = 0
    
    # Create validation set DataLoader
    val_loader = DataLoader(datasets['val'], batch_size=config['data']['batch_size'], 
                           shuffle=False, collate_fn=collate_fn)
    
    val_preds = []
    val_true = []
    with torch.no_grad():  # Turn off gradient computation
        for batch_idx, (seqs, labels, timestamps) in enumerate(val_loader):
            seqs, labels = seqs.to(device), labels.to(device)
            
            # GNN embedding
            gnn_emb = gnn(graph_data)
            
            # Construct text input
            seq_texts = []
            for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
                acts = [idx_to_act_all.get(i, f"Unknown_Activity_{i}") for i in seq]
                ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
                sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
                seq_texts.append(sentence)

            # Tokenizer encoding into token ids
            inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

            input_ids, attention_mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

            # Get token embeddings
            with torch.no_grad():
                token_embs = llm.llm.embeddings(input_ids)  # [bs, seq_len, emb_dim]

            # Average pooling for GNN structure embeddings
            batch_gnn_emb = []
            for seq in seqs:
                act_embs = gnn_emb[seq]  # [seq_len, gnn_dim]
                mean_emb = act_embs.mean(dim=0)  # [gnn_dim]
                batch_gnn_emb.append(mean_emb)
            batch_gnn_emb = torch.stack(batch_gnn_emb, dim=0)  # [bs, gnn_dim]

            # Map to the same dimension and insert as [CLS] token
            gnn_as_cls = llm.project_gnn(batch_gnn_emb).unsqueeze(1)  # [bs, 1, emb_dim]
            fused_embeds = torch.cat([gnn_as_cls, token_embs[:, 1:, :]], dim=1)  # Replace CLS

            # Pass into Transformer model (with mask)
            outputs = llm.llm(inputs_embeds=fused_embeds, attention_mask=attention_mask)
            cls_output = outputs.last_hidden_state[:, 0]  # Take the first token output as sentence vector
            logits = llm.classifier(cls_output)
            loss = F.cross_entropy(logits, labels)
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()
            
            val_loss += loss.item()
            val_acc += acc
            val_batches += 1

            val_preds.extend(preds.cpu().numpy())
            val_true.extend(labels.cpu().numpy())
    
    # Calculate average values
    avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
    avg_val_acc = val_acc / val_batches if val_batches > 0 else 0
    
    # Log to TensorBoard
    writer.add_scalar('Loss/val', avg_val_loss, epoch)
    writer.add_scalar('Acc/val', avg_val_acc, epoch)
    print(f"Validation Loss: {avg_val_loss:.4f} Acc: {avg_val_acc:.4f}")
    
    # Calculate multiple metrics
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    val_f1 = f1_score(val_true, val_preds, average='weighted', zero_division=0)
    val_precision = precision_score(val_true, val_preds, average='weighted', zero_division=0)
    val_recall = recall_score(val_true, val_preds, average='weighted', zero_division=0)

    # Use F1 score instead of accuracy to select model
    if 'best_val_f1' not in locals():
        best_val_f1 = 0.0
        
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        print(f"Saving best model, validation F1 score: {best_val_f1:.4f}")
        torch.save({
            'gnn_state_dict': gnn.state_dict(),
            'llm_state_dict': llm.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'val_f1': best_val_f1,
        }, os.path.join(log_dir, "best_model.pt"))

writer.close()

print("Training finished!")
print("\n" + "="*50)
print("Starting Test Set Evaluation...")
print("="*50)

# Test set evaluation
test_set = datasets['test']
test_loader = DataLoader(test_set, batch_size=config['data']['batch_size'], shuffle=False, collate_fn=collate_fn)

# Load the best model for testing
best_model_path = os.path.join(log_dir, "best_model.pt")
if os.path.exists(best_model_path):
    print(f"Loading best model from: {best_model_path}")
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    gnn.load_state_dict(checkpoint['gnn_state_dict'], strict=False)
    llm.load_state_dict(checkpoint['llm_state_dict'], strict=False)
    print(f"Best model epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(f"Best validation F1 score: {checkpoint.get('val_f1', 'Unknown'):.4f}")
else:
    print("No best model found, using current model weights")

# Set models to evaluation mode
gnn.eval()
llm.eval()
test_loss = 0
test_acc = 0
test_batches = 0
test_preds = []
test_true = []

with torch.no_grad():
    for batch_idx, (seqs, labels, timestamps) in enumerate(test_loader):
        seqs, labels = seqs.to(device), labels.to(device)

        # GNN embedding
        gnn_emb = gnn(graph_data)

        # Construct text input
        seq_texts = []
        for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
            acts = [idx_to_act_all.get(i, f"Unknown_Activity_{i}") for i in seq]
            ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
            sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
            seq_texts.append(sentence)

        # Tokenizer encoding into token ids
        inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

        input_ids, attention_mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

        # Get token embeddings
        token_embs = llm.llm.embeddings(input_ids)  # [bs, seq_len, emb_dim]

        # Average pooling for GNN structure embeddings
        batch_gnn_emb = []
        for seq in seqs:
            act_embs = gnn_emb[seq]  # [seq_len, gnn_dim]
            mean_emb = act_embs.mean(dim=0)  # [gnn_dim]
            batch_gnn_emb.append(mean_emb)
        batch_gnn_emb = torch.stack(batch_gnn_emb, dim=0)  # [bs, gnn_dim]

        # Map to the same dimension and insert as [CLS] token
        gnn_as_cls = llm.project_gnn(batch_gnn_emb).unsqueeze(1)  # [bs, 1, emb_dim]
        fused_embeds = torch.cat([gnn_as_cls, token_embs[:, 1:, :]], dim=1)  # Replace CLS

        # Pass into Transformer model (with mask)
        outputs = llm.llm(inputs_embeds=fused_embeds, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0]  # Take the first token output as sentence vector
        logits = llm.classifier(cls_output)
        loss = F.cross_entropy(logits, labels)
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        test_loss += loss.item()
        test_acc += acc
        test_batches += 1

        test_preds.extend(preds.cpu().numpy())
        test_true.extend(labels.cpu().numpy())

# Calculate test metrics
avg_test_loss = test_loss / test_batches if test_batches > 0 else 0
avg_test_acc = test_acc / test_batches if test_batches > 0 else 0

print(f"\n=== Test Results ===")
print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {avg_test_acc:.4f}")

# Calculate comprehensive metrics
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import numpy as np

test_f1 = f1_score(test_true, test_preds, average='weighted', zero_division=0)
test_precision = precision_score(test_true, test_preds, average='weighted', zero_division=0)
test_recall = recall_score(test_true, test_preds, average='weighted', zero_division=0)

print(f"Test F1: {test_f1:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")

# Performance evaluation
if test_f1 > 0.8:
    print("🏆 Excellent test performance!")
elif test_f1 > 0.7:
    print("✅ Good test performance")
elif test_f1 > 0.6:
    print("⚠️ Acceptable performance, but room for improvement")
else:
    print("❌ Poor performance, needs further optimization")

# Detailed classification report
print(f"\n=== Detailed Classification Report ===")
labels_in_test = np.unique(test_true)
print(f"Number of labels in test set: {len(labels_in_test)} / {len(idx_to_act_all)}")

target_names = [idx_to_act_all[i] for i in labels_in_test]
print(classification_report(test_true, test_preds, labels=labels_in_test, 
                          target_names=target_names, digits=4, zero_division=0))

# Check prediction distribution
unique_pred = np.unique(test_preds)
missing_in_pred = set(labels_in_test) - set(unique_pred)
if missing_in_pred:
    print(f"\n⚠️ Labels never predicted by model: {missing_in_pred}")
    missing_labels = [idx_to_act_all[i] for i in missing_in_pred]
    print(f"Corresponding label names: {missing_labels}")

# Save test results
test_results = {
    'test_loss': avg_test_loss,
    'test_accuracy': avg_test_acc,
    'test_f1': test_f1,
    'test_precision': test_precision,
    'test_recall': test_recall,
    'predictions': test_preds,
    'true_labels': test_true,
    'label_mapping': idx_to_act_all
}

results_path = os.path.join(log_dir, "test_results.pt")
torch.save(test_results, results_path)
print(f"\nTest results saved to: {results_path}")

print("\nEvaluation completed!")
print("="*50)

# global_step = 0
# for epoch in range(config['training']['num_epochs']):
#     gnn.train()
#     fusion.train()
#     llm.model.train()

#     total_loss = 0
#     total_acc = 0
#     total_batches = 0

#     sample_logged = False  # 每个 epoch 只记录一次样例预测

#     for batch_idx, (seqs, labels, timestamps) in enumerate(train_loader):
#         seqs, labels = seqs.to(device), labels.to(device)

#         # GNN embedding
#         gnn_emb = gnn(graph_data)


#         # 构造文本输入（带时间）
#         seq_texts = []
#         for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
#             acts = [list(datasets['act_to_idx'].keys())[i] for i in seq]
#             # 保证时间戳是 datetime 类型
#             ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
#             sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
#             seq_texts.append(sentence)

#         # 文本 Embedding
#         text_embeddings = text_processor.encode_texts(seq_texts).to(device)

#         batch_gnn_emb = []
#         for seq in seqs:
#             act_embs = gnn_emb[seq]  # [seq_len, gnn_hidden_dim]
#             act_emb_mean = act_embs.mean(dim=0)  # [gnn_hidden_dim]，简单平均，可改为 attention
#             batch_gnn_emb.append(act_emb_mean)
#         batch_gnn_emb = torch.stack(batch_gnn_emb, dim=0)  # [batch_size, gnn_hidden_dim]

#         # 再融合
#         fused_emb = fusion(batch_gnn_emb, text_embeddings)  # [batch_size, fusion_dim]

#         # LLM 前向传播
#         loss, acc = llm.forward(fused_emb, labels, act_to_idx=datasets['act_to_idx'])

#         if torch.isnan(loss) or torch.isinf(loss):
#             print("Abnormal loss detected!")
#             continue

#         optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(
#             [p for group in optimizer.param_groups for p in group['params']], max_norm=1.0
#         )
#         optimizer.step()

#         total_loss += loss.item()
#         total_acc += acc
#         total_batches += 1

#         # TensorBoard 日志
#         writer.add_scalar('Loss/iteration', loss.item(), global_step)
#         writer.add_scalar('Acc/iteration', acc, global_step)
#         global_step += 1

#         # 样例预测展示（每个 epoch 只展示一次）
#         if not sample_logged:
#             with torch.no_grad():
#                 idx_to_act = {v: k for k, v in datasets['act_to_idx'].items()}
#                 sample_texts = []
#                 for seq, ts_list in zip(seqs[:5].cpu().tolist(), timestamps[:5]):
#                     acts = [list(datasets['act_to_idx'].keys())[i] for i in seq]
#                     ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
#                     sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
#                     sample_texts.append(sentence)

#                 sample_text_emb = text_processor.encode_texts(sample_texts).to(device)
#                 sample_gnn_emb = gnn(graph_data, seqs[:5].to(device))
#                 sample_fused = fusion(sample_gnn_emb, sample_text_emb)

#                 preds = llm.predict(
#                     fused_embeddings=sample_fused,
#                     sequences=None,
#                     act_to_text=act_to_text,
#                     act_to_idx=datasets['act_to_idx']
#                 )
#                 labels_text = [act_to_text[idx_to_act[l.item()]] for l in labels[:5]]
#                 tb_text = "\n---\n".join([f"Prediction: {p}\nLabel: {l}" for p, l in zip(preds, labels_text)])
#                 writer.add_text("Prediction_vs_Label", tb_text, epoch)

#             sample_logged = True

#     # Epoch 级别日志
#     avg_loss = total_loss / total_batches
#     avg_acc = total_acc / total_batches
#     writer.add_scalar('Loss/train', avg_loss, epoch)
#     writer.add_scalar('Acc/train', avg_acc, epoch)

#     print(f"Epoch {epoch+1}/{config['training']['num_epochs']} Loss: {avg_loss:.4f} Acc: {avg_acc:.4f}")

#     gc.collect()
#     torch.cuda.empty_cache()

# writer.close()
# print("Training finished!")