import torch
from torch.utils.data import DataLoader
from myutils.dataset import collate_fn
from myutils.text_processing import TextProcessor
from models.gnn_encoder import TimeAwareGAT
from models.llm_predictor import FusionLLMClassifier
import torch.nn.functional as F
from datetime import datetime
import os
import pandas as pd
from myutils.dataset import load_and_split_data
from myutils.build_graph import build_activity_graph
from myutils.config_loader import load_config
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import numpy as np

# Load configuration
config = load_config(path="configs/helpdesk.yaml")
device = config['device']

# Load data
df = pd.read_csv(config['data']['path'])
df['timestamp'] = pd.to_datetime(df['timestamp'])

data_path = config['data']['path'].lower()
if 'helpdesk' in data_path:
    source = 'helpdesk'
elif 'bpic2020' in data_path:
    source = 'bpic2020'
elif 'bpic2017' in data_path:
    source = 'bpic2017'
elif 'sepsis' in data_path:
    source = 'sepsis'
else:
    source = 'default'

# Data splitting
datasets = load_and_split_data(df, window_size=config['data']['window_size'])
config['model']['num_labels'] = len(datasets['act_to_idx'])  # Set num_labels

# Build graph
graph_data = build_activity_graph(df, datasets['act_to_idx'], config=config).to(device)

# Text preprocessing
text_processor = TextProcessor(source=source)
act_to_text = text_processor.clean_activity_names(list(datasets['act_to_idx'].keys()))

# DataLoader
test_set = datasets['test']
test_loader = DataLoader(test_set, batch_size=config['data']['batch_size'], shuffle=False, collate_fn=collate_fn)

# Initialize model
gnn = TimeAwareGAT(config=config).to(device)
tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
llm_backbone = AutoModel.from_pretrained(config['model']['model_name'])

gnn_dim = config['model']['gnn_embed_dim']
llm_embed_dim = llm_backbone.config.hidden_size
num_labels = config['model']['num_labels']

llm = FusionLLMClassifier(
    llm_model=llm_backbone,
    gnn_emb_dim=gnn_dim,
    llm_embed_dim=llm_embed_dim,
    num_labels=num_labels
    #dropout=0.3 
).to(device)
# Load the best model
checkpoint_path = r"logs/experiment_helpdesk_WS4_1/best_model.pt"
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
gnn.load_state_dict(checkpoint['gnn_state_dict'], strict=False)
llm.load_state_dict(checkpoint['llm_state_dict'], strict=False)

print("Model weights loaded successfully.")
print(f"Epoch of the loaded model: {checkpoint.get('epoch', 'Unknown')}")
print(f"Best validation F1 score: {checkpoint.get('val_f1', 'Unknown'):.4f}")

# 【关键修改】使用与训练一致的活动映射
idx_to_act_all = {}
for act, idx in datasets['act_to_idx'].items():
    idx_to_act_all[idx] = act

print(f"标签空间大小: {len(idx_to_act_all)}")

# 评估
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

        # 文本输入构建
        seq_texts = []
        for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
            acts = [idx_to_act_all.get(i, f"Unknown_Activity_{i}") for i in seq]
            ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
            sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
            seq_texts.append(sentence)

        # tokenizer编码成token ids
        inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # 获取token embedding
        token_embs = llm.llm.embeddings(input_ids)  # [bs, seq_len, emb_dim]

        # GNN结构embedding平均池化
        batch_gnn_emb = []
        for seq in seqs:
            act_embs = gnn_emb[seq]  # [seq_len, gnn_dim]
            mean_emb = act_embs.mean(dim=0)  # [gnn_dim]
            batch_gnn_emb.append(mean_emb)
        batch_gnn_emb = torch.stack(batch_gnn_emb, dim=0)  # [bs, gnn_dim]

        # 映射为相同维度并作为[CLS] token插入
        gnn_as_cls = llm.project_gnn(batch_gnn_emb).unsqueeze(1)  # [bs, 1, emb_dim]
        fused_embeds = torch.cat([gnn_as_cls, token_embs[:, 1:, :]], dim=1)  # 替换CLS

        # 传入Transformer模型（带mask）
        outputs = llm.llm(inputs_embeds=fused_embeds, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0]  # 取第一个 token 输出作为句子向量
        logits = llm.classifier(cls_output)
        loss = F.cross_entropy(logits, labels)
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        test_loss += loss.item()
        test_acc += acc
        test_batches += 1

        test_preds.extend(preds.cpu().numpy())
        test_true.extend(labels.cpu().numpy())

# 计算平均值
avg_test_loss = test_loss / test_batches if test_batches > 0 else 0
avg_test_acc = test_acc / test_batches if test_batches > 0 else 0

print(f"\n=== 测试结果 ===")
print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {avg_test_acc:.4f}")

# 计算多种指标（添加 zero_division 参数）
test_f1 = f1_score(test_true, test_preds, average='weighted', zero_division=0)
test_precision = precision_score(test_true, test_preds, average='weighted', zero_division=0)
test_recall = recall_score(test_true, test_preds, average='weighted', zero_division=0)

print(f"Test F1: {test_f1:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")

# F1分数评价
if test_f1 > 0.8:
    print("🏆 优秀的测试性能！")
elif test_f1 > 0.7:
    print("✅ 良好的测试性能")
elif test_f1 > 0.6:
    print("⚠️  可接受的性能，但还有改进空间")
else:
    print("❌ 性能较差，需要进一步优化")

# 详细分类报告
print(f"\n=== 详细分类报告 ===")
labels_in_test = np.unique(test_true)
print(f"测试集中出现的标签数量: {len(labels_in_test)} / {len(idx_to_act_all)}")

target_names = [idx_to_act_all[i] for i in labels_in_test]
print(classification_report(test_true, test_preds, labels=labels_in_test, 
                          target_names=target_names, digits=4, zero_division=0))

# 检查预测分布
unique_pred = np.unique(test_preds)
missing_in_pred = set(labels_in_test) - set(unique_pred)
if missing_in_pred:
    print(f"\n⚠️  模型从未预测的标签索引: {missing_in_pred}")
    missing_labels = [idx_to_act_all[i] for i in missing_in_pred]
    print(f"对应的标签名称: {missing_labels}")
