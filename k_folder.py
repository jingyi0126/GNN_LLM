import torch
from torch.utils.data import DataLoader, Subset
import numpy as np
import os
from sklearn.model_selection import KFold


from train_predict import *  # 导入训练代码中的函数和类

# 加载配置和数据
config = load_config(path="configs/BPIC2020.yaml")
device = config['device']

# 载入数据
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

# 数据划分
datasets = load_and_split_data(df, window_size=config['data']['window_size'])
config['model']['num_labels'] = len(datasets['act_to_idx'])  # set num_labels

# 构图
graph_data = build_activity_graph(df, datasets['act_to_idx'],config=config).to(device)

# 文本预处理
text_processor = TextProcessor(source=source)
act_to_text = text_processor.clean_activity_names(list(datasets['act_to_idx'].keys()))


# K折交叉验证
k_folds = 5  # 设置折数
kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

# 合并训练集和验证集
all_train_data = datasets['train'] + datasets['val']  # 假设你的数据集是列表格式
# 如果是Dataset对象，可能需要特殊处理

# 保存所有折的结果
fold_results = []

# 执行K折交叉验证
for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(len(all_train_data)))):
    print(f"开始第 {fold+1}/{k_folds} 折训练...")
    
    # 创建当前折的训练集和验证集
    train_subset = Subset(all_train_data, train_idx)
    val_subset = Subset(all_train_data, val_idx)
    
    train_loader = DataLoader(train_subset, batch_size=config['data']['batch_size'], 
                             shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_subset, batch_size=config['data']['batch_size'], 
                           shuffle=False, collate_fn=collate_fn)
    
    # 初始化新模型
    gnn = TimeAwareGAT(config=config).to(device)
    llm_backbone = AutoModel.from_pretrained(config['model']['model_name'])
    llm = FusionLLMClassifier(
        llm_model=llm_backbone,
        gnn_emb_dim=config['model']['gnn_embed_dim'],
        llm_embed_dim=llm_backbone.config.hidden_size,
        num_labels=config['model']['num_labels']
    ).to(device)
    
    # 优化器
    trainable_params = [
        {'params': gnn.parameters(), 'lr': float(config['training']['gnn_learning_rate'])},
        {'params': llm.parameters(), 'lr': float(config['training']['llm_learning_rate'])}
    ]
    optimizer = torch.optim.Adam(trainable_params)
    
    # 设置日志目录
    fold_log_dir = f"{config['logging']['log_base']}_fold{fold+1}"
    writer = SummaryWriter(log_dir=fold_log_dir)
    
    best_val_acc = 0.0
    
    # 训练循环
    for epoch in range(config['training']['num_epochs']):
        # 训练阶段
        gnn.train()
        llm.train()
        
        total_loss = 0
        total_acc = 0
        total_batches = 0
        global_step = 0
        
        for batch_idx, (seqs, labels, timestamps) in enumerate(train_loader):
            seqs, labels = seqs.to(device), labels.to(device)

            # GNN embedding
            gnn_emb = gnn(graph_data)  # shape: [num_nodes, gnn_dim]

            # 文本输入构建
            seq_texts = []
            for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
                acts = [idx_to_act_list[i] for i in seq]
                ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
                sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
                seq_texts.append(sentence)

            # tokenizer编码成token ids
            inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

            input_ids, attention_mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

            # 获取token embedding
            with torch.no_grad():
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

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group['params']], max_norm=1.0
            )
            optimizer.step()
            total_loss += loss.item()
            total_acc += acc
            total_batches += 1

            writer.add_scalar(f'Fold_{fold+1}/Loss/iteration', loss.item(), global_step)
            writer.add_scalar(f'Fold_{fold+1}/Acc/iteration', acc, global_step)
            global_step += 1
            
            # 打印批次进度（每10个批次）
            if batch_idx % 10 == 0:
                print(f"Fold {fold+1}, Epoch {epoch+1}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, Acc: {acc:.4f}")

        # 计算训练集平均损失和准确率
        avg_train_loss = total_loss / total_batches if total_batches > 0 else 0
        avg_train_acc = total_acc / total_batches if total_batches > 0 else 0
        writer.add_scalar(f'Fold_{fold+1}/Loss/train', avg_train_loss, epoch)
        writer.add_scalar(f'Fold_{fold+1}/Acc/train', avg_train_acc, epoch)
        
        print(f"Fold {fold+1}, Epoch {epoch+1}/{config['training']['num_epochs']} - Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f}")
        
        # 验证阶段
        gnn.eval()
        llm.eval()
        val_loss = 0
        val_acc = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch_idx, (seqs, labels, timestamps) in enumerate(val_loader):
                seqs, labels = seqs.to(device), labels.to(device)
                
                # GNN embedding
                gnn_emb = gnn(graph_data)
                
                # 文本输入构建
                seq_texts = []
                for seq, ts_list in zip(seqs.cpu().tolist(), timestamps):
                    acts = [idx_to_act_list[i] for i in seq]
                    ts_list = [pd.Timestamp(t).to_pydatetime() if not isinstance(t, datetime) else t for t in ts_list]
                    sentence = text_processor.sequence_to_sentence_with_time(acts, ts_list, act_to_text)
                    seq_texts.append(sentence)

                # tokenizer编码成token ids
                inputs = tokenizer(seq_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

                input_ids, attention_mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)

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
                
                val_loss += loss.item()
                val_acc += acc
                val_batches += 1
                
            # 计算验证集平均损失和准确率
            avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
            avg_val_acc = val_acc / val_batches if val_batches > 0 else 0
            
            writer.add_scalar(f'Fold_{fold+1}/Loss/val', avg_val_loss, epoch)
            writer.add_scalar(f'Fold_{fold+1}/Acc/val', avg_val_acc, epoch)
            print(f"Fold {fold+1}, Epoch {epoch+1}/{config['training']['num_epochs']} - Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f}")
            
        # 保存最佳模型
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save({
                'gnn_state_dict': gnn.state_dict(),
                'llm_state_dict': llm.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': best_val_acc,
            }, os.path.join(fold_log_dir, "best_model.pt"))
            print(f"Fold {fold+1} - 保存最佳模型，验证准确率: {best_val_acc:.4f}")
    
    # 收集当前折的结果
    fold_results.append({
        'fold': fold+1,
        'best_val_acc': best_val_acc
    })
    
    writer.close()
    
    # 清理内存
    del gnn, llm, optimizer
    torch.cuda.empty_cache()
    
# 评估所有折的平均性能
avg_val_acc = np.mean([res['best_val_acc'] for res in fold_results])
print(f"K折交叉验证结束，平均验证集准确率: {avg_val_acc:.4f}")

# 可选：使用最佳折的模型在测试集上进行最终评估
best_fold = max(fold_results, key=lambda x: x['best_val_acc'])
print(f"最佳模型来自第 {best_fold['fold']} 折，验证准确率: {best_fold['best_val_acc']:.4f}")