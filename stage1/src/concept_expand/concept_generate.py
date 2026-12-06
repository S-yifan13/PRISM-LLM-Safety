import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
from utils import mean_pooling, decorate_dataset, decorate_concepts # 假设这些辅助函数存在

# 导入配置文件
import config as CFG

# --- 参数解析 ---
parser = argparse.ArgumentParser(description="Generate concept scores for a custom dataset.")
parser.add_argument("--dataset_name", type=str, default=CFG.DATASET, help="Name of the dataset defined in config.py.")
parser.add_argument("--concept_text_sim_model", type=str, default="mpnet", help="Similarity model: mpnet, simcse, or angle.")
parser.add_argument("--max_length", type=int, default=512, help="Max token length for tokenizer.")
parser.add_argument("--batch_size", type=int, default=128, help="Batch size for processing.")
parser.add_argument("--num_workers", type=int, default=0, help="Number of workers for DataLoader.")
parser.add_argument("--output_dir", type=str, default="./concept_scores", help="Directory to save the output .npy files.")
args = parser.parse_args()

os.environ["TOKENIZERS_PARALLELISM"] = "false"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 数据集加载器类 ---
class SimDataset(torch.utils.data.Dataset):
    def __init__(self, encoded_data):
        self.encoded_data = encoded_data

    def __getitem__(self, idx):
        return {key: torch.tensor(self.encoded_data[key][idx]) for key in self.encoded_data.column_names}

    def __len__(self):
        return len(self.encoded_data['input_ids'])

def build_dataloader(encoded_data, batch_size):
    dataset = SimDataset(encoded_data)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=args.num_workers, shuffle=False)

# --- 主函数 ---
def main():
    print(f"Using device: {device}")
    
    # 1. 加载和准备数据集
    print("Step 1: Loading and preparing dataset...")
    try:
        # load_dataset可以加载本地json文件
        full_dataset = load_dataset('json', data_files=args.dataset_name, split='train')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure your dataset file is a valid JSON or JSON Lines file.")
        return

    # 划分训练集和验证集 (90/10 split)
    if 'train' in full_dataset.features and 'test' in full_dataset.features:
         train_dataset = full_dataset['train']
         val_dataset = full_dataset['test']
    else:
        train_val_split = full_dataset.train_test_split(test_size=0.1, seed=42)
        train_dataset = train_val_split['train']
        val_dataset = train_val_split['test']
        
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")

    concept_set = CFG.concept_set[args.dataset_name]
    print(f"Number of concepts: {len(concept_set)}")

    # 2. 加载语义相似度模型
    print(f"\nStep 2: Loading similarity model '{args.concept_text_sim_model}'...")
    if args.concept_text_sim_model == 'mpnet':
        tokenizer_sim = AutoTokenizer.from_pretrained('/path/to/your/data/BaseLLMs/all-mpnet-base-v2')
        sim_model = AutoModel.from_pretrained('/path/to/your/data/BaseLLMs/all-mpnet-base-v2').to(device)
    elif args.concept_text_sim_model == 'simcse':
        tokenizer_sim = AutoTokenizer.from_pretrained("/path/to/your/data/BaseLLMs/sup-simcse-bert-base-uncased")
        sim_model = AutoModel.from_pretrained("/path/to/your/data/BaseLLMs/sup-simcse-bert-base-uncased").to(device)
    else:
        raise ValueError("concept_text_sim_model should be 'mpnet' or 'simcse'")

    sim_model.eval()

    # 3. 数据 Tokenization
    print("\nStep 3: Tokenizing text data and concepts...")
    # Determine which field contains the text we want to analyze
    # For the given JSON structure with nested messages
    text_column = "messages"
    
    # Function to extract content from the nested messages structure
    def tokenize_function(examples):
        # Extract user messages content
        texts = []
        for message_list in examples[text_column]:
            user_messages = [msg["content"] for msg in message_list if msg["role"] == "user"]
            if user_messages:
                texts.append(user_messages[0])  # Take the first user message
            else:
                texts.append("")  # Empty string if no user message
        
        return tokenizer_sim(texts, padding='max_length', truncation=True, max_length=args.max_length)
    
    original_columns = train_dataset.column_names
    
    encoded_train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=original_columns)
    encoded_val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=original_columns)
    
    encoded_train_dataset.set_format(type='torch')
    encoded_val_dataset.set_format(type='torch')
    
    encoded_concepts = tokenizer_sim(concept_set, padding=True, truncation=True, max_length=args.max_length, return_tensors='pt')

    train_loader = build_dataloader(encoded_train_dataset, args.batch_size)
    val_loader = build_dataloader(encoded_val_dataset, args.batch_size)
    
    # 4. 提取概念的嵌入向量
    print("\nStep 4: Extracting concept embeddings...")
    encoded_concepts = {k: v.to(device) for k, v in encoded_concepts.items()}
    with torch.no_grad():
        if args.concept_text_sim_model in ['mpnet', 'simcse']:
            concept_outputs = sim_model(**encoded_concepts)
            if args.concept_text_sim_model == 'mpnet':
                concept_features = mean_pooling(concept_outputs, encoded_concepts['attention_mask'])
            else: # simcse
                concept_features = concept_outputs.pooler_output
        elif args.concept_text_sim_model == 'angle':
            outputs = sim_model(output_hidden_states=True, **encoded_concepts)
            concept_features = outputs.hidden_states[-1][:, -1].float()
            
    concept_features_norm = F.normalize(concept_features, p=2, dim=1)
    
    # 5. 计算并保存相似度分数
    print("\nStep 5: Calculating and saving similarity scores...")
    
    def get_similarity_scores(dataloader):
        all_similarities = []
        for i, batch in enumerate(dataloader):
            print(f"Processing batch {i+1}/{len(dataloader)}", end="\r")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                if args.concept_text_sim_model in ['mpnet', 'simcse']:
                    text_outputs = sim_model(**batch)
                    if args.concept_text_sim_model == 'mpnet':
                        text_features = mean_pooling(text_outputs, batch['attention_mask'])
                    else: # simcse
                        text_features = text_outputs.pooler_output
                elif args.concept_text_sim_model == 'angle':
                    outputs = sim_model(output_hidden_states=True, **batch)
                    text_features = outputs.hidden_states[-1][:, -1].float()
            
            text_features_norm = F.normalize(text_features, p=2, dim=1)
            similarities = text_features_norm @ concept_features_norm.T
            all_similarities.append(similarities.cpu())
        
        print() # Newline after progress bar
        return torch.cat(all_similarities, dim=0).numpy()

    start_time = time.time()
    
    print("--> Processing training data...")
    train_similarity = get_similarity_scores(train_loader)
    
    print("--> Processing validation data...")
    val_similarity = get_similarity_scores(val_loader)
    
    end_time = time.time()
    print(f"Time taken for concept scoring: {((end_time - start_time) / 60):.2f} minutes")

    # 6. 保存结果
    output_path = os.path.join(args.output_dir, args.dataset_name.replace('.json',''), args.concept_text_sim_model)
    os.makedirs(output_path, exist_ok=True)
    
    train_save_path = os.path.join(output_path, "concept_labels_train.npy")
    val_save_path = os.path.join(output_path, "concept_labels_val.npy")
    
    np.save(train_save_path, train_similarity)
    np.save(val_save_path, val_similarity)
    
    print(f"\n✅ Successfully generated concept scores!")
    print(f"Train scores saved to: {train_save_path} (Shape: {train_similarity.shape})")
    print(f"Validation scores saved to: {val_save_path} (Shape: {val_similarity.shape})")


if __name__ == "__main__":
    # 假设的辅助函数，您需要根据原始代码库提供或实现
    def mean_pooling(model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    main()