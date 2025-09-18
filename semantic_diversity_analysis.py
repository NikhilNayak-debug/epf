#!/usr/bin/env python3
"""
Semantic Diversity Analysis using Sem-Ent (Semantic Entropy) Metric
Compares EPF vs PF using multiple sentence embedding models.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU usage
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# Ensure PyTorch uses CPU
torch.set_default_device('cpu')

def load_embedding_models():
    """Load the 3 sentence transformer models on CPU."""
    models = {}
    model_names = [
        'all-mpnet-base-v2',
        'BAAI/bge-large-en-v1.5', 
        'BAAI/bge-m3'
    ]
    
    for model_name in model_names:
        print(f"Loading {model_name}...")
        # Force CPU usage to avoid GPU memory issues
        models[model_name] = SentenceTransformer(model_name, device='cpu')
    
    return models

def compute_sem_ent(responses, model, temperature=0.1):
    """
    Compute Sem-Ent score for a set of 6 responses using the specified model.
    
    Args:
        responses: List of 6 response strings
        model: SentenceTransformer model
        temperature: Temperature parameter for softmax (τ)
    
    Returns:
        Sem-Ent score (float between 0 and 1)
    """
    if len(responses) != 6:
        raise ValueError(f"Expected 6 responses, got {len(responses)}")
    
    # Step 1: Embed whole responses and normalize
    embeddings = model.encode(responses, normalize_embeddings=True)
    embeddings = torch.tensor(embeddings)
    
    # Step 2: Cosine similarity matrix with diagonal set to -inf
    similarity_matrix = torch.matmul(embeddings, embeddings.T)
    similarity_matrix.fill_diagonal_(-float('inf'))
    
    # Step 3: Row-wise softmax with temperature
    prob_distributions = torch.softmax(similarity_matrix / temperature, dim=1)
    
    # Step 4: Aggregate neighborhood distribution
    # Average across all 6 rows to get overall distribution
    p_bar = prob_distributions.mean(dim=0)
    
    # Step 5: Compute normalized entropy
    # The diagonal entries should be 0 after softmax with -inf, so we can use all entries
    # But let's be safe and filter very small values
    p_bar_clean = p_bar[p_bar > 1e-10]
    
    if len(p_bar_clean) == 0:
        return 0.0
    
    # Renormalize to ensure it sums to 1
    p_bar_clean = p_bar_clean / p_bar_clean.sum()
    
    # Shannon entropy
    h_sem = -torch.sum(p_bar_clean * torch.log(p_bar_clean + 1e-10)).item()
    
    # Normalize by log(5) since we have 5 neighbors for each response
    # But if we have 6 effective entries, normalize by log(6)
    max_entropy = np.log(len(p_bar_clean))
    sem_ent = h_sem / max_entropy if max_entropy > 0 else 0.0
    
    # Clamp to [0, 1] range
    sem_ent = max(0.0, min(1.0, sem_ent))
    
    return sem_ent

def analyze_semantic_diversity(data, method_name, models):
    """Analyze semantic diversity for a dataset using all models."""
    # Group responses by unique_id
    grouped = defaultdict(list)
    for entry in data:
        grouped[entry['unique_id']].append(entry['response'])
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n--- {method_name} Analysis with {model_name} ---")
        question_scores = []
        
        for unique_id, responses in grouped.items():
            if len(responses) != 6:
                print(f"Warning: Question {unique_id} has {len(responses)} responses, expected 6")
                continue
            
            # Compute Sem-Ent for this question
            sem_ent_score = compute_sem_ent(responses, model)
            question_scores.append(sem_ent_score)
            
            print(f"Question {unique_id}: {sem_ent_score:.4f}")
        
        # Average across all questions
        avg_score = np.mean(question_scores)
        results[model_name] = avg_score
        
        print(f"\n{method_name} - {model_name} Average Sem-Ent: {avg_score:.4f}")
    
    return results

def main():
    print("=== Semantic Diversity Analysis with Sem-Ent Metric ===")
    print("Loading datasets...")
    
    # Load data
    with open('/workspace/epf/dct_epf.json', 'r') as f:
        epf_data = json.load(f)
    
    with open('/workspace/epf/dct_pf.json', 'r') as f:
        pf_data = json.load(f)
    
    print(f"Loaded {len(epf_data)} EPF entries and {len(pf_data)} PF entries")
    
    # Load embedding models
    print("\nLoading embedding models...")
    models = load_embedding_models()
    
    # Analyze EPF
    print("\n" + "="*60)
    print("ENTROPIC PARTICLE FILTERING (EPF) ANALYSIS")
    print("="*60)
    epf_results = analyze_semantic_diversity(epf_data, "EPF", models)
    
    # Analyze PF
    print("\n" + "="*60)
    print("STANDARD PARTICLE FILTERING (PF) ANALYSIS")
    print("="*60)
    pf_results = analyze_semantic_diversity(pf_data, "PF", models)
    
    # Final summary
    print("\n" + "="*60)
    print("FINAL RESULTS: 6 NUMBERS")
    print("="*60)
    print("(Higher Sem-Ent = More Semantic Diversity)")
    print()
    
    model_names = ['all-mpnet-base-v2', 'BAAI/bge-large-en-v1.5', 'BAAI/bge-m3']
    
    for model_name in model_names:
        epf_score = epf_results[model_name]
        pf_score = pf_results[model_name]
        
        print(f"{model_name}:")
        print(f"  EPF Sem-Ent: {epf_score:.4f}")
        print(f"  PF Sem-Ent:  {pf_score:.4f}")
        
        if epf_score > pf_score:
            improvement = ((epf_score - pf_score) / pf_score) * 100
            print(f"  → EPF is {improvement:.2f}% more diverse")
        else:
            decline = ((pf_score - epf_score) / epf_score) * 100
            print(f"  → PF is {decline:.2f}% more diverse")
        print()
    
    # Overall comparison
    print("OVERALL COMPARISON:")
    avg_epf = np.mean(list(epf_results.values()))
    avg_pf = np.mean(list(pf_results.values()))
    
    print(f"Average EPF Sem-Ent across models: {avg_epf:.4f}")
    print(f"Average PF Sem-Ent across models:  {avg_pf:.4f}")
    
    if avg_epf > avg_pf:
        overall_improvement = ((avg_epf - avg_pf) / avg_pf) * 100
        print(f"EPF shows {overall_improvement:.2f}% better semantic diversity overall")
    else:
        overall_decline = ((avg_pf - avg_epf) / avg_epf) * 100
        print(f"PF shows {overall_decline:.2f}% better semantic diversity overall")

if __name__ == "__main__":
    main()