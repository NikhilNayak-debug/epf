#!/usr/bin/env python3
"""
L2 Distance-Based Semantic Diversity Analysis
Compares EPF vs PF using L2 distances between embeddings from multiple models.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU usage
import json
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from itertools import combinations
import matplotlib.pyplot as plt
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

def truncate_response_words(response, max_words):
    """Truncate response to first max_words for early exploration analysis."""
    if max_words is None:  # Full response
        return response
    return ' '.join(response.split()[:max_words])

def compute_l2_diversity(responses, model, max_words=None):
    """
    Compute L2 distance-based diversity for a set of 6 responses.

    Args:
        responses: List of 6 response strings
        model: SentenceTransformer model
        max_words: Maximum number of words to use (None for full response)

    Returns:
        Average L2 distance across all pairs (float)
    """
    if len(responses) != 6:
        raise ValueError(f"Expected 6 responses, got {len(responses)}")

    # Truncate all responses to specified word count
    truncated_responses = [truncate_response_words(response, max_words) for response in responses]

    # Embed all truncated responses
    embeddings = model.encode(truncated_responses, normalize_embeddings=False)
    embeddings = torch.tensor(embeddings)

    # Compute all pairwise L2 distances (15 pairs from 6 responses)
    pairwise_distances = []
    for i, j in combinations(range(6), 2):
        l2_distance = torch.norm(embeddings[i] - embeddings[j], p=2).item()
        pairwise_distances.append(l2_distance)

    # Return average L2 distance
    avg_l2_distance = np.mean(pairwise_distances)
    return avg_l2_distance

def analyze_l2_diversity_multitrunc(data, method_name, models, word_limits):
    """Analyze L2-based diversity for multiple truncation levels."""
    # Group responses by unique_id
    grouped = defaultdict(list)
    for entry in data:
        grouped[entry['unique_id']].append(entry['response'])

    results = {}

    for model_name, model in models.items():
        print(f"\n--- {method_name} Analysis with {model_name} ---")
        model_results = {}

        for word_limit in word_limits:
            limit_name = f"{word_limit}_words" if word_limit is not None else "full"
            print(f"\n  Analyzing {limit_name}...")

            question_scores = []

            for unique_id, responses in grouped.items():
                if len(responses) != 6:
                    print(f"Warning: Question {unique_id} has {len(responses)} responses, expected 6")
                    continue

                # Compute L2 diversity for this question at this truncation level
                l2_diversity_score = compute_l2_diversity(responses, model, word_limit)
                question_scores.append(l2_diversity_score)

            # Average across all questions
            avg_score = np.mean(question_scores)
            model_results[limit_name] = avg_score

            print(f"    {method_name} - {model_name} - {limit_name}: {avg_score:.4f}")

        results[model_name] = model_results

    return results

def plot_diversity_results(epf_results, pf_results, word_limits):
    """Create comprehensive plot of diversity results."""
    # Prepare data for plotting
    model_names = ['all-mpnet-base-v2', 'BAAI/bge-large-en-v1.5', 'BAAI/bge-m3']
    limit_names = [f"{w}_words" for w in word_limits]
    x_labels = [str(w) for w in word_limits]

    plt.figure(figsize=(14, 8))

    colors = ['blue', 'green', 'red']
    markers = ['o', 's', '^']

    for i, model_name in enumerate(model_names):
        epf_scores = [epf_results[model_name][limit_name] for limit_name in limit_names]
        pf_scores = [pf_results[model_name][limit_name] for limit_name in limit_names]

        plt.plot(x_labels, epf_scores, color=colors[i], marker=markers[i],
                linewidth=2, markersize=6, label=f'EPF - {model_name}', linestyle='-')
        plt.plot(x_labels, pf_scores, color=colors[i], marker=markers[i],
                linewidth=2, markersize=6, label=f'PF - {model_name}', linestyle='--', alpha=0.7)

    plt.xlabel('Word Limit', fontsize=12)
    plt.ylabel('L2 Diversity Score', fontsize=12)
    plt.title('Semantic Diversity: EPF vs PF Across Word Limits (100-1000)\n(Higher = More Diverse)', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
    plt.tight_layout()

    # Save plot
    plt.savefig('/workspace/epf/diversity_comparison.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'diversity_comparison.png'")
    plt.show()

def main():
    print("=== L2 Distance-Based Semantic Diversity Analysis ===")
    print("(Analyzing 100-1000 words in increments of 100)")
    print("Loading datasets...")

    # Load data
    with open('/workspace/epf/dct_epf.json', 'r') as f:
        epf_data = json.load(f)

    with open('/workspace/epf/dct_pf.json', 'r') as f:
        pf_data = json.load(f)

    print(f"Loaded {len(epf_data)} EPF entries and {len(pf_data)} PF entries")

    # Define word limits for analysis (100-1000 in increments of 100)
    word_limits = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

    # Load embedding models
    print("\nLoading embedding models...")
    models = load_embedding_models()

    # Analyze EPF
    print("\n" + "="*60)
    print("ENTROPIC PARTICLE FILTERING (EPF) ANALYSIS")
    print("="*60)
    epf_results = analyze_l2_diversity_multitrunc(epf_data, "EPF", models, word_limits)

    # Analyze PF
    print("\n" + "="*60)
    print("STANDARD PARTICLE FILTERING (PF) ANALYSIS")
    print("="*60)
    pf_results = analyze_l2_diversity_multitrunc(pf_data, "PF", models, word_limits)

    # Create comprehensive plot
    print("\n" + "="*60)
    print("CREATING VISUALIZATION")
    print("="*60)
    plot_diversity_results(epf_results, pf_results, word_limits)

    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)

    model_names = ['all-mpnet-base-v2', 'BAAI/bge-large-en-v1.5', 'BAAI/bge-m3']
    limit_names = [f"{w}_words" for w in word_limits]

    for model_name in model_names:
        print(f"\n{model_name}:")
        print(f"{'Word Limit':<12} {'EPF':<12} {'PF':<12} {'EPF Better':<12}")
        print("-" * 50)

        for word_limit, limit_name in zip(word_limits, limit_names):
            epf_score = epf_results[model_name][limit_name]
            pf_score = pf_results[model_name][limit_name]
            better = "✓" if epf_score > pf_score else "✗"
            limit_display = str(word_limit)

            print(f"{limit_display:<12} {epf_score:<12.4f} {pf_score:<12.4f} {better:<12}")

    print(f"\nVisualization saved as 'diversity_comparison.png'")

if __name__ == "__main__":
    main()