#!/usr/bin/env python3
"""
Diversity Analysis for Particle Filtering vs Entropic Particle Filtering
Compares response diversity using Jaccard similarity on unique tokens.
"""

import json
import re
import string
from itertools import combinations
from collections import defaultdict

def tokenize_response(response):
    """Extract unique tokens from a response."""
    # Convert to lowercase and remove punctuation
    text = response.lower()
    # Remove punctuation but keep mathematical symbols and numbers
    text = re.sub(r'[^\w\s\+\-\*\/\=\(\)\[\]\{\}\^\$\\]', ' ', text)
    # Split on whitespace and get unique tokens
    tokens = set(text.split())
    # Remove empty tokens
    tokens = {token for token in tokens if token.strip()}
    return tokens

def jaccard_similarity(set1, set2):
    """Calculate Jaccard similarity between two sets."""
    if not set1 and not set2:
        return 1.0  # Both empty sets are identical
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def analyze_diversity(data, method_name):
    """Analyze diversity for a dataset."""
    # Group responses by unique_id
    grouped = defaultdict(list)
    for entry in data:
        grouped[entry['unique_id']].append(entry['response'])
    
    question_similarities = []
    
    for unique_id, responses in grouped.items():
        if len(responses) != 6:
            print(f"Warning: Question {unique_id} has {len(responses)} responses, expected 6")
            continue
            
        # Tokenize all responses for this question
        token_sets = [tokenize_response(response) for response in responses]
        
        # Calculate all pairwise Jaccard similarities (15 pairs for 6 responses)
        pairwise_similarities = []
        for i, j in combinations(range(6), 2):
            similarity = jaccard_similarity(token_sets[i], token_sets[j])
            pairwise_similarities.append(similarity)
        
        # Average similarity for this question
        avg_similarity = sum(pairwise_similarities) / len(pairwise_similarities)
        question_similarities.append(avg_similarity)
        
        print(f"{method_name} - Question {unique_id}: {avg_similarity:.4f} (based on {len(pairwise_similarities)} pairs)")
    
    # Overall average similarity
    overall_avg = sum(question_similarities) / len(question_similarities)
    return overall_avg, question_similarities

def main():
    print("Loading datasets...")
    
    # Load EPF data (entropic particle filtering)
    with open('/workspace/epf/dct_epf.json', 'r') as f:
        epf_data = json.load(f)
    
    # Load PF data (standard particle filtering)  
    with open('/workspace/epf/dct_pf.json', 'r') as f:
        pf_data = json.load(f)
    
    print(f"Loaded {len(epf_data)} EPF entries and {len(pf_data)} PF entries")
    print()
    
    # Analyze EPF diversity
    print("=== Entropic Particle Filtering (EPF) Analysis ===")
    epf_avg, epf_similarities = analyze_diversity(epf_data, "EPF")
    print(f"\nEPF Overall Average Similarity: {epf_avg:.4f}")
    print()
    
    # Analyze PF diversity
    print("=== Standard Particle Filtering (PF) Analysis ===")
    pf_avg, pf_similarities = analyze_diversity(pf_data, "PF")
    print(f"\nPF Overall Average Similarity: {pf_avg:.4f}")
    print()
    
    # Summary comparison
    print("=== FINAL RESULTS ===")
    print(f"Entropic Particle Filtering (EPF) Average Similarity: {epf_avg:.4f}")
    print(f"Standard Particle Filtering (PF) Average Similarity:  {pf_avg:.4f}")
    print()
    
    if epf_avg < pf_avg:
        print(f"EPF is MORE diverse (lower similarity by {pf_avg - epf_avg:.4f})")
    elif pf_avg < epf_avg:
        print(f"PF is MORE diverse (lower similarity by {epf_avg - pf_avg:.4f})")
    else:
        print("Both methods have equal diversity")
    
    print(f"\nDiversity Improvement: {((pf_avg - epf_avg) / pf_avg * 100):.2f}%")

if __name__ == "__main__":
    main()