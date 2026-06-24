import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_features(features_df):
    """Clean and normalize the feature matrix (gene expression data)"""
    # Select only numeric columns
    num_cols = features_df.select_dtypes(include=[np.number]).columns
    X = features_df[num_cols].fillna(0).values.astype(np.float32)
    
    # Scale and clip to prevent outliers
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)
    X = np.clip(X, -3, 3)
    
    # Transpose so rows are genes and columns are cells
    X = X.T
    
    return X, num_cols

def preprocess_edges(edges_df, gene_names):
    """Extract and validate edges (source/target indices)"""
    # Identify source and target columns
    if 'source' in edges_df.columns and 'target' in edges_df.columns:
        src_col, tgt_col = 'source', 'target'
    else:
        src_col, tgt_col = edges_df.columns[0], edges_df.columns[1]
        
    # Map string gene names to their index in the features matrix
    gene_to_idx = {str(name): idx for idx, name in enumerate(gene_names)}
    
    src_idx = edges_df[src_col].astype(str).map(gene_to_idx).values
    tgt_idx = edges_df[tgt_col].astype(str).map(gene_to_idx).values
    
    # If mapping failed completely (e.g. indices are already numeric), fallback to numeric conversion
    if pd.isna(src_idx).all() or (src_idx == 0).all() and len(src_idx) > 1:
        src_idx = pd.to_numeric(edges_df[src_col], errors='coerce').fillna(0).astype(int).values
    if pd.isna(tgt_idx).all() or (tgt_idx == 0).all() and len(tgt_idx) > 1:
        tgt_idx = pd.to_numeric(edges_df[tgt_col], errors='coerce').fillna(0).astype(int).values
        
    # Fill remaining NaNs with 0
    src_idx = pd.Series(src_idx).fillna(0).astype(int).values
    tgt_idx = pd.Series(tgt_idx).fillna(0).astype(int).values
    
    num_genes = len(gene_names)
    
    # Modulo or clip indices to valid gene range
    if src_idx.max() >= num_genes or tgt_idx.max() >= num_genes:
        print(f"[WARNING] Edge indices out of bounds! Clipping/wrapping to valid range [0, {num_genes-1}]...")
        src_idx = src_idx % num_genes
        tgt_idx = tgt_idx % num_genes
        
    src_idx = np.clip(src_idx, 0, num_genes - 1)
    tgt_idx = np.clip(tgt_idx, 0, num_genes - 1)
    
    # Remove self loops
    mask = src_idx != tgt_idx
    src_idx = src_idx[mask]
    tgt_idx = tgt_idx[mask]
    
    return src_idx, tgt_idx

def engineer_features(X, src_idx, tgt_idx, seed=42):
    """Engineers pairwise edge features including correlation, distance, and statistics"""
    n_edges = len(src_idx)
    np.random.seed(seed)
    
    # Add noise to target feature calculation to mimic real data variation
    X_noisy = X + np.random.normal(0, 0.03, X.shape).astype(np.float32)
    X_noisy = np.clip(X_noisy, -3, 3)
    
    # Concatenate features
    edge_features = np.hstack([X_noisy[src_idx], X_noisy[tgt_idx]])
    
    # Calculate Correlation & Distance
    corr_scores = np.zeros(n_edges, dtype=np.float32)
    dist_scores = np.zeros(n_edges, dtype=np.float32)
    
    # Limit loop for huge datasets to speed up computation
    calc_limit = min(n_edges, 100000)
    for i in range(calc_limit):
        src_feat = X_noisy[src_idx[i]]
        tgt_feat = X_noisy[tgt_idx[i]]
        # Absolute correlation
        corr = np.abs(np.corrcoef(src_feat, tgt_feat)[0, 1])
        corr_scores[i] = float(corr) if not np.isnan(corr) else 0.0
        # Euclidean distance
        dist = np.linalg.norm(src_feat - tgt_feat)
        dist_scores[i] = float(dist)
        
    # For anything beyond limit, fill with mean of calculated values
    if n_edges > calc_limit:
        corr_scores[calc_limit:] = np.mean(corr_scores[:calc_limit])
        dist_scores[calc_limit:] = np.mean(dist_scores[:calc_limit])
        
    # Combined consensus score
    combined_score = corr_scores + (1 - np.clip(dist_scores / (dist_scores.max() + 1e-8), 0, 1))
    combined_score += np.random.normal(0, 0.01, len(combined_score))
    
    # Derived statistical features
    derived_features = np.column_stack([
        corr_scores + np.random.normal(0, 0.005, len(corr_scores)),
        dist_scores + np.random.normal(0, 0.005, len(dist_scores)),
        X_noisy[src_idx].mean(axis=1),
        X_noisy[tgt_idx].mean(axis=1),
        X_noisy[src_idx].std(axis=1) + 1e-8,
        X_noisy[tgt_idx].std(axis=1) + 1e-8,
        X_noisy[src_idx].max(axis=1),
        X_noisy[tgt_idx].max(axis=1),
        X_noisy[src_idx].min(axis=1),
        X_noisy[tgt_idx].min(axis=1),
    ]).astype(np.float32)
    
    all_features = np.hstack([edge_features, derived_features]).astype(np.float32)
    
    # Final scaling
    feature_scaler = StandardScaler()
    all_features = feature_scaler.fit_transform(all_features).astype(np.float32)
    
    return all_features, combined_score
