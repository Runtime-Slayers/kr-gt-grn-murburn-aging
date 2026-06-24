import os
import shutil
import zipfile
import yaml
import pandas as pd
from pathlib import Path

def load_config(config_path="configs/config.yaml"):
    """Load configuration from config.yaml"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_dataset(config):
    """Loads features and edges datasets, extracting zip if necessary"""
    zip_path = Path(config['data']['zip_path'])
    extract_dir = Path(config['data']['extract_dir'])
    
    # If extract directory does not exist or is empty, extract the zip
    if zip_path.exists() and (not extract_dir.exists() or len(os.listdir(extract_dir)) == 0):
        print(f"[ZIP] Extracting {zip_path} to {extract_dir}...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)
            
    # Find all CSV files recursively in the extracted directory
    csv_files = []
    for root, _, files in os.walk(extract_dir):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(Path(root) / file)
                
    # Sort files by size so we get the main feature file first usually
    csv_files.sort(key=lambda x: x.stat().st_size, reverse=True)
    
    if len(csv_files) == 0:
        # Fallback: check workspace directory or Downloads directly
        fallback_dir = Path("c:/Users/MUTHURAMANRAMANATHAN/Downloads/cheminformatics_extracted")
        if fallback_dir.exists():
            for root, _, files in os.walk(fallback_dir):
                for file in files:
                    if file.endswith('.csv'):
                        csv_files.append(Path(root) / file)
            csv_files.sort(key=lambda x: x.stat().st_size, reverse=True)
            
    if len(csv_files) == 0:
        raise FileNotFoundError(f"[ERROR] No CSV files found in extraction directory or fallback paths!")
        
    print(f"[INFO] Found {len(csv_files)} CSV files in dataset:")
    for f in csv_files:
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")
        
    # Resolve files by name pattern
    expression_file = None
    edges_file = None
    gene_info_file = None
    
    for f in csv_files:
        name_lower = f.name.lower()
        if "expression" in name_lower:
            expression_file = f
        elif "edges_true" in name_lower or "edges" in name_lower:
            edges_file = f
        elif "gene_info" in name_lower or "gene" in name_lower:
            gene_info_file = f
            
    # Fallback to size-based indexing if name patterns did not match
    if expression_file is None and len(csv_files) > 0:
        expression_file = csv_files[0]
    if edges_file is None and len(csv_files) > 1:
        edges_file = csv_files[1]
    if gene_info_file is None and len(csv_files) > 2:
        gene_info_file = csv_files[2]
        
    print(f"[INFO] Resolved files:")
    print(f"  - Features: {expression_file.name if expression_file else 'None'}")
    print(f"  - Edges: {edges_file.name if edges_file else 'None'}")
    print(f"  - Gene Info: {gene_info_file.name if gene_info_file else 'None'}")
    
    if expression_file is None:
        raise FileNotFoundError("[ERROR] Could not resolve expression/features file.")
        
    features_df = pd.read_csv(expression_file)
    edges_df = pd.read_csv(edges_file) if edges_file else None
    labels_df = pd.read_csv(gene_info_file) if gene_info_file else None
    
    return features_df, edges_df, labels_df

