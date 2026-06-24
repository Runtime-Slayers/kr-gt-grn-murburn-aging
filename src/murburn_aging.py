import os
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path

def analyze_murburn_role(gene, graph):
    """Classifies a node's Murburn ROS activity role based on graph degree"""
    try:
        if graph.out_degree(gene) > 5:
            return "ROS Generator (Oxidase Hub)"
        elif graph.in_degree(gene) > 5:
            return "ROS Target (Effector)"
        else:
            return "Diffusible Mediator"
    except:
        return "Unknown"

def check_system_resilience(graph, source, target):
    """Checks if there are alternative paths of length <= 3 to route signals in case of failure"""
    try:
        paths = list(nx.all_simple_paths(graph, source, target, cutoff=3))
        if len(paths) > 1:
            return "Backup Available"
        return "CRITICAL (Single Point of Failure)"
    except:
        return "CRITICAL (No Backup)"

def simulate_efficiency(role, age, config):
    """Calculates gene functional efficiency based on Murburn aging decay rules"""
    base = 1.0
    age_sen = config['murburn']['age_senescence_cutoff']
    
    if age < 0:
        return 1.25  # Prenatal high efficiency
    if age < age_sen:
        return 1.0   # Prime adult baseline
        
    # Murburn entropy degradation rates
    degradation = config['murburn']['degradation_generator'] if "Generator" in role else config['murburn']['degradation_target']
    
    # Sigmoidal/logistic aging decay
    slope = config['murburn']['ros_masking_slope']
    midpoint = config['murburn']['ros_masking_midpoint']
    ros_masking = 1 / (1 + np.exp(slope * (age - midpoint)))
    
    return base * np.exp(-degradation * (age - age_sen)) * ros_masking

def run_murburn_inference(network_df, config):
    """Orchestrates the full Murburn ROS aging simulation over predicted GRN connections"""
    # Build NetworkX Directed Graph
    G = nx.from_pandas_edgelist(network_df, 'source', 'target', ['score'], create_using=nx.DiGraph())
    
    disease_map = {
        "Generator_Critical": ("Carcinoma", "Unchecked ROS", "Tyrosine Kinase Inhibitor"),
        "Target_Critical": ("Neurodegeneration", "Synaptic Failure", "Memantine"),
        "Mediator": ("Diabetes", "Insulin Resistance", "Metformin"),
        "General": ("Senescence", "Mito-Dysfunction", "CoQ10")
    }
    
    print("[Murburn] Running Murburn Aging Deep Inference...")
    inference_data = []
    
    # Analyze the top 2000 predictions for deep clinical mapping
    top_edges = network_df.sort_values('score', ascending=False).head(2000)
    
    for _, row in top_edges.iterrows():
        src = row['source']
        tgt = row['target']
        role = analyze_murburn_role(src, G)
        backup = check_system_resilience(G, src, tgt)
        
        # Decide disease hallmark key
        key = "General"
        if "CRITICAL" in backup:
            key = "Generator_Critical" if "Generator" in role else "Target_Critical"
        elif "Mediator" in role:
            key = "Mediator"
            
        dis, trig, drug = disease_map[key]
        
        inference_data.append({
            'Source': src, 
            'Target': tgt, 
            'Role': role, 
            'Backup': backup,
            'Disease': dis, 
            'Drug': drug,
            'Eff_Prenatal': simulate_efficiency(role, -5, config),
            'Eff_Adult': simulate_efficiency(role, 30, config),
            'Eff_Aging': simulate_efficiency(role, 75, config)
        })
        
    df_res = pd.DataFrame(inference_data)
    
    # Export CSV
    processed_dir = Path(config['data']['processed_dir'])
    processed_dir.mkdir(parents=True, exist_ok=True)
    csv_path = processed_dir / "gene_expression_inference.csv"
    df_res.to_csv(csv_path, index=False)
    
    # Save a copy in results/ directory if specified in default options
    results_dir = Path(config['data']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(results_dir / "gene_expression_inference.csv", index=False)
    
    print(f"[OK] Exported inference CSV to: {csv_path}")
    return df_res, G
