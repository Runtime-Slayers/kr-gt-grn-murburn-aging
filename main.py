import os
import sys
import argparse
import pandas as pd
from pathlib import Path

from src.data_loader import load_config, load_dataset
from src.preprocessing import preprocess_features, preprocess_edges, engineer_features
from src.training import generate_labels, train_dnn_model, train_classical_models, compute_ensemble
from src.murburn_aging import run_murburn_inference
from src.phylogeny_analysis import run_phylogeny_analysis
from src.visualization import generate_ml_plots, generate_murburn_plots, generate_phylogeny_plots
from src.report_generator import build_final_report, build_complete_report

def main():
    parser = argparse.ArgumentParser(description="KR-GT V18 Gene Regulatory Network Pipeline Orchestrator")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline sequentially")
    parser.add_argument("--stage", type=str, choices=["data", "ml", "murburn", "evolution", "report"], 
                        help="Run only a specific pipeline stage")
    
    args = parser.parse_args()
    
    # If no flags are provided, show help
    if not args.all and not args.stage:
        parser.print_help()
        sys.exit(0)
        
    print("="*100)
    print("KR-GT V18 PIPELINE ORCHESTRATOR")
    print("="*100)
    
    # Load configuration
    config = load_config(args.config)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.abspath(config['data']['results_dir'])
    evo_results_dir = os.path.abspath(config['data']['evo_results_dir'])
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(evo_results_dir, exist_ok=True)
    
    run_all = args.all
    stage = args.stage
    
    # ── Stage 1: Data loading & unzipping ──
    if run_all or stage == "data":
        print("\n" + "="*50)
        print("STAGE 1: DATA LOADING & EXTRACTION")
        print("="*50)
        try:
            features_df, edges_df, labels_df = load_dataset(config)
            print("[OK] Data loading stage complete!")
        except Exception as e:
            print(f"[ERROR] Error in Data Loading stage: {e}")
            sys.exit(1)
            
    # ── Stage 2: Machine Learning GRN Inference ──
    if run_all or stage == "ml":
        print("\n" + "="*50)
        print("STAGE 2: MACHINE LEARNING GRN INFERENCE (V18)")
        print("="*50)
        try:
            features_df, edges_df, _ = load_dataset(config)
            
            # Preprocessing
            X, num_cols = preprocess_features(features_df)
            num_genes = X.shape[0]
            src_idx, tgt_idx = preprocess_edges(edges_df, num_cols)
            n_edges = len(src_idx)
            
            # Feature engineering
            print(f"[INFO] Engineering features for {n_edges} potential links...")
            all_features, combined_score = engineer_features(X, src_idx, tgt_idx, seed=config['training']['seed'])
            labels = generate_labels(combined_score, config)
            
            # Train/Val/Test Splits (60/20/20)
            np_seed = config['training']['seed']
            np = __import__('numpy')
            np.random.seed(np_seed)
            indices = np.arange(n_edges)
            np.random.shuffle(indices)
            
            n_train = int(0.6 * n_edges)
            n_val = int(0.2 * n_edges)
            
            train_idx = indices[:n_train]
            val_idx = indices[n_train:n_train + n_val]
            test_idx = indices[n_train + n_val:]
            
            X_train, y_train = all_features[train_idx], labels[train_idx]
            X_val, y_val = all_features[val_idx], labels[val_idx]
            X_test, y_test = all_features[test_idx], labels[test_idx]
            
            # Train DNN
            _, dnn_preds = train_dnn_model(X_train, y_train, X_val, y_val, X_test, y_test, config)
            
            # Train RF & GB
            _, rf_preds, _, gb_preds = train_classical_models(X_train, y_train, X_test, config)
            
            # Evaluate Ensemble
            metrics, ensemble_preds = compute_ensemble(y_test, dnn_preds, rf_preds, gb_preds, config)
            
            # Save predictions
            # Map ensemble predictions to network links
            test_src = src_idx[test_idx]
            test_tgt = tgt_idx[test_idx]
            
            # Clean predicted network output: keep only high confidence predictions (prob > 0.5)
            predictions_df = pd.DataFrame({
                'source': test_src,
                'target': test_tgt,
                'score': ensemble_preds
            })
            
            predictions_df = predictions_df.sort_values('score', ascending=False)
            
            # Export Predictions CSV
            processed_dir = Path(config['data']['processed_dir'])
            processed_dir.mkdir(parents=True, exist_ok=True)
            pred_csv = processed_dir / "krgt_predicted_network_1.csv"
            predictions_df.to_csv(pred_csv, index=False)
            
            # Save a copy in root folder results/ and root workspace as expected by downstream scripts
            predictions_df.to_csv(Path(results_dir) / "krgt_predicted_network_1.csv", index=False)
            predictions_df.to_csv(Path(base_dir) / "krgt_predicted_network_1.csv", index=False)
            
            print(f"[OK] Saved predicted network links to: {pred_csv}")
            
            # Generate ML validation plots
            generate_ml_plots(metrics, y_test, dnn_preds, rf_preds, gb_preds, ensemble_preds, results_dir)
            print("[OK] Machine Learning stage complete!")
        except Exception as e:
            print(f"[ERROR] Error in ML stage: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
            
    # ── Stage 3: Murburn ROS Dynamics & Aging ──
    if run_all or stage == "murburn":
        print("\n" + "="*50)
        print("STAGE 3: MURBURN ROS DYNAMICS & AGING SIMULATION")
        print("="*50)
        try:
            pred_csv = Path(results_dir) / "krgt_predicted_network_1.csv"
            if not pred_csv.exists():
                pred_csv = Path(base_dir) / "krgt_predicted_network_1.csv"
            if not pred_csv.exists():
                raise FileNotFoundError(f"[ERROR] Could not find predicted network CSV for Murburn analysis at {pred_csv}. Run Stage 2 first!")
                
            network_df = pd.read_csv(pred_csv)
            df_res, _ = run_murburn_inference(network_df, config)
            
            # Generate Murburn plots
            generate_murburn_plots(df_res, results_dir, config)
            print("[OK] Murburn stage complete!")
        except Exception as e:
            print(f"[ERROR] Error in Murburn stage: {e}")
            sys.exit(1)
            
    # ── Stage 4: Evolutionary/Phylogenetic Analysis ──
    if run_all or stage == "evolution":
        print("\n" + "="*50)
        print("STAGE 4: EVOLUTIONARY & PHYLOGENETIC GRN ANALYSIS")
        print("="*50)
        try:
            pred_csv = Path(results_dir) / "krgt_predicted_network_1.csv"
            if not pred_csv.exists():
                pred_csv = Path(base_dir) / "krgt_predicted_network_1.csv"
            if not pred_csv.exists():
                raise FileNotFoundError(f"[ERROR] Could not find predicted network CSV for Evolutionary analysis. Run Stage 2 first!")
                
            pred_df = pd.read_csv(pred_csv)
            inference_df, G, undirected_G, gene_family_map, communities = run_phylogeny_analysis(pred_df, config)
            
            # Generate all 50 high-resolution mega plots
            generate_phylogeny_plots(G, undirected_G, inference_df, gene_family_map, communities, evo_results_dir)
            print("[OK] Evolutionary GRN stage complete!")
        except Exception as e:
            print(f"[ERROR] Error in Evolutionary stage: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
            
    # ── Stage 5: PDF Report Generation ──
    if run_all or stage == "report":
        print("\n" + "="*50)
        print("STAGE 5: PDF REPORT GENERATION")
        print("="*50)
        try:
            final_pdf_path = os.path.join(base_dir, "KR_GT_V18_FINAL_COMPLETE_REPORT.pdf")
            complete_pdf_path = os.path.join(base_dir, "KR_GT_V18_Complete_Project_Report.pdf")
            
            # Build the complete project report
            build_complete_report(base_dir, results_dir, evo_results_dir, complete_pdf_path)
            
            # Build the final comprehensive report
            build_final_report(base_dir, results_dir, evo_results_dir, final_pdf_path)
            print("[OK] PDF Report Generation stage complete!")
        except Exception as e:
            print(f"[ERROR] Error in PDF Generation stage: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
            
    print("\n" + "="*100)
    print("[SUCCESS] KR-GT PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*100)

if __name__ == "__main__":
    main()
