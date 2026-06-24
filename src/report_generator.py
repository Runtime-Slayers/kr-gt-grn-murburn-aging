import os
import sys
import importlib

def build_final_report(base_dir, results_dir, evo_results_dir, output_path):
    """Dynamically loads and patches generate_final_report from the archive directory to run report build"""
    archive_dir = os.path.join(base_dir, "archive")
    if archive_dir not in sys.path:
        sys.path.append(archive_dir)
        
    import generate_final_report
    importlib.reload(generate_final_report)
    
    # Override path constants
    generate_final_report.BASE = base_dir
    generate_final_report.RES = results_dir
    generate_final_report.EVOPL = evo_results_dir
    generate_final_report.OUT = output_path
    
    # Overwrite the default argument of folder in generate_final_report.img because defaults are evaluated at definition time
    original_img = generate_final_report.img
    def custom_img(filename, folder=results_dir, width=6.0, height=3.8):
        return original_img(filename, folder=folder, width=width, height=height)
    generate_final_report.img = custom_img
    
    print(f"[INFO] Building Final PDF Report: {output_path}")
    generate_final_report.build_report()

def build_complete_report(base_dir, results_dir, evo_results_dir, output_path):
    """Dynamically loads and patches generate_report from the archive directory to run report build"""
    archive_dir = os.path.join(base_dir, "archive")
    if archive_dir not in sys.path:
        sys.path.append(archive_dir)
        
    import generate_report
    importlib.reload(generate_report)
    
    # Override path constants
    generate_report.OUTPUT_PATH = output_path
    generate_report.PLOT_DIR = evo_results_dir
    
    print(f"[INFO] Building Complete PDF Report: {output_path}")
    generate_report.build_report()
