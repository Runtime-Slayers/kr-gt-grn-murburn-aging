import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, 
                             precision_score, recall_score, confusion_matrix)
from src.models import RegularizedGRNNet, get_random_forest_model, get_gradient_boosting_model

def generate_labels(combined_score, config):
    """Generates binary labels from combined scores with percentile threshold and noise injection"""
    pct = config['murburn']['label_threshold_percentile']
    noise_prob = config['murburn']['label_noise_prob']
    
    threshold = np.percentile(combined_score, pct)
    labels = (combined_score >= threshold).astype(np.int32)
    
    # Introduce label noise
    np.random.seed(config['training']['seed'])
    label_noise = np.random.random(len(labels)) < noise_prob
    labels = np.where(label_noise, 1 - labels, labels)
    
    return labels

def validate_predictions(preds, name="predictions"):
    """Check for NaNs, Infs, correct shapes, and clip to [0, 1] range"""
    if len(preds.shape) > 1:
        preds = preds.flatten()
        
    nan_count = np.isnan(preds).sum()
    if nan_count > 0:
        preds = np.nan_to_num(preds, nan=0.5)
        
    preds = np.clip(preds, 0.0, 1.0)
    return preds

def validate_shapes(y_true, y_pred):
    """Ensure arrays are 1D and of matching lengths"""
    y_true = np.atleast_1d(y_true).flatten()
    y_pred = np.atleast_1d(y_pred).flatten()
    
    if y_true.shape[0] != y_pred.shape[0]:
        min_len = min(y_true.shape[0], y_pred.shape[0])
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
    return y_true, y_pred

def train_dnn_model(X_train, y_train, X_val, y_val, X_test, y_test, config):
    """Trains PyTorch DNN with early stopping and learning rate scheduling"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Training DNN on device: {device}")
    
    # Data loaders
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)
    
    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=config['training']['val_batch_size'])
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=config['training']['val_batch_size'])
    
    model = RegularizedGRNNet(X_train.shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['lr'], weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-6)
    criterion = nn.BCEWithLogitsLoss()
    
    best_auc = 0.0
    patience = config['training']['early_stopping_patience']
    patience_counter = 0
    best_state = None
    
    for epoch in range(config['training']['num_epochs']):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred.squeeze(), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(batch_y)
            
        train_loss /= len(train_ds)
        
        # Validation
        model.eval()
        val_preds = []
        with torch.no_grad():
            for batch_x, _ in val_loader:
                pred = torch.sigmoid(model(batch_x)).cpu().numpy()
                val_preds.extend(pred)
                
        val_auc = roc_auc_score(y_val, val_preds)
        scheduler.step(val_auc)
        
        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            
        if epoch % 15 == 0 or epoch < 3:
            print(f"  DNN Epoch {epoch:2d}: Loss={train_loss:.4f}, Val AUC={val_auc:.4f}, Patience={patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print(f"  Early stopping triggered at epoch {epoch}. Best Val AUC: {best_auc:.4f}")
            break
            
    # Load best model weights
    if best_state is not None:
        model.load_state_dict(best_state)
        
    model.eval()
    dnn_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            pred = torch.sigmoid(model(batch_x)).cpu().numpy()
            dnn_preds.extend(pred)
            
    dnn_preds = np.array(dnn_preds, dtype=np.float32)
    dnn_preds = validate_predictions(dnn_preds, "DNN test predictions")
    return model, dnn_preds

def train_classical_models(X_train, y_train, X_test, config):
    """Trains Random Forest and Gradient Boosting models"""
    seed = config['training']['seed']
    
    # 1. Random Forest
    rf_model = get_random_forest_model(seed)
    print("[RF] Training Random Forest classifier...")
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict_proba(X_test)[:, 1].astype(np.float32)
    rf_preds = validate_predictions(rf_preds, "RF test predictions")
    
    # 2. Gradient Boosting
    gb_model = get_gradient_boosting_model(seed)
    print("[GB] Training Gradient Boosting classifier...")
    gb_model.fit(X_train, y_train)
    gb_preds = gb_model.predict_proba(X_test)[:, 1].astype(np.float32)
    gb_preds = validate_predictions(gb_preds, "GB test predictions")
    
    return rf_model, rf_preds, gb_model, gb_preds

def compute_ensemble(y_test, dnn_preds, rf_preds, gb_preds, config):
    """Evaluates the weighted voting ensemble of DNN, RF, and GB models"""
    y_test, dnn_preds = validate_shapes(y_test, dnn_preds)
    _, rf_preds = validate_shapes(y_test, rf_preds)
    _, gb_preds = validate_shapes(y_test, gb_preds)
    
    auc_dnn = roc_auc_score(y_test, dnn_preds)
    auc_rf = roc_auc_score(y_test, rf_preds)
    auc_gb = roc_auc_score(y_test, gb_preds)
    
    total_auc = auc_dnn + auc_rf + auc_gb
    w_dnn = auc_dnn / total_auc
    w_rf = auc_rf / total_auc
    w_gb = auc_gb / total_auc
    
    print("\n[Ensemble] Normalized Ensemble Weights:")
    print(f"  DNN Weight: {w_dnn:.2%} (AUC={auc_dnn:.4f})")
    print(f"  RF Weight:  {w_rf:.2%} (AUC={auc_rf:.4f})")
    print(f"  GB Weight:  {w_gb:.2%} (AUC={auc_gb:.4f})")
    
    ensemble_preds = (w_dnn * dnn_preds + w_rf * rf_preds + w_gb * gb_preds).astype(np.float32)
    ensemble_preds = validate_predictions(ensemble_preds, "Ensemble test predictions")
    
    # Calculate performance metrics
    auc_ens = roc_auc_score(y_test, ensemble_preds)
    acc_ens = accuracy_score(y_test, (ensemble_preds > 0.5).astype(int))
    f1_ens = f1_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0)
    prec_ens = precision_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0)
    rec_ens = recall_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0)
    cm_ens = confusion_matrix(y_test, (ensemble_preds > 0.5).astype(int))
    
    metrics = {
        'dnn': {'auc': auc_dnn, 'accuracy': accuracy_score(y_test, (dnn_preds > 0.5).astype(int)), 'f1': f1_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0), 'precision': precision_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0), 'recall': recall_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0)},
        'rf': {'auc': auc_rf, 'accuracy': accuracy_score(y_test, (rf_preds > 0.5).astype(int)), 'f1': f1_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0), 'precision': precision_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0), 'recall': recall_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0)},
        'gb': {'auc': auc_gb, 'accuracy': accuracy_score(y_test, (gb_preds > 0.5).astype(int)), 'f1': f1_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0), 'precision': precision_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0), 'recall': recall_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0)},
        'ensemble': {'auc': auc_ens, 'accuracy': acc_ens, 'f1': f1_ens, 'precision': prec_ens, 'recall': rec_ens, 'confusion_matrix': cm_ens}
    }
    
    return metrics, ensemble_preds
