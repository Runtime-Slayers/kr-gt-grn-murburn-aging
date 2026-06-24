import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

class RegularizedGRNNet(nn.Module):
    """Deep Neural Network model for GRN Link Classification"""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), 
            nn.BatchNorm1d(256), 
            nn.ReLU(), 
            nn.Dropout(0.4),
            
            nn.Linear(256, 128), 
            nn.BatchNorm1d(128), 
            nn.ReLU(), 
            nn.Dropout(0.35),
            
            nn.Linear(128, 64), 
            nn.BatchNorm1d(64), 
            nn.ReLU(), 
            nn.Dropout(0.3),
            
            nn.Linear(64, 32), 
            nn.ReLU(), 
            nn.Dropout(0.2),
            
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        return self.net(x)

def get_random_forest_model(seed=42):
    """Factory to instantiate the RandomForest classifier with best tuned hyperparameters"""
    return RandomForestClassifier(
        n_estimators=400, 
        max_depth=15, 
        min_samples_split=15,
        min_samples_leaf=8, 
        max_features='sqrt', 
        random_state=seed, 
        n_jobs=-1, 
        class_weight='balanced'
    )

def get_gradient_boosting_model(seed=42):
    """Factory to instantiate the GradientBoosting classifier with best tuned hyperparameters"""
    return GradientBoostingClassifier(
        n_estimators=400, 
        learning_rate=0.02, 
        max_depth=6,
        min_samples_split=15, 
        min_samples_leaf=8, 
        subsample=0.8, 
        random_state=seed
    )
