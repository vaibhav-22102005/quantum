import numpy as np
import pandas as pd
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.utils import algorithm_globals

# Fix seed for demo consistency
algorithm_globals.random_seed = 42

class QuantumBanditQNN:
    def __init__(self):
        # We look at the return of the last 2 days to predict the next
        self.num_features = 2
        
        # 1. Map classical data to Quantum State
        self.feature_map = ZZFeatureMap(feature_dimension=self.num_features, reps=1)
        
        # 2. Trainable Circuit (Weights)
        self.ansatz = RealAmplitudes(num_qubits=self.num_features, reps=1)
        
        # 3. Optimizer (COBYLA is fast for noiseless simulations)
        self.optimizer = COBYLA(maxiter=25)

    def prepare_data(self, prices):
        """Generates features (lags) and labels (1=Up, 0=Down/Flat)"""
        df = pd.DataFrame(prices, columns=['Close'])
        df['Return'] = df['Close'].pct_change()
        df = df.dropna()
        
        data = []
        labels = []
        
        vals = df['Return'].values
        # Need enough data for lags
        if len(df) < self.num_features + 5:
            return None, None
            
        for i in range(self.num_features, len(vals)):
            # Features: Previous N returns
            features = vals[i-self.num_features:i]
            # Label: Did it go up today?
            label = 1 if vals[i] > 0 else 0
            
            data.append(features)
            labels.append(label)
            
        return np.array(data), np.array(labels)

    def get_analysis(self, prices, lookback_days=30):
        """
        Trains on history (pre-lookback), then predicts the lookback window.
        Returns: 
          - q_probs (list of float): Quantum probabilities for last 30 days
          - c_probs (list of float): Classical MA probabilities for last 30 days
        """
        try:
            X, y = self.prepare_data(prices)
            
            # Ensure we have enough data
            if X is None or len(X) < lookback_days + 15:
                return [], []

            # Split: Train on older data, Predict on recent window
            split_idx = len(X) - lookback_days
            X_train = X[:split_idx]
            y_train = y[:split_idx]
            X_test = X[split_idx:]
            
            # --- Quantum Training ---
            vqc = VQC(
                feature_map=self.feature_map,
                ansatz=self.ansatz,
                optimizer=self.optimizer
            )
            vqc.fit(X_train, y_train)
            
            # Predict probabilities for the test window
            # predict_proba returns [[prob_0, prob_1], ...]
            pred_results = vqc.predict_proba(X_test)
            q_probs = [float(p[1]) for p in pred_results]
            
            # --- Classical Baseline (Moving Average) ---
            c_probs = []
            # Calculate simple rolling probability of "up" over last 5 days
            for i in range(split_idx, len(X)):
                window = y[i-5:i] if i >= 5 else y[:i]
                c_probs.append(float(np.mean(window)) if len(window) > 0 else 0.5)

            return q_probs, c_probs
            
        except Exception as e:
            print(f"QNN Processing Error: {e}")
            return [], []