"""
Manual Logistic Regression Implementation
Implements logistic regression from scratch using gradient descent
NO sklearn.linear_model.LogisticRegression used
"""

import numpy as np


class ManualLogisticRegression:
    """
    Manual implementation of logistic regression using gradient descent.
    
    This implementation does NOT use sklearn.linear_model.LogisticRegression.
    All core functionality (sigmoid, cost function, gradient descent) is 
    implemented manually using numpy.
    
    Mathematical Formulas:
    ----------------------
    Sigmoid: σ(z) = 1 / (1 + e^(-z))
    Linear Combination: z = X·w + b
    Binary Cross-Entropy Cost: J(w,b) = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
    Gradients: ∂J/∂w = 1/m * X^T · (ŷ - y), ∂J/∂b = 1/m * Σ(ŷ - y)
    Parameter Updates: w := w - α * ∂J/∂w, b := b - α * ∂J/∂b
    
    Attributes:
        learning_rate: Step size for gradient descent (α)
        n_iterations: Number of training iterations
        weights: Model weights (learned during training)
        bias: Model bias term (learned during training)
        cost_history: List of cost values per iteration
    """
    
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        """
        Initialize the logistic regression model.
        
        Args:
            learning_rate: Step size for gradient descent (default: 0.01)
            n_iterations: Number of training iterations (default: 1000)
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.
        
        Formula: σ(z) = 1 / (1 + e^(-z))
        
        The sigmoid function maps any real number to a value between 0 and 1,
        making it suitable for binary classification probabilities.
        
        Args:
            z: Linear combination of features and weights (X·w + b)
            
        Returns:
            Probabilities between 0 and 1
            
        Example:
            >>> model = ManualLogisticRegression()
            >>> model.sigmoid(np.array([0, 1, -1]))
            array([0.5, 0.73105858, 0.26894142])
        """
        # Clip z to prevent overflow in exp(-z)
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def compute_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Binary cross-entropy cost function.
        
        Formula: J = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        
        This measures the average loss across all training samples. Lower cost
        indicates better model performance.
        
        Args:
            y_true: True labels (0 or 1), shape (m,)
            y_pred: Predicted probabilities, shape (m,)
            
        Returns:
            Scalar cost value (non-negative)
            
        Example:
            >>> model = ManualLogisticRegression()
            >>> y_true = np.array([1, 0, 1])
            >>> y_pred = np.array([0.9, 0.1, 0.8])
            >>> model.compute_cost(y_true, y_pred)
            0.136...
        """
        m = len(y_true)
        epsilon = 1e-15  # Prevent log(0) for numerical stability
        
        # Clip predictions to avoid log(0) or log(1)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Binary cross-entropy formula
        cost = -1/m * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        
        return cost
    
    def compute_gradients(self, X: np.ndarray, y_true: np.ndarray, 
                         y_pred: np.ndarray) -> tuple:
        """
        Compute gradients for weights and bias.
        
        Formulas:
            dw = 1/m * X^T * (ŷ - y)
            db = 1/m * Σ(ŷ - y)
        
        These gradients indicate the direction and magnitude to adjust
        parameters to minimize the cost function.
        
        Args:
            X: Feature matrix (m samples × n features)
            y_true: True labels, shape (m,)
            y_pred: Predicted probabilities, shape (m,)
            
        Returns:
            Tuple of (dw, db) where:
                dw: Gradient for weights, shape (n,)
                db: Gradient for bias, scalar
                
        Example:
            >>> model = ManualLogisticRegression()
            >>> X = np.array([[1, 2], [3, 4]])
            >>> y_true = np.array([1, 0])
            >>> y_pred = np.array([0.7, 0.3])
            >>> dw, db = model.compute_gradients(X, y_true, y_pred)
        """
        m = X.shape[0]
        error = y_pred - y_true
        
        # Gradient for weights: (1/m) * X^T · error
        dw = (1/m) * X.T.dot(error)
        
        # Gradient for bias: (1/m) * sum(error)
        db = (1/m) * np.sum(error)
        
        return dw, db
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the logistic regression model using gradient descent.
        
        This method implements the complete training loop:
        1. Initialize weights and bias
        2. For each iteration:
           a. Compute predictions (forward pass)
           b. Compute cost
           c. Compute gradients (backward pass)
           d. Update parameters
        3. Store cost history for convergence analysis
        
        Args:
            X: Training features (m samples × n features)
            y: Training labels (m samples), binary (0 or 1)
            
        Example:
            >>> model = ManualLogisticRegression(learning_rate=0.01, n_iterations=1000)
            >>> X_train = np.random.randn(100, 10)
            >>> y_train = np.random.randint(0, 2, 100)
            >>> model.fit(X_train, y_train)
        """
        m, n = X.shape
        
        # Initialize weights to small random values and bias to zero
        np.random.seed(42)  # For reproducibility
        self.weights = np.random.randn(n) * 0.01
        self.bias = 0
        
        # Gradient descent loop
        for i in range(self.n_iterations):
            # Forward pass: compute predictions
            z = X.dot(self.weights) + self.bias
            y_pred = self.sigmoid(z)
            
            # Compute cost
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)
            
            # Backward pass: compute gradients
            dw, db = self.compute_gradients(X, y, y_pred)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Print progress every 100 iterations
            if (i + 1) % 100 == 0:
                print(f"Iteration {i+1}/{self.n_iterations}, Cost: {cost:.4f}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for input samples.
        
        Args:
            X: Feature matrix (m samples × n features)
            
        Returns:
            Array of probabilities, shape (m,)
            
        Example:
            >>> model = ManualLogisticRegression()
            >>> # After training...
            >>> X_test = np.random.randn(10, 5)
            >>> probabilities = model.predict_proba(X_test)
        """
        z = X.dot(self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels for input samples.
        
        Args:
            X: Feature matrix (m samples × n features)
            threshold: Classification threshold (default 0.5)
            
        Returns:
            Array of binary predictions (0 or 1), shape (m,)
            
        Example:
            >>> model = ManualLogisticRegression()
            >>> # After training...
            >>> X_test = np.random.randn(10, 5)
            >>> predictions = model.predict(X_test)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
