# Design Document: Cyberbullying Detection Pipeline

## Overview

This design document specifies the architecture for restructuring a monolithic cyberbullying detection system into a modular, well-organized pipeline. The system transforms raw tweet data through a series of Jupyter notebooks, implements logistic regression manually from scratch using gradient descent, and deploys a Streamlit dashboard for real-time predictions.

### System Goals

- **Modularity**: Separate concerns into distinct, maintainable components
- **Educational**: Demonstrate ML fundamentals through manual implementation
- **Production-Ready**: Export trained models for deployment
- **Interpretability**: Provide transparent predictions with confidence scores

### Key Design Decisions

1. **Notebook-Based Pipeline**: Use Jupyter notebooks for exploratory, iterative development with clear documentation
2. **Manual ML Implementation**: Implement logistic regression from scratch to demonstrate algorithm fundamentals
3. **Model Serialization**: Use pickle format for model persistence and deployment
4. **Streamlit Dashboard**: Provide user-friendly interface for real-time predictions

## Architecture

### High-Level Architecture

```mermaid
graph TD
    A[Raw Dataset] --> B[Data Cleaning Notebook]
    B --> C[Cleaned Dataset]
    C --> D[EDA Notebook]
    C --> E[Feature Engineering Notebook]
    E --> F[Vectorized Features]
    F --> G[Model Training Notebook]
    G --> H[Model Artifact .pkl]
    H --> I[Streamlit Dashboard]
    I --> J[User Predictions]
```

### Project Structure


```
cyberbullying-detection-pipeline/
├── data/
│   ├── cyberbullying_tweets.csv          # Raw dataset
│   ├── cleaned_tweets.csv                # Output from cleaning notebook
│   └── vectorized_features.npz           # Output from feature engineering
├── notebooks/
│   ├── 01_data_cleaning.ipynb           # Data cleaning and validation
│   ├── 02_exploratory_analysis.ipynb    # EDA and visualizations
│   ├── 03_feature_engineering.ipynb     # Text preprocessing and TF-IDF
│   └── 04_model_training.ipynb          # Manual logistic regression training
├── models/
│   └── cyberbullying_model_YYYYMMDD_HHMMSS.pkl  # Trained model artifact
├── dashboard/
│   └── app.py                            # Streamlit dashboard application
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                  # Shared text preprocessing functions
│   ├── logistic_regression.py           # Manual logistic regression implementation
│   └── utils.py                          # Shared utility functions
├── README.md                             # Project documentation
└── requirements.txt                      # Python dependencies
```

### Data Flow

1. **Raw Data** → Data Cleaning Notebook → **Cleaned CSV**
2. **Cleaned CSV** → EDA Notebook → **Insights & Visualizations**
3. **Cleaned CSV** → Feature Engineering Notebook → **Vectorized Features (NPZ)**
4. **Vectorized Features** → Model Training Notebook → **Model Artifact (PKL)**
5. **Model Artifact** → Streamlit Dashboard → **Real-Time Predictions**

## Components and Interfaces

### 1. Data Cleaning Notebook (`01_data_cleaning.ipynb`)

**Purpose**: Load, validate, and clean the raw tweet dataset.

**Sections**:
1. Import libraries and load dataset
2. Data validation (columns, types, missing values)
3. Duplicate detection and removal
4. Category verification
5. Summary statistics
6. Export cleaned dataset

**Key Functions**:
```python
def load_dataset(filepath: str) -> pd.DataFrame
def check_missing_values(df: pd.DataFrame) -> dict
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame
def verify_categories(df: pd.DataFrame, expected_categories: list) -> bool
def export_cleaned_data(df: pd.DataFrame, output_path: str) -> None
```

**Inputs**:
- `data/cyberbullying_tweets.csv`

**Outputs**:
- `data/cleaned_tweets.csv`
- Summary statistics displayed in notebook

**Validation Checks**:
- Dataset contains `tweet_text` and `cyberbullying_type` columns
- All six categories present: religion, age, gender, ethnicity, not_cyberbullying, other_cyberbullying
- No missing values in critical columns
- Duplicate tweets removed

---

### 2. Exploratory Data Analysis Notebook (`02_exploratory_analysis.ipynb`)

**Purpose**: Understand dataset characteristics, distributions, and patterns.

**Sections**:
1. Load cleaned dataset
2. Class distribution analysis
3. Tweet length analysis
4. Word frequency analysis per category
5. Visualization generation
6. Insights summary

**Key Visualizations**:
1. Bar chart: Category distribution
2. Histogram: Tweet length distribution by category
3. Word clouds: Top words per category
4. Box plot: Tweet length comparison across categories
5. Heatmap: Class balance analysis

**Key Functions**:
```python
def plot_category_distribution(df: pd.DataFrame) -> None
def analyze_tweet_lengths(df: pd.DataFrame) -> pd.DataFrame
def extract_top_words(df: pd.DataFrame, category: str, n: int = 20) -> list
def create_wordcloud(text: str, title: str) -> None
def display_sample_tweets(df: pd.DataFrame, category: str, n: int = 3) -> None
```

**Inputs**:
- `data/cleaned_tweets.csv`

**Outputs**:
- Visualizations displayed in notebook
- Statistical insights

---

### 3. Feature Engineering Notebook (`03_feature_engineering.ipynb`)

**Purpose**: Transform raw text into numerical features suitable for machine learning.

**Sections**:
1. Load cleaned dataset
2. Text preprocessing pipeline
3. TF-IDF vectorization
4. Binary label creation
5. Train-test split
6. Export vectorized features

**Text Preprocessing Pipeline**:
```python
def preprocess_text(text: str) -> str:
    """
    Complete text preprocessing pipeline.
    
    Steps:
    1. Convert to lowercase
    2. Anonymize usernames (@user → <user>)
    3. Replace URLs with <url> token
    4. Remove hashtag symbols but keep words
    5. Remove special characters (keep !?.)
    6. Remove extra whitespace
    7. Remove stop words (except negations and intensifiers)
    
    Args:
        text: Raw tweet text
        
    Returns:
        Preprocessed text string
    """
```

**TF-IDF Configuration**:
```python
vectorizer = TfidfVectorizer(
    max_features=5000,      # Vocabulary size
    ngram_range=(1, 2),     # Unigrams and bigrams
    min_df=5,               # Minimum document frequency
    max_df=0.8,             # Maximum document frequency
    analyzer='word'         # Word-level analysis
)
```

**Key Functions**:
```python
def preprocess_text(text: str) -> str
def create_binary_labels(df: pd.DataFrame) -> pd.Series
def vectorize_text(texts: pd.Series, vectorizer: TfidfVectorizer = None) -> tuple
def split_data(X, y, test_size: float = 0.2, random_state: int = 42) -> tuple
def export_features(X_train, X_test, y_train, y_test, vectorizer, output_path: str) -> None
```

**Inputs**:
- `data/cleaned_tweets.csv`

**Outputs**:
- `data/vectorized_features.npz` (contains X_train, X_test, y_train, y_test, vectorizer)

---

### 4. Manual Logistic Regression Implementation (`src/logistic_regression.py`)

**Purpose**: Implement logistic regression from scratch using gradient descent.

**Class Design**:

```python
class ManualLogisticRegression:
    """
    Manual implementation of logistic regression using gradient descent.
    
    This implementation does NOT use sklearn.linear_model.LogisticRegression.
    All core functionality (sigmoid, cost function, gradient descent) is 
    implemented manually using numpy.
    
    Attributes:
        learning_rate: Step size for gradient descent
        n_iterations: Number of training iterations
        weights: Model weights (learned during training)
        bias: Model bias term (learned during training)
        cost_history: List of cost values per iteration
    """
    
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.
        
        Formula: σ(z) = 1 / (1 + e^(-z))
        
        Args:
            z: Linear combination of features and weights
            
        Returns:
            Probabilities between 0 and 1
        """
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def compute_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Binary cross-entropy cost function.
        
        Formula: J = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        
        Args:
            y_true: True labels (0 or 1)
            y_pred: Predicted probabilities
            
        Returns:
            Scalar cost value
        """
        m = len(y_true)
        epsilon = 1e-15  # Prevent log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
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
        
        Args:
            X: Feature matrix (m samples × n features)
            y_true: True labels
            y_pred: Predicted probabilities
            
        Returns:
            Tuple of (dw, db) gradients
        """
        m = X.shape[0]
        error = y_pred - y_true
        
        dw = (1/m) * X.T.dot(error)
        db = (1/m) * np.sum(error)
        
        return dw, db
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the logistic regression model using gradient descent.
        
        Args:
            X: Training features (m samples × n features)
            y: Training labels (m samples)
        """
        m, n = X.shape
        
        # Initialize weights and bias
        self.weights = np.random.randn(n) * 0.01
        self.bias = 0
        
        # Gradient descent
        for i in range(self.n_iterations):
            # Forward pass
            z = X.dot(self.weights) + self.bias
            y_pred = self.sigmoid(z)
            
            # Compute cost
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)
            
            # Compute gradients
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
            X: Feature matrix
            
        Returns:
            Array of probabilities
        """
        z = X.dot(self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels for input samples.
        
        Args:
            X: Feature matrix
            threshold: Classification threshold (default 0.5)
            
        Returns:
            Array of binary predictions (0 or 1)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
```

**Mathematical Formulas**:

1. **Sigmoid Function**:
   ```
   σ(z) = 1 / (1 + e^(-z))
   ```

2. **Linear Combination**:
   ```
   z = X·w + b
   ```

3. **Binary Cross-Entropy Cost**:
   ```
   J(w,b) = -1/m * Σ[y_i * log(ŷ_i) + (1-y_i) * log(1-ŷ_i)]
   ```

4. **Gradients**:
   ```
   ∂J/∂w = 1/m * X^T · (ŷ - y)
   ∂J/∂b = 1/m * Σ(ŷ - y)
   ```

5. **Parameter Updates**:
   ```
   w := w - α * ∂J/∂w
   b := b - α * ∂J/∂b
   ```

---

### 5. Model Training Notebook (`04_model_training.ipynb`)

**Purpose**: Train the manual logistic regression model and export the trained artifact.

**Sections**:
1. Load vectorized features
2. Initialize manual logistic regression
3. Train model with gradient descent
4. Visualize training progress (cost curve)
5. Evaluate on test set
6. Display performance metrics
7. Serialize model to .pkl file

**Training Configuration**:
```python
HYPERPARAMETERS = {
    'learning_rate': 0.01,
    'n_iterations': 1000,
    'test_size': 0.2,
    'random_state': 42,
    'threshold': 0.5
}
```

**Evaluation Metrics**:
- Accuracy: Overall correctness
- Precision: Of flagged tweets, how many are actually cyberbullying
- Recall: Of actual cyberbullying, how many we catch
- F1-Score: Harmonic mean of precision and recall
- Confusion Matrix: Breakdown of predictions

**Key Functions**:
```python
def load_vectorized_features(filepath: str) -> tuple
def train_model(X_train, y_train, hyperparameters: dict) -> ManualLogisticRegression
def evaluate_model(model, X_test, y_test) -> dict
def plot_cost_curve(cost_history: list) -> None
def plot_confusion_matrix(y_true, y_pred) -> None
def serialize_model(model, vectorizer, hyperparameters, output_path: str) -> None
```

**Model Artifact Structure**:
```python
model_artifact = {
    'model': {
        'weights': model.weights,
        'bias': model.bias,
        'learning_rate': model.learning_rate,
        'n_iterations': model.n_iterations
    },
    'vectorizer': vectorizer,  # Fitted TfidfVectorizer
    'hyperparameters': HYPERPARAMETERS,
    'metadata': {
        'training_date': datetime.now().isoformat(),
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'vocabulary_size': len(vectorizer.vocabulary_),
        'test_accuracy': accuracy,
        'test_precision': precision,
        'test_recall': recall,
        'test_f1': f1
    },
    'preprocessing_function': preprocess_text  # For dashboard use
}
```

**Inputs**:
- `data/vectorized_features.npz`

**Outputs**:
- `models/cyberbullying_model_YYYYMMDD_HHMMSS.pkl`
- Training visualizations
- Performance metrics

---

### 6. Streamlit Dashboard (`dashboard/app.py`)

**Purpose**: Provide a user-friendly web interface for real-time cyberbullying detection.

**Architecture**:

```mermaid
graph LR
    A[User Input] --> B[Text Preprocessing]
    B --> C[TF-IDF Vectorization]
    C --> D[Model Prediction]
    D --> E[Result Display]
    E --> F[Confidence Visualization]
    E --> G[Triggered Words]
    E --> H[Recommendation]
```

**Key Components**:

1. **Model Loading**:
```python
@st.cache_resource
def load_model(model_path: str):
    """
    Load the trained model artifact.
    Cached to avoid reloading on every interaction.
    """
    try:
        with open(model_path, 'rb') as f:
            artifact = pickle.load(f)
        return artifact
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}")
        st.info("Please train the model first using the training notebook.")
        st.stop()
```

2. **Prediction Pipeline**:
```python
def predict_text(text: str, artifact: dict) -> dict:
    """
    Complete prediction pipeline.
    
    Args:
        text: Raw input text
        artifact: Loaded model artifact
        
    Returns:
        Dictionary with prediction, confidence, and metadata
    """
    # Preprocess
    preprocessed = artifact['preprocessing_function'](text)
    
    # Vectorize
    vectorized = artifact['vectorizer'].transform([preprocessed])
    
    # Convert to dense array for manual model
    X = vectorized.toarray()
    
    # Predict
    model_weights = artifact['model']['weights']
    model_bias = artifact['model']['bias']
    
    # Manual prediction
    z = X.dot(model_weights) + model_bias
    probability = 1 / (1 + np.exp(-z))
    prediction = int(probability >= 0.5)
    
    return {
        'prediction': prediction,
        'probability': float(probability),
        'confidence': float(probability if prediction == 1 else 1 - probability),
        'preprocessed_text': preprocessed
    }
```

3. **UI Layout**:

**Header Section**:
- Application title and description
- SafeNet Analytics branding

**Sidebar**:
- Navigation menu (Live Detection, Analytics, System Info, About)
- Quick stats (model accuracy, precision, analyses count)

**Main Content** (Live Detection Page):
- Text input area (type or select examples)
- Analyze button
- Results display:
  - Risk level indicator (High/Moderate/Low/Safe)
  - Confidence gauge visualization
  - Flagged terms
  - Recommendation for action

**Analytics Page**:
- Model performance metrics
- Confusion matrix visualization
- Top cyberbullying indicators
- Top safe content indicators
- Dataset distribution

**System Info Page**:
- Model details (algorithm, features, training time)
- Dataset information
- Performance targets vs achieved
- Known limitations
- Model configuration

**About Page**:
- System overview
- How it works
- Ethical considerations
- Academic context
- References

4. **Visual Design**:
```python
# Risk level styling
RISK_STYLES = {
    'high': {
        'background': '#fff5f5',
        'border_color': '#e53e3e',
        'icon': '⚠️',
        'title': 'HIGH RISK - Likely Cyberbullying'
    },
    'moderate': {
        'background': '#fffaf0',
        'border_color': '#ed8936',
        'icon': '⚠️',
        'title': 'MODERATE RISK - Possible Cyberbullying'
    },
    'low': {
        'background': '#fffff0',
        'border_color': '#ecc94b',
        'icon': '⚠️',
        'title': 'LOW RISK - Review Recommended'
    },
    'safe': {
        'background': '#f0fff4',
        'border_color': '#48bb78',
        'icon': '✅',
        'title': 'SAFE CONTENT - Not Cyberbullying'
    }
}
```

**Inputs**:
- `models/cyberbullying_model_YYYYMMDD_HHMMSS.pkl`
- User text input

**Outputs**:
- Prediction result with confidence
- Visual indicators and recommendations
- Analysis history

---

### 7. Shared Utilities (`src/`)

**preprocessing.py**:
```python
def preprocess_text(text: str) -> str:
    """Shared text preprocessing function used across notebooks and dashboard."""
    
def remove_stopwords(text: str, keep_words: set = None) -> str:
    """Remove stop words while preserving important context words."""
    
def anonymize_usernames(text: str) -> str:
    """Replace @username with <user> token."""
    
def handle_urls(text: str) -> str:
    """Replace URLs with <url> token."""
```

**utils.py**:
```python
def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    
def create_timestamp() -> str:
    """Generate timestamp for file naming."""
    
def ensure_directory_exists(path: str) -> None:
    """Create directory if it doesn't exist."""
```

## Data Models

### Dataset Schema

**Raw Dataset** (`cyberbullying_tweets.csv`):
```python
{
    'tweet_text': str,           # Raw tweet content
    'cyberbullying_type': str    # Category label
}
```

**Categories**:
- `religion`: Religious-based cyberbullying
- `age`: Age-based cyberbullying
- `gender`: Gender-based cyberbullying
- `ethnicity`: Ethnicity-based cyberbullying
- `not_cyberbullying`: Safe content
- `other_cyberbullying`: Other forms of cyberbullying

**Cleaned Dataset** (`cleaned_tweets.csv`):
```python
{
    'tweet_text': str,           # Original text
    'cyberbullying_type': str,   # Category label
    'tweet_length': int,         # Character count
    'word_count': int            # Word count
}
```

**Vectorized Features** (`vectorized_features.npz`):
```python
{
    'X_train': scipy.sparse.csr_matrix,  # Training features (sparse)
    'X_test': scipy.sparse.csr_matrix,   # Test features (sparse)
    'y_train': np.ndarray,               # Training labels (binary)
    'y_test': np.ndarray,                # Test labels (binary)
    'feature_names': np.ndarray,         # Vocabulary
    'vectorizer': TfidfVectorizer        # Fitted vectorizer
}
```

### Model Artifact Schema

**Model PKL File**:
```python
{
    'model': {
        'weights': np.ndarray,           # Shape: (n_features,)
        'bias': float,                   # Scalar
        'learning_rate': float,
        'n_iterations': int,
        'cost_history': list             # Cost per iteration
    },
    'vectorizer': TfidfVectorizer,       # Fitted vectorizer
    'hyperparameters': dict,             # Training configuration
    'metadata': {
        'training_date': str,            # ISO format timestamp
        'training_samples': int,
        'test_samples': int,
        'vocabulary_size': int,
        'test_accuracy': float,
        'test_precision': float,
        'test_recall': float,
        'test_f1': float
    },
    'preprocessing_function': callable   # Text preprocessing function
}
```

## Error Handling

### Data Cleaning Notebook

**Error Scenarios**:
1. **Missing Dataset File**:
   - Check: File exists at `data/cyberbullying_tweets.csv`
   - Action: Display error message with expected file path
   
2. **Missing Columns**:
   - Check: `tweet_text` and `cyberbullying_type` columns present
   - Action: Raise ValueError with missing column names
   
3. **Invalid Categories**:
   - Check: All six expected categories present
   - Action: Display warning with missing categories

4. **Excessive Missing Values**:
   - Check: Missing values < 5% of dataset
   - Action: Display warning and handle appropriately

### Feature Engineering Notebook

**Error Scenarios**:
1. **Empty Text After Preprocessing**:
   - Check: Preprocessed text length > 0
   - Action: Replace with placeholder or remove sample
   
2. **Vectorization Failure**:
   - Check: Vocabulary size > 0
   - Action: Adjust TF-IDF parameters or check preprocessing

### Model Training Notebook

**Error Scenarios**:
1. **Gradient Explosion**:
   - Check: Cost values remain finite
   - Action: Reduce learning rate or clip gradients
   
2. **Non-Convergence**:
   - Check: Cost decreasing over iterations
   - Action: Increase iterations or adjust learning rate
   
3. **Numerical Instability**:
   - Check: Sigmoid inputs within reasonable range
   - Action: Clip values before exponential

### Streamlit Dashboard

**Error Scenarios**:
1. **Model File Not Found**:
   - Check: PKL file exists in models directory
   - Action: Display error with instructions to train model
   
2. **Invalid Model Format**:
   - Check: PKL contains required keys
   - Action: Display error and request model retraining
   
3. **Empty Input Text**:
   - Check: User input length > 0
   - Action: Display warning message
   
4. **Prediction Failure**:
   - Check: Prediction pipeline completes successfully
   - Action: Display error and log details

## Testing Strategy

This project involves manual implementation of mathematical algorithms, data processing pipelines, and model serialization. We will use a dual testing approach:

### Unit Tests

Unit tests will focus on:
- **Specific examples**: Verify correct behavior with known inputs
- **Edge cases**: Empty strings, special characters, extreme values
- **Integration points**: Data flow between components
- **Error conditions**: Invalid inputs, missing files

**Example Unit Tests**:
```python
def test_preprocess_text_removes_urls():
    text = "Check this out http://example.com"
    result = preprocess_text(text)
    assert "<url>" in result
    assert "http" not in result

def test_sigmoid_returns_probability():
    model = ManualLogisticRegression()
    result = model.sigmoid(np.array([0]))
    assert result == 0.5

def test_model_serialization_roundtrip():
    # Train model
    model = ManualLogisticRegression()
    model.fit(X_train, y_train)
    
    # Serialize
    with open('test_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Deserialize
    with open('test_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    
    # Verify predictions match
    assert np.array_equal(
        model.predict(X_test),
        loaded_model.predict(X_test)
    )
```

### Property-Based Tests

Property-based tests will verify universal properties across many generated inputs. We will use **Hypothesis** for Python property-based testing.

**Configuration**:
- Minimum 100 iterations per property test
- Each test references its design document property
- Tag format: `# Feature: cyberbullying-detection-pipeline, Property {number}: {property_text}`

**Test Organization**:
```
tests/
├── unit/
│   ├── test_preprocessing.py
│   ├── test_logistic_regression.py
│   └── test_utils.py
└── property/
    ├── test_preprocessing_properties.py
    ├── test_logistic_regression_properties.py
    └── test_serialization_properties.py
```



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property Reflection

After analyzing all acceptance criteria, I identified the following property categories:
- **Mathematical correctness**: Sigmoid, cost function, gradient computation
- **Data transformation**: Preprocessing, vectorization, serialization
- **Algorithm behavior**: Gradient descent convergence, prediction consistency
- **Reproducibility**: Deterministic results with same configuration

Several redundant properties were consolidated:
- Multiple threshold checks (9.5, 9.6) → Single threshold property
- Multiple serialization checks (10.1, 10.2, 10.3) → Single round-trip property
- Multiple preprocessing consistency checks (4.2, 11.4) → Single preprocessing property

### Property 1: Sigmoid Symmetry

*For any* real number z, the sigmoid function SHALL satisfy the symmetry property: σ(-z) = 1 - σ(z)

**Validates: Requirements 5.1**

### Property 2: Sigmoid Range

*For any* real number z, the sigmoid function SHALL return a value strictly between 0 and 1 (exclusive), except σ(0) = 0.5

**Validates: Requirements 5.1**

### Property 3: Cost Function Non-Negativity

*For any* set of true labels and predicted probabilities, the binary cross-entropy cost function SHALL return a non-negative scalar value

**Validates: Requirements 5.2, 8.1**

### Property 4: Cost Function Numerical Stability

*For any* set of true labels and predicted probabilities (including edge cases with probabilities at 0 or 1), the cost function SHALL return a finite value without producing NaN or Inf

**Validates: Requirements 8.3**

### Property 5: Gradient Descent Convergence

*For any* linearly separable training dataset and appropriate learning rate, gradient descent SHALL produce a decreasing sequence of cost values over iterations

**Validates: Requirements 5.3, 7.3, 7.4, 7.5, 7.6**

### Property 6: Weight Update Formula

*For any* current weights, computed gradients, and learning rate, the weight update SHALL follow the formula: w_new = w_old - learning_rate * gradient

**Validates: Requirements 5.5, 7.6**

### Property 7: Prediction Threshold Consistency

*For any* feature vector, if the predicted probability is greater than or equal to 0.5, the class prediction SHALL be 1; otherwise, it SHALL be 0

**Validates: Requirements 9.5, 9.6**

### Property 8: Linear Combination Correctness

*For any* feature matrix X, weight vector w, and bias b, the linear combination SHALL equal X·w + b

**Validates: Requirements 9.2**

### Property 9: Preprocessing Idempotence

*For any* text string, applying the preprocessing function twice SHALL produce the same result as applying it once: preprocess(preprocess(text)) = preprocess(text)

**Validates: Requirements 4.2, 11.4**

### Property 10: Deduplication Completeness

*For any* dataset containing duplicate rows, after deduplication, no duplicate rows SHALL remain

**Validates: Requirements 2.3**

### Property 11: Binary Label Mapping

*For any* dataset with the six cyberbullying categories, creating binary labels SHALL map "not_cyberbullying" to 0 and all other categories to 1

**Validates: Requirements 4.4**

### Property 12: Stratification Preservation

*For any* dataset split with stratification, the class proportions in training and test sets SHALL match the original dataset proportions within a tolerance of 5%

**Validates: Requirements 4.5**

### Property 13: Model Serialization Round-Trip

*For any* trained model with weights w and bias b, serializing to .pkl and deserializing SHALL preserve the weights and bias exactly: deserialize(serialize(model)).weights = model.weights

**Validates: Requirements 6.8, 10.1, 10.2, 10.3**

### Property 14: Prediction Consistency After Serialization

*For any* trained model and test dataset, predictions before serialization SHALL equal predictions after deserialization and reloading: model.predict(X) = loaded_model.predict(X)

**Validates: Requirements 6.8, 10.1**

### Property 15: Vectorizer Serialization Round-Trip

*For any* fitted TF-IDF vectorizer, serializing and deserializing SHALL preserve the vocabulary and produce identical feature vectors for the same input text

**Validates: Requirements 10.2**

### Property 16: Preprocessing Function Serialization

*For any* text input, the preprocessing function after serialization SHALL produce the same output as before serialization

**Validates: Requirements 10.3**

### Property 17: TF-IDF Vocabulary Consistency

*For any* text corpus, fitting a TF-IDF vectorizer with the same parameters SHALL produce a vocabulary of consistent size (within the max_features limit)

**Validates: Requirements 4.3**

### Property 18: Feature Matrix Dimensions

*For any* text corpus of m samples vectorized with vocabulary size n, the feature matrix SHALL have dimensions m × n

**Validates: Requirements 4.3**

### Property 19: Reproducibility with Fixed Seed

*For any* pipeline execution with the same random seed and hyperparameters, all random operations (train-test split, weight initialization) SHALL produce identical results

**Validates: Requirements 15.1, 15.5**

### Property 20: Hyperparameter Preservation

*For any* trained model artifact, the serialized hyperparameters SHALL be preserved exactly after deserialization

**Validates: Requirements 15.4**

### Property 21: CSV Export Round-Trip

*For any* cleaned dataset, exporting to CSV and re-importing SHALL preserve all data values (within floating-point precision)

**Validates: Requirements 2.6**

### Property 22: Missing Value Handling Consistency

*For any* dataset with missing values in the same positions, the missing value handling function SHALL produce consistent results

**Validates: Requirements 2.4**

### Property 23: Dashboard Preprocessing Consistency

*For any* text input, preprocessing in the dashboard SHALL produce the same result as preprocessing during training

**Validates: Requirements 11.4, 11.5**

### Property 24: Gradient Computation Correctness

*For any* feature matrix X, true labels y, and predicted probabilities ŷ, the gradient SHALL equal (1/m) * X^T · (ŷ - y)

**Validates: Requirements 7.5**

### Property 25: Cost Average Correctness

*For any* set of individual sample losses, the total cost SHALL equal the arithmetic mean of all sample losses

**Validates: Requirements 8.5**

## Testing Strategy (Continued)

### Property-Based Test Library

We will use **Hypothesis** for Python property-based testing with the following configuration:

```python
from hypothesis import given, settings, strategies as st
import hypothesis.extra.numpy as npst

# Global settings
settings.register_profile("default", max_examples=100, deadline=None)
settings.load_profile("default")
```

### Example Property Tests

**Test 1: Sigmoid Symmetry (Property 1)**
```python
# Feature: cyberbullying-detection-pipeline, Property 1: Sigmoid Symmetry
@given(z=st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_sigmoid_symmetry(z):
    model = ManualLogisticRegression()
    sigma_z = model.sigmoid(np.array([z]))[0]
    sigma_neg_z = model.sigmoid(np.array([-z]))[0]
    
    assert np.isclose(sigma_neg_z, 1 - sigma_z, rtol=1e-5)
```

**Test 2: Preprocessing Idempotence (Property 9)**
```python
# Feature: cyberbullying-detection-pipeline, Property 9: Preprocessing Idempotence
@given(text=st.text(min_size=0, max_size=1000))
@settings(max_examples=100)
def test_preprocessing_idempotence(text):
    from src.preprocessing import preprocess_text
    
    once = preprocess_text(text)
    twice = preprocess_text(once)
    
    assert once == twice
```

**Test 3: Model Serialization Round-Trip (Property 13)**
```python
# Feature: cyberbullying-detection-pipeline, Property 13: Model Serialization Round-Trip
@given(
    n_features=st.integers(min_value=10, max_value=100),
    n_samples=st.integers(min_value=50, max_value=200)
)
@settings(max_examples=100)
def test_model_serialization_roundtrip(n_features, n_samples):
    # Generate random training data
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    # Train model
    model = ManualLogisticRegression(learning_rate=0.01, n_iterations=10)
    model.fit(X, y)
    
    # Serialize
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
        pickle.dump(model, f)
        temp_path = f.name
    
    # Deserialize
    with open(temp_path, 'rb') as f:
        loaded_model = pickle.load(f)
    
    # Verify weights and bias preserved
    assert np.allclose(model.weights, loaded_model.weights)
    assert np.isclose(model.bias, loaded_model.bias)
    
    # Cleanup
    os.unlink(temp_path)
```

**Test 4: Gradient Descent Convergence (Property 5)**
```python
# Feature: cyberbullying-detection-pipeline, Property 5: Gradient Descent Convergence
@given(
    n_features=st.integers(min_value=5, max_value=20),
    n_samples=st.integers(min_value=50, max_value=100),
    learning_rate=st.floats(min_value=0.001, max_value=0.1)
)
@settings(max_examples=100)
def test_gradient_descent_convergence(n_features, n_samples, learning_rate):
    # Generate linearly separable data
    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features)
    y = (X.dot(true_weights) > 0).astype(int)
    
    # Train model
    model = ManualLogisticRegression(learning_rate=learning_rate, n_iterations=100)
    model.fit(X, y)
    
    # Verify cost decreases (allowing for some noise in early iterations)
    cost_history = model.cost_history
    
    # Check that final cost is less than initial cost
    assert cost_history[-1] < cost_history[0]
    
    # Check that cost generally decreases (allow some fluctuation)
    # Use moving average to smooth out noise
    window_size = 10
    if len(cost_history) >= window_size * 2:
        early_avg = np.mean(cost_history[:window_size])
        late_avg = np.mean(cost_history[-window_size:])
        assert late_avg < early_avg
```

**Test 5: Stratification Preservation (Property 12)**
```python
# Feature: cyberbullying-detection-pipeline, Property 12: Stratification Preservation
@given(
    n_samples=st.integers(min_value=100, max_value=500),
    class_0_ratio=st.floats(min_value=0.2, max_value=0.8)
)
@settings(max_examples=100)
def test_stratification_preservation(n_samples, class_0_ratio):
    # Generate dataset with specific class ratio
    n_class_0 = int(n_samples * class_0_ratio)
    n_class_1 = n_samples - n_class_0
    
    X = np.random.randn(n_samples, 10)
    y = np.array([0] * n_class_0 + [1] * n_class_1)
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X, y = X[indices], y[indices]
    
    # Split with stratification
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Check proportions
    original_ratio = np.mean(y == 0)
    train_ratio = np.mean(y_train == 0)
    test_ratio = np.mean(y_test == 0)
    
    tolerance = 0.05
    assert abs(train_ratio - original_ratio) < tolerance
    assert abs(test_ratio - original_ratio) < tolerance
```

### Test Coverage Summary

**Property-Based Tests** (25 properties):
- Mathematical functions: 8 properties
- Data transformations: 7 properties
- Serialization: 6 properties
- Algorithm behavior: 4 properties

**Unit Tests** (estimated 40+ tests):
- Data cleaning: 10 tests
- EDA: 7 tests
- Feature engineering: 8 tests
- Model training: 10 tests
- Dashboard: 5 tests

**Integration Tests** (estimated 5 tests):
- End-to-end pipeline execution
- Dashboard with real model
- Notebook sequence execution

**Total Test Coverage**: 70+ tests ensuring comprehensive validation



## Deployment and Usage

### Running the Pipeline

**Step 1: Environment Setup**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Step 2: Execute Notebooks in Sequence**
```bash
# Navigate to notebooks directory
cd notebooks

# Run notebooks in order
jupyter notebook 01_data_cleaning.ipynb
jupyter notebook 02_exploratory_analysis.ipynb
jupyter notebook 03_feature_engineering.ipynb
jupyter notebook 04_model_training.ipynb
```

**Step 3: Launch Dashboard**
```bash
# Navigate to dashboard directory
cd ../dashboard

# Run Streamlit app
streamlit run app.py
```

### Dependencies

**requirements.txt**:
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
streamlit>=1.10.0
plotly>=5.0.0
hypothesis>=6.50.0  # For property-based testing
pytest>=7.0.0       # For unit testing
```

### Configuration Files

**config.py** (shared configuration):
```python
# Random seed for reproducibility
RANDOM_SEED = 42

# Data paths
DATA_DIR = '../data'
RAW_DATA_PATH = f'{DATA_DIR}/cyberbullying_tweets.csv'
CLEANED_DATA_PATH = f'{DATA_DIR}/cleaned_tweets.csv'
FEATURES_PATH = f'{DATA_DIR}/vectorized_features.npz'

# Model paths
MODELS_DIR = '../models'

# Hyperparameters
HYPERPARAMETERS = {
    'learning_rate': 0.01,
    'n_iterations': 1000,
    'test_size': 0.2,
    'random_state': RANDOM_SEED,
    'threshold': 0.5
}

# TF-IDF parameters
TFIDF_PARAMS = {
    'max_features': 5000,
    'ngram_range': (1, 2),
    'min_df': 5,
    'max_df': 0.8,
    'analyzer': 'word'
}

# Categories
CATEGORIES = [
    'religion',
    'age',
    'gender',
    'ethnicity',
    'not_cyberbullying',
    'other_cyberbullying'
]
```

## Performance Considerations

### Computational Complexity

**Data Cleaning**: O(n) where n = number of tweets
- Duplicate detection: O(n log n)
- Missing value handling: O(n)

**Feature Engineering**: O(n * m) where n = number of tweets, m = average tweet length
- Text preprocessing: O(n * m)
- TF-IDF vectorization: O(n * m * v) where v = vocabulary size

**Model Training**: O(i * n * f) where i = iterations, n = samples, f = features
- Gradient descent: O(i * n * f)
- Cost computation: O(n)

**Prediction**: O(f) per sample where f = number of features
- Linear combination: O(f)
- Sigmoid: O(1)

### Memory Requirements

**Dataset**: ~50MB for 47,692 tweets
**Feature Matrix**: ~200MB for sparse TF-IDF representation (5000 features)
**Model Weights**: ~40KB for 5000 features
**Total Pipeline**: ~300MB peak memory usage

### Optimization Strategies

1. **Sparse Matrix Storage**: Use scipy.sparse for TF-IDF features
2. **Batch Processing**: Process data in chunks for large datasets
3. **Vectorized Operations**: Use numpy for all mathematical operations
4. **Caching**: Cache loaded models in Streamlit with @st.cache_resource
5. **Early Stopping**: Monitor cost convergence to stop training early

## Security and Privacy

### Data Privacy

1. **Username Anonymization**: Replace @username with <user> token
2. **URL Removal**: Replace URLs with <url> token to prevent tracking
3. **No PII Storage**: Do not store personally identifiable information
4. **Local Processing**: All processing happens locally, no external API calls

### Model Security

1. **Input Validation**: Validate all user inputs before processing
2. **Sanitization**: Remove potentially harmful characters from input
3. **Rate Limiting**: Implement rate limiting in production dashboard
4. **Model Versioning**: Track model versions for audit trail

### Ethical Considerations

1. **Bias Mitigation**: Regularly audit model for bias across demographics
2. **Transparency**: Provide explanations for predictions (flagged words)
3. **Human Oversight**: Use as flagging tool, not automated enforcement
4. **Appeal Process**: Allow users to appeal automated flags
5. **False Positive Awareness**: Acknowledge risk of silencing legitimate speech

## Monitoring and Maintenance

### Model Monitoring

**Metrics to Track**:
- Prediction distribution (% flagged as cyberbullying)
- Confidence score distribution
- Processing time per prediction
- Error rates and types

**Retraining Triggers**:
- Model performance degrades below threshold
- New cyberbullying patterns emerge
- Dataset grows significantly
- Bias detected in predictions

### Logging

**Training Logs**:
```python
{
    'timestamp': '2024-01-15T10:30:00',
    'model_version': 'v1.0',
    'hyperparameters': {...},
    'training_samples': 37462,
    'test_accuracy': 0.81,
    'training_time_seconds': 120
}
```

**Prediction Logs**:
```python
{
    'timestamp': '2024-01-15T14:22:33',
    'input_text_hash': 'abc123...',  # Hash for privacy
    'prediction': 1,
    'confidence': 0.87,
    'processing_time_ms': 45
}
```

## Future Enhancements

### Short-Term (1-3 months)

1. **Multi-Class Classification**: Predict specific cyberbullying types
2. **Confidence Calibration**: Improve probability calibration
3. **Feature Importance**: Add SHAP values for interpretability
4. **A/B Testing**: Compare manual vs sklearn implementation

### Medium-Term (3-6 months)

1. **Deep Learning**: Experiment with LSTM/BERT models
2. **Active Learning**: Incorporate user feedback for retraining
3. **Multi-Language Support**: Extend to non-English text
4. **Real-Time Monitoring**: Dashboard for live tweet streams

### Long-Term (6-12 months)

1. **Federated Learning**: Train on distributed data without centralization
2. **Adversarial Robustness**: Defend against evasion attacks
3. **Context Understanding**: Incorporate conversation context
4. **Multimodal Detection**: Analyze images and videos

## Appendix

### Mathematical Derivations

**Gradient of Binary Cross-Entropy**:

Given cost function:
```
J(w,b) = -1/m * Σ[y_i * log(σ(z_i)) + (1-y_i) * log(1-σ(z_i))]
```

Where z_i = w^T * x_i + b

Taking derivative with respect to w:
```
∂J/∂w = -1/m * Σ[y_i * (1/σ(z_i)) * σ'(z_i) * x_i - (1-y_i) * (1/(1-σ(z_i))) * σ'(z_i) * x_i]
```

Using σ'(z) = σ(z) * (1 - σ(z)):
```
∂J/∂w = -1/m * Σ[y_i * (1-σ(z_i)) * x_i - (1-y_i) * σ(z_i) * x_i]
      = -1/m * Σ[(y_i - σ(z_i)) * x_i]
      = 1/m * Σ[(σ(z_i) - y_i) * x_i]
      = 1/m * X^T * (ŷ - y)
```

### Notebook Templates

**Notebook Header Template**:
```markdown
# [Notebook Number]: [Notebook Title]

**Purpose**: [Brief description]

**Inputs**: 
- [Input file 1]
- [Input file 2]

**Outputs**:
- [Output file 1]
- [Output file 2]

**Author**: SafeNet Analytics Team
**Date**: [Date]
**Version**: 1.0

---

## Table of Contents
1. [Section 1]
2. [Section 2]
3. [Section 3]
```

### Code Style Guidelines

**Python Style**:
- Follow PEP 8 conventions
- Use type hints for function signatures
- Maximum line length: 88 characters (Black formatter)
- Docstring format: Google style

**Example Function**:
```python
def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Preprocess tweet text for model input.
    
    This function applies a series of text cleaning operations including
    lowercasing, URL removal, username anonymization, and optional
    stopword removal.
    
    Args:
        text: Raw tweet text to preprocess
        remove_stopwords: Whether to remove stop words (default: True)
        
    Returns:
        Preprocessed text string ready for vectorization
        
    Raises:
        ValueError: If text is None or empty
        
    Example:
        >>> preprocess_text("Check out @user's post http://example.com")
        'check <user> post <url>'
    """
    if not text:
        raise ValueError("Text cannot be None or empty")
    
    # Implementation...
    return processed_text
```

### Troubleshooting Guide

**Common Issues**:

1. **"Model file not found" in dashboard**
   - Solution: Run the model training notebook first
   - Check that .pkl file exists in models/ directory

2. **"Vocabulary mismatch" error**
   - Solution: Ensure same TF-IDF parameters used in training and inference
   - Retrain model if parameters changed

3. **Gradient descent not converging**
   - Solution: Reduce learning rate (try 0.001 instead of 0.01)
   - Increase number of iterations
   - Check for data scaling issues

4. **Memory error during vectorization**
   - Solution: Reduce max_features in TF-IDF
   - Process data in smaller batches
   - Use sparse matrix representation

5. **Slow dashboard predictions**
   - Solution: Ensure model is cached with @st.cache_resource
   - Check that vectorizer is loaded once, not per prediction
   - Profile code to identify bottlenecks

### References

**Academic Papers**:
- Hosmer, D. W., & Lemeshow, S. (2000). *Applied Logistic Regression*
- Jurafsky, D., & Martin, J. H. (2023). *Speech and Language Processing*
- Goodfellow, I., et al. (2016). *Deep Learning*

**Libraries**:
- NumPy: https://numpy.org/doc/
- Pandas: https://pandas.pydata.org/docs/
- Scikit-learn: https://scikit-learn.org/stable/
- Streamlit: https://docs.streamlit.io/
- Hypothesis: https://hypothesis.readthedocs.io/

**Ethical AI**:
- Partnership on AI: https://partnershiponai.org/
- ACM Code of Ethics: https://www.acm.org/code-of-ethics
- Fairness, Accountability, and Transparency in ML: https://www.fatml.org/

---

## Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2024-01-15 | SafeNet Analytics | Initial design document |

---

**End of Design Document**
