# Cyberbullying Detection Pipeline

A modular, well-organized machine learning pipeline for detecting cyberbullying in tweets using manual logistic regression implementation.

## Project Overview

This project restructures a monolithic cyberbullying detection system into a production-ready pipeline with:
- **Manual ML Implementation**: Logistic regression from scratch using gradient descent
- **Modular Architecture**: Separate notebooks for data cleaning, EDA, feature engineering, and model training
- **Production Dashboard**: Streamlit web application for real-time predictions
- **Comprehensive Testing**: Property-based and unit tests for correctness validation

## Project Structure

```
cyberbullying-detection-pipeline/
├── data/                                 # Data files
│   ├── cyberbullying_tweets.csv         # Raw dataset
│   ├── cleaned_tweets.csv               # Cleaned dataset
│   └── vectorized_features.npz          # Vectorized features
├── notebooks/                            # Jupyter notebooks
│   ├── 01_data_cleaning.ipynb          # Data cleaning and validation
│   ├── 02_exploratory_analysis.ipynb   # EDA and visualizations
│   ├── 03_feature_engineering.ipynb    # Text preprocessing and TF-IDF
│   └── 04_model_training.ipynb         # Manual logistic regression training
├── models/                               # Trained model artifacts
│   └── cyberbullying_model_*.pkl       # Serialized models
├── dashboard/                            # Streamlit dashboard
│   └── app.py                           # Dashboard application
├── src/                                  # Shared utilities
│   ├── __init__.py
│   ├── preprocessing.py                 # Text preprocessing functions
│   ├── logistic_regression.py          # Manual logistic regression
│   └── utils.py                         # Helper functions
├── tests/                                # Test suite
│   ├── unit/                            # Unit tests
│   └── property/                        # Property-based tests
├── README.md                             # This file
└── requirements.txt                      # Python dependencies
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Dataset

Place the `cyberbullying_tweets.csv` file in the `data/` directory.

## Usage

### Running the Pipeline

Execute the notebooks in sequence:

#### Step 1: Data Cleaning
```bash
jupyter notebook notebooks/01_data_cleaning.ipynb
```
- Loads raw dataset
- Removes duplicates and handles missing values
- Validates categories
- Exports cleaned dataset

#### Step 2: Exploratory Data Analysis
```bash
jupyter notebook notebooks/02_exploratory_analysis.ipynb
```
- Analyzes class distribution
- Visualizes tweet length patterns
- Creates word clouds per category
- Generates insights

#### Step 3: Feature Engineering
```bash
jupyter notebook notebooks/03_feature_engineering.ipynb
```
- Preprocesses text (lowercase, URL removal, username anonymization)
- Applies TF-IDF vectorization
- Creates binary labels
- Splits into train/test sets

#### Step 4: Model Training
```bash
jupyter notebook notebooks/04_model_training.ipynb
```
- Trains manual logistic regression
- Visualizes training progress
- Evaluates model performance
- Exports model artifact (.pkl)

### Launching the Dashboard

```bash
cd dashboard
streamlit run app.py
```

The dashboard provides:
- Real-time cyberbullying detection
- Confidence scores and risk indicators
- Model performance analytics
- Interpretability features (flagged words)

## Hyperparameters and Configuration

### Model Training
- **Learning Rate**: 0.01
- **Iterations**: 1000
- **Test Size**: 0.2 (20% of data)
- **Random Seed**: 42 (for reproducibility)

### TF-IDF Vectorization
- **Max Features**: 5000
- **N-gram Range**: (1, 2) - unigrams and bigrams
- **Min Document Frequency**: 5
- **Max Document Frequency**: 0.8

## Model Performance

Expected performance metrics:
- **Accuracy**: ~81%
- **Precision**: ~80%
- **Recall**: ~82%
- **F1-Score**: ~81%

## Ethical Considerations

This system should be used as a **flagging tool** for human review, not for automated decision-making:
- **False Positives**: May flag legitimate content
- **False Negatives**: May miss actual cyberbullying
- **Bias**: Regularly audit for demographic bias
- **Transparency**: Provide explanations for predictions
- **Appeals**: Allow users to contest automated flags

## Troubleshooting

### "Model file not found" in dashboard
- Run the model training notebook first
- Verify .pkl file exists in `models/` directory

### Gradient descent not converging
- Reduce learning rate (try 0.001)
- Increase number of iterations
- Check data scaling

### Memory errors during vectorization
- Reduce `max_features` in TF-IDF
- Use sparse matrix representation

## Testing

Run the test suite:

```bash
# Unit tests
pytest tests/unit/

# Property-based tests
pytest tests/property/

# All tests
pytest tests/
```

## References

- **Dataset**: Cyberbullying tweets dataset with 6 categories
- **Algorithm**: Manual logistic regression with gradient descent
- **Framework**: Scikit-learn (for utilities only, not LogisticRegression)
- **Dashboard**: Streamlit for web interface

## License

This project is for educational purposes demonstrating ML fundamentals and responsible AI practices.

## Acknowledgments

SafeNet Analytics Team - Responsible AI for Digital Safety
