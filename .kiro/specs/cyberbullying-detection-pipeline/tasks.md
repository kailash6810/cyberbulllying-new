# Implementation Plan: Cyberbullying Detection Pipeline

## Overview

This implementation plan transforms the cyberbullying detection system design into a series of incremental coding tasks. The pipeline consists of four Jupyter notebooks for data processing and model training, a manual logistic regression implementation, shared utility modules, and a Streamlit dashboard for real-time predictions.

## Tasks

- [ ] 1. Set up project structure and shared utilities
  - Create directory structure (data/, notebooks/, models/, dashboard/, src/, tests/)
  - Create src/__init__.py
  - Create requirements.txt with all dependencies
  - Create README.md with project overview and setup instructions
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 14.5, 14.6, 14.7_

- [ ] 2. Implement shared preprocessing utilities
  - [ ] 2.1 Create src/preprocessing.py with text preprocessing functions
    - Implement preprocess_text() function (lowercase, URL removal, username anonymization, special character handling)
    - Implement remove_stopwords() function
    - Implement anonymize_usernames() function
    - Implement handle_urls() function
    - Add docstrings for all functions
    - _Requirements: 4.2, 13.1, 13.4, 13.5, 14.1_
  
  - [ ]* 2.2 Write property test for preprocessing idempotence
    - **Property 9: Preprocessing Idempotence**
    - **Validates: Requirements 4.2, 11.4**
  
  - [ ]* 2.3 Write unit tests for preprocessing functions
    - Test URL removal, username anonymization, special character handling
    - Test edge cases (empty strings, special characters only)
    - _Requirements: 4.2_

- [ ] 3. Implement manual logistic regression
  - [ ] 3.1 Create src/logistic_regression.py with ManualLogisticRegression class
    - Implement __init__() with learning_rate and n_iterations parameters
    - Implement sigmoid() activation function
    - Implement compute_cost() for binary cross-entropy
    - Implement compute_gradients() for weight and bias gradients
    - Implement fit() method with gradient descent
    - Implement predict_proba() and predict() methods
    - Add comprehensive docstrings with mathematical formulas
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 14.2, 14.3, 14.4_
  
  - [ ]* 3.2 Write property test for sigmoid symmetry
    - **Property 1: Sigmoid Symmetry**
    - **Validates: Requirements 5.1**
  
  - [ ]* 3.3 Write property test for sigmoid range
    - **Property 2: Sigmoid Range**
    - **Validates: Requirements 5.1**
  
  - [ ]* 3.4 Write property test for cost function non-negativity
    - **Property 3: Cost Function Non-Negativity**
    - **Validates: Requirements 5.2, 8.1**
  
  - [ ]* 3.5 Write property test for cost function numerical stability
    - **Property 4: Cost Function Numerical Stability**
    - **Validates: Requirements 8.3**
  
  - [ ]* 3.6 Write property test for weight update formula
    - **Property 6: Weight Update Formula**
    - **Validates: Requirements 5.5, 7.6**
  
  - [ ]* 3.7 Write property test for prediction threshold consistency
    - **Property 7: Prediction Threshold Consistency**
    - **Validates: Requirements 9.5, 9.6**
  
  - [ ]* 3.8 Write property test for linear combination correctness
    - **Property 8: Linear Combination Correctness**
    - **Validates: Requirements 9.2**
  
  - [ ]* 3.9 Write property test for gradient computation correctness
    - **Property 24: Gradient Computation Correctness**
    - **Validates: Requirements 7.5**
  
  - [ ]* 3.10 Write property test for cost average correctness
    - **Property 25: Cost Average Correctness**
    - **Validates: Requirements 8.5**
  
  - [ ]* 3.11 Write unit tests for logistic regression
    - Test sigmoid with known values
    - Test cost function with edge cases
    - Test gradient descent convergence on simple dataset
    - _Requirements: 5.1, 5.2, 5.3_

- [ ] 4. Create shared utility functions
  - [ ] 4.1 Create src/utils.py with helper functions
    - Implement set_random_seed() for reproducibility
    - Implement create_timestamp() for file naming
    - Implement ensure_directory_exists() for directory creation
    - Add docstrings for all functions
    - _Requirements: 13.4, 13.5, 15.1_
  
  - [ ]* 4.2 Write unit tests for utility functions
    - Test random seed setting produces consistent results
    - Test timestamp format
    - Test directory creation
    - _Requirements: 15.1_

- [ ] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement data cleaning notebook
  - [ ] 6.1 Create notebooks/01_data_cleaning.ipynb
    - Add markdown cells explaining purpose and steps
    - Import libraries (pandas, numpy, matplotlib)
    - Load cyberbullying_tweets.csv from data directory
    - Verify dataset contains tweet_text and cyberbullying_type columns
    - Check for missing values and handle appropriately
    - Remove duplicate tweets
    - Verify all six categories are present
    - Add tweet_length and word_count columns
    - Display summary statistics
    - Export cleaned dataset to data/cleaned_tweets.csv
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 14.1_
  
  - [ ]* 6.2 Write property test for deduplication completeness
    - **Property 10: Deduplication Completeness**
    - **Validates: Requirements 2.3**
  
  - [ ]* 6.3 Write property test for CSV export round-trip
    - **Property 21: CSV Export Round-Trip**
    - **Validates: Requirements 2.6**
  
  - [ ]* 6.4 Write property test for missing value handling consistency
    - **Property 22: Missing Value Handling Consistency**
    - **Validates: Requirements 2.4**
  
  - [ ]* 6.5 Write unit tests for data cleaning functions
    - Test duplicate detection
    - Test missing value handling
    - Test category verification
    - _Requirements: 2.3, 2.4, 2.5_

- [ ] 7. Implement exploratory data analysis notebook
  - [ ] 7.1 Create notebooks/02_exploratory_analysis.ipynb
    - Add markdown cells explaining purpose and steps
    - Import libraries (pandas, numpy, matplotlib, seaborn, wordcloud)
    - Load cleaned_tweets.csv
    - Create bar chart for category distribution
    - Create histogram for tweet length distribution by category
    - Display sample tweets from each category (3 per category)
    - Analyze tweet length distributions across categories
    - Create word clouds for top words per category
    - Create box plot for tweet length comparison
    - Create heatmap for class balance analysis
    - Display insights summary
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 14.1_
  
  - [ ]* 7.2 Write unit tests for EDA functions
    - Test visualization generation
    - Test word frequency extraction
    - Test sample tweet display
    - _Requirements: 3.2, 3.3, 3.4, 3.5_

- [ ] 8. Implement feature engineering notebook
  - [ ] 8.1 Create notebooks/03_feature_engineering.ipynb
    - Add markdown cells explaining purpose and steps
    - Import libraries and preprocessing functions from src/preprocessing.py
    - Load cleaned_tweets.csv
    - Apply preprocess_text() to all tweets
    - Create binary labels (not_cyberbullying=0, others=1)
    - Initialize TfidfVectorizer with specified parameters (max_features=5000, ngram_range=(1,2), min_df=5, max_df=0.8)
    - Fit and transform text to TF-IDF features
    - Split data into train/test sets with stratification (test_size=0.2, random_state=42)
    - Display vocabulary size and feature matrix dimensions
    - Export vectorized features to data/vectorized_features.npz
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 14.1_
  
  - [ ]* 8.2 Write property test for binary label mapping
    - **Property 11: Binary Label Mapping**
    - **Validates: Requirements 4.4**
  
  - [ ]* 8.3 Write property test for stratification preservation
    - **Property 12: Stratification Preservation**
    - **Validates: Requirements 4.5**
  
  - [ ]* 8.4 Write property test for TF-IDF vocabulary consistency
    - **Property 17: TF-IDF Vocabulary Consistency**
    - **Validates: Requirements 4.3**
  
  - [ ]* 8.5 Write property test for feature matrix dimensions
    - **Property 18: Feature Matrix Dimensions**
    - **Validates: Requirements 4.3**
  
  - [ ]* 8.6 Write unit tests for feature engineering functions
    - Test binary label creation
    - Test TF-IDF vectorization
    - Test train-test split
    - _Requirements: 4.3, 4.4, 4.5_

- [ ] 9. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 10. Implement model training notebook
  - [ ] 10.1 Create notebooks/04_model_training.ipynb
    - Add markdown cells explaining purpose and steps
    - Import libraries and ManualLogisticRegression from src/logistic_regression.py
    - Load vectorized features from data/vectorized_features.npz
    - Convert sparse matrices to dense arrays
    - Define hyperparameters (learning_rate=0.01, n_iterations=1000, random_state=42)
    - Initialize ManualLogisticRegression with hyperparameters
    - Train model using fit() method
    - Plot cost curve showing training progress
    - Evaluate model on test set (accuracy, precision, recall, F1-score)
    - Display confusion matrix visualization
    - Create model artifact dictionary with model, vectorizer, hyperparameters, metadata, and preprocessing function
    - Serialize model artifact to models/cyberbullying_model_YYYYMMDD_HHMMSS.pkl
    - Display file path and size of exported model
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 14.1, 15.2, 15.3, 15.4_
  
  - [ ]* 10.2 Write property test for gradient descent convergence
    - **Property 5: Gradient Descent Convergence**
    - **Validates: Requirements 5.3, 7.3, 7.4, 7.5, 7.6**
  
  - [ ]* 10.3 Write property test for model serialization round-trip
    - **Property 13: Model Serialization Round-Trip**
    - **Validates: Requirements 6.8, 10.1, 10.2, 10.3**
  
  - [ ]* 10.4 Write property test for prediction consistency after serialization
    - **Property 14: Prediction Consistency After Serialization**
    - **Validates: Requirements 6.8, 10.1**
  
  - [ ]* 10.5 Write property test for vectorizer serialization round-trip
    - **Property 15: Vectorizer Serialization Round-Trip**
    - **Validates: Requirements 10.2**
  
  - [ ]* 10.6 Write property test for preprocessing function serialization
    - **Property 16: Preprocessing Function Serialization**
    - **Validates: Requirements 10.3**
  
  - [ ]* 10.7 Write property test for reproducibility with fixed seed
    - **Property 19: Reproducibility with Fixed Seed**
    - **Validates: Requirements 15.1, 15.5**
  
  - [ ]* 10.8 Write property test for hyperparameter preservation
    - **Property 20: Hyperparameter Preservation**
    - **Validates: Requirements 15.4**
  
  - [ ]* 10.9 Write unit tests for model training functions
    - Test model loading from .npz file
    - Test model evaluation metrics
    - Test model serialization
    - _Requirements: 6.1, 6.5, 6.8_

- [ ] 11. Implement Streamlit dashboard
  - [ ] 11.1 Create dashboard/app.py with model loading and prediction pipeline
    - Import libraries (streamlit, pickle, numpy, pandas)
    - Implement load_model() function with @st.cache_resource decorator
    - Implement predict_text() function for complete prediction pipeline
    - Handle model file not found error with user-friendly message
    - _Requirements: 11.1, 11.2, 13.2, 13.3_
  
  - [ ] 11.2 Implement dashboard header and sidebar
    - Create header with application title and description
    - Create sidebar with navigation menu (Live Detection, Analytics, System Info, About)
    - Display quick stats in sidebar (model accuracy, precision, analyses count)
    - _Requirements: 12.1_
  
  - [ ] 11.3 Implement Live Detection page
    - Create text input area for user input
    - Provide example texts for testing
    - Add "Analyze" button
    - Preprocess input text using loaded preprocessing function
    - Vectorize text using loaded TF-IDF vectorizer
    - Generate prediction using loaded model weights
    - Display prediction result (cyberbullying or not) with confidence score
    - Display risk level indicator with color coding (High/Moderate/Low/Safe)
    - Display confidence gauge visualization
    - Display flagged words that contributed to classification
    - Display recommendation for action
    - Maintain session history of recent analyses
    - Ensure prediction completes within 2 seconds
    - _Requirements: 11.3, 11.4, 11.5, 11.6, 11.7, 11.8, 12.2, 12.4, 12.5, 12.6, 12.7_
  
  - [ ] 11.4 Implement Analytics page
    - Display model performance metrics (accuracy, precision, recall, F1-score)
    - Display confusion matrix visualization
    - Display top cyberbullying indicators (words with highest weights)
    - Display top safe content indicators (words with lowest weights)
    - Display dataset distribution chart
    - _Requirements: 12.3_
  
  - [ ] 11.5 Implement System Info and About pages
    - System Info: Display model details, dataset information, performance targets, known limitations, model configuration
    - About: Display system overview, how it works, ethical considerations, academic context, references
    - _Requirements: 12.1_
  
  - [ ]* 11.6 Write property test for dashboard preprocessing consistency
    - **Property 23: Dashboard Preprocessing Consistency**
    - **Validates: Requirements 11.4, 11.5**
  
  - [ ]* 11.7 Write unit tests for dashboard functions
    - Test model loading
    - Test prediction pipeline
    - Test error handling for missing model
    - Test empty input handling
    - _Requirements: 11.1, 11.2, 11.3_

- [ ] 12. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 13. Create project documentation
  - [ ] 13.1 Update README.md with comprehensive documentation
    - Add project overview and goals
    - Document project structure
    - Add setup instructions (virtual environment, dependencies)
    - Document how to run notebooks in sequence
    - Document how to launch Streamlit dashboard
    - Add usage examples
    - Document hyperparameters and configuration
    - Add troubleshooting guide
    - Add references and acknowledgments
    - _Requirements: 14.5, 14.6, 14.7_
  
  - [ ] 13.2 Create requirements.txt with all dependencies
    - Add numpy>=1.21.0
    - Add pandas>=1.3.0
    - Add scikit-learn>=1.0.0
    - Add matplotlib>=3.4.0
    - Add seaborn>=0.11.0
    - Add streamlit>=1.10.0
    - Add plotly>=5.0.0
    - Add hypothesis>=6.50.0 (for property-based testing)
    - Add pytest>=7.0.0 (for unit testing)
    - Add wordcloud>=1.8.0
    - _Requirements: 1.1_

- [ ] 14. Final integration and validation
  - [ ] 14.1 Run complete pipeline end-to-end
    - Execute all notebooks in sequence (01 → 02 → 03 → 04)
    - Verify all intermediate files are created correctly
    - Verify model artifact is created successfully
    - Launch Streamlit dashboard and test predictions
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  
  - [ ]* 14.2 Write integration tests
    - Test end-to-end pipeline execution
    - Test dashboard with real model
    - Test notebook sequence execution
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

- [ ] 15. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties (25 total)
- Unit tests validate specific examples and edge cases
- The implementation uses Python with manual logistic regression (no sklearn.linear_model.LogisticRegression)
- All notebooks include markdown documentation explaining purpose and steps
- Shared utilities promote code reusability across notebooks and dashboard
- Model serialization enables deployment without retraining
