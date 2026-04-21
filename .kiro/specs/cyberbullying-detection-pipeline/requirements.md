# Requirements Document

## Introduction

This document specifies the requirements for restructuring a monolithic cyberbullying detection system into a modular, well-organized pipeline. The current system consists of single Python files for analysis, visualization, and a Streamlit dashboard using sklearn's LogisticRegression. The restructured system will separate concerns into distinct Jupyter notebooks, implement logistic regression manually from scratch, and create a production-ready model export/import workflow.

## Glossary

- **Pipeline**: The complete cyberbullying detection system from data ingestion to prediction
- **Data_Cleaning_Notebook**: Jupyter notebook responsible for loading and cleaning the raw tweet dataset
- **EDA_Notebook**: Jupyter notebook for exploratory data analysis and visualization
- **Feature_Engineering_Notebook**: Jupyter notebook for text preprocessing and TF-IDF vectorization
- **Model_Training_Notebook**: Jupyter notebook implementing manual logistic regression training
- **Manual_Logistic_Regression**: Custom implementation of logistic regression using gradient descent without sklearn's LogisticRegression class
- **Gradient_Descent**: Optimization algorithm implemented manually to train the logistic regression model
- **Cost_Function**: Loss function (binary cross-entropy) implemented manually to measure model performance
- **Prediction_Function**: Sigmoid-based prediction function implemented manually
- **Model_Artifact**: Serialized .pkl file containing the trained model and vectorizer
- **Streamlit_Dashboard**: Web application that loads the model artifact and provides real-time predictions
- **Project_Structure**: Organized folder hierarchy separating notebooks, data, models, and dashboard code
- **Dataset**: cyberbullying_tweets.csv containing tweet_text and cyberbullying_type columns
- **Categories**: Six classification labels (religion, age, gender, ethnicity, not_cyberbullying, other_cyberbullying)

## Requirements

### Requirement 1: Project Structure Organization

**User Story:** As a developer, I want a well-organized folder structure, so that I can easily navigate and maintain the project components.

#### Acceptance Criteria

1. THE Pipeline SHALL create a root project directory with subdirectories for data, notebooks, models, and dashboard
2. THE Pipeline SHALL place all Jupyter notebooks in a dedicated notebooks directory
3. THE Pipeline SHALL place the dataset file in a dedicated data directory
4. THE Pipeline SHALL place exported model artifacts in a dedicated models directory
5. THE Pipeline SHALL place the Streamlit dashboard code in a dedicated dashboard directory

### Requirement 2: Data Cleaning Notebook

**User Story:** As a data scientist, I want a dedicated notebook for data cleaning, so that I can ensure data quality before analysis.

#### Acceptance Criteria

1. THE Data_Cleaning_Notebook SHALL load the cyberbullying_tweets.csv file from the data directory
2. THE Data_Cleaning_Notebook SHALL verify the dataset contains tweet_text and cyberbullying_type columns
3. WHEN duplicate tweets are detected, THE Data_Cleaning_Notebook SHALL remove them
4. WHEN missing values are detected, THE Data_Cleaning_Notebook SHALL handle them appropriately
5. THE Data_Cleaning_Notebook SHALL verify all six categories are present in the dataset
6. THE Data_Cleaning_Notebook SHALL export the cleaned dataset to a new CSV file
7. THE Data_Cleaning_Notebook SHALL display summary statistics of the cleaned dataset

### Requirement 3: Exploratory Data Analysis Notebook

**User Story:** As a data scientist, I want a dedicated notebook for EDA, so that I can understand the dataset characteristics and distributions.

#### Acceptance Criteria

1. THE EDA_Notebook SHALL load the cleaned dataset from the Data_Cleaning_Notebook output
2. THE EDA_Notebook SHALL visualize the distribution of all six cyberbullying categories
3. THE EDA_Notebook SHALL display sample tweets from each category
4. THE EDA_Notebook SHALL analyze tweet length distributions across categories
5. THE EDA_Notebook SHALL identify and visualize the most common words per category
6. THE EDA_Notebook SHALL create visualizations showing class balance analysis
7. THE EDA_Notebook SHALL generate at least five distinct visualization plots

### Requirement 4: Feature Engineering Notebook

**User Story:** As a data scientist, I want a dedicated notebook for feature engineering, so that I can transform raw text into numerical features for model training.

#### Acceptance Criteria

1. THE Feature_Engineering_Notebook SHALL load the cleaned dataset
2. THE Feature_Engineering_Notebook SHALL implement text preprocessing functions (lowercase conversion, URL removal, username anonymization, special character handling)
3. THE Feature_Engineering_Notebook SHALL apply TF-IDF vectorization to the preprocessed text
4. THE Feature_Engineering_Notebook SHALL create binary labels (cyberbullying vs not_cyberbullying)
5. THE Feature_Engineering_Notebook SHALL split the data into training and testing sets with stratification
6. THE Feature_Engineering_Notebook SHALL export the vectorized features and labels for model training
7. THE Feature_Engineering_Notebook SHALL display the vocabulary size and feature matrix dimensions

### Requirement 5: Manual Logistic Regression Implementation

**User Story:** As a machine learning engineer, I want to implement logistic regression from scratch, so that I understand the algorithm fundamentals without relying on sklearn's implementation.

#### Acceptance Criteria

1. THE Manual_Logistic_Regression SHALL implement a sigmoid activation function using numpy
2. THE Manual_Logistic_Regression SHALL implement a binary cross-entropy cost function manually
3. THE Manual_Logistic_Regression SHALL implement gradient descent optimization manually
4. THE Manual_Logistic_Regression SHALL initialize model weights and bias parameters
5. THE Manual_Logistic_Regression SHALL update weights using computed gradients
6. THE Manual_Logistic_Regression SHALL implement a prediction function that returns probabilities and class labels
7. THE Manual_Logistic_Regression SHALL NOT import or use sklearn.linear_model.LogisticRegression
8. WHERE sklearn utilities are needed, THE Manual_Logistic_Regression SHALL only use train_test_split, metrics, and TfidfVectorizer

### Requirement 6: Model Training Notebook

**User Story:** As a machine learning engineer, I want a dedicated notebook for model training, so that I can train and evaluate the manual logistic regression implementation.

#### Acceptance Criteria

1. THE Model_Training_Notebook SHALL load the vectorized features from the Feature_Engineering_Notebook output
2. THE Model_Training_Notebook SHALL instantiate the Manual_Logistic_Regression implementation
3. THE Model_Training_Notebook SHALL train the model using gradient descent with configurable learning rate and iterations
4. THE Model_Training_Notebook SHALL display training progress showing cost function values over iterations
5. THE Model_Training_Notebook SHALL evaluate the trained model on the test set
6. THE Model_Training_Notebook SHALL display accuracy, precision, recall, and F1-score metrics
7. THE Model_Training_Notebook SHALL display a confusion matrix visualization
8. THE Model_Training_Notebook SHALL export the trained model and vectorizer as a .pkl file to the models directory

### Requirement 7: Gradient Descent Training Algorithm

**User Story:** As a machine learning engineer, I want a properly implemented gradient descent algorithm, so that the model converges to optimal parameters.

#### Acceptance Criteria

1. THE Gradient_Descent SHALL accept hyperparameters for learning rate and number of iterations
2. WHEN training begins, THE Gradient_Descent SHALL initialize weights to small random values
3. FOR EACH iteration, THE Gradient_Descent SHALL compute predictions using current weights
4. FOR EACH iteration, THE Gradient_Descent SHALL compute the cost function value
5. FOR EACH iteration, THE Gradient_Descent SHALL compute gradients with respect to weights and bias
6. FOR EACH iteration, THE Gradient_Descent SHALL update weights and bias using the computed gradients
7. THE Gradient_Descent SHALL store cost values for each iteration to enable convergence visualization
8. WHEN training completes, THE Gradient_Descent SHALL return the optimized weights and bias

### Requirement 8: Cost Function Implementation

**User Story:** As a machine learning engineer, I want a properly implemented cost function, so that I can measure model performance during training.

#### Acceptance Criteria

1. THE Cost_Function SHALL implement binary cross-entropy loss formula manually
2. THE Cost_Function SHALL accept true labels and predicted probabilities as inputs
3. THE Cost_Function SHALL handle numerical stability issues (log of zero)
4. THE Cost_Function SHALL return a scalar cost value
5. THE Cost_Function SHALL compute the average loss across all training samples
6. THE Cost_Function SHALL NOT use sklearn or other library implementations of cross-entropy

### Requirement 9: Prediction Function Implementation

**User Story:** As a machine learning engineer, I want a properly implemented prediction function, so that I can generate predictions from the trained model.

#### Acceptance Criteria

1. THE Prediction_Function SHALL accept feature vectors and model weights as inputs
2. THE Prediction_Function SHALL compute the linear combination of features and weights
3. THE Prediction_Function SHALL apply the sigmoid function to produce probabilities
4. THE Prediction_Function SHALL return both probability scores and binary class predictions
5. WHEN probability is greater than or equal to 0.5, THE Prediction_Function SHALL predict class 1
6. WHEN probability is less than 0.5, THE Prediction_Function SHALL predict class 0

### Requirement 10: Model Serialization

**User Story:** As a developer, I want to export the trained model as a pickle file, so that I can load it in the dashboard without retraining.

#### Acceptance Criteria

1. THE Model_Training_Notebook SHALL serialize the trained model weights and bias to a .pkl file
2. THE Model_Training_Notebook SHALL serialize the fitted TF-IDF vectorizer to the same .pkl file
3. THE Model_Training_Notebook SHALL include preprocessing functions in the serialized artifact
4. THE Model_Training_Notebook SHALL save the .pkl file with a descriptive filename including timestamp
5. THE Model_Training_Notebook SHALL verify the .pkl file was created successfully
6. THE Model_Training_Notebook SHALL display the file path and size of the exported model

### Requirement 11: Streamlit Dashboard with Model Loading

**User Story:** As an end user, I want a Streamlit dashboard that loads the trained model, so that I can make real-time predictions on new text.

#### Acceptance Criteria

1. THE Streamlit_Dashboard SHALL load the .pkl model artifact from the models directory on startup
2. WHEN the .pkl file is not found, THE Streamlit_Dashboard SHALL display an error message with instructions
3. THE Streamlit_Dashboard SHALL provide a text input area for users to enter tweet text
4. WHEN a user submits text, THE Streamlit_Dashboard SHALL preprocess the text using the same pipeline as training
5. WHEN a user submits text, THE Streamlit_Dashboard SHALL vectorize the text using the loaded TF-IDF vectorizer
6. WHEN a user submits text, THE Streamlit_Dashboard SHALL generate predictions using the loaded model weights
7. THE Streamlit_Dashboard SHALL display the prediction result (cyberbullying or not) with confidence score
8. THE Streamlit_Dashboard SHALL display the prediction within 2 seconds of submission

### Requirement 12: Dashboard User Interface

**User Story:** As an end user, I want an intuitive dashboard interface, so that I can easily interact with the cyberbullying detection system.

#### Acceptance Criteria

1. THE Streamlit_Dashboard SHALL display a header with the application title and description
2. THE Streamlit_Dashboard SHALL provide example texts that users can select for testing
3. THE Streamlit_Dashboard SHALL display model performance metrics (accuracy, precision, recall, F1-score)
4. WHEN a prediction is made, THE Streamlit_Dashboard SHALL highlight high-risk content with visual indicators
5. WHEN a prediction is made, THE Streamlit_Dashboard SHALL display which words contributed to the classification
6. THE Streamlit_Dashboard SHALL provide a confidence meter visualization
7. THE Streamlit_Dashboard SHALL maintain a history of recent analyses in the session

### Requirement 13: Code Modularity and Reusability

**User Story:** As a developer, I want modular and reusable code, so that I can maintain and extend the system easily.

#### Acceptance Criteria

1. THE Pipeline SHALL define text preprocessing functions that are reused across notebooks and dashboard
2. THE Pipeline SHALL define the Manual_Logistic_Regression as a reusable class or module
3. THE Pipeline SHALL avoid code duplication between notebooks
4. THE Pipeline SHALL include docstrings for all functions and classes
5. THE Pipeline SHALL use consistent variable naming conventions across all components
6. WHERE common functionality exists, THE Pipeline SHALL extract it into shared utility modules

### Requirement 14: Documentation and Comments

**User Story:** As a developer, I want well-documented code, so that I can understand the implementation and make modifications.

#### Acceptance Criteria

1. THE Pipeline SHALL include markdown cells in each notebook explaining the purpose and steps
2. THE Pipeline SHALL include inline comments explaining complex mathematical operations
3. THE Pipeline SHALL document the gradient descent algorithm with mathematical formulas
4. THE Pipeline SHALL document the cost function with the binary cross-entropy formula
5. THE Pipeline SHALL include a README file in the root directory explaining the project structure
6. THE Pipeline SHALL document how to run each notebook in sequence
7. THE Pipeline SHALL document how to launch the Streamlit dashboard

### Requirement 15: Reproducibility and Configuration

**User Story:** As a data scientist, I want reproducible results, so that I can verify the model performance consistently.

#### Acceptance Criteria

1. THE Pipeline SHALL set random seeds for all random operations (train-test split, weight initialization)
2. THE Pipeline SHALL define hyperparameters (learning rate, iterations, test size) as configurable variables
3. THE Pipeline SHALL document the hyperparameter values used for the final model
4. THE Pipeline SHALL save the hyperparameter configuration alongside the model artifact
5. WHEN the same hyperparameters and random seed are used, THE Pipeline SHALL produce identical results
