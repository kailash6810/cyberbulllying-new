"""
Cyberbullying Detection Dashboard
SafeNet Analytics - Streamlit Application
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

# Page configuration
st.set_page_config(
    page_title="SafeNet Analytics - Cyberbullying Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .risk-high {
        background-color: #fff5f5;
        border-left: 5px solid #e53e3e;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .risk-moderate {
        background-color: #fffaf0;
        border-left: 5px solid #ed8936;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .risk-low {
        background-color: #fffff0;
        border-left: 5px solid #ecc94b;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .risk-safe {
        background-color: #f0fff4;
        border-left: 5px solid #48bb78;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model artifact with caching."""
    models_dir = Path(__file__).parent.parent / 'models'
    
    # Find the most recent model file
    model_files = list(models_dir.glob('cyberbullying_model_*.pkl'))
    
    if not model_files:
        st.error("❌ Model file not found!")
        st.info("Please train the model first using the training notebook (04_model_training.ipynb)")
        st.stop()
    
    # Get most recent model
    model_path = max(model_files, key=lambda p: p.stat().st_mtime)
    
    try:
        with open(model_path, 'rb') as f:
            artifact = pickle.load(f)
        return artifact, model_path.name
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()


def predict_text(text, artifact):
    """
    Complete prediction pipeline.
    
    Args:
        text: Raw input text
        artifact: Loaded model artifact
        
    Returns:
        Dictionary with prediction, confidence, and metadata
    """
    if not text or len(text.strip()) == 0:
        return None
    
    # Preprocess
    preprocess_fn = artifact['preprocessing_function']
    preprocessed = preprocess_fn(text)
    
    if len(preprocessed.strip()) == 0:
        return {
            'prediction': 0,
            'probability': 0.0,
            'confidence': 1.0,
            'preprocessed_text': preprocessed,
            'error': 'Text became empty after preprocessing'
        }
    
    # Vectorize
    vectorizer = artifact['vectorizer']
    vectorized = vectorizer.transform([preprocessed])
    X = vectorized.toarray()
    
    # Predict using manual model
    model_weights = artifact['model']['weights']
    model_bias = artifact['model']['bias']
    
    # Manual prediction (sigmoid function)
    z = X.dot(model_weights) + model_bias
    z_scalar = z[0] if isinstance(z, np.ndarray) else z
    
    # Debug: Print z value for troubleshooting
    # st.write(f"Debug - z value: {z_scalar:.4f}, bias: {model_bias:.4f}")
    
    probability = float(1 / (1 + np.exp(-np.clip(z_scalar, -500, 500))))
    
    # Adjusted threshold to account for class imbalance (83% cyberbullying in training)
    # Using a higher threshold reduces false positives
    threshold = 0.7
    prediction = int(probability >= threshold)
    confidence = float(probability if prediction == 1 else 1 - probability)
    
    # Get top contributing features
    feature_contributions = X[0] * model_weights
    top_indices = np.argsort(np.abs(feature_contributions))[-10:]
    feature_names = vectorizer.get_feature_names_out()
    flagged_words = [feature_names[i] for i in top_indices if feature_contributions[i] > 0]
    
    return {
        'prediction': prediction,
        'probability': probability,
        'confidence': confidence,
        'preprocessed_text': preprocessed,
        'flagged_words': flagged_words[:5]  # Top 5
    }


def render_header():
    """Render application header."""
    st.markdown('<div class="main-header">🛡️ SafeNet Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Cyberbullying Detection System</div>', unsafe_allow_html=True)


def render_sidebar(artifact):
    """Render sidebar with navigation and stats."""
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🔍 Live Detection", "📊 Analytics", "⚙️ System Info", "ℹ️ About"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Quick Stats")
    
    metadata = artifact['metadata']
    st.sidebar.metric("Model Accuracy", f"{metadata['test_accuracy']*100:.1f}%")
    st.sidebar.metric("Precision", f"{metadata['test_precision']*100:.1f}%")
    st.sidebar.metric("Recall", f"{metadata['test_recall']*100:.1f}%")
    
    if 'analysis_count' not in st.session_state:
        st.session_state.analysis_count = 0
    st.sidebar.metric("Analyses This Session", st.session_state.analysis_count)
    
    # Model diagnostics
    st.sidebar.markdown("---")
    with st.sidebar.expander("🔧 Model Diagnostics"):
        st.write(f"**Bias value:** {artifact['model']['bias']:.4f}")
        st.write(f"**Weight range:** [{artifact['model']['weights'].min():.4f}, {artifact['model']['weights'].max():.4f}]")
        st.write(f"**Vocab size:** {len(artifact['model']['weights']):,}")
    
    return page


def page_live_detection(artifact):
    """Live Detection page."""
    st.header("🔍 Live Cyberbullying Detection")
    st.markdown("Enter text below to analyze for potential cyberbullying content.")
    
    # Example texts
    examples = {
        "Example 1 - Cyberbullying": "You're so stupid, nobody likes you. Go kill yourself.",
        "Example 2 - Safe Content": "Great job on the presentation today! Really impressive work.",
        "Example 3 - Borderline": "lol you're such a loser haha",
        "Example 4 - Safe Content": "I disagree with your opinion, but I respect your perspective."
    }
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_example = st.selectbox("Or select an example:", ["Custom Input"] + list(examples.keys()))
        
        if selected_example == "Custom Input":
            user_input = st.text_area("Enter text to analyze:", height=150, 
                                      placeholder="Type or paste text here...")
        else:
            user_input = st.text_area("Enter text to analyze:", value=examples[selected_example], height=150)
    
    with col2:
        st.markdown("### Quick Guide")
        st.markdown("""
        **Risk Levels:**
        - 🔴 High (>80%)
        - 🟠 Moderate (60-80%)
        - 🟡 Low (50-60%)
        - 🟢 Safe (<50%)
        """)
    
    if st.button("🔍 Analyze Text", type="primary"):
        if user_input and len(user_input.strip()) > 0:
            with st.spinner("Analyzing..."):
                result = predict_text(user_input, artifact)
                
                if result and 'error' not in result:
                    st.session_state.analysis_count += 1
                    
                    # Add to history
                    if 'history' not in st.session_state:
                        st.session_state.history = []
                    st.session_state.history.append({
                        'text': user_input[:100] + '...' if len(user_input) > 100 else user_input,
                        'prediction': result['prediction'],
                        'confidence': result['confidence']
                    })
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("Analysis Results")
                    
                    # Risk level determination
                    prob = result['probability']
                    if result['prediction'] == 1:
                        if prob >= 0.8:
                            risk_level = "HIGH RISK"
                            risk_class = "risk-high"
                            icon = "⚠️"
                            color = "#e53e3e"
                        elif prob >= 0.6:
                            risk_level = "MODERATE RISK"
                            risk_class = "risk-moderate"
                            icon = "⚠️"
                            color = "#ed8936"
                        else:
                            risk_level = "LOW RISK"
                            risk_class = "risk-low"
                            icon = "⚠️"
                            color = "#ecc94b"
                    else:
                        risk_level = "SAFE CONTENT"
                        risk_class = "risk-safe"
                        icon = "✅"
                        color = "#48bb78"
                    
                    # Risk indicator
                    st.markdown(f'<div class="{risk_class}"><h3>{icon} {risk_level}</h3></div>', 
                              unsafe_allow_html=True)
                    
                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Prediction", 
                                "Cyberbullying" if result['prediction'] == 1 else "Not Cyberbullying")
                    with col2:
                        st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                    with col3:
                        st.metric("Probability", f"{result['probability']*100:.1f}%")
                    
                    # Confidence gauge
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result['confidence'] * 100,
                        title={'text': "Confidence Level"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': color},
                            'steps': [
                                {'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 75], 'color': "gray"},
                                {'range': [75, 100], 'color': "darkgray"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Flagged words
                    if result['flagged_words']:
                        st.subheader("🔍 Flagged Terms")
                        st.markdown("Words that contributed to the classification:")
                        st.write(", ".join([f"**{word}**" for word in result['flagged_words']]))
                    
                    # Debug information
                    with st.expander("🔧 Debug Information"):
                        st.write(f"**Preprocessed text:** {result['preprocessed_text']}")
                        st.write(f"**Raw probability:** {result['probability']:.6f}")
                        st.write(f"**Prediction threshold:** 0.7 (adjusted for class imbalance)")
                        st.write(f"**Number of flagged words:** {len(result['flagged_words'])}")
                        st.info("Note: Threshold is set to 0.7 instead of 0.5 to reduce false positives due to training data imbalance (83% cyberbullying samples).")
                    
                    # Recommendation
                    st.subheader("💡 Recommendation")
                    if result['prediction'] == 1:
                        if prob >= 0.8:
                            st.warning("**High-risk content detected.** Immediate review recommended. Consider content removal or user warning.")
                        elif prob >= 0.6:
                            st.warning("**Moderate-risk content detected.** Human review recommended to assess context.")
                        else:
                            st.info("**Low-risk content detected.** Monitor for patterns or escalation.")
                    else:
                        st.success("**Safe content.** No action required.")
                    
                elif result and 'error' in result:
                    st.error(f"Error: {result['error']}")
                else:
                    st.error("Failed to analyze text.")
        else:
            st.warning("Please enter some text to analyze.")
    
    # Analysis history
    if 'history' in st.session_state and len(st.session_state.history) > 0:
        st.markdown("---")
        st.subheader("📜 Recent Analyses")
        
        history_df = pd.DataFrame(st.session_state.history[-5:])  # Last 5
        history_df['Result'] = history_df['prediction'].apply(
            lambda x: "🔴 Cyberbullying" if x == 1 else "🟢 Safe"
        )
        history_df['Confidence'] = history_df['confidence'].apply(lambda x: f"{x*100:.1f}%")
        
        st.dataframe(
            history_df[['text', 'Result', 'Confidence']].rename(columns={'text': 'Text'}),
            use_container_width=True
        )


def page_analytics(artifact):
    """Analytics page."""
    st.header("📊 Model Analytics")
    
    metadata = artifact['metadata']
    
    # Performance metrics
    st.subheader("Model Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metadata['test_accuracy']*100:.2f}%")
    with col2:
        st.metric("Precision", f"{metadata['test_precision']*100:.2f}%")
    with col3:
        st.metric("Recall", f"{metadata['test_recall']*100:.2f}%")
    with col4:
        st.metric("F1-Score", f"{metadata['test_f1']*100:.2f}%")
    
    st.markdown("---")
    
    # Feature importance
    st.subheader("Top Predictive Features")
    
    weights = artifact['model']['weights']
    feature_names = artifact['vectorizer'].get_feature_names_out()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Top Cyberbullying Indicators**")
        top_bullying_idx = np.argsort(weights)[-15:]
        bullying_features = [(feature_names[i], weights[i]) for i in reversed(top_bullying_idx)]
        
        df_bullying = pd.DataFrame(bullying_features, columns=['Feature', 'Weight'])
        fig = px.bar(df_bullying, x='Weight', y='Feature', orientation='h',
                    title='Top 15 Cyberbullying Indicators',
                    color='Weight', color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Top Safe Content Indicators**")
        top_safe_idx = np.argsort(weights)[:15]
        safe_features = [(feature_names[i], abs(weights[i])) for i in top_safe_idx]
        
        df_safe = pd.DataFrame(safe_features, columns=['Feature', 'Weight'])
        fig = px.bar(df_safe, x='Weight', y='Feature', orientation='h',
                    title='Top 15 Safe Content Indicators',
                    color='Weight', color_continuous_scale='Greens')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Training progress
    st.subheader("Training Progress")
    cost_history = artifact['model']['cost_history']
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(cost_history))),
        y=cost_history,
        mode='lines',
        name='Cost',
        line=dict(color='steelblue', width=2)
    ))
    fig.update_layout(
        title='Cost Function Over Training Iterations',
        xaxis_title='Iteration',
        yaxis_title='Cost (Binary Cross-Entropy)',
        hovermode='x'
    )
    st.plotly_chart(fig, use_container_width=True)


def page_system_info(artifact):
    """System Info page."""
    st.header("⚙️ System Information")
    
    metadata = artifact['metadata']
    hyperparams = artifact['hyperparameters']
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Details")
        st.markdown(f"""
        - **Algorithm**: Manual Logistic Regression
        - **Training Method**: Gradient Descent
        - **Training Date**: {metadata['training_date'][:10]}
        - **Training Time**: {metadata['training_time_seconds']:.2f} seconds
        - **Training Samples**: {metadata['training_samples']:,}
        - **Test Samples**: {metadata['test_samples']:,}
        """)
        
        st.subheader("Hyperparameters")
        st.markdown(f"""
        - **Learning Rate**: {hyperparams['learning_rate']}
        - **Iterations**: {hyperparams['n_iterations']:,}
        - **Test Size**: {hyperparams['test_size']*100:.0f}%
        - **Random State**: {hyperparams['random_state']}
        - **Threshold**: {hyperparams['threshold']}
        """)
    
    with col2:
        st.subheader("Dataset Information")
        st.markdown(f"""
        - **Vocabulary Size**: {metadata['vocabulary_size']:,} features
        - **Feature Type**: TF-IDF (unigrams + bigrams)
        - **Max Features**: 5,000
        - **N-gram Range**: (1, 2)
        - **Min Document Frequency**: 5
        - **Max Document Frequency**: 0.8
        """)
        
        st.subheader("Performance Targets")
        st.markdown(f"""
        - **Accuracy**: {metadata['test_accuracy']*100:.2f}% ✓
        - **Precision**: {metadata['test_precision']*100:.2f}% ✓
        - **Recall**: {metadata['test_recall']*100:.2f}% ✓
        - **F1-Score**: {metadata['test_f1']*100:.2f}% ✓
        """)
    
    st.markdown("---")
    
    st.subheader("Known Limitations")
    st.warning("""
    - **Context Understanding**: May miss sarcasm or context-dependent meanings
    - **Language**: Optimized for English text only
    - **Evolving Language**: May not detect new slang or emerging patterns
    - **False Positives**: May flag legitimate discourse as cyberbullying
    - **False Negatives**: May miss subtle or coded bullying
    """)
    
    st.info("""
    **Recommendation**: Use this system as a **flagging tool** for human review, 
    not for automated decision-making. Always involve human moderators for final decisions.
    """)


def page_about():
    """About page."""
    st.header("ℹ️ About SafeNet Analytics")
    
    st.markdown("""
    ## System Overview
    
    SafeNet Analytics is a cyberbullying detection system designed to identify potentially 
    harmful content in social media text. The system uses a manually implemented logistic 
    regression model trained on a dataset of labeled tweets.
    
    ## How It Works
    
    1. **Text Preprocessing**: Input text is cleaned and normalized
       - Lowercase conversion
       - Username anonymization (@user → <user>)
       - URL replacement (http://... → <url>)
       - Special character handling
       - Stop word removal (preserving negations)
    
    2. **Feature Extraction**: Text is converted to numerical features
       - TF-IDF vectorization
       - Unigrams and bigrams
       - 5,000 feature vocabulary
    
    3. **Classification**: Manual logistic regression predicts probability
       - Sigmoid activation function
       - Binary cross-entropy cost function
       - Gradient descent optimization
       - Threshold: 0.5 for binary classification
    
    4. **Interpretation**: Results include confidence scores and flagged terms
    
    ## Ethical Considerations
    
    ### Responsible AI Principles
    
    - **Transparency**: Model decisions are explainable through feature weights
    - **Human Oversight**: System designed as flagging tool, not automated enforcement
    - **Bias Awareness**: Regular auditing for demographic bias required
    - **Privacy**: Usernames and URLs are anonymized during processing
    - **Appeals**: Users should be able to contest automated flags
    
    ### Trade-offs
    
    - **False Positives**: May flag harmless content, potentially suppressing free speech
    - **False Negatives**: May miss actual bullying, allowing harm to continue
    - **Context**: Cannot fully understand sarcasm, cultural context, or intent
    
    ## Academic Context
    
    This project demonstrates:
    - Manual implementation of machine learning algorithms
    - Text preprocessing and feature engineering
    - Model evaluation and interpretability
    - Ethical considerations in AI systems
    - Production deployment with Streamlit
    
    ## References
    
    - **Dataset**: Cyberbullying tweets with 6 categories
    - **Algorithm**: Logistic Regression with Gradient Descent
    - **Framework**: Scikit-learn (utilities only), NumPy, Pandas
    - **Dashboard**: Streamlit, Plotly
    
    ---
    
    **SafeNet Analytics** - Responsible AI for Digital Safety
    
    *This system is for educational and research purposes, demonstrating ML fundamentals 
    and responsible AI practices.*
    """)


def main():
    """Main application."""
    # Load model
    artifact, model_name = load_model()
    
    # Render header
    render_header()
    
    # Render sidebar and get selected page
    page = render_sidebar(artifact)
    
    # Render selected page
    if page == "🔍 Live Detection":
        page_live_detection(artifact)
    elif page == "📊 Analytics":
        page_analytics(artifact)
    elif page == "⚙️ System Info":
        page_system_info(artifact)
    elif page == "ℹ️ About":
        page_about()
    
    # Footer
    st.markdown("---")
    st.markdown(f"<div style='text-align: center; color: #666;'>Model: {model_name} | SafeNet Analytics © 2024</div>", 
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
