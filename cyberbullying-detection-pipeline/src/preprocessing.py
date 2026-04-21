"""
Text Preprocessing Utilities for Cyberbullying Detection
Shared functions used across notebooks and dashboard
"""

import re
import pandas as pd


# Define stop words manually (avoiding NLTK network issues)
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "might", "more", "most", "must", "my", "myself", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
    "same", "she", "should", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "until", "up", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "yourself", "yourselves"
}

# Keep important words for context (negations and intensifiers)
KEEP_WORDS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "very", "really", "so", "too"
}


def anonymize_usernames(text: str) -> str:
    """
    Replace @username mentions with <user> token for privacy protection.
    
    Args:
        text: Input text containing potential username mentions
        
    Returns:
        Text with usernames anonymized
        
    Example:
        >>> anonymize_usernames("Hey @john how are you?")
        'Hey <user> how are you?'
    """
    return re.sub(r'@\w+', '<user>', text)


def handle_urls(text: str) -> str:
    """
    Replace URLs with <url> token to normalize web links.
    
    Args:
        text: Input text containing potential URLs
        
    Returns:
        Text with URLs replaced by <url> token
        
    Example:
        >>> handle_urls("Check this http://example.com")
        'Check this <url>'
    """
    return re.sub(r'http\S+|www\S+', '<url>', text)


def remove_stopwords(text: str, keep_words: set = None) -> str:
    """
    Remove stop words while preserving important context words.
    
    Args:
        text: Input text to process
        keep_words: Set of words to preserve (default: negations and intensifiers)
        
    Returns:
        Text with stop words removed
        
    Example:
        >>> remove_stopwords("this is not a good idea")
        'not good idea'
    """
    if keep_words is None:
        keep_words = KEEP_WORDS
    
    # Create effective stop words list (excluding words to keep)
    effective_stop_words = STOP_WORDS - keep_words
    
    # Simple tokenization by splitting on whitespace
    tokens = text.split()
    
    # Remove stop words while preserving context
    tokens = [word for word in tokens if word not in effective_stop_words or len(word) > 2]
    
    return ' '.join(tokens)


def preprocess_text(text: str) -> str:
    """
    Complete text preprocessing pipeline for cyberbullying detection.
    
    This function applies a series of text cleaning operations to prepare
    raw tweet text for machine learning model input. The preprocessing is
    designed to normalize text while preserving emotionally significant
    content and context.
    
    Steps:
    1. Convert to lowercase for case-insensitive matching
    2. Anonymize usernames (@user → <user>) for privacy
    3. Replace URLs with <url> token to normalize links
    4. Remove hashtag symbols but keep words for context
    5. Remove special characters (keep !?. for emotional context)
    6. Remove extra whitespace
    7. Remove stop words (except negations and intensifiers)
    
    Args:
        text: Raw tweet text to preprocess
        
    Returns:
        Preprocessed text string ready for vectorization
        
    Raises:
        None - handles None/NaN inputs gracefully
        
    Example:
        >>> preprocess_text("Check out @user's post http://example.com #AI")
        'check <user> post <url> ai'
    """
    # Handle None or NaN values
    if pd.isna(text) or text is None:
        return ""
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Anonymize usernames (privacy protection)
    text = anonymize_usernames(text)
    
    # Remove URLs (while preserving context)
    text = handle_urls(text)
    
    # Remove hashtag symbol but keep the word (context preservation)
    text = re.sub(r'#', '', text)
    
    # Remove special characters but keep emotionally relevant punctuation
    text = re.sub(r'[^\w\s!?.]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stop words while preserving context
    text = remove_stopwords(text)
    
    return text
