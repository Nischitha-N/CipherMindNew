# app.py (Updated)

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
# Import ALL necessary functions, including decryption and the new feature utility
from model_train import (
    sanitize_letters, 
    caesar_encrypt, caesar_decrypt, 
    vigenere_encrypt, vigenere_decrypt, 
    playfair_encrypt, playfair_decrypt,
    numeric_features_list, extract_features_for_display # New feature utility
)

app = Flask(__name__)

# Load dataset and train model once (Assuming 'labelled_cipher_choice_dataset.csv' exists)
try:
    df_labelled = pd.read_csv("labelled_cipher_choice_dataset.csv")

    numeric_features = numeric_features_list(df_labelled['plaintext'])
    numeric_features_sparse = csr_matrix(numeric_features)

    char_vec = CountVectorizer(analyzer='char', ngram_range=(2,4))
    char_vec_features = char_vec.fit_transform(df_labelled['plaintext'])

    X = hstack([char_vec_features, numeric_features_sparse])
    y = df_labelled['chosen_cipher']

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

except FileNotFoundError:
    print("Warning: labelled_cipher_choice_dataset.csv not found. Ensure model_train.py has been run first.")
    # Create dummy objects to avoid crash, but model will not be functional
    model = None
    char_vec = None

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    result_text = None
    confidence_scores = None
    feature_summary = None
    error_message = None
    user_input = ""
    key_input = ""
    operation = "encrypt" # Feature #3: Default operation
    
    if request.method == "POST" and model:
        user_input = request.form.get("text_input", "")
        key_input = request.form.get("key_input", "")
        operation = request.form.get("operation", "encrypt")
        
        # 1. Feature Extraction (Feature #4, #5)
        feature_summary = extract_features_for_display(user_input)
        
        # 2. Prediction and Confidence (Feature #2)
        sample_numeric = numeric_features_list([user_input])
        sample_char_vec = char_vec.transform([user_input])
        X_sample = hstack([sample_char_vec, sample_numeric])
        
        prediction = model.predict(X_sample)[0]
        proba = model.predict_proba(X_sample)[0]
        class_names = model.classes_
        
        confidence_scores = {
            name: f"{prob*100:.1f}%" for name, prob in zip(class_names, proba)
        }
        
        # 3. Key/Shift Processing (Feature #1)
        shift = None
        key = None
        try:
            if prediction == "Caesar":
                shift = int(key_input)
            else:
                key = sanitize_letters(key_input) 
                if not key:
                     # Allow a non-alpha key for Vigenere/Playfair to trigger an error message
                     raise ValueError("Vigenere/Playfair key must contain letters.")
        except ValueError:
            error_message = f"Error: Key/Shift input is invalid for {prediction} cipher."
            if prediction == "Caesar": error_message += " Caesar shift must be a whole number (e.g., 3)."
            else: error_message += " Key for Vigenere/Playfair must be letters (A-Z)."
            
            # Return error early, preserving user input
            return render_template("index.html", 
                                   error_message=error_message, 
                                   user_input=user_input, 
                                   key_input=key_input, 
                                   operation=operation)

        
        # 4. Cipher Operation
        # For Vigenere/Playfair, we use the sanitized text (Feature #5)
        text_for_cipher = feature_summary['Sanitized Text']
        
        if operation == "encrypt":
            # Caesar encrypt uses raw input to preserve case/punc for a nicer look
            if prediction == "Caesar":
                result_text = caesar_encrypt(user_input, shift) 
            elif prediction == "Vigenere":
                result_text = vigenere_encrypt(text_for_cipher, key)
            elif prediction == "Playfair":
                result_text = playfair_encrypt(text_for_cipher, key)
            
        elif operation == "decrypt":
            # Decrypt uses raw input (ciphertext)
            if prediction == "Caesar":
                result_text = caesar_decrypt(user_input, shift)
            elif prediction == "Vigenere":
                result_text = vigenere_decrypt(user_input, key)
            elif prediction == "Playfair":
                result_text = playfair_decrypt(user_input, key)


    return render_template("index.html",
                           prediction=prediction,
                           result_text=result_text, # Generic result variable
                           user_input=user_input,
                           key_input=key_input,
                           operation=operation,
                           confidence_scores=confidence_scores,
                           feature_summary=feature_summary,
                           error_message=error_message)


if __name__ == "__main__":
    app.run(debug=True)