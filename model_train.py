# model_train.py (Updated)

import math
import random
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.exceptions import UndefinedMetricWarning
import warnings
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# --- Helper Utilities (Moved to the top for clean import) ---

def sanitize_letters(s):
    # Uppercase, replace J with I for Playfair compatibility, keep only A-Z
    s = s.upper().replace("J", "I")
    return ''.join(ch for ch in s if 'A' <= ch <= 'Z')

def shannon_entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    total = sum(counts.values())
    ent = 0.0
    for c in counts:
        p = counts[c] / total
        ent -= p * math.log2(p)
    return ent

def index_of_coincidence(text):
    counts = Counter(text)
    N = sum(counts.values())
    if N <= 1:
        return 0.0
    num = sum(v * (v - 1) for v in counts.values())
    den = N * (N - 1)
    return num / den

# --- NEW FUNCTION FOR UI FEATURE DISPLAY (Feature #4, #5) ---
def extract_features_for_display(text):
    """Calculates numeric features and returns them in a display-friendly dict."""
    t_clean = sanitize_letters(text)
    length = len(t_clean)
    ent = shannon_entropy(t_clean)
    ioc = index_of_coincidence(t_clean)
    vowel_ratio = sum(c in "AEIOU" for c in t_clean) / (length or 1)
    
    return {
        'Sanitized Text': t_clean,
        'Length': length,
        'Shannon Entropy': f"{ent:.4f}",
        'Index of Coincidence (IOC)': f"{ioc:.4f}",
        'Vowel Ratio': f"{vowel_ratio:.4f}"
    }

# --- Cipher Functions ---

# Caesar Cipher
def caesar_encrypt(text, shift):
    # Caesar encrypt preserves case and non-alpha chars for better UI experience
    result = ""
    for char in text:
        if char.isalpha():
            shift_base = 65 if char.isupper() else 97
            result += chr((ord(char) - shift_base + shift) % 26 + shift_base)
        else:
            result += char
    return result

def caesar_decrypt(ciphertext, shift):
    return caesar_encrypt(ciphertext, -shift)


# Vigenere Cipher
def vigenere_encrypt(plaintext, key):
    result = ""
    # Vigenere and Playfair typically operate on clean text, so we clean the key
    key = sanitize_letters(key)
    if not key: key = 'A' # Default to A if key is empty
    key_index = 0

    # The input text to these functions should be pre-sanitized letters (from app.py)
    for char in plaintext:
        if char.isalpha():
            shift = ord(key[key_index]) - 65
            enc_char = chr(((ord(char) - 65 + shift) % 26) + 65)
            result += enc_char
            key_index = (key_index + 1) % len(key)
        else:
            result += char  
    return result

def vigenere_decrypt(ciphertext, key):
    result = ""
    key = sanitize_letters(key)
    if not key: key = 'A'
    key_index = 0

    for char in ciphertext:
        if char.isalpha():
            shift = ord(key[key_index]) - 65
            dec_char = chr(((ord(char) - 65 - shift + 26) % 26) + 65)
            result += dec_char
            key_index = (key_index + 1) % len(key)
        else:
            result += char
    return result

# Playfair Cipher (Functions unchanged, they rely on sanitize_letters internally)
def generate_matrix(key):
    key = sanitize_letters(key)
    matrix = []
    for ch in key:
        if ch not in matrix and ch.isalpha():
            matrix.append(ch)
    for ch in "ABCDEFGHIKLMNOPQRSTUVWXYZ":
        if ch not in matrix:
            matrix.append(ch)
    return [matrix[i:i+5] for i in range(0, 25, 5)]

def find_pos(matrix, ch):
    for i, row in enumerate(matrix):
        if ch in row:
            return i, row.index(ch)

def playfair_encrypt(plaintext, key):
    # Playfair ciphers text is already sanitized, but we re-sanitize for safety and J->I
    plaintext = sanitize_letters(plaintext)
    matrix = generate_matrix(key)
    pairs = []
    i = 0
    
    filtered = [c for c in plaintext if c.isalpha()]

    while i < len(filtered):
        a = filtered[i]
        b = filtered[i+1] if i+1 < len(filtered) else 'X'
        if a == b:
            pairs.append((a, 'X'))
            i += 1
        else:
            pairs.append((a, b))
            i += 2

    result = ""
    # ... (rest of playfair_encrypt logic) ...
    for a, b in pairs:
        row1, col1 = find_pos(matrix, a)
        row2, col2 = find_pos(matrix, b)
        if row1 == row2:
            result += matrix[row1][(col1 + 1) % 5]
            result += matrix[row2][(col2 + 1) % 5]
        elif col1 == col2:
            result += matrix[(row1 + 1) % 5][col1]
            result += matrix[(row2 + 1) % 5][col2]
        else:
            result += matrix[row1][col2]
            result += matrix[row2][col1]
    return result


def playfair_decrypt(ciphertext, key):
    matrix = generate_matrix(key)
    result = ""
    # Only process letters
    filtered = [c for c in ciphertext if c.isalpha()]
    for i in range(0, len(filtered), 2):
        a, b = filtered[i], filtered[i+1]
        row1, col1 = find_pos(matrix, a)
        row2, col2 = find_pos(matrix, b)
        if row1 == row2:
            result += matrix[row1][(col1 - 1) % 5]
            result += matrix[row2][(col2 - 1) % 5]
        elif col1 == col2:
            result += matrix[(row1 - 1) % 5][col1]
            result += matrix[(row2 - 1) % 5][col2]
        else:
            result += matrix[row1][col2]
            result += matrix[row2][col1]
    return result

# --- Model Training Section (Unchanged, relies on numeric_features_list) ---
def numeric_features_list(texts):
    # This remains optimized for ML model input
    feats = []
    for t in texts:
        t_clean = sanitize_letters(t)
        length = len(t_clean)
        ent = shannon_entropy(t_clean)
        vowel_ratio = sum(c in "AEIOU" for c in t_clean) / (length or 1)
        feats.append([length, ent, vowel_ratio])
    return np.array(feats)

# ... (rest of data generation and model training code) ...

# (Ensure all your original data generation and training code remains below this line)
# ... (your original code continues from line 192 of model_train.py) ...