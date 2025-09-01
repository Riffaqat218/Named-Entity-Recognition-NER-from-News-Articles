import pandas as pd
import sklearn_crfsuite
from sklearn_crfsuite import metrics
import re
import nltk
import spacy

nltk.download('punkt')
nlp = spacy.load("en_core_web_sm")

# Helper Functions

def read_conll_data(filepath):
    """
    Reads data in CoNLL format and returns list of sentences with tokens and entities.
    """
    sentences = []
    sentence = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if sentence:
                    sentences.append(sentence)
                    sentence = []
                continue
            splits = line.split()
            if len(splits) >= 2:
                token = splits[0]
                ner_tag = splits[-1]
                sentence.append((token, ner_tag))
    if sentence:  # Append last sentence if any
        sentences.append(sentence)
    return sentences

def word2features(sent, i):
    """
    Extract features for CRF model from a sentence for word i.
    """
    word = sent[i][0]
    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
    }
    if i > 0:
        word1 = sent[i-1][0]
        features.update({
            '-1:word.lower()': word1.lower(),
            '-1:word.istitle()': word1.istitle(),
            '-1:word.isupper()': word1.isupper(),
        })
    else:
        features['BOS'] = True
    if i < len(sent) - 1:
        word1 = sent[i+1][0]
        features.update({
            '+1:word.lower()': word1.lower(),
            '+1:word.istitle()': word1.istitle(),
            '+1:word.isupper()': word1.isupper(),
        })
    else:
        features['EOS'] = True
    return features

def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]

def sent2labels(sent):
    return [label for token, label in sent]

def sent2tokens(sent):
    return [token for token, label in sent]

# Load data
train_sents = read_conll_data('train.txt')
valid_sents = read_conll_data('valid.txt')
test_sents = read_conll_data('test.txt')

# Prepare features and labels
X_train = [sent2features(s) for s in train_sents]
y_train = [sent2labels(s) for s in train_sents]

X_valid = [sent2features(s) for s in valid_sents]
y_valid = [sent2labels(s) for s in valid_sents]

X_test = [sent2features(s) for s in test_sents]
y_test = [sent2labels(s) for s in test_sents]

# Train CRF Model
crf = sklearn_crfsuite.CRF(
    algorithm='lbfgs',
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True
)

crf.fit(X_train, y_train)

# Predict on validation and test
y_pred_val = crf.predict(X_valid)
y_pred_test = crf.predict(X_test)

# Evaluation
labels = list(crf.classes_)
labels.remove('O')  # Usually 'O' is outside any named entity

print("Validation F1 Score:")
print(metrics.flat_f1_score(y_valid, y_pred_val, average='weighted', labels=labels))

print("Test F1 Score:")
print(metrics.flat_f1_score(y_test, y_pred_test, average='weighted', labels=labels))

# Example: Highlight & categorize extracted entities on a test sentence

def extract_entities(sent_tokens, pred_labels):
    """
    Extract named entities and categorize them from tokens and predicted labels.
    """
    entities = []
    entity = []
    entity_type = None
    for token, label in zip(sent_tokens, pred_labels):
        if label.startswith('B-'):
            if entity:
                entities.append((' '.join(entity), entity_type))
                entity = []
            entity_type = label[2:]
            entity = [token]
        elif label.startswith('I-') and entity:
            entity.append(token)
        else:
            if entity:
                entities.append((' '.join(entity), entity_type))
                entity = []
            entity_type = None
    # Catch last entity
    if entity:
        entities.append((' '.join(entity), entity_type))
    return entities

# Display entities for a few test sentences
for i in range(3):
    tokens = sent2tokens(test_sents[i])
    pred_labels = y_pred_test[i]
    entities = extract_entities(tokens, pred_labels)
    sentence = ' '.join(tokens)
    highlighted_sentence = sentence
    for ent, category in entities:
        # Highlight entity in red (using ANSI escape codes for console)
        highlighted_sentence = highlighted_sentence.replace(ent, f"\033[91m{ent}\033[0m ({category})")
    print(f"\nHighlighted Sentence: {highlighted_sentence}")
    print("Named Entities and Categories:")
    for ent, category in entities:
        print(f" - {ent}: {category}")

# Rule-based NER Example (Simple regex for Location, Person names starting with capital letters)

def rule_based_ner(text):
    """
    Simple rule-based NER using regex and Spacy.
    """
    # Example regex rule for capitalized words (could be names or locations)
    pattern = r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b'

    candidates = re.findall(pattern, text)
    # Filter with spaCy entity recognizer
    doc = nlp(text)
    spacy_entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Combine and highlight
    print("\nRule-Based NER Results:")
    for candidate in candidates:
        # Check if candidate is recognized as a named entity by spacy
        matches = [ent for ent in spacy_entities if ent[0] == candidate]
        if matches:
            print(f"{candidate}: {matches[0][1]}")

# Run rule-based NER on a test article (joining tokens into a text string)
test_text = ' '.join(sent2tokens(test_sents[0]))
rule_based_ner(test_text)
