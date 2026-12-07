#!/usr/bin/env python3
"""
train.py — trains the phishing classifier and exports game_data.json.
Usage:  python train.py <path-to-dataset-directory>
Output: game_data.json  (read by build_game.py to produce phishing_spotter.html)

What this file does, top to bottom:
  1. Load six CSV files, clean the text (strip URLs and email addresses),
     and label each row as phishing (1) or legit (0).
  2. Split the data into 80 % training / 20 % test.
     Nazario and Nigerian Fraud are held out entirely — the model never
     sees them — so we can measure how well it generalises to new phishing styles.
  3. Train a Multinomial Naive Bayes classifier on TF-IDF word-frequency features.
  4. Evaluate on the test set and print accuracy, precision, recall, and
     a per-source breakdown. Evaluate separately on the held-out OOD sources.
  5. Load the 40 modern emails written for the game (modern_emails.json),
     have the model judge them too, and save them with their red flags
     and the model stats to game_data.json. These show how a model trained
     on older public data copes with the phishing people get today.
     (The game doesn't show dataset emails: most of CEAS_08's "phishing"
     is old sex and pill spam, not something to show a class.)
"""

import re, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, confusion_matrix)

# ── constants ──────────────────────────────────────────────────────────────────

RANDOM_SEED = 42
N_TOP_WORDS = 5     # influential words shown per email in the game
MODERN_FILE = Path(__file__).resolve().parent / 'modern_emails.json'

URL_RE   = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
EMAIL_RE = re.compile(r'\S+@\S+\.\S+')
LINK_RE  = re.compile(r'\[\[([^|\]]+)\|[^\]]+\]\]')   # [[shown text|real address]]

# ── text cleaning ──────────────────────────────────────────────────────────────

def clean_field(value):
    """Remove URLs and email addresses from a single string."""
    text = str(value or '')
    text = URL_RE.sub('', text)
    text = EMAIL_RE.sub('', text)
    return ' '.join(text.split())

def make_text(subject, body):
    """Combined clean subject + body — this is what the model trains on."""
    return clean_field(f"{subject or ''} {body or ''}")

# ── data loading ───────────────────────────────────────────────────────────────

def load_sources(dataset_dir):
    """
    Load each CSV, normalise columns, and return two DataFrames.

    main_df:
        CEAS_08 (phishing + legit), Enron legit, SpamAssassin legit, Ling legit.
        This is the data that goes into the train / test split.

    ood_df:
        Nazario and Nigerian Fraud, completely withheld from training.
        Used after training to show how the model handles unfamiliar phishing styles.

    Why exclude spam rows from Enron / SpamAssassin / Ling?
        Those sources use label=1 for generic spam, not phishing.
        Spam and phishing are different problems; mixing them muddies the classifier.

    Why hold out Nazario and Nigerian Fraud?
        They use very different language than CEAS_08-style phishing.
        Keeping them out of training lets us demonstrate that the model partly
        learns "which dataset did this come from" rather than pure phishing signals.
    """

    def read(filename, source, keep_labels=None):
        df = pd.read_csv(f"{dataset_dir}/{filename}", low_memory=False)
        df['source'] = source
        if keep_labels is not None:
            df = df[df['label'].isin(keep_labels)].copy()
        # The model's input: subject + body, with links and addresses removed
        df['text'] = df.apply(
            lambda r: make_text(r.get('subject', ''), r.get('body', '')), axis=1
        )
        return df[['text', 'label', 'source']]

    main_df = pd.concat([
        read('CEAS_08.csv',     'CEAS_08',      keep_labels=[0, 1]),  # phishing + legit
        read('Enron.csv',       'Enron',         keep_labels=[0]),     # legit only
        read('SpamAssasin.csv', 'SpamAssassin',  keep_labels=[0]),     # legit only
        read('Ling.csv',        'Ling',          keep_labels=[0]),     # legit only
    ], ignore_index=True)

    ood_df = pd.concat([
        read('Nazario.csv',       'Nazario'),        # all phishing, held out
        read('Nigerian_Fraud.csv','Nigerian_Fraud'),  # all phishing, held out
    ], ignore_index=True)

    return main_df, ood_df

# ── model ──────────────────────────────────────────────────────────────────────

def train_model(X_train, y_train):
    """
    TF-IDF vectoriser → Multinomial Naive Bayes.

    TF-IDF converts each email into a vector of word-importance scores.
    Multinomial Naive Bayes then learns which words are more common in
    phishing vs legit emails and uses that to classify new emails.

    Key choices:
        max_features=10000  — keep the 10,000 most useful words
        ngram_range=(1,2)   — include single words and two-word phrases
        min_df=2            — ignore words that appear in only one email
        sublinear_tf=True   — dampen the effect of very frequent words
        alpha=0.1           — light smoothing so rare words still count
    """
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_vec = vectorizer.fit_transform(X_train)
    clf = MultinomialNB(alpha=0.1)
    clf.fit(X_vec, y_train)
    return vectorizer, clf


def top_words(text, vectorizer, clf, n=N_TOP_WORDS):
    """
    Return the n words that most influenced the prediction.

    Score = (TF-IDF weight of word in this email)
            × (log P(word | phishing) − log P(word | legit))

    A high positive score means the word strongly suggests phishing.
    A large negative score means it strongly suggests legit.
    We return the top n by absolute value, each tagged with the class it
    pushed toward, so the game can colour the words by direction.
    """
    vec = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    scores = vec.toarray()[0] * log_ratio
    top_idx = np.argsort(np.abs(scores))[::-1][:n]
    return [{'word': str(names[i]),
             'toward': 'phishing' if scores[i] > 0 else 'legit'}
            for i in top_idx if scores[i] != 0]

# ── evaluation ─────────────────────────────────────────────────────────────────

def evaluate(clf, vectorizer, X, y, source_col=None):
    """Return stats dict, predictions array, and probabilities array."""
    X_vec = vectorizer.transform(X)
    preds = clf.predict(X_vec)
    probs = clf.predict_proba(X_vec)[:, 1]  # probability of phishing

    stats = {
        'accuracy':         round(float(accuracy_score(y, preds)),             4),
        'precision':        round(float(precision_score(y, preds, zero_division=0)), 4),
        'recall':           round(float(recall_score(y, preds, zero_division=0)),    4),
        'confusion_matrix': confusion_matrix(y, preds).tolist(),
    }

    if source_col is not None:
        per_source = {}
        for src in sorted(source_col.unique()):
            mask = (source_col == src).values
            if mask.sum() == 0:
                continue
            per_source[src] = round(float(accuracy_score(
                np.array(y)[mask], preds[mask]
            )), 4)
        stats['per_source'] = per_source

    return stats, preds, probs

# ── modern emails ──────────────────────────────────────────────────────────────

def shown_body(body):
    """Body text as the player sees it: [[shown|real]] links become just the shown text."""
    return LINK_RE.sub(r'\1', body)

def load_modern_emails():
    """
    Load the emails written for the game and check every flag.
    A flag with 'in' must quote text that really appears in that part of the
    email, because the game highlights it there after the player answers.
    """
    emails = json.loads(MODERN_FILE.read_text(encoding='utf-8'))['emails']
    problems = []
    for i, e in enumerate(emails, 1):
        parts = {
            'sender':  f"{e['sender_name']} <{e['sender_addr']}>",
            'subject': e['subject'],
            'body':    shown_body(e['body']),
        }
        for f in e.get('flags', []):
            where = f.get('in')
            if where is None:
                continue
            if where not in parts:
                problems.append(f"email {i}: unknown place '{where}'")
            elif f.get('text', '') not in parts[where]:
                problems.append(f"email {i}: '{f.get('text')}' not found in {where}")
    if problems:
        sys.exit("modern_emails.json has flag problems:\n  " + "\n  ".join(problems))
    return emails

def score_modern_emails(emails, vectorizer, clf):
    """
    Run the model on the modern emails. It reads them exactly like the
    dataset emails: subject + body, with links and addresses removed.
    """
    texts  = pd.Series([make_text(e['subject'], shown_body(e['body'])) for e in emails])
    labels = pd.Series([e['label'] for e in emails])
    stats, preds, probs = evaluate(clf, vectorizer, texts, labels)
    scored = []
    for e, text, pred, prob in zip(emails, texts, preds, probs):
        scored.append({**e,
                       'source':    'Modern',
                       'ai_pred':   int(pred),
                       'ai_prob':   round(float(prob), 4),
                       'top_words': top_words(text, vectorizer, clf)})
    return scored, stats

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python train.py <path-to-dataset-directory>")
        sys.exit(1)

    dataset_dir = sys.argv[1]

    # ── 1. load ────────────────────────────────────────────────────────────────
    print("Loading data...")
    main_df, ood_df = load_sources(dataset_dir)

    # Drop exact duplicates. If one copy lands in training and another in test,
    # the model is graded on an email it already saw, which inflates the score.
    n_before = len(main_df)
    main_df = main_df.drop_duplicates(subset='text').reset_index(drop=True)
    ood_df  = ood_df.drop_duplicates(subset='text').reset_index(drop=True)
    print(f"  Removed {n_before - len(main_df):,} duplicate emails")

    n_phish = int(main_df['label'].sum())
    n_legit = int((main_df['label'] == 0).sum())
    print(f"  In-distribution: {len(main_df):,} emails  "
          f"({n_phish:,} phishing, {n_legit:,} legit)")
    print(f"  Held-out OOD:    {len(ood_df):,} emails  (all phishing)")

    # ── 2. split ───────────────────────────────────────────────────────────────
    X, y, src = main_df['text'], main_df['label'], main_df['source']
    X_tr, X_te, y_tr, y_te, src_tr, src_te = train_test_split(
        X, y, src, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # ── 3. train ───────────────────────────────────────────────────────────────
    print("\nTraining Multinomial Naive Bayes...")
    vectorizer, clf = train_model(X_tr, y_tr)

    # ── 4. evaluate ────────────────────────────────────────────────────────────
    print("\nMain test set results  (20% held-out from training sources):")
    stats, _, _ = evaluate(clf, vectorizer, X_te, y_te, src_te)
    print(f"  Accuracy  : {stats['accuracy']:.1%}")
    print(f"  Precision : {stats['precision']:.1%}")
    print(f"  Recall    : {stats['recall']:.1%}")
    cm = stats['confusion_matrix']
    print(f"  Confusion : TP={cm[1][1]}  FP={cm[0][1]}  FN={cm[1][0]}  TN={cm[0][0]}")
    if 'per_source' in stats:
        print("  Per-source accuracy:")
        for src_name, acc in stats['per_source'].items():
            print(f"    {src_name:15s} {acc:.1%}")

    print("\nOut-of-distribution results  (never seen during training):")
    ood_stats, _, _ = evaluate(clf, vectorizer, ood_df['text'], ood_df['label'],
                               ood_df['source'])
    if 'per_source' in ood_stats:
        for src_name, acc in ood_stats['per_source'].items():
            print(f"  {src_name:15s} {acc:.1%}")

    # ── 5. modern emails, then save ───────────────────────────────────────────────────
    print("\nModern emails  (written for the game, never seen in training):")
    modern, modern_stats = score_modern_emails(load_modern_emails(), vectorizer, clf)
    mcm = modern_stats['confusion_matrix']
    print(f"  {len(modern)} emails  "
          f"({sum(e['label'] for e in modern)} phishing, "
          f"{sum(e['label'] == 0 for e in modern)} legit)")
    print(f"  Accuracy  : {modern_stats['accuracy']:.1%}")
    print(f"  Precision : {modern_stats['precision']:.1%}")
    print(f"  Recall    : {modern_stats['recall']:.1%}")
    print(f"  Confusion : TP={mcm[1][1]}  FP={mcm[0][1]}  FN={mcm[1][0]}  TN={mcm[0][0]}")

    game_data = {
        'emails':      modern,
        'model_stats': {
            'accuracy':         stats['accuracy'],
            'precision':        stats['precision'],
            'recall':           stats['recall'],
            'confusion_matrix': stats['confusion_matrix'],
            'per_source':       stats.get('per_source', {}),
            'held_out':         ood_stats.get('per_source', {}),
            'modern':           modern_stats,
        },
    }

    with open('game_data.json', 'w') as f:
        json.dump(game_data, f)

    print("\nSaved game_data.json — run build_game.py to build phishing_spotter.html")


if __name__ == '__main__':
    main()
