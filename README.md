# Phishing Spotter

A game where you and an AI judge the same emails as **phishing** or **legit**, then compare who did better.
The game is made to look like a webmail inbox. After each answer it shows the email's red flags, or the
reasons it's safe, highlighted in the email itself, plus which words the AI based its pick on.

AI 201 final project - Charles Sabatini.

## The main finding

| Emails | AI accuracy | Phishing caught |
|---|---|---|
| Older public emails (11,271 held-back test emails) | 96.2% | 87.8% |
| Older phishing datasets it never trained on (Nazario / Nigerian fraud) | n/a | 1.2% / 0.3% |
| **The 40 modern emails in the game** | **50%** | **0 of 20** |

On data like its training data, the classifier looks excellent. On modern phishing it calls every email legit.
It learned the words of mostly 2008-era emails and partly learned *which dataset* an email came from, not what makes
an email phishing. Modern tricks live in the sender address and where links really go, and the model never sees those.

## How to play

1. Build the game (see below), then open `phishing_spotter.html` in any browser. It works offline with no server.
2. Each round gives you 10 emails, and 4 to 6 of them are phishing. Open them in any order.
3. Press **P** (Report phishing) or **L** (Looks legit). Hover over a link to see where it really goes.
   **Enter** opens the next email, **Esc** goes back to the inbox, **?** shows the how-to-play pop-up.
4. Each right answer adds to your streak, and a wrong one resets it. Your best streak is saved in your browser.
5. After 10 emails, the results screen compares you with the AI: scores, confusion matrices, precision and recall.

New rounds deal emails you haven't seen yet, so 4 rounds cover all 40 with no repeats.

## Build and run

Needs Python 3.10+ and the dataset (see Data below).

```bash
python3 -m venv venv
venv/bin/pip install pandas numpy scikit-learn

# 1. train the model and write game_data.json
venv/bin/python train.py path/to/Phishing-Email-Dataset

# 2. bake the data into the page
python3 build_game.py
```

Then open `phishing_spotter.html`.

| File | What it does |
|---|---|
| `train.py` | Cleans the data, removes duplicates, trains the classifier, prints the results, scores the 40 modern emails, writes `game_data.json` |
| `modern_emails.json` | The 40 game emails (20 phishing, 20 legit) with hand-written red flags or reasons each one is safe |
| `template.html` | The game: layout, styles and logic. Edit this one |
| `build_game.py` | Combines `template.html` and `game_data.json` into one self-contained `phishing_spotter.html` |

`game_data.json` and `phishing_spotter.html` are generated files, so they aren't in the repo.

## How the model works

- **Model:** TF-IDF word features (single words and two-word phrases, top 10,000) with Multinomial Naive Bayes, from scikit-learn.
- **Input:** only the subject and body, with links and email addresses removed. It never sees the sender or link addresses.
- **Training data:** CEAS_08 (phishing and legit), plus the legit emails from Enron, SpamAssassin and Ling.
  Rows labeled as spam in those last three are dropped, because spam isn't the same as phishing.
- **Duplicates:** 5,084 exact duplicate emails are removed *before* the 80/20 train/test split, so the test set
  has no copies of training emails.
- **Held out completely:** Nazario and Nigerian fraud are never trained on, to test how the model handles phishing styles it hasn't seen.

## Limitations

- Many of CEAS_08's "phishing" emails are really spam (pills, adult content). That's why dataset emails are only
  used to train and test the model and never appear in the game.
- The 40 modern emails were written with AI for this game, and every company and person in them is made up. They're a
  small, hand-made set, not a benchmark.
- The red flags were written by hand. They aren't produced by the AI. The AI's influential words are shown separately.
- Naive Bayes only counts words, so it can't notice look-alike domains, mismatched links or an odd sender.

## Safety

Email text is treated as untrusted. The page only inserts it as plain text (never as HTML), and links are shown as text
that can't be clicked. Hovering shows the real address.

## Data

[Phishing Email Dataset](https://github.com/rokibulroni/Phishing-Email-Dataset) by rokibulroni, listed as CC BY-SA 4.0.
The dataset isn't included in this repo. Download it and pass its folder to `train.py`.
