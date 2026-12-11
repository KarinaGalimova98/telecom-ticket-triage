"""Train, evaluate and run the offline telecom triage assistant."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
KB = list(csv.DictReader((ROOT / "kb.tsv").open(encoding="utf8"), delimiter="\t"))
LABELS = [r["label"] for r in KB]
ROWS = {r["label"]: r for r in KB}
SEED = 41
PATTERNS = {"device": r"\b(?:iphone(?: \d+(?: pro(?: max)?)?)?|galaxy s\d+|pixel \d+|android)\b",
            "period": r"\b(?:since (?:yesterday|monday|last week)|for (?:two|\d+) (?:days|weeks)|today|yesterday)\b",
            "service": r"\b(?:mobile data|voicemail|roaming|hotspot|wi-fi calling)\b"}


def entities(text):
    return sorted((m.start(), m.end(), kind) for kind, pattern in PATTERNS.items()
                  for m in re.finditer(pattern, text, re.I))


def attributes(text):
    negative = re.search(r"frustrat|annoy|angry|terrible|upset|disappoint", text, re.I)
    positive = re.search(r"thank|happy|great|appreciate", text, re.I)
    high = re.search(r"urgent|immediately|emergency|locked out|no service|stolen", text, re.I)
    low = re.search(r"no rush|just wondering|whenever", text, re.I)
    return ("negative" if negative else "positive" if positive else "neutral",
            "high" if high else "low" if low else "normal")


def sample(path):
    buckets = defaultdict(list)
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            t = row["text"].strip()
            if row["speaker"] != "client" or re.search(r"\b(pin|password is|account number|address is)\b|@|\d{5}", t, re.I):
                continue
            key = re.sub(r"\W+", " ", t.lower()).strip()
            if key in seen:
                continue
            matches = [r["label"] for r in KB if any(c in key or c in t.lower() for c in r["cues"].split("|"))]
            if len(matches) == 1 and len(buckets[matches[0]]) < 330:
                seen.add(key)
                buckets[matches[0]].append((row["conversation_id"], t, matches[0]))
            if sum(map(len, buckets.values())) == 330 * len(KB):
                break
    return [v for bucket in buckets.values() for v in bucket]


def train(path):
    import torch
    from neural import fit_encoder
    rows = sample(path)
    groups, texts, labels = map(np.array, zip(*rows))
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(texts, labels, groups))
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED))
    model.fit(texts[tr], labels[tr])
    joblib.dump(model, ROOT / "baseline.joblib")
    neural = fit_encoder(texts[tr], labels[tr], texts[te], LABELS, ROOT)
    report = {"seed": SEED, "train_rows": len(tr), "test_rows": len(te),
              "class_counts": dict(Counter(labels)), "test_classes": dict(Counter(labels[te])),
              "split_digest": hashlib.sha256("\n".join(sorted(set(groups[te]))).encode()).hexdigest()}
    for name, pred in [("baseline", model.predict(texts[te])), ("transformer", neural)]:
        report[name] = {"sub_intent_macro_f1": f1_score(labels[te], pred, labels=LABELS, average="macro", zero_division=0),
                        "intent_macro_f1": f1_score([ROWS[x]["queue"] for x in labels[te]], [ROWS[x]["queue"] for x in pred], average="macro"),
                        "confusions": Counter(f"{a} -> {b}" for a,b in zip(labels[te], pred) if a != b).most_common(5)}
    save("metrics.json", report)


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


class Assistant:
    def __init__(self):
        self.model = joblib.load(ROOT / "baseline.joblib")
        self.vector = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.index = self.vector.fit_transform([r["cues"].replace("|"," ")+" "+r["article"] for r in KB])

    def run(self, text):
        p = self.model.predict_proba([text])[0]
        label = self.model.classes_[p.argmax()]
        scores = (self.index @ self.vector.transform([text]).T).toarray().ravel()
        ids = scores.argsort()[::-1][:3]
        best = KB[ids[0]]
        accepted = best["label"] == label and scores[ids[0]] >= .12 and max(p) >= .30
        sentiment, urgency = attributes(text)
        return dict(intent=ROWS[label]["queue"], sub_intent=label, route=ROWS[label]["queue"] if accepted else "manual_review",
                    confidence=round(max(p),3), urgency=urgency, sentiment=sentiment,
                    entities=[dict(text=text[a:b], start=a,end=b,type=k) for a,b,k in entities(text)],
                    hits=[dict(id=KB[i]["label"], score=round(scores[i],3)) for i in ids if scores[i]>0],
                    source=label if accepted else None,
                    draft=best["article"] if accepted else "Could you describe the affected service and the symptom in more detail?")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--train", metavar="CSV")
    cli.add_argument("--message")
    args = cli.parse_args()
    if args.train:
        train(args.train)
    else:
        app = Assistant()
        while True:
            msg = args.message or input("Customer (English, Enter to quit)> ").strip()
            if not msg:
                break
            print(json.dumps(app.run(msg), ensure_ascii=False, indent=2))
            if args.message:
                break
