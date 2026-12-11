import csv
import re
from collections import Counter
from time import perf_counter
import numpy as np
from sklearn.metrics import f1_score
from triage import Assistant, ROOT, ROWS, entities, save

app = Assistant()
results = []
tp = fp = fn = 0
timings = []
for r in csv.DictReader((ROOT/"cases.tsv").open(encoding="utf8"), delimiter="\t"):
    text, spans, end = "", set(), 0
    for m in re.finditer(r"\[(\w+):([^\]]+)\]",r["message"]):
        text += r["message"][end:m.start()]
        spans.add((len(text), len(text)+len(m[2]),m[1]))
        text += m[2]
        end = m.end()
    text += r["message"][end:]
    pred = set(entities(text))
    tp += len(spans & pred)
    fp += len(pred-spans)
    fn += len(spans-pred)
    start = perf_counter()
    out = app.run(text)
    timings.append(1000*(perf_counter()-start))
    results.append(dict(gold=r, output=out))
domain = [r for r in results if r["gold"]["label"] != "unknown"]
accepted = [r for r in results if r["output"]["source"]]
metrics = {"cases":len(results), "entity_exact_f1":2*tp/(2*tp+fp+fn),"entity_counts":[tp,fp,fn],
           "latency_p95_ms_single_cpu_run":float(np.percentile(timings,95)),
           "drafts_issued":len(accepted),"correct_article_on_issued":sum(r["gold"]["label"]==r["output"]["source"] for r in accepted),
           "verbatim_supported":sum(ROWS[r["output"]["source"]]["article"]==r["output"]["draft"] for r in accepted),
           "unknown_abstained":sum(not r["output"]["source"] for r in results if r not in domain)}
for k in (1,3):
    metrics[f"recall@{k}"] = sum(r["gold"]["label"] in [v["id"] for v in r["output"]["hits"][:k]] for r in domain)/len(domain)
for field in ("urgency","sentiment"):
    metrics[field+"_macro_f1"] = f1_score([r["gold"][field] for r in results],[r["output"][field] for r in results],average="macro")
metrics["sub_intent_macro_f1"] = f1_score([r["gold"]["label"] for r in domain],[r["output"]["sub_intent"] for r in domain],average="macro")
save("challenge.json",dict(metrics=metrics,examples=results))
print(metrics)
