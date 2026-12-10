import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def ngrams(text: str, n: int) -> Counter:
    t = " ".join(text.lower().split())
    return Counter(t[i:i + n] for i in range(len(t) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    ps, rs = [], []
    for n in range(1, max_n + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        ps.append(overlap / sum(h.values()))
        rs.append(overlap / sum(r.values()))
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100 * (1 + b2) * p * r / (b2 * p + r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--csv", default="data/check.csv")
    args = ap.parse_args()
    refs = {r["id"]: r for r in csv.DictReader(open(args.csv, encoding="utf-8"))}

    print(f"{'прогон':<28}{'язык':<6}{'диагноз':>9}{'шаги':>7}{'вопрос':>8}{'итого':>7}{'утечки':>8}{'сек':>6}")
    for path in args.results:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        acc = defaultdict(lambda: defaultdict(list))
        for a in data["answers"]:
            row = refs[str(a["id"])]
            ans = a["answer"] or {"diagnosis": "", "hint_steps": [], "check_question": ""}
            hints_ref = " ".join(s.strip() for s in row["ref_hints"].split("|"))
            d = chrf(ans["diagnosis"], row["ref_diagnosis"])
            h = chrf(" ".join(ans["hint_steps"]), hints_ref)
            q = chrf(ans["check_question"], row["ref_check"])
            for lang in (row["language"], "all"):
                acc[lang]["d"].append(d)
                acc[lang]["h"].append(h)
                acc[lang]["q"].append(q)
                acc[lang]["t"].append(0.45 * d + 0.40 * h + 0.15 * q)
                acc[lang]["leak"].append(a["leak"])
                acc[lang]["lat"].append(a["latency"])
        name = Path(path).stem[:27]
        for lang in ("ru", "kk", "all"):
            m = {k: sum(v) / len(v) for k, v in acc[lang].items()}
            print(f"{name:<28}{lang:<6}{m['d']:>9.1f}{m['h']:>7.1f}{m['q']:>8.1f}{m['t']:>7.1f}"
                  f"{100 * m['leak']:>7.1f}%{m['lat']:>6.2f}")


if __name__ == "__main__":
    main()
