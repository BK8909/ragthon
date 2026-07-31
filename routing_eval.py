"""routing_eval.py — '도메인별 라우팅'이 단일 비율을 이기는지 실증한다.

오라클 라우팅: 각 이미지의 정답 도메인을 알고, 도메인별 ALPHA로 결합.
  paint -> 0.7(CLIP 강세), ink -> 0.3, vector -> 0.3(Gram 강세)
비교군: 단일 ALPHA(0.3/0.5/0.7)로 전 도메인 동일 결합.
채점은 score.py 의 precision_at_k 를 그대로 재사용(공정 비교).
주의: 정답 도메인을 아는 오라클 = 라우팅의 상한. 실제 판별 오류는 미반영.
"""
import os, sys, json, csv
import numpy as np
from PIL import Image

KIT = os.environ.get("KIT", "/content/kit")
sys.path.insert(0, KIT)
sys.path.insert(0, os.path.join(KIT, "encoders"))
from score import precision_at_k

PACK = os.environ.get("DAYPACK", "/content/daypack_v2")
ROUTE = {"paint": 0.7, "ink": 0.3, "vector": 0.3}


def load_meta():
    rows = list(csv.DictReader(open(os.path.join(PACK, "meta.csv"), encoding="utf-8")))
    imgs = [Image.open(os.path.join(PACK, r["file"])).convert("RGB") for r in rows]
    style = np.array([r["style"] for r in rows])
    group = np.array([r.get("group", r.get("content", "")) or "" for r in rows])
    domain = np.array([r.get("domain", "") or "" for r in rows])
    return imgs, style, group, domain


def combine(clip, gram, alpha):
    return np.concatenate([clip * alpha, gram * (1 - alpha)], axis=1).astype("float32")


def combine_routed(clip, gram, domain):
    N = len(clip)
    out = np.zeros((N, clip.shape[1] + gram.shape[1]), dtype="float32")
    for d, a in ROUTE.items():
        m = (domain == d)
        if m.any():
            out[m] = combine(clip[m], gram[m], a)
    known = np.isin(domain, list(ROUTE))
    if (~known).any():
        out[~known] = combine(clip[~known], gram[~known], 0.5)
    return out


def evaluate(E, style, group, domain):
    hits, _ = precision_at_k(E, style, group)
    hin, _ = precision_at_k(E, style, group, restrict=domain)
    per_dom = {d: round(float(hin[domain == d].mean()), 4)
               for d in sorted(set(domain) - {""})}
    return round(float(hits.mean()), 4), per_dom


def main():
    from clip_base import encode as clip_encode
    from gram_vgg19 import encode as gram_encode

    print("[1] 메타·이미지 로드…")
    imgs, style, group, domain = load_meta()
    print(f"    {len(imgs)}장, 도메인 {sorted(set(domain)-{''})}")

    print("[2] CLIP·Gram 임베딩 추출…")
    clip = clip_encode(imgs)
    gram = gram_encode(imgs)
    clip = clip / (np.linalg.norm(clip, axis=1, keepdims=True) + 1e-8)
    gram = gram / (np.linalg.norm(gram, axis=1, keepdims=True) + 1e-8)

    print("[3] 채점 — 단일 ALPHA vs 오라클 라우팅\n")
    results = {}
    for a in (0.3, 0.5, 0.7):
        results[f"단일 a{a}"] = evaluate(combine(clip, gram, a), style, group, domain)
    results["오라클 라우팅"] = evaluate(combine_routed(clip, gram, domain), style, group, domain)

    print(f"{'방법':14s} {'전체':>8s}   도메인안")
    print("-" * 52)
    for name, (overall, per_dom) in results.items():
        dom_str = "  ".join(f"{d}={v:.3f}" for d, v in per_dom.items())
        print(f"{name:14s} {overall:8.4f}   {dom_str}")

    best_single = max(v[0] for k, v in results.items() if k.startswith("단일"))
    routed = results["오라클 라우팅"][0]
    gain = routed - best_single
    print("\n" + "=" * 52)
    print(f"단일 ALPHA 최고: {best_single:.4f}")
    print(f"오라클 라우팅  : {routed:.4f}   ({gain:+.4f})")
    if gain > 0:
        print("→ 라우팅이 더 높다. '단일 비율론 부족, 라우팅이 답' 실측 확인.")
    else:
        print("→ 이득이 없거나 작음. 전체 점수가 부분 개선을 희석 — 도메인별로 볼 것.")
    print("  (주의: 정답 도메인을 아는 오라클 = 상한. 실제 판별 오류 미반영.)")

    json.dump({k: {"전체": v[0], "도메인안": v[1]} for k, v in results.items()},
              open(os.path.join(KIT, "routing_result.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\n저장 -> routing_result.json")


if __name__ == "__main__":
    main()
