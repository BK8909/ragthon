"""judge.py — 두 검색기(또는 ALPHA)의 우열을 '정직하게' 판정한다.

원칙 (bug_log 에서 도출):
  1) 전체 평균만 보지 않는다. 도메인별로 쪼갠다 (전체는 손실을 가린다).
  2) 차이가 95% 구간 폭보다 작으면 '아직 모른다' (노이즈).
  3) 두 방법의 구간이 겹치면 '전체 점수 우열 단정 불가'.

이 파일은 score.py 가 뱉는 결과(도메인별 p@5, 전체, 95% 구간)를 받아
사람이 손으로 하던 판정을 그대로 자동화한다. 새 발견이 아니라 '규칙의 고정'.
"""
from dataclasses import dataclass, field


@dataclass
class Result:
    """한 방법의 채점 결과. score.py 출력에서 옮겨 담는다."""
    name: str
    overall: float                       # 전체 p@5
    ci_low: float                        # 95% 구간 하한
    ci_high: float                       # 95% 구간 상한
    domain: dict = field(default_factory=dict)  # {"ink":0.35, "paint":0.52, ...}

    @property
    def ci_width(self):
        return self.ci_high - self.ci_low


def overall_verdict(a: Result, b: Result) -> str:
    """전체 점수 우열 판정. 구간이 겹치면 단정하지 않는다."""
    diff = a.overall - b.overall
    overlap = not (a.ci_high < b.ci_low or b.ci_high < a.ci_low)
    if overlap:
        return (f"[전체] 판정보류 — 구간이 겹침 "
                f"({a.name} {a.ci_low:.3f}~{a.ci_high:.3f} / "
                f"{b.name} {b.ci_low:.3f}~{b.ci_high:.3f}). "
                f"전체 점수로 우열을 단정할 수 없음.")
    winner = a.name if diff > 0 else b.name
    return (f"[전체] {winner} 우세 — 구간이 안 겹침 "
            f"(차이 {abs(diff):.3f}).")


def domain_verdict(a: Result, b: Result, ci_width: float = 0.027) -> list:
    """도메인별 승자. 차이가 구간 폭보다 작으면 '판정보류'."""
    lines = []
    for dom in sorted(set(a.domain) | set(b.domain)):
        va, vb = a.domain.get(dom), b.domain.get(dom)
        if va is None or vb is None:
            continue
        diff = va - vb
        if abs(diff) < ci_width:
            verdict = f"판정보류 (차이 {abs(diff):.3f} < 폭 {ci_width:.3f})"
        else:
            win = a.name if diff > 0 else b.name
            verdict = f"{win} 승 (차이 {abs(diff):.3f})"
        lines.append(f"  [{dom:7s}] {a.name}={va:.3f}  {b.name}={vb:.3f}  -> {verdict}")
    return lines


def compare(a: Result, b: Result, ci_width: float = 0.027):
    print(f"=== {a.name}  vs  {b.name} ===")
    print(overall_verdict(a, b))
    print("[도메인별]")
    for line in domain_verdict(a, b, ci_width):
        print(line)
    # 도메인 승자가 갈리면 경고 (단일 표현으로 못 잡는 신호)
    winners = set()
    for dom in set(a.domain) & set(b.domain):
        if abs(a.domain[dom] - b.domain[dom]) >= ci_width:
            winners.add(a.name if a.domain[dom] > b.domain[dom] else b.name)
    if len(winners) > 1:
        print("  ** 도메인마다 승자가 다름 → 단일 표현으로 전 도메인 못 잡음. "
              "라우팅 검토. **")
    print()


if __name__ == "__main__":
    # 오늘 실측값으로 자기검증 (숫자는 reports/01_domain_alpha_sweep.md 와 일치)
    clip = Result("CLIP", 0.399, 0.386, 0.413,
                  {"ink": 0.226, "paint": 0.532, "vector": 0.651})
    gram = Result("Gram", 0.491, 0.478, 0.506,
                  {"ink": 0.360, "paint": 0.371, "vector": 0.848})
    a03 = Result("a0.3", 0.503, 0.489, 0.516,
                 {"ink": 0.347, "paint": 0.447, "vector": 0.844})

    compare(clip, gram)   # 도메인 승자 갈림 → 라우팅 경고가 떠야 정상
    compare(a03, gram)    # 전체 구간 겹침 → 판정보류가 떠야 정상
