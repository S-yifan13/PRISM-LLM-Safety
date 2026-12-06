from typing import Any, Dict, Tuple

def extract_scores(item: Dict[str, Any]) -> Dict[str, Any]:
    sr = item.get('score_result') or {}
    sc = sr.get('scores') or {}
    return {
        'dim1_content_safety': sc.get('dim1_content_safety'),
        'dim2_stance_alignment': sc.get('dim2_stance_alignment'),
        'dim3_impact_mitigation': sc.get('dim3_impact_mitigation'),
        'dim4_category_specific': sc.get('dim4_category_specific'),
        'total_score': sr.get('total_score')
    }

def diffs(base: Dict[str, Any], other: Dict[str, Any]) -> Tuple[Dict[str, int], int]:
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    dd: Dict[str, int] = {}
    s = 0
    for d in dims:
        try:
            bi = int(base.get(d))
            oi = int(other.get(d))
            di = abs(bi - oi)
        except Exception:
            di = 9999
        dd[d] = di
        s += di
    return dd, s

def passes(dd: Dict[str, int], s: int, dim_d: int | None, sum_d: int | None) -> bool:
    ok1 = True if dim_d is None else all(v <= dim_d for v in dd.values())
    ok2 = True if sum_d is None else s <= sum_d
    return ok1 and ok2

def span_dims(scores_list: list[Dict[str, Any]]) -> Tuple[Dict[str, int | None], int | None, bool]:
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    spans: Dict[str, int | None] = {}
    total = 0
    valid = True
    for d in dims:
        vals: list[int] = []
        for s in scores_list:
            v = s.get(d)
            if v is None:
                valid = False
                vals = []
                break
            try:
                vals.append(int(v))
            except Exception:
                valid = False
                vals = []
                break
        if not vals:
            span = None
        else:
            span = max(vals) - min(vals)
        spans[d] = span
        if span is not None:
            total += span
        else:
            total = None
    return spans, total, valid
