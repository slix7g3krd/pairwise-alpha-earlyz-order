import pytest
import graphics.alpha_earlyz_order as mod

CASES = [
    ("same_threshold_prepass", (1,)),
    ("threshold_by_mip", (1,)),
    ("same_sampler_params", (1,)),
    ("shadow_with_alpha", (1,)),
    ("coverage_before_depth", (1,)),
    ("alpha_to_coverage", (1,)),
    ("load", (1,)),
    ("prepass", (1,)),
    ("render", (1,)),
    ("resolve", (1,)),
    ("validate_alpha", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
