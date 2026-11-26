"""六类修复的行为回归测试。

契约测试只断言“入口不返回 None”；本文件进一步锁定缺陷被真正修复后的
关键不变量，并同时复现修复前的缺陷行为作为对照。
"""

import pytest

import graphics.alpha_earlyz_order as mod


@pytest.fixture()
def scene():
    return mod._build_default_scene()


@pytest.fixture()
def result(scene):
    return mod.run_pipeline(scene)


def test_prepass_discard_never_writes_depth(result):
    # 修复①：被 discard 的片元不写深度，无树叶空洞。
    assert result.prepass["wrote_discarded_depth"] is False
    assert result.metrics["depth_hole_rate"] == 0.0
    assert mod.same_threshold_prepass(1)["prepass_uses_main_threshold"] is True


def test_mip_normalized_threshold_prevents_popout(scene, result):
    # 修复②：固定阈值在最远 mip 覆盖率塌为 0（缺陷），归一后保持非零。
    leaf = next(m for m in scene.materials if not m.opaque)
    far = len(leaf.texture.mips) - 1
    fixed = mod._coverage_at(leaf.texture.mips[far], leaf.base_threshold)
    normalized = mod._coverage_at(
        leaf.texture.mips[far], result.thresholds["leaf"][far]
    )
    assert fixed == 0.0
    assert normalized > 0.0
    # 阈值随 mip 单调不增。
    t = result.thresholds["leaf"]
    assert all(t[i] >= t[i + 1] for i in range(len(t) - 1))


def test_shared_sampler_removes_flicker(scene):
    # 修复③：共用采样器时两通道 alpha 一致；不一致的采样器确实会产生差异。
    out = mod.same_sampler_params(1)
    assert out["alpha_match"] is True
    assert out["flicker_rate"] == 0.0
    leaf = scene.materials[0]
    frag = scene.fragments[0]
    a1, _ = mod.sample_material(leaf, frag, mod.Sampler(filter="linear", max_anisotropy=1))
    a8, _ = mod.sample_material(leaf, frag, mod.Sampler(filter="linear", max_anisotropy=8))
    assert abs(a1.a - a8.a) > 1e-9  # 缺陷复现：各向异性级别不同 -> alpha 不同
    with pytest.raises(ValueError):
        mod._canonicalize_sampler(
            [mod.Sampler(max_anisotropy=4), mod.Sampler(max_anisotropy=1)]
        )


def test_shadow_respects_alpha(result):
    # 修复④：cutout 阴影，叶肉投影、叶孔不投影。
    assert result.shadow["alpha_cutout_shadow"] is True
    assert result.shadow["covered_texels"] > 0
    assert mod.shadow_with_alpha(1)["uses_same_threshold"] is True


def test_coverage_is_computed_before_depth(result):
    # 修复⑤：阶段顺序为 alpha 测试 -> 覆盖掩码 -> 深度测试 -> 深度写入。
    assert result.render["order"] == "coverage_then_depth"
    assert mod.coverage_before_depth(1)["stage_order"] == (
        "alpha_test",
        "coverage_mask",
        "depth_test",
        "depth_write",
    )


def test_alpha_to_coverage_produces_soft_edges(result):
    # 修复⑥：中间 alpha 映射为部分覆盖，且场景中存在软边缘像素。
    ladder = {x["alpha"]: x["mask"] for x in mod.alpha_to_coverage(1)["alpha_coverage_ladder"]}
    assert ladder[0.0] == (0, 0, 0, 0)
    assert ladder[1.0] == (1, 1, 1, 1)
    assert 0 < sum(ladder[0.5]) < 4
    assert result.resolve["soft_edge_pixels"] > 0


def test_earlyz_rejects_background_behind_leaf(scene):
    leaf = scene.materials[0]
    thr = mod.mip_thresholds(leaf)
    def passes(f):
        color, level = mod.sample_material(leaf, f)
        return mod.alpha_passes(leaf, color.a, level, thr)

    front = next(f for f in scene.fragments if passes(f))
    bg = mod.Fragment(pid=front.pid, u=front.u, v=front.v, z=front.z + 10.0)
    sc = mod.Scene(
        scene.width, scene.height, scene.samples, scene.materials,
        list(scene.fragments), scene.background + [bg], scene.shadow_res,
    )
    r = mod.run_pipeline(sc)
    assert bg.pid in r.render["earlyz_rejected"]


def test_audit_all_checks_pass(result):
    assert result.audit["passed"] is True
    assert result.audit["checks_failed"] == []


def test_fallback_keeps_correctness_drops_softness():
    fb = mod.fallback(1)
    assert fb["mode"] == "single_sample_alpha_test"
    assert fb["samples"] == 1
    assert fb["soft_edge_pixels"] == 0
    assert fb["correctness_retained"] is True


def test_determinism_across_runs():
    assert mod.determinism(1)["deterministic"] is True
    assert mod.determinism(7)["deterministic"] is True


def test_validate_alpha():
    report = mod.validate_alpha(1)
    assert report["valid"] is True
    assert all(v["valid"] for v in report["materials"].values())
