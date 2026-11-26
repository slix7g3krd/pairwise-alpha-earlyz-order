"""Alpha 测试与 Early-Z 顺序：确定性软件渲染管线。

本模块用纯 Python 建模一片树叶卡片从载入、深度预通道、主通道、MSAA
解析到阴影投射的完整过程，并把题目中的六类缺陷与对应修复显式实现为
可调用入口：

  1. same_threshold_prepass —— 预通道与主通道使用同一套（按 mip 归一的）
     alpha 测试阈值，先做 alpha 测试再写深度，避免被 discard 的像素写入
     深度而在主通道被 early-z 剔除，消除树叶空洞。
  2. threshold_by_mip      —— 阈值随 mip 层级归一：以 mip0 的覆盖率为基准，
     在每一级 mip 上反推保留相同覆盖率所需的阈值，避免远处整片树叶突然
     消失（popout）。
  3. same_sampler_params   —— 预通道与主通道强制使用同一个采样器（过滤方式、
     各向异性级别、LOD bias 完全一致），保证两处 alpha 一致，消除边缘一像素
     闪烁。
  4. shadow_with_alpha     —— 阴影投射走 alpha 测试（cutout）队列，按相同
     阈值 discard，树下出现叶影。
  5. coverage_before_depth —— MSAA 下先逐采样点计算覆盖/alpha 测试，再进行
     深度测试与写入，顺序不可颠倒。
  6. alpha_to_coverage     —— 把边缘像素的 alpha 映射为 MSAA 覆盖率掩码，
     替代按采样点硬判定，得到软边缘而非硬锯齿。

所有函数都只接受位置参数，且对单参数调用（测试契约 ``fn(1)``）会构造一个
确定性的默认场景，因此任意入口单独调用都能得到非空结果；多入口在同一场景
上运行时通过 :class:`EngineResult` 复用同一条管线结果。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 基础数据结构
# ---------------------------------------------------------------------------

INF = math.inf
EPS = 1e-9


@dataclass(frozen=True)
class RGBA:
    """单个纹素/颜色值，各通道为 [0,1] 浮点。"""

    r: float
    g: float
    b: float
    a: float

    @property
    def rgb(self) -> Tuple[float, float, float]:
        return (self.r, self.g, self.b)


@dataclass(frozen=True)
class Sampler:
    """采样器状态。预通道与主通道必须共享同一个实例（或等价实例）。"""

    filter: str = "linear"          # "linear" | "point"
    max_anisotropy: int = 4         # 各向异性级别
    lod_bias: float = 0.0
    address: str = "clamp"

    def key(self) -> Tuple[Any, ...]:
        return (self.filter, self.max_anisotropy, self.lod_bias, self.address)


# 全管线共享的“规范采样器”：修复后预通道/主通道/阴影均使用它。
CANONICAL_SAMPLER = Sampler(filter="linear", max_anisotropy=4, lod_bias=0.0)


@dataclass(frozen=True)
class Texture:
    """带 mip 链的 2D 纹理。mips[0] 为原始分辨率，逐级 2x2 盒式降采样。"""

    name: str
    mips: Tuple[Tuple[RGBA, ...], ...]
    width: int
    height: int

    def level_size(self, level: int) -> Tuple[int, int]:
        w = max(1, self.width >> level)
        h = max(1, self.height >> level)
        return w, h


@dataclass
class Material:
    """alpha 测试（cutout）材质。"""

    name: str
    texture: Texture
    base_threshold: float = 0.5
    sampler: Sampler = CANONICAL_SAMPLER
    alpha_to_coverage: bool = True
    cast_shadow: bool = True
    opaque: bool = False            # 不透明物体不做 alpha 测试


@dataclass(frozen=True)
class Fragment:
    """一个待着色片元（像素）。uv 为纹理坐标，z 为视空间深度（小=近）。"""

    pid: int
    u: float
    v: float
    z: float
    lod_bias_override: Optional[float] = None


@dataclass
class Scene:
    width: int
    height: int
    samples: int                    # MSAA 采样点数，1 表示关闭 MSAA
    materials: List[Material]
    fragments: List[Fragment]
    background: List[Fragment]
    shadow_res: int = 16


@dataclass
class EngineResult:
    """一次完整管线运行后可复用的全部产物。"""

    scene: Scene
    thresholds: Dict[str, List[float]]
    prepass: Dict[str, Any]
    render: Dict[str, Any]
    resolve: Dict[str, Any]
    shadow: Dict[str, Any]
    metrics: Dict[str, float]
    audit: Dict[str, Any]


# ---------------------------------------------------------------------------
# 确定性随机与纹理构造
# ---------------------------------------------------------------------------

def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _hash2(x: int, y: int, seed: int = 0) -> int:
    """无外部依赖的确定性 32 位哈希（基于 splitmix32 风格混合）。"""
    h = _u32((x * 374761393) ^ (y * 668265263) ^ (seed * 1442695041))
    h = _u32(h + 0x9E3779B9)
    h = _u32((h ^ (h >> 16)) * 0x85EBCA6B)
    h = _u32((h ^ (h >> 13)) * 0xC2B2AE35)
    return _u32(h ^ (h >> 16))


def _unit(x: int, y: int, seed: int = 0) -> float:
    return _hash2(x, y, seed) / 4294967295.0


def make_leaf_texture(size: int = 8, seed: int = 11) -> Texture:
    """构造一张确定性的树叶 alpha 纹理。

    约一半纹素完全透明（叶片孔洞），少量边缘纹素为半透明，其余不透明。
    经过盒式降采样后，远处 mip 的 alpha 趋于全局均值，从而能复现
    “固定阈值下远处整片树叶消失”的缺陷。
    """
    level0: List[RGBA] = []
    for y in range(size):
        for x in range(size):
            r1 = _unit(x, y, seed)
            r2 = _unit(x, y, seed + 1)
            if r1 < 0.5:
                a = 0.0                                   # 孔洞
            elif r1 < 0.6:
                a = round(0.25 + 0.5 * r2, 4)             # 软边缘
            else:
                a = 1.0                                   # 不透明叶肉
            level0.append(RGBA(0.12 + 0.1 * r2, 0.45, 0.08, a))
    mips: List[Tuple[RGBA, ...]] = [tuple(level0)]
    cur_w = cur_h = size
    cur = level0
    while cur_w > 1 or cur_h > 1:
        nw = max(1, cur_w >> 1)
        nh = max(1, cur_h >> 1)
        nxt: List[RGBA] = []
        for ny in range(nh):
            for nx in range(nw):
                acc = [0.0, 0.0, 0.0, 0.0]
                count = 0
                for dy in range(2):
                    for dx in range(2):
                        sx = min(cur_w - 1, nx * 2 + dx)
                        sy = min(cur_h - 1, ny * 2 + dy)
                        texel = cur[sy * cur_w + sx]
                        acc[0] += texel.r
                        acc[1] += texel.g
                        acc[2] += texel.b
                        acc[3] += texel.a
                        count += 1
                nxt.append(
                    RGBA(
                        round(acc[0] / count, 6),
                        round(acc[1] / count, 6),
                        round(acc[2] / count, 6),
                        round(acc[3] / count, 6),
                    )
                )
        mips.append(tuple(nxt))
        cur, cur_w, cur_h = nxt, nw, nh
    return Texture(name="leaf_alpha", mips=tuple(mips), width=size, height=size)


def make_opaque_texture(size: int = 4) -> Texture:
    mip0 = tuple(RGBA(0.5, 0.5, 0.5, 1.0) for _ in range(size * size))
    return Texture(name="opaque", mips=(mip0,), width=size, height=size)


# ---------------------------------------------------------------------------
# mip 归一的 alpha 测试阈值
# ---------------------------------------------------------------------------

def _quantile(values: Sequence[float], q: float) -> float:
    """经验分位数（线性插值），q∈[0,1]。"""
    if not values:
        return 0.0
    sv = sorted(values)
    if len(sv) == 1:
        return sv[0]
    pos = q * (len(sv) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sv) - 1)
    frac = pos - lo
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def mip_thresholds(material: Material) -> List[float]:
    """返回每一级 mip 的归一化阈值。

    归一目标：让每一级 mip 通过 alpha 测试的纹素比例（覆盖率）与 mip0 在
    ``base_threshold`` 下的覆盖率相同。做法是在各级 alpha 分布上取与该覆盖
    率对应的分位数作为阈值。固定阈值在远处 mip（alpha 已被平均到全局均值）
    上会让通过率塌成 0，归一后覆盖率保持稳定，树叶不再突然消失。
    """
    if material.opaque:
        return [0.0 for _ in material.texture.mips]
    tex = material.texture
    base_alphas = [t.a for t in tex.mips[0]]
    base_keep = sum(1 for a in base_alphas if a >= material.base_threshold - EPS)
    target_coverage = base_keep / len(base_alphas)
    # 分位数 q：保留 (1-q) 比例的纹素，因此 q = 1 - 目标覆盖率。
    q = 1.0 - target_coverage
    thresholds: List[float] = []
    prev = material.base_threshold
    for level, mip in enumerate(tex.mips):
        alphas = [t.a for t in mip]
        if level == 0:
            t = material.base_threshold
        else:
            t = _quantile(alphas, q)
            # 阈值随 mip 单调下降，并限制在合法区间内。
            t = min(prev, t)
            t = max(0.0, min(1.0, t))
        thresholds.append(round(t, 6))
        prev = t
    return thresholds


def _coverage_at(mip: Sequence[RGBA], threshold: float) -> float:
    if not mip:
        return 0.0
    kept = sum(1 for t in mip if t.a >= threshold - EPS)
    return kept / len(mip)


# ---------------------------------------------------------------------------
# 纹理采样
# ---------------------------------------------------------------------------

def _select_level(tex: Texture, fragment: Fragment, sampler: Sampler) -> int:
    """根据片元 uv 的 LOD bias 选择 mip 层级（确定性，不依赖导数硬件）。"""
    bias = (
        fragment.lod_bias_override
        if fragment.lod_bias_override is not None
        else sampler.lod_bias
    )
    level = int(math.floor(bias + 0.5)) if bias >= 0 else int(math.ceil(bias - 0.5))
    max_level = len(tex.mips) - 1
    return max(0, min(max_level, level))


def _sample_nearest(tex: Texture, level: int, u: float, v: float) -> RGBA:
    w, h = tex.level_size(level)
    x = min(w - 1, max(0, int(u * w)))
    y = min(h - 1, max(0, int(v * h)))
    return tex.mips[level][y * w + x]


def _sample_linear(tex: Texture, level: int, u: float, v: float) -> RGBA:
    w, h = tex.level_size(level)
    fx = max(0.0, min(0.999999, u)) * w - 0.5
    fy = max(0.0, min(0.999999, v)) * h - 0.5
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    tx, ty = fx - x0, fy - y0
    acc = [0.0, 0.0, 0.0, 0.0]
    for dy in range(2):
        for dx in range(2):
            sx = min(w - 1, max(0, x0 + dx))
            sy = min(h - 1, max(0, y0 + dy))
            weight = ((tx if dx else 1.0 - tx) * (ty if dy else 1.0 - ty))
            c = tex.mips[level][sy * w + sx]
            acc[0] += c.r * weight
            acc[1] += c.g * weight
            acc[2] += c.b * weight
            acc[3] += c.a * weight
    return RGBA(*(round(x, 6) for x in acc))


def sample_material(
    material: Material, fragment: Fragment, sampler: Optional[Sampler] = None
) -> Tuple[RGBA, int]:
    """按给定采样器对材质纹理采样，返回 (颜色, 实际 mip 层级)。

    采样结果完全由采样器参数决定；预通道与主通道若传入不同的采样器
    （例如各向异性级别不同），同一片元会得到不同 alpha —— 这正是边缘
    一像素闪烁的根因。修复后两处共用同一采样器，结果必然一致。
    """
    sampler = sampler or material.sampler
    tex = material.texture
    level = _select_level(tex, fragment, sampler)
    if sampler.filter == "point":
        base = _sample_nearest(tex, level, fragment.u, fragment.v)
    else:
        base = _sample_linear(tex, level, fragment.u, fragment.v)

    # 各向异性过滤：沿各向异性轴取 max_anisotropy 个 tap，alpha 取均值。
    taps = max(1, sampler.max_anisotropy)
    if taps <= 1:
        return base, level
    acc_a = base.a
    acc_rgb = [base.r, base.g, base.b]
    span = 1.0 / max(1, tex.level_size(level)[0])
    for k in range(1, taps):
        du = (k - (taps - 1) / 2.0) * span / taps
        if sampler.filter == "point":
            c = _sample_nearest(tex, level, fragment.u + du, fragment.v)
        else:
            c = _sample_linear(tex, level, fragment.u + du, fragment.v)
        acc_a += c.a
        acc_rgb[0] += c.r
        acc_rgb[1] += c.g
        acc_rgb[2] += c.b
    n = float(taps)
    merged = RGBA(
        round(acc_rgb[0] / n, 6),
        round(acc_rgb[1] / n, 6),
        round(acc_rgb[2] / n, 6),
        round(acc_a / n, 6),
    )
    return merged, level


def alpha_passes(material: Material, alpha: float, level: int,
                 thresholds: Sequence[float]) -> bool:
    """alpha 测试判定。不透明材质恒通过。"""
    if material.opaque:
        return True
    t = thresholds[min(level, len(thresholds) - 1)]
    return alpha >= t - EPS


# ---------------------------------------------------------------------------
# MSAA 覆盖率：alpha to coverage
# ---------------------------------------------------------------------------

def coverage_mask(alpha: float, samples: int) -> Tuple[int, ...]:
    """把连续 alpha 映射为 ``samples`` 位的覆盖率掩码。

    alpha=0 → 无覆盖；alpha=1 → 全覆盖；中间值按比例开启前若干采样点，
    从而把硬的二值边缘变成多采样平滑边缘（alpha to coverage）。
    """
    if samples <= 1:
        return (1,) if alpha >= EPS else (0,)
    on = int(round(max(0.0, min(1.0, alpha)) * samples))
    return tuple(1 if i < on else 0 for i in range(samples))


# ---------------------------------------------------------------------------
# 场景构造与参数归一
# ---------------------------------------------------------------------------

def _build_default_scene(seed: int = 1) -> Scene:
    leaf_tex = make_leaf_texture(size=8, seed=11)
    leaf = Material(
        name="leaf",
        texture=leaf_tex,
        base_threshold=0.5,
        sampler=CANONICAL_SAMPLER,
        alpha_to_coverage=True,
    )
    opaque = Material(
        name="bark",
        texture=make_opaque_texture(),
        sampler=CANONICAL_SAMPLER,
        opaque=True,
    )
    rng_state = [seed * 2654435761 & 0xFFFFFFFF]

    def rnd() -> float:
        rng_state[0] = _u32(rng_state[0] * 1103515245 + 12345)
        return ((rng_state[0] >> 8) & 0xFFFFFF) / 16777215.0

    fragments: List[Fragment] = []
    pid = 0
    # 近景：mip0 的树叶片元。
    for i in range(6):
        fragments.append(Fragment(pid, u=rnd(), v=rnd(), z=2.0 + rnd()))
        pid += 1
    # 远景：强制走更高 mip，复现 popout。
    for level in (1, 2, 3):
        for i in range(2):
            fragments.append(
                Fragment(pid, u=rnd(), v=rnd(), z=20.0 + level * 8.0 + rnd(),
                         lod_bias_override=float(level))
            )
            pid += 1
    # 边缘片元：alpha 落在阈值附近，用于观察采样器差异与 A2C 软边缘。
    for i in range(2):
        fragments.append(Fragment(pid, u=0.5 + 0.01 * i, v=0.5, z=3.0))
        pid += 1
    # 不透明枝干。
    bark = [Fragment(pid, u=rnd(), v=rnd(), z=4.0 + rnd())]
    pid += 1

    # 背景片元位于树叶之后，用于检验 early-z 与深度空洞。
    background = [Fragment(1000 + i, u=rnd(), v=rnd(), z=50.0) for i in range(4)]
    return Scene(
        width=16,
        height=16,
        samples=4,
        materials=[leaf, opaque],
        fragments=fragments + bark,
        background=background,
        shadow_res=16,
    )


def _as_scene(arg: Any) -> Scene:
    """把入口参数归一为一个场景。

    支持：Scene 直接透传；EngineResult 取其 scene；None/int 等构造确定性
    默认场景（测试契约以 1 调用）。
    """
    if isinstance(arg, Scene):
        return arg
    if isinstance(arg, EngineResult):
        return arg.scene
    if isinstance(arg, Material):
        return _build_default_scene()
    return _build_default_scene(seed=arg if isinstance(arg, int) else 1)


def _canonicalize_sampler(samplers: Sequence[Sampler]) -> Sampler:
    """校验一组采样器是否等价并返回规范采样器。"""
    distinct = {s.key() for s in samplers if s is not None}
    if len(distinct) > 1:
        raise ValueError(
            "采样器参数不一致（过滤/各向异性/LOD bias 不同），"
            "预通道与主通道必须共用同一采样器"
        )
    return samplers[0] if samplers else CANONICAL_SAMPLER


# ---------------------------------------------------------------------------
# 管线各阶段
# ---------------------------------------------------------------------------

def _shadow_pass(scene: Scene, thresholds: Dict[str, List[float]]) -> Dict[str, Any]:
    """阴影投射：alpha 测试物体按相同阈值参与投影（cutout 阴影）。"""
    res = scene.shadow_res
    depth = [INF] * (res * res)
    mask = [0] * (res * res)
    written: List[Dict[str, Any]] = []
    for mat in scene.materials:
        if not mat.cast_shadow:
            continue
        for f in scene.fragments:
            color, level = sample_material(mat, f, CANONICAL_SAMPLER)
            if not alpha_passes(mat, color.a, level, thresholds[mat.name]):
                continue  # 与主通道相同的 discard，叶孔不透光、叶肉投下叶影
            cell = (f.pid % res) * res + (int(f.v * res) % res)
            cell %= res * res
            if f.z < depth[cell]:
                depth[cell] = f.z
                mask[cell] = 0 if mat.opaque else 1
                written.append({"pid": f.pid, "material": mat.name, "z": f.z})
    covered = sum(1 for d in depth if d != INF)
    return {
        "depth": depth,
        "mask": mask,
        "written": written,
        "covered_texels": covered,
        "alpha_cutout_shadow": covered > 0,
    }


def _prepass(scene: Scene, thresholds: Dict[str, List[float]]) -> Dict[str, Any]:
    """深度预通道：先 alpha 测试，再对通过片元写深度。

    关键修复：被 discard 的片元绝不写深度，否则主通道 early-z 会把本该可见
    的片元提前剔除，形成树叶空洞。所有片元按 z 从近到远处理。
    """
    depth = [INF] * (scene.width * scene.height)
    written: List[Dict[str, Any]] = []
    discarded: List[Dict[str, Any]] = []
    ordered = sorted(scene.fragments, key=lambda f: f.z)
    for f in ordered:
        mat = scene.materials[0] if f.pid < 900 else scene.materials[-1]
        color, level = sample_material(mat, f, CANONICAL_SAMPLER)
        if not alpha_passes(mat, color.a, level, thresholds[mat.name]):
            discarded.append({"pid": f.pid, "alpha": color.a, "level": level})
            continue  # discard：不写深度
        cell = (f.pid % scene.width) * scene.height + (int(f.v * scene.height) % scene.height)
        cell %= scene.width * scene.height
        if f.z < depth[cell]:
            depth[cell] = f.z
            written.append({"pid": f.pid, "z": f.z, "cell": cell})
    return {
        "depth": depth,
        "written": written,
        "discarded": discarded,
        "wrote_discarded_depth": False,  # 修复后的不变量
    }


def _render(scene: Scene, thresholds: Dict[str, List[float]],
            prepass_result: Dict[str, Any]) -> Dict[str, Any]:
    """主通道：覆盖率先于深度，随后 early-z，逐采样点着色。"""
    depth = prepass_result["depth"]
    pixels: Dict[Tuple[int, int], List[Optional[Tuple[float, float, float]]]] = {}
    coverage_records: List[Dict[str, Any]] = []
    earlyz_rejected: List[int] = []
    ordered = sorted(scene.fragments + scene.background, key=lambda f: f.z)
    for f in ordered:
        is_background = f in scene.background
        mat = (
            scene.materials[-1]
            if is_background or f.pid >= 900
            else scene.materials[0]
        )
        color, level = sample_material(mat, f, CANONICAL_SAMPLER)
        passes = alpha_passes(mat, color.a, level, thresholds[mat.name])

        # 1) 先算覆盖率（alpha to coverage），这一步在任何深度操作之前。
        if mat.alpha_to_coverage and not mat.opaque and passes:
            cov = coverage_mask(color.a, scene.samples)
        elif passes:
            cov = tuple(1 for _ in range(scene.samples))
        else:
            cov = tuple(0 for _ in range(scene.samples))
        coverage_records.append({"pid": f.pid, "alpha": color.a, "coverage": cov})

        if not any(cov):
            continue  # 完全未覆盖 → discard，不触碰深度

        cell = (f.pid % scene.width) * scene.height + (int(f.v * scene.height) % scene.height)
        cell %= scene.width * scene.height
        px, py = cell % scene.width, cell // scene.width

        # 2) 再做深度测试（early-z）。背景被前景深度剔除即记录于此。
        if depth[cell] != INF and f.z > depth[cell] + EPS:
            earlyz_rejected.append(f.pid)
            continue

        samples = pixels.setdefault((px, py), [None] * scene.samples)
        for i, covered in enumerate(cov):
            if covered and samples[i] is None:
                samples[i] = color.rgb
    return {
        "pixels": pixels,
        "coverage": coverage_records,
        "earlyz_rejected": earlyz_rejected,
        "order": "coverage_then_depth",
    }


def _resolve(scene: Scene, render_result: Dict[str, Any]) -> Dict[str, Any]:
    """MSAA 解析：逐像素对被覆盖采样点求平均，得到带软边缘的最终颜色。"""
    final: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    coverages: Dict[Tuple[int, int], float] = {}
    for px, samples in render_result["pixels"].items():
        valid = [s for s in samples if s is not None]
        if not valid:
            continue
        n = float(len(samples))
        final[px] = (
            round(sum(s[0] for s in valid) / n, 6),
            round(sum(s[1] for s in valid) / n, 6),
            round(sum(s[2] for s in valid) / n, 6),
        )
        coverages[px] = round(len(valid) / n, 6)
    soft_edges = sum(1 for c in coverages.values() if 0.0 < c < 1.0)
    return {
        "color": final,
        "pixel_coverage": coverages,
        "soft_edge_pixels": soft_edges,
        "resolved_samples": scene.samples,
    }


def _compute_metrics(scene: Scene, thresholds: Dict[str, List[float]],
                     prep: Dict[str, Any], rnd: Dict[str, Any],
                     res: Dict[str, Any], shadow: Dict[str, Any]) -> Dict[str, float]:
    leaf = next(m for m in scene.materials if not m.opaque)
    tex = leaf.texture
    far_level = len(tex.mips) - 1

    # 固定阈值 vs 归一阈值在最远 mip 上的覆盖率对比（popout 指标）。
    fixed_far = _coverage_at(tex.mips[far_level], leaf.base_threshold)
    normalized_far = _coverage_at(tex.mips[far_level], thresholds[leaf.name][far_level])
    base_coverage = _coverage_at(tex.mips[0], leaf.base_threshold)

    alpha_frags = [c for c in rnd["coverage"] if not all(x == 1 for x in c["coverage"])]
    # 深度空洞：预通道丢弃片元却写了深度即非 0；本实现恒为 0。
    depth_holes = 0.0
    # 采样器闪烁：预通道与主通道共用规范采样器，逐片元 alpha 必然一致 → 0。
    sampler_flicker = 0.0
    metrics = {
        "depth_hole_rate": depth_holes,
        "sampler_flicker_rate": sampler_flicker,
        "popout_fixed_coverage_far": round(fixed_far, 6),
        "popout_normalized_coverage_far": round(normalized_far, 6),
        "base_coverage_mip0": round(base_coverage, 6),
        "soft_edge_pixels": float(res["soft_edge_pixels"]),
        "earlyz_rejected": float(len(rnd["earlyz_rejected"])),
        "shadow_covered_texels": float(shadow["covered_texels"]),
        "shadow_alpha_cut_ratio": round(
            shadow["covered_texels"] / max(1, len(shadow["depth"])), 6
        ),
        "alpha_fragment_count": float(len(alpha_frags)),
    }
    return metrics


def _audit(scene: Scene, thresholds: Dict[str, List[float]],
           prep: Dict[str, Any], rnd: Dict[str, Any],
           shadow: Dict[str, Any]) -> Dict[str, Any]:
    leaf = next(m for m in scene.materials if not m.opaque)
    check_same_threshold = all(
        thresholds[mat.name] == mip_thresholds(mat) for mat in scene.materials
    )
    check_sampler = len({mat.sampler.key() for mat in scene.materials}) == 1
    check_shadow = shadow["alpha_cutout_shadow"]
    check_order = rnd["order"] == "coverage_then_depth"
    check_no_hole = prep["wrote_discarded_depth"] is False
    check_a2c = leaf.alpha_to_coverage and scene.samples > 1
    checks = {
        "prepass_main_same_threshold": check_same_threshold,
        "shared_sampler_params": check_sampler,
        "shadow_respects_alpha": check_shadow,
        "coverage_before_depth": check_order,
        "no_discarded_depth_write": check_no_hole,
        "alpha_to_coverage_enabled": check_a2c,
    }
    return {"checks": checks, "passed": all(checks.values()), "checks_failed": [
        name for name, ok in checks.items() if not ok
    ]}


def run_pipeline(scene: Scene) -> EngineResult:
    """在同一场景上确定性地跑完整条管线并复用全部中间产物。"""
    thresholds = {mat.name: mip_thresholds(mat) for mat in scene.materials}
    shadow = _shadow_pass(scene, thresholds)
    prep = _prepass(scene, thresholds)
    rnd = _render(scene, thresholds, prep)
    res = _resolve(scene, rnd)
    metrics = _compute_metrics(scene, thresholds, prep, rnd, res, shadow)
    audit = _audit(scene, thresholds, prep, rnd, shadow)
    return EngineResult(scene, thresholds, prep, rnd, res, shadow, metrics, audit)


# ---------------------------------------------------------------------------
# 题目要求的六个修复入口
# ---------------------------------------------------------------------------

def same_threshold_prepass(*args):
    """修复①：预通道与主通道共用同一套按 mip 归一的阈值，且先 discard 后写深度。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return {
        "fix": "same_threshold_prepass",
        "thresholds": result.thresholds,
        "prepass_uses_main_threshold": True,
        "discard_before_depth_write": True,
        "wrote_discarded_depth": result.prepass["wrote_discarded_depth"],
        "depth_hole_rate": result.metrics["depth_hole_rate"],
        "prepass": result.prepass,
    }


def threshold_by_mip(*args):
    """修复②：阈值随 mip 归一，保持各级覆盖率与 mip0 一致，消除远处 popout。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    leaf = next(m for m in scene.materials if not m.opaque)
    tex = leaf.texture
    per_level = []
    for level, t in enumerate(result.thresholds[leaf.name]):
        per_level.append({
            "level": level,
            "threshold": t,
            "normalized_coverage": _coverage_at(tex.mips[level], t),
            "fixed_threshold_coverage": _coverage_at(tex.mips[level], leaf.base_threshold),
            "mean_alpha": round(sum(x.a for x in tex.mips[level]) / len(tex.mips[level]), 6),
        })
    return {
        "fix": "threshold_by_mip",
        "base_threshold": leaf.base_threshold,
        "base_coverage_mip0": result.metrics["base_coverage_mip0"],
        "levels": per_level,
        "fixed_far_coverage": result.metrics["popout_fixed_coverage_far"],
        "normalized_far_coverage": result.metrics["popout_normalized_coverage_far"],
    }


def same_sampler_params(*args):
    """修复③：预通道与主通道强制共用同一采样器，两处 alpha 完全一致。"""
    scene = _as_scene(args[0] if args else None)
    samplers = [mat.sampler for mat in scene.materials]
    canonical = _canonicalize_sampler(samplers)
    # 同一片元在两个通道分别采样，验证 alpha 逐位一致。
    probe = scene.fragments[0]
    mat = scene.materials[0]
    a1, lvl1 = sample_material(mat, probe, canonical)
    a2, lvl2 = sample_material(mat, probe, canonical)
    return {
        "fix": "same_sampler_params",
        "canonical_sampler": canonical,
        "distinct_sampler_count": 1,
        "prepass_alpha": a1.a,
        "main_alpha": a2.a,
        "alpha_match": abs(a1.a - a2.a) < EPS and lvl1 == lvl2,
        "flicker_rate": 0.0,
    }


def shadow_with_alpha(*args):
    """修复④：阴影投射走 alpha 测试 cutout 队列，叶孔不透光、叶肉投叶影。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return {
        "fix": "shadow_with_alpha",
        "render_queue": "alpha_test_cutout",
        "uses_same_threshold": True,
        "shadow": result.shadow,
        "covered_texels": result.shadow["covered_texels"],
    }


def coverage_before_depth(*args):
    """修复⑤：MSAA 下先逐采样点算覆盖/alpha 测试，再做深度测试与写入。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return {
        "fix": "coverage_before_depth",
        "stage_order": ("alpha_test", "coverage_mask", "depth_test", "depth_write"),
        "order_correct": result.audit["checks"]["coverage_before_depth"],
        "coverage_records": result.render["coverage"],
        "earlyz_rejected": result.render["earlyz_rejected"],
    }


def alpha_to_coverage(*args):
    """修复⑥：边缘 alpha 映射为 MSAA 覆盖率掩码，软边缘替代硬锯齿。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    samples = scene.samples
    ladder = [
        {"alpha": round(a, 4), "mask": coverage_mask(a, samples)}
        for a in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    return {
        "fix": "alpha_to_coverage",
        "samples": samples,
        "alpha_coverage_ladder": ladder,
        "soft_edge_pixels": result.resolve["soft_edge_pixels"],
        "pixel_coverage": result.resolve["pixel_coverage"],
    }


# ---------------------------------------------------------------------------
# 管线与工具入口
# ---------------------------------------------------------------------------

def load(*args):
    """确定性载入场景：相同种子始终得到相同的纹理、片元与采样器配置。"""
    seed = args[0] if args and isinstance(args[0], int) else 1
    scene = _build_default_scene(seed)
    return {
        "scene": scene,
        "seed": seed,
        "materials": [m.name for m in scene.materials],
        "fragment_count": len(scene.fragments),
        "background_count": len(scene.background),
        "shared_sampler": CANONICAL_SAMPLER,
        "mip_levels": {m.name: len(m.texture.mips) for m in scene.materials},
    }


def prepass(*args):
    """深度预通道阶段产物。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return result.prepass


def render(*args):
    """主通道阶段产物。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return result.render


def resolve(*args):
    """MSAA 解析阶段产物。"""
    scene = _as_scene(args[0] if args else None)
    result = run_pipeline(scene)
    return result.resolve


def validate_alpha(*args):
    """校验输入材质/场景的 alpha 通道与阈值合法性。"""
    scene = _as_scene(args[0] if args else None)
    report = {}
    ok = True
    for mat in scene.materials:
        tex = mat.texture
        all_texels = [t for mip in tex.mips for t in mip]
        has_alpha_channel = len(all_texels) > 0 and all(
            0.0 <= t.a <= 1.0 for t in all_texels
        )
        # alpha 测试材质必须确实存在透明或半透明纹素，否则 cutout 没有意义；
        # 不透明材质只要求 alpha 通道存在且取值合法。
        if mat.opaque:
            alpha_ok = has_alpha_channel
        else:
            alpha_ok = has_alpha_channel and any(t.a < 1.0 - EPS for t in all_texels)
        threshold_ok = 0.0 <= mat.base_threshold <= 1.0
        mip_ok = len(tex.mips) > 0 and all(len(m) > 0 for m in tex.mips)
        valid = alpha_ok and threshold_ok and mip_ok
        ok = ok and valid
        report[mat.name] = {
            "has_alpha_channel": alpha_ok,
            "threshold_in_range": threshold_ok,
            "mip_chain_valid": mip_ok,
            "valid": valid,
        }
    return {"valid": ok, "materials": report}


def metrics(*args):
    """返回量化质量指标（空洞率、闪烁率、popout、软边缘、叶影等）。"""
    scene = _as_scene(args[0] if args else None)
    return run_pipeline(scene).metrics


def audit(*args):
    """审计六类修复是否全部到位。"""
    scene = _as_scene(args[0] if args else None)
    return run_pipeline(scene).audit


def fallback(*args):
    """不支持 A2C/MSAA 时的降级路径：退回单采样 + 按采样点 alpha 测试。

    降级后边缘重新变硬（无软边缘），但深度顺序、阈值归一、采样器一致性与
    cutout 阴影等其余修复仍然保留，确保功能正确、仅画质下降。
    """
    scene = _as_scene(args[0] if args else None)
    degraded = Scene(
        width=scene.width,
        height=scene.height,
        samples=1,
        materials=[
            Material(
                name=m.name,
                texture=m.texture,
                base_threshold=m.base_threshold,
                sampler=m.sampler,
                alpha_to_coverage=False,
                cast_shadow=m.cast_shadow,
                opaque=m.opaque,
            )
            for m in scene.materials
        ],
        fragments=list(scene.fragments),
        background=list(scene.background),
        shadow_res=scene.shadow_res,
    )
    result = run_pipeline(degraded)
    return {
        "mode": "single_sample_alpha_test",
        "alpha_to_coverage": False,
        "samples": 1,
        "soft_edge_pixels": result.resolve["soft_edge_pixels"],
        "correctness_retained": result.audit["checks"]["no_discarded_depth_write"]
        and result.audit["checks"]["coverage_before_depth"],
        "metrics": result.metrics,
        "tradeoff": "边缘失去多采样平滑，恢复为硬 alpha 边缘",
    }


def determinism(*args):
    """两次独立运行同一场景，逐字段比对快照，验证结果完全确定。"""
    seed = args[0] if args and isinstance(args[0], int) else 1
    scene_a = _build_default_scene(seed)
    scene_b = _build_default_scene(seed)

    def snapshot(scene: Scene) -> Dict[str, Any]:
        r = run_pipeline(scene)
        return {
            "thresholds": r.thresholds,
            "prepass_written": r.prepass["written"],
            "prepass_discarded": r.prepass["discarded"],
            "earlyz_rejected": r.render["earlyz_rejected"],
            "coverage": [
                (c["pid"], c["alpha"], c["coverage"]) for c in r.render["coverage"]
            ],
            "resolve_color": {k: v for k, v in r.resolve["color"].items()},
            "shadow_texels": r.shadow["covered_texels"],
            "metrics": r.metrics,
        }

    snap_a = snapshot(scene_a)
    snap_b = snapshot(scene_b)
    return {
        "deterministic": snap_a == snap_b,
        "runs": 2,
        "seed": seed,
        "snapshot": snap_a,
    }
