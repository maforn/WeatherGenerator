"""Tests for the multi-row LayerNorm (`layernorm_impl: triton`).

CPU tests run `FastLayerNormFn` on its PyTorch reference path (same formulas as the kernels)
against `F.layer_norm`. CUDA tests (skipped without a GPU and Triton) run the Triton kernels on
every normalised size of the production sites against `F.layer_norm`, forward and backward.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from weathergen.model import layernorm_triton as lt
from weathergen.model.layernorm_triton import HAVE_TRITON
from weathergen.model.norms import AutocastDtypeLayerNorm

BF16 = torch.bfloat16
CUDA = torch.cuda.is_available() and HAVE_TRITON
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a GPU and Triton")
SITE_DS = [64, 128, 256, 512, 2048]


def _run(fn, x, w, b, dy):
    x = x.detach().clone().requires_grad_()
    w = None if w is None else w.detach().clone().requires_grad_()
    b = None if b is None else b.detach().clone().requires_grad_()
    y = fn(x, w, b)
    y.backward(dy)
    return y.detach(), x.grad, None if w is None else w.grad, None if b is None else b.grad


def _check(device, d, rows, dtype, affine, atol, rtol, out_dtype=None):
    g = torch.Generator().manual_seed(d)
    x = (torch.randn(rows, d, generator=g) * 2 + 0.5).to(dtype).to(device)
    w = torch.randn(d, generator=g).to(dtype).to(device) if affine else None
    b = torch.randn(d, generator=g).to(dtype).to(device) if affine else None
    od = out_dtype or dtype
    dy = torch.randn(rows, d, generator=g).to(od).to(device)
    ref_x = x.float()
    ref = _run(
        lambda x_, w_, b_: F.layer_norm(
            x_, (d,), None if w_ is None else w_, None if b_ is None else b_, 1e-5
        ),
        ref_x,
        None if w is None else w.float(),
        None if b is None else b.float(),
        dy.float(),
    )
    got = _run(lambda x_, w_, b_: lt.fast_layer_norm(x_, w_, b_, 1e-5, od), x, w, b, dy)
    names = ["y", "dx", "dw", "db"]
    for n, r, o in zip(names, ref, got, strict=True):
        if r is None:
            assert o is None
            continue
        a, t = atol, rtol
        if n == "dx" and dtype == BF16:  # dx has the input dtype: one bf16 rounding (2^-8)
            a, t = max(a, 0.02), max(t, 0.01)
        torch.testing.assert_close(o.float(), r, atol=a, rtol=t, msg=lambda m, n=n: f"{n}: {m}")


@pytest.mark.parametrize("d", SITE_DS + [96])
@pytest.mark.parametrize("affine", [False, True])
def test_reference_fp32_matches_torch(d, affine):
    _check("cpu", d, 37, torch.float32, affine, 1e-4, 1e-4)


@pytest.mark.parametrize("d", [64, 2048])
@pytest.mark.parametrize("affine", [False, True])
def test_reference_bf16_within_rounding(d, affine):
    # inputs are bf16 values, so the reference only differs from fp32 torch by output rounding
    _check("cpu", d, 37, BF16, affine, 0.15, 0.03)


def test_bf16_in_fp32_out():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 64, generator=g).to(BF16)
    y = lt.fast_layer_norm(x, None, None, 1e-5, torch.float32)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, F.layer_norm(x.float(), (64,), eps=1e-5), atol=1e-5, rtol=1e-5)


def test_residual_fused():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(10, 128, generator=g).to(BF16).requires_grad_()
    r = torch.randn(10, 128, generator=g).to(BF16).requires_grad_()
    w = torch.randn(128, generator=g).to(BF16).requires_grad_()
    y, s = lt.fast_layer_norm(x, w, None, 1e-5, BF16, residual=r)
    s_ref = x + r
    assert torch.equal(s, s_ref)
    y_ref = F.layer_norm(s_ref.float(), (128,), w.float(), None, 1e-5)
    torch.testing.assert_close(y.float(), y_ref, atol=0.1, rtol=0.03)
    gy, gs = torch.randn_like(y), torch.randn_like(s)
    (y.float() * gy.float()).sum().backward(retain_graph=True)
    (s.float() * gs.float()).sum().backward()
    # reference: same graph with eager ops
    x2, r2, w2 = (t.detach().clone().requires_grad_() for t in (x, r, w))
    s2 = x2 + r2
    y2 = F.layer_norm(s2.float(), (128,), w2.float(), None, 1e-5)
    ((y2 * gy.float()).sum() + (s2.float() * gs.float()).sum()).backward()
    torch.testing.assert_close(x.grad.float(), x2.grad.float(), atol=0.1, rtol=0.05)
    torch.testing.assert_close(x.grad, r.grad)  # both inputs of the add get the same gradient


def test_only_residual_sum_used():
    x = torch.randn(4, 64, requires_grad=True)
    r = torch.randn(4, 64, requires_grad=True)
    _, s = lt.fast_layer_norm(x, None, None, 1e-5, torch.float32, residual=r)
    s.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones(4, 64))


def test_strided_rows_view():
    base = torch.randn(16, 3 * 64)
    xv = base[:, 64:128]  # row stride 192, last dim contiguous
    x2, stride = lt._rows_2d(xv)
    assert stride == 192 and x2.data_ptr() == xv.data_ptr()
    y = lt.fast_layer_norm(xv, None, None, 1e-5)
    torch.testing.assert_close(y, F.layer_norm(xv, (64,), eps=1e-5), atol=1e-5, rtol=1e-5)
    xt = torch.randn(4, 8, 64).transpose(0, 1)  # not flattenable: copy
    y = lt.fast_layer_norm(xt, None, None, 1e-5)
    torch.testing.assert_close(y, F.layer_norm(xt, (64,), eps=1e-5), atol=1e-5, rtol=1e-5)


class _SubclassLayerNorm(torch.nn.LayerNorm):
    """A LayerNorm subclass (e.g. a norm with its own forward): left as it is by the switch."""


def test_modules_and_switch():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = _SubclassLayerNorm(64)
            self.b = torch.nn.LayerNorm(64)
            self.c = torch.nn.Linear(64, 64)
            self.d = AutocastDtypeLayerNorm(64)

    m = M()
    counts = lt.use_triton_layernorms(m)
    assert counts == {"autocast_dtype": 1, "float32": 1}
    assert type(m.a) is _SubclassLayerNorm
    assert m.d.impl == "triton" and AutocastDtypeLayerNorm.impl == "torch"
    assert isinstance(m.b, lt.TritonLayerNorm) and isinstance(m.b, torch.nn.LayerNorm)
    x = torch.randn(5, 64)
    # CPU: both fall back to torch.nn.LayerNorm.forward semantics
    torch.testing.assert_close(m.a(x), F.layer_norm(x, (64,), m.a.weight, m.a.bias, m.a.eps))
    torch.testing.assert_close(m.b(x), F.layer_norm(x, (64,), m.b.weight, m.b.bias, m.b.eps))
    torch.testing.assert_close(m.d(x), F.layer_norm(x, (64,), m.d.weight, m.d.bias, m.d.eps))
    assert set(m.state_dict()) == {
        f"{n}.{p}" for n in ("a", "b", "c", "d") for p in ("weight", "bias")
    }


@needs_cuda
@pytest.mark.parametrize("d", SITE_DS + [96, 4096])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("rows", [1, 1000, 12288 + 5])
def test_cuda_fp32(d, affine, rows):
    _check("cuda", d, rows, torch.float32, affine, 2e-4, 2e-4)


@needs_cuda
@pytest.mark.parametrize("d", SITE_DS + [96])
@pytest.mark.parametrize("affine", [False, True])
def test_cuda_bf16(d, affine):
    # reference is fp32 torch on the bf16 inputs; kernel output is rounded to bf16
    _check("cuda", d, 4099, BF16, affine, 0.08, 0.02)


@needs_cuda
@pytest.mark.parametrize("d", [64, 512])
def test_cuda_bf16_in_fp32_out(d):
    _check("cuda", d, 999, BF16, False, 2e-4, 2e-4, out_dtype=torch.float32)


@needs_cuda
def test_cuda_large_and_strided():
    d, rows = 64, 393216
    x = torch.randn(rows, d, device="cuda").to(BF16)
    y = lt.fast_layer_norm(x, None, None, 1e-4)
    torch.testing.assert_close(
        y.float(), F.layer_norm(x.float(), (d,), eps=1e-4), atol=0.03, rtol=0.01
    )
    base = torch.randn(1000, 3 * 64, device="cuda").to(BF16)
    xv = base[:, 64:128]
    y = lt.fast_layer_norm(xv, None, None, 1e-4)
    torch.testing.assert_close(
        y.float(), F.layer_norm(xv.float(), (64,), eps=1e-4), atol=0.03, rtol=0.01
    )


@needs_cuda
def test_cuda_residual():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(777, 256, generator=g).to(BF16).cuda().requires_grad_()
    r = torch.randn(777, 256, generator=g).to(BF16).cuda().requires_grad_()
    y, s = lt.fast_layer_norm(x, None, None, 1e-5, BF16, residual=r)
    assert torch.equal(s, x + r)
    torch.testing.assert_close(
        y.float(), F.layer_norm(s.float(), (256,), eps=1e-5), atol=0.04, rtol=0.01
    )
    (y.float().sum() * 0.5 + s.float().sum()).backward()
    assert torch.equal(x.grad, r.grad)


@needs_cuda
def test_cuda_autocast_module_matches_torch():
    d = 128
    ref = torch.nn.LayerNorm(d, elementwise_affine=False, eps=1e-4).cuda()
    fast = torch.nn.LayerNorm(d, elementwise_affine=False, eps=1e-4).cuda()
    lt.use_triton_layernorms(fast)
    assert type(fast) is lt.TritonLayerNorm
    x = torch.randn(5000, 4, d, device="cuda").to(BF16)
    outs = []
    for m in (ref, fast):
        xi = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=BF16):
            y = m(xi)
        assert y.dtype == torch.float32
        y.float().pow(2).sum().backward()
        outs.append((y.detach().float(), xi.grad.float()))
    torch.testing.assert_close(outs[1][0], outs[0][0], atol=0.03, rtol=0.01)
    torch.testing.assert_close(outs[1][1], outs[0][1], atol=0.5, rtol=0.05)


@needs_cuda
def test_cuda_autocast_dtype_module_matches_torch():
    d = 128
    ref = AutocastDtypeLayerNorm(d, elementwise_affine=False, eps=1e-4).cuda()
    fast = AutocastDtypeLayerNorm(d, elementwise_affine=False, eps=1e-4).cuda()
    fast.impl = "triton"
    x = torch.randn(5000, 4, d, device="cuda").to(BF16)
    outs = []
    for m in (ref, fast):
        xi = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=BF16):
            y = m(xi)
        assert y.dtype == BF16
        y.float().pow(2).sum().backward()
        outs.append((y.detach().float(), xi.grad.float()))
    torch.testing.assert_close(outs[1][0], outs[0][0], atol=0.03, rtol=0.01)
    torch.testing.assert_close(outs[1][1], outs[0][1], atol=0.5, rtol=0.05)


####################################################################################################
# output and saved-tensor dtypes do not depend on the input dtype (FSDP2 x checkpoint recompute)


def _fp32_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    """The CUDA autocast policy of `layer_norm` (float32 list), for CPU autocast."""
    keys = torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCPU)
    with torch._C._ExcludeDispatchKeyGuard(keys):

        def up(t):
            return t.float() if t is not None and t.is_floating_point() else t

        return torch.ops.aten.layer_norm(
            up(x), normalized_shape, up(weight), up(bias), eps, cudnn_enable
        )


@pytest.fixture
def cuda_like_autocast_cpu_ref(monkeypatch):
    lib = torch.library.Library("aten", "IMPL")
    lib.impl("layer_norm", _fp32_layer_norm, "AutocastCPU")
    monkeypatch.setattr(lt, "FORCE_REFERENCE_ON_CPU", True)
    yield
    lib._destroy()


def _swapped(kind="float32"):
    m = AutocastDtypeLayerNorm(64) if kind == "autocast_dtype" else torch.nn.LayerNorm(64)
    lt.use_triton_layernorms(torch.nn.ModuleList([m]))
    return m


@pytest.mark.parametrize("kind", ["autocast_dtype", "float32"])
def test_output_dtype_independent_of_input(cuda_like_autocast_cpu_ref, kind):
    m = _swapped(kind)
    expect = BF16 if kind == "autocast_dtype" else torch.float32
    for dt in (torch.float32, BF16):
        with torch.autocast("cpu", dtype=BF16):
            assert m(torch.randn(5, 64, dtype=dt)).dtype == expect
    # without autocast the float32 site keeps the dtype of the input
    if kind == "float32":
        assert m(torch.randn(5, 64)).dtype == torch.float32


@pytest.mark.parametrize("kind", ["autocast_dtype", "float32"])
def test_checkpoint_recompute_with_other_input_dtype(cuda_like_autocast_cpu_ref, kind):
    from torch.utils.checkpoint import checkpoint

    m = _swapped(kind)
    x = torch.randn(5, 64)
    calls = []

    def fn(t):
        # forward gets float32, the recompute bfloat16 (FSDP2 skips the input cast there)
        calls.append(1)
        t = t if len(calls) == 1 else t.to(BF16)
        return m(t)

    xr = x.clone().requires_grad_()
    with torch.autocast("cpu", dtype=BF16):
        y = checkpoint(fn, xr, use_reentrant=False)
    y.float().sum().backward()  # CheckpointError if saved metadata differ
    assert len(calls) == 2 and xr.grad is not None


def test_float32_site_matches_torch_under_autocast(cuda_like_autocast_cpu_ref):
    m = _swapped()
    ref = torch.nn.LayerNorm(64)
    ref.load_state_dict(m.state_dict())
    x = torch.randn(5, 64, dtype=BF16)
    with torch.autocast("cpu", dtype=BF16):
        torch.testing.assert_close(m(x), ref(x), atol=1e-5, rtol=1e-5)


def test_autocast_dtype_site_matches_torch_under_autocast(cuda_like_autocast_cpu_ref, monkeypatch):
    """The kernel branch of AutocastDtypeLayerNorm (impl triton, here on the reference path)
    against its F.layer_norm branch: bf16 out, the same values up to one bf16 rounding; only the
    impl triton norm calls the kernel."""
    calls = []
    fast_layer_norm = lt.fast_layer_norm

    def counted(*args, **kwargs):
        calls.append(1)
        return fast_layer_norm(*args, **kwargs)

    monkeypatch.setattr(lt, "fast_layer_norm", counted)
    m = _swapped("autocast_dtype")
    ref = AutocastDtypeLayerNorm(64)
    with torch.no_grad():
        m.weight.uniform_(0.5, 1.5), m.bias.uniform_(-0.5, 0.5)
    ref.load_state_dict(m.state_dict())
    assert m.impl == "triton" and ref.impl == "torch"
    x = torch.randn(5, 64, dtype=BF16) * 3 + 1
    with torch.autocast("cpu", dtype=BF16):
        out = m(x)
        assert len(calls) == 1
        out_ref = ref(x)
        assert len(calls) == 1
    assert out.dtype == out_ref.dtype == BF16
    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=1.6e-2)


####################################################################################################
# the config key: get_model switches the LayerNorms only with layernorm_impl: triton


@pytest.mark.parametrize(
    "options, switched",
    [({}, False), ({"layernorm_impl": "torch"}, False), ({"layernorm_impl": "triton"}, True)],
)
def test_get_model_reads_layernorm_impl(monkeypatch, options, switched):
    pytest.importorskip("flash_attn")  # the model imports flash-attn (not in the cpu extra)
    from weathergen.model import model_interface

    class FakeModel:
        def __init__(self, cf, *sizes):
            self.cf = cf

        def create(self):
            return torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.LayerNorm(64))

    monkeypatch.setattr(model_interface, "Model", FakeModel)
    dataset = SimpleNamespace(
        get_sources_size=lambda: 1,
        get_targets_num_channels=lambda: 1,
        get_targets_coords_size=lambda: 1,
    )
    model = model_interface.get_model(OmegaConf.create(options), "student", dataset, {})
    assert type(model[1]) is (lt.TritonLayerNorm if switched else torch.nn.LayerNorm)


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"layernorm_bf16": True}, ("autocast_dtype", "torch")),
        ({"layernorm_impl": "triton"}, ("triton_float32", "triton_float32")),
        (
            {"layernorm_bf16": True, "layernorm_impl": "triton"},
            ("autocast_dtype_triton", "triton_float32"),
        ),
    ],
)
def test_get_model_layernorm_bf16_then_triton(monkeypatch, options, expected):
    """get_model applies layernorm_bf16 before layernorm_impl: triton. Both select exact
    torch.nn.LayerNorm instances: with both keys the norms layernorm_bf16 selects (here the MLP
    pre-norm) run in the autocast dtype on the kernel, the others (here a norm of a Sequential)
    become TritonLayerNorm. The reverse order would leave nothing for layernorm_bf16."""
    pytest.importorskip("flash_attn")  # the model imports flash-attn (not in the cpu extra)
    from weathergen.model import model_interface
    from weathergen.model.layers import MLP

    class FakeModel:
        def __init__(self, cf, *sizes):
            self.cf = cf

        def create(self):
            return torch.nn.ModuleDict(
                {"mlp": MLP(64, 64), "seq": torch.nn.Sequential(torch.nn.LayerNorm(64))}
            )

    def kind(module):
        if type(module) is AutocastDtypeLayerNorm:
            return "autocast_dtype_triton" if module.impl == "triton" else "autocast_dtype"
        if type(module) is lt.TritonLayerNorm:
            return "triton_float32"
        return "torch" if type(module) is torch.nn.LayerNorm else type(module).__name__

    monkeypatch.setattr(model_interface, "Model", FakeModel)
    dataset = SimpleNamespace(
        get_sources_size=lambda: 1,
        get_targets_num_channels=lambda: 1,
        get_targets_coords_size=lambda: 1,
    )
    model = model_interface.get_model(OmegaConf.create(options), "student", dataset, {})
    assert (kind(model["mlp"].layers[0]), kind(model["seq"][0])) == expected
