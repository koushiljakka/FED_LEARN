import numpy as np
import torch

from app import drift
from app.model import Autoencoder, load_autoencoder
from app.scoring import Calibrator, score_from_residuals


def test_checkpoint_formats_load_identically(tmp_path):
    torch.manual_seed(0)
    m = Autoencoder([68, 64, 32, 16, 32, 64, 68])
    x = torch.randn(4, 68)
    ref = m(x)
    torch.save(m.state_dict(), tmp_path / "a.pt")
    torch.save({"state_dict": m.state_dict(), "layers": m.sizes}, tmp_path / "b.pt")
    for name in ("a.pt", "b.pt"):
        loaded = load_autoencoder(tmp_path / name)
        assert loaded.sizes == m.sizes
        assert torch.allclose(loaded(x), ref)


def test_mse_matches_definition():
    res = np.array([[1.0, -1.0], [2.0, 0.0]])
    assert np.allclose(score_from_residuals(res, "mse"), [1.0, 2.0])


def test_log1p_scorer_monotone_in_residual():
    scale = np.ones(3)
    small = score_from_residuals(np.full((1, 3), 0.1), "log1p_norm_residual", scale)
    large = score_from_residuals(np.full((1, 3), 3.0), "log1p_norm_residual", scale)
    assert large[0] > small[0]


def test_calibrator_threshold_hits_target_fpr():
    rng = np.random.default_rng(0)
    benign = rng.exponential(size=100_000)
    cal = Calibrator(benign)
    thr = cal.threshold_at_fpr(0.01)
    assert abs((benign >= thr).mean() - 0.01) < 0.001
    assert cal.percentile(np.array([thr]))[0] >= 0.99


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    feats = ["a", "b"]
    ref = drift.fit_reference(rng.normal(size=(20_000, 2)), feats)
    same = drift.psi(ref, rng.normal(size=(5_000, 2)), feats)
    shifted = drift.psi(ref, rng.normal(loc=[0, 1.5], size=(5_000, 2)), feats)
    assert max(same.values()) < 0.1
    assert shifted["b"] > 0.25 and shifted["a"] < 0.1


def test_numpy_backend_matches_torch():
    from app.model import Classifier
    from app.npnet import NumpyNet, from_torch

    torch.manual_seed(1)
    x = torch.randn(16, 68)
    for m in (Autoencoder([68, 64, 32, 16, 32, 64, 68]), Classifier([68, 64, 32, 1])):
        np_net = from_torch(m)
        with torch.no_grad():
            ref = m(x).numpy()
        assert np.allclose(np_net.forward_np(x.numpy()).reshape(ref.shape), ref, atol=1e-5)


def test_numpy_net_roundtrip(tmp_path):
    from app.npnet import NumpyNet, from_torch

    net = from_torch(Autoencoder([68, 64, 32, 16, 32, 64, 68]))
    net.save(tmp_path / "m.npz")
    back = NumpyNet.load(tmp_path / "m.npz")
    x = np.random.default_rng(0).normal(size=(4, 68)).astype(np.float32)
    assert np.allclose(back.forward_np(x), net.forward_np(x)) and back.acts == net.acts
