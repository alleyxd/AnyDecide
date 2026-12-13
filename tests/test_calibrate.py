import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anydecide import calibrate  # noqa: E402
from anydecide.calibrate import Calibration, fit_choice, fit_yes_no  # noqa: E402


def test_platt_recovers_known_slope_and_offset():
    g = torch.Generator().manual_seed(0)
    margins = torch.randn(4000, generator=g, dtype=torch.float64) * 3
    labels = torch.bernoulli(torch.sigmoid(0.5 * margins - 1.0), generator=g)
    a, b = fit_yes_no(margins.tolist(), labels.int().tolist(), l2=0.0)
    assert a == pytest.approx(0.5, abs=0.05)
    assert b == pytest.approx(-1.0, abs=0.1)


def test_choice_fit_recovers_temperature_and_bias():
    g = torch.Generator().manual_seed(1)
    lp = torch.log_softmax(torch.randn(3000, 3, generator=g, dtype=torch.float64) * 4, -1)
    true_bias = torch.tensor([0.6, -0.2, -0.4], dtype=torch.float64)
    gold = torch.multinomial(torch.softmax(lp / 2.0 + true_bias, -1), 1, generator=g).squeeze(1)
    t, bias = fit_choice(lp.tolist(), gold.tolist(), l2=0.0)
    assert t == pytest.approx(2.0, rel=0.1)
    assert bias == pytest.approx(true_bias.tolist(), abs=0.1)
    assert sum(bias) == pytest.approx(0.0, abs=1e-9)


def test_apply_and_save_round_trip(tmp_path):
    lp = torch.log_softmax(torch.tensor([2.0, 0.5, -1.0]), -1)
    cal = Calibration("choice", temperature=1.7, bias=[0.3, 0.0, -0.3], n=12)
    cal.save(tmp_path / "c.json")
    loaded = Calibration.load(tmp_path / "c.json")
    assert loaded == cal
    assert sum(loaded.apply(lp)) == pytest.approx(1.0)
    assert Calibration("choice").apply(lp) == pytest.approx(lp.exp().tolist())   # identity when untouched

    noul = Calibration("noul", a=2.0, b=-0.5)
    p_yes, p_no = noul.apply(torch.tensor([-0.1, -2.4]))
    assert p_yes == pytest.approx(torch.sigmoid(torch.tensor(2.0 * 2.3 - 0.5)).item())
    assert p_yes + p_no == pytest.approx(1.0)


class FakeDecider:
    """Returns fixed code log-probs per state, standing in for a model forward pass."""

    def __init__(self, rows):
        self.rows = rows

    def code_logprobs(self, states, question):
        return [self.rows[s] for s in states]


def test_fit_with_a_decider():
    rows = {"refund": [-0.1, -2.5], "hello": [-1.5, -0.3], "cancel": [-0.2, -1.8], "thanks": [-2.0, -0.2]}
    q = {"type": "noul", "instructions": "Does the user want money back?"}
    cal = calibrate.fit(FakeDecider(rows), q, [("refund", "Yes"), ("hello", "no"), ("cancel", True), ("thanks", False)],
                        batch=3)
    assert cal.kind == "noul" and cal.n == 4
    assert cal.apply(torch.tensor(rows["refund"]))[0] > 0.5 > cal.apply(torch.tensor(rows["hello"]))[0]

    with pytest.raises(ValueError, match="at least one Yes and one No"):
        calibrate.fit(FakeDecider(rows), q, [("refund", "Yes"), ("cancel", "yes")])

    choice = {"type": "choice", "instructions": "Which team?", "criteria": {"billing": None, "tech": None}}
    cal = calibrate.fit(FakeDecider(rows), choice, [("refund", "billing"), ("hello", "tech"), ("cancel", "billing")])
    assert cal.kind == "choice" and len(cal.bias) == 2
