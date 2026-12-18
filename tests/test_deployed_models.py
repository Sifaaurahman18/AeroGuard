"""Checks on the committed deployable bundles. Skipped when they have not been built."""

from pathlib import Path

import pandas as pd
import pytest

from aeroguard.config import DEPLOYED_MODELS_DIR, ROOT, SAMPLES_DIR
from aeroguard.inference import AeroGuardService

pytestmark = pytest.mark.skipif(
    not (DEPLOYED_MODELS_DIR / "single_condition" / "model.json").is_file(),
    reason="deployable bundles not built",
)


@pytest.fixture(scope="module")
def service() -> AeroGuardService:
    return AeroGuardService.from_directory(DEPLOYED_MODELS_DIR)


def test_bundles_describe_themselves(service: AeroGuardService) -> None:
    for regime, metadata in service.metadata().items():
        assert metadata["regime"] == regime
        assert metadata["interval_nominal_coverage"] == 0.9
        assert "simulated" in metadata["disclaimer"]


def test_mixed_sample_is_routed_and_bounded(service: AeroGuardService) -> None:
    frame = pd.read_csv(SAMPLES_DIR / "sample_mixed.csv")
    out = service.predict(frame).set_index("unit_id")
    assert (out.loc[1:5, "regime"] == "single_condition").all()
    assert (out.loc[6:8, "regime"] == "multi_condition").all()
    assert ((out["lower"] <= out["predicted_rul"]) & (out["predicted_rul"] <= out["upper"])).all()
    assert (out["lower"] >= 0).all()


def test_load_uses_packaged_models() -> None:
    import aeroguard

    assert set(aeroguard.load().predictors) == {"single_condition", "multi_condition"}


def test_dashboard_with_real_models(monkeypatch) -> None:
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    monkeypatch.setenv("AEROGUARD_MODELS_DIR", str(Path(DEPLOYED_MODELS_DIR)))
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not app.exception
    assert app.metric[0].value == "8"
