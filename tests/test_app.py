from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_every_product_view_renders_without_exceptions() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.run(timeout=30)

    product_view = next(item for item in app.radio if item.label == "Product view")
    for view in ("MATCHUP LAB", "PLAYOFF SIM", "MODEL ROOM"):
        product_view.set_value(view).run(timeout=30)
        assert not app.exception
        product_view = next(item for item in app.radio if item.label == "Product view")


def test_reset_to_snapshot_status_clears_widget_override() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.run(timeout=30)

    jayson_status = next(
        item for item in app.selectbox if item.label == "Jayson Tatum status"
    )
    jayson_status.set_value("Out").run(timeout=30)
    assert (
        next(
            item.value for item in app.selectbox if item.label == "Jayson Tatum status"
        )
        == "Out"
    )

    reset = next(
        item for item in app.button if item.label == "RESET TO SNAPSHOT STATUS"
    )
    reset.click().run(timeout=30)

    assert not app.exception
    assert (
        next(
            item.value for item in app.selectbox if item.label == "Jayson Tatum status"
        )
        == "Available"
    )
