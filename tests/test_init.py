from importlib.metadata import version

import yalexs_ble_credentials


def test_version_matches_the_distribution() -> None:
    assert yalexs_ble_credentials.__version__ == version("yalexs-ble-credentials")
