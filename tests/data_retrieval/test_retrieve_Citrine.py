import os
import unittest
from unittest import mock

try:
    import pkg_resources  # type: ignore[import] # noqa: F401
except ImportError:
    raise unittest.SkipTest("`pkg_resources` removed from this version of `setuptools`.")

from matminer.data_retrieval.retrieve_Citrine import CitrineDataRetrieval

from .conftest import on_ci

citrine_key = os.environ.get("CITRINATION_API_KEY", None)


class CitrineGetDataframeOfflineTest(unittest.TestCase):
    """get_dataframe on canned hits, no API access needed (DataFrame.append is gone in pandas 2)."""

    def test_get_dataframe_builds_rows_without_df_append(self):
        hits = [
            {
                "system": {
                    "uid": f"u{i}",
                    "chemicalFormula": "W",
                    "properties": [{"name": "Band gap", "scalars": [{"value": str(i)}]}],
                }
            }
            for i in range(3)
        ]
        cdr = CitrineDataRetrieval(api_key="dummy")
        with mock.patch.object(CitrineDataRetrieval, "get_data", return_value=hits):
            df = cdr.get_dataframe(criteria={}, properties=["Band gap"], print_properties_options=False)
        self.assertEqual(df.shape[0], 3)
        self.assertIn("Band gap", df.columns)


@unittest.skipIf(on_ci.upper() == "TRUE", "Bad Citrination-GHActions pipeline")
@unittest.skipIf(citrine_key is None, "CITRINATION_API_KEY env variable not set.")
class CitrineDataRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.cdr = CitrineDataRetrieval(citrine_key)

    def test_get_data(self):
        pifs_lst = self.cdr.get_data(formula="W", data_type="EXPERIMENTAL", max_results=10)
        self.assertEqual(len(pifs_lst), 10)
        df = self.cdr.get_dataframe(
            criteria={"formula": "W", "data_type": "EXPERIMENTAL", "max_results": 10},
            print_properties_options=False,
        )
        self.assertEqual(df.shape[0], 10)

    def test_multiple_items_in_list(self):
        df = self.cdr.get_dataframe(
            criteria={"data_set_id": 114192, "max_results": 102},
            print_properties_options=False,
        )
        self.assertEqual(df.shape[0], 102)
        test_cols = {
            "Thermal conductivity_5-conditions",
            "Condition_1",
            "Thermal conductivity_10",
        }
        self.assertTrue(test_cols < set(df.columns))


if __name__ == "__main__":
    unittest.main()
