import hashlib
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from matminer.datasets.utils import (
    _fetch_external_dataset,
    _get_data_home,
    _get_file_sha256_hash,
    _load_dataset_dict,
    _read_dataframe_from_file,
    _validate_dataset,
)

from .conftest import DatasetTest


class UtilsTest(DatasetTest):
    def test_load_dataset_dict(self):
        dataset_dict = _load_dataset_dict()
        # Check to make sure all datasets are present and have string type keys
        self.assertEqual(set(dataset_dict.keys()), set(self.dataset_names))
        # Check the validity of each set of values in each dataset
        for value in dataset_dict.values():
            # Check to make sure each dataset has all attributes
            # and string type keys
            self.assertEqual(set(value.keys()), set(self.dataset_attributes))
            # Make sure string attributes have string values
            for item in ["file_type", "url", "hash", "reference", "description"]:
                self.assertIsInstance(value[item], str)
            # Make sure int attributes have int values
            self.assertIsInstance(value["num_entries"], int)
            # Make sure refs are in a list and are strings
            self.assertIsInstance(value["bibtex_refs"], list)
            for ref in value["bibtex_refs"]:
                self.assertIsInstance(ref, str)
            # Make sure columns is a dict and it has string valued entries
            self.assertIsInstance(value["columns"], dict)
            for column_name, column_description in value["columns"].items():
                self.assertIsInstance(column_name, str)
                self.assertIsInstance(column_description, str)

    def test_get_data_home(self):
        home = _get_data_home()
        self.assertEqual(home, self.dataset_dir)
        specified_home = _get_data_home("/some/specified/path")
        self.assertEqual(specified_home, "/some/specified/path")

    def test_validate_dataset(self):
        if os.path.exists(self._path):
            os.remove(self._path)

        with self.assertRaises(IOError):
            _validate_dataset(self._path, self._url, self._hash, download_if_missing=False)

        # Check to make sure the IOError takes precedence over the ValueError
        with self.assertRaises(IOError):
            _validate_dataset(self._path, url=None, file_hash=self._hash, download_if_missing=False)

        with self.assertRaises(ValueError):
            _validate_dataset(self._path, url=None, file_hash=self._hash, download_if_missing=True)

        with self.assertRaises(UserWarning):
            _validate_dataset(
                self._path, self._url, file_hash="!@#$%^&*", download_if_missing=True, n_retries_allowed=0
            )
        if os.path.exists(self._path):
            os.remove(self._path)

        with self.assertRaises(ValueError):
            _validate_dataset(
                self._path, self._url, file_hash=self._hash, download_if_missing=True, n_retries_allowed=-1
            )

        _validate_dataset(self._path, self._url, self._hash, download_if_missing=True)
        self.assertTrue(os.path.exists(self._path))
        os.remove(self._path)

        _validate_dataset(self._path, self._url, file_hash=None, download_if_missing=True)
        self.assertTrue(os.path.exists(self._path))
        os.remove(self._path)

    def test_validate_dataset_removes_corrupt_file(self):
        # Regression test for #840: a corrupt download must not be left on disk
        if os.path.exists(self._path):
            os.remove(self._path)

        def fake_fetch(url, file_path):
            with open(file_path, "w") as f:
                f.write("corrupt")

        with patch("matminer.datasets.utils._fetch_external_dataset", side_effect=fake_fetch):
            with self.assertRaises(UserWarning):
                _validate_dataset(self._path, self._url, file_hash=self._hash, n_retries_allowed=0)
        self.assertFalse(os.path.exists(self._path))

    def test_validate_dataset_retries_after_hash_mismatch(self):
        if os.path.exists(self._path):
            os.remove(self._path)

        contents = iter(["corrupt", "good"])

        def fake_fetch(url, file_path):
            with open(file_path, "w") as f:
                f.write(next(contents))

        good_hash = hashlib.sha256(b"good").hexdigest()
        with patch("matminer.datasets.utils._fetch_external_dataset", side_effect=fake_fetch), patch(
            "matminer.datasets.utils.time.sleep"
        ):
            _validate_dataset(self._path, self._url, file_hash=good_hash, n_retries_allowed=1)
        self.assertEqual(_get_file_sha256_hash(self._path), good_hash)
        os.remove(self._path)

    def test_fetch_external_dataset(self):
        if os.path.exists(self._path):
            os.remove(self._path)

        _fetch_external_dataset(self._url, self._path)
        self.assertTrue(os.path.exists(self._path))
        os.remove(self._path)

    def test_get_file_sha256_hash(self):
        from pathlib import Path

        if not os.path.exists(self._path):
            _fetch_external_dataset(self._url, self._path)
        print(list(Path(self._path).parent.glob("*")))
        self.assertTrue(_get_file_sha256_hash(self._path) == self._hash)
        os.remove(self._path)

    def test_read_dataframe_from_file(self):
        if not os.path.exists(self._path):
            _fetch_external_dataset(self._url, self._path)

        self.assertTrue(isinstance(_read_dataframe_from_file(self._path), pd.DataFrame))

        with self.assertRaises(ValueError):
            _read_dataframe_from_file("nonexistent.txt")

    @staticmethod
    def _mock_stream_response(headers=None):
        class _Resp(Mock):
            @property
            def content(self):
                raise AssertionError("r.content must not be accessed when streaming")

        resp = _Resp(headers=headers or {"Content-Length": "10"})
        resp.__enter__ = Mock(return_value=resp)
        resp.__exit__ = Mock(return_value=False)
        return resp

    def test_fetch_external_dataset_streams_with_timeout(self):
        fake_resp = self._mock_stream_response()
        fake_resp.iter_content.return_value = iter([b"hello", b"world"])
        with patch("matminer.datasets.utils.requests.get", return_value=fake_resp) as mock_get:
            _fetch_external_dataset(self._url, self._path)
        self.assertEqual(mock_get.call_args.kwargs, {"stream": True, "timeout": (10, 60)})
        fake_resp.raise_for_status.assert_called_once()
        self.assertEqual(Path(self._path).read_bytes(), b"helloworld")
        self.assertEqual(os.listdir(self._tempdir.name), [os.path.basename(self._path)])

    def test_fetch_external_dataset_cleanup_on_errors(self):
        def broken_stream(chunk_size=2048):
            yield b"partial"
            raise requests.exceptions.ChunkedEncodingError("dropped")

        fake_resp = self._mock_stream_response()
        fake_resp.raise_for_status.side_effect = requests.HTTPError("404")
        with patch("matminer.datasets.utils.requests.get", return_value=fake_resp):
            with self.assertRaises(requests.HTTPError):
                _fetch_external_dataset(self._url, self._path)
            fake_resp.raise_for_status.side_effect = None
            fake_resp.iter_content.side_effect = broken_stream
            with self.assertRaises(requests.exceptions.ChunkedEncodingError):
                _fetch_external_dataset(self._url, self._path)
        self.assertEqual(os.listdir(self._tempdir.name), [])

    def test_validate_dataset_recovers_after_interrupted_download(self):
        good_hash = hashlib.sha256(b"good").hexdigest()

        def failing_fetch(_url, file_path):
            Path(file_path).write_bytes(b"partial")
            raise requests.exceptions.ReadTimeout("timed out")

        with patch("matminer.datasets.utils._fetch_external_dataset", side_effect=failing_fetch):
            with self.assertRaises(requests.exceptions.ReadTimeout):
                _validate_dataset(self._path, self._url, file_hash=good_hash, n_retries_allowed=0)
        self.assertEqual(os.listdir(self._tempdir.name), [])

        with patch(
            "matminer.datasets.utils._fetch_external_dataset", side_effect=lambda _u, p: Path(p).write_bytes(b"good")
        ):
            _validate_dataset(self._path, self._url, file_hash=good_hash, n_retries_allowed=0)
        self.assertEqual(_get_file_sha256_hash(self._path), good_hash)


if __name__ == "__main__":
    unittest.main()
