"""Tests for dashboard v2-F-3 station mapping, Link Load validation, and prediction contract IO."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_panel  # noqa: E402
from v2.contracts import CONTRACT_VERSION, ContractError  # noqa: E402


def _load_build_module():
    spec = importlib.util.spec_from_file_location("build_dashboard", ROOT / "dashboard" / "build_dashboard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_v2_predictions(stations: list[str], *, split: str = "validation") -> pd.DataFrame:
    origin = pd.Timestamp("2026-08-01 07:00") if split == "validation" else pd.Timestamp("2026-09-01 07:00")
    rows = []
    for direction in ("entries", "exits"):
        for s in stations:
            valid = not (s == "O景安" and direction == "entries")
            rows.append({
                "station_id": s,
                "origin_ts": origin,
                "target_ts": origin + pd.Timedelta(hours=1),
                "horizon": 1,
                "direction": direction,
                "y_true": 100.0,
                "y_pred": 999.0 if not valid else 123.0,
                "lower": 90.0,
                "upper": 160.0,
                "valid_mask": valid,
                "model_id": "synthetic_lgbm",
                "seed": 42,
                "split": split,
                "information_mode": "operational",
                "od_information_mode": "train_only_od",
                "panel_version": "panel_v1",
            })
    return pd.DataFrame(rows)


class DashboardV2ITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_build_module()
        cls.panel = load_panel()
        cls.stations = [str(s) for s in cls.panel["station"].cat.categories]

    def test_network_aligns_with_v2_station_mapping(self):
        net, station_meta = self.mod.network(self.stations)
        audit = net["mapping_audit"]
        self.assertEqual(audit["contract_version"], CONTRACT_VERSION)
        self.assertEqual(audit["panel_names"], 122)
        self.assertEqual(audit["physical_nodes"], 118)
        self.assertEqual(audit["kmeans_units"], 108)
        self.assertEqual(audit["invalid_entries"], 3)
        self.assertEqual(audit["invalid_exits"], 14)
        self.assertEqual(len(net["phys"]), 118)
        self.assertEqual(len(station_meta), 122)

        by_panel = {m["panel_station"]: m for m in station_meta}
        self.assertEqual(by_panel["BL板橋"]["physical_station_id"], "PHY006")
        self.assertEqual(by_panel["Y板橋"]["physical_station_id"], "PHY006")
        self.assertEqual(by_panel["BL板橋"]["physical_station"], "板橋")
        self.assertFalse(by_panel["Y板橋"]["exits_valid"])
        self.assertEqual(by_panel["O景安"]["physical_station_id"], "PHY088")
        self.assertEqual(by_panel["O景安"]["physical_station"], "景安")
        self.assertFalse(by_panel["O景安"]["entries_valid"])
        self.assertTrue(all(p["id"].startswith("PHY") for p in net["phys"]))

    def test_validate_link_load_nodes(self):
        net, _ = self.mod.network(self.stations)
        valid_phys = {p["name"] for p in net["phys"]}
        ok_df = pd.DataFrame({
            "ts": [pd.Timestamp("2026-09-01 08:00")],
            "u": ["板橋"],
            "v": ["新埔"],
            "line": ["BL"],
            "link_load_assigned_obs_entries": [1234.5],
            "link_load_pred": [1200.0],
        })
        self.assertEqual(self.mod.validate_link_load_nodes(ok_df, valid_phys), "link_load_assigned_obs_entries")

        bad_station = ok_df.assign(u="不存在的站")
        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(bad_station, valid_phys)

        bad_neg = ok_df.assign(link_load_pred=-1.0)
        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(bad_neg, valid_phys)

        bad_nan = ok_df.assign(link_load_assigned_obs_entries=np.nan)
        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(bad_nan, valid_phys)

    def test_load_v2_predictions_contract_and_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pred_path = tdir / "pred_val.parquet"
            run_path = tdir / "run_val.json"
            df = _synthetic_v2_predictions(self.stations, split="validation")
            df.to_parquet(pred_path, index=False)
            run_path.write_text(json.dumps({
                "run_id": "val_demo",
                "stage": "validation",
                "contract_version": CONTRACT_VERSION,
                "fit_cutoff": "2026-07-31 23:00",
                "git_sha": "0" * 40,
            }), encoding="utf-8")

            sc, run_rec = self.mod.load_v2_predictions(pred_path, run_path, self.panel, self.stations)
            self.assertTrue(sc["has_pred"])
            self.assertFalse(sc["has_score"])
            self.assertTrue(sc["has_quantile"])
            self.assertEqual(sc["model_label"], "synthetic_lgbm")
            self.assertEqual(run_rec["contract_version"], CONTRACT_VERSION)
            pred1_e = self.mod.unpack_array(sc["arrays"]["pred1_e"])
            q1_e_lo = self.mod.unpack_array(sc["arrays"]["q1_e_lo"])
            idx_bad = self.stations.index("O景安")
            idx_ok = self.stations.index("台北車站")
            self.assertTrue(np.isnan(pred1_e[idx_bad, 0]))
            self.assertTrue(np.isnan(q1_e_lo[idx_bad, 0]))
            self.assertEqual(pred1_e[idx_ok, 0], 123.0)
            self.assertEqual(q1_e_lo[idx_ok, 0], 90.0)

            # Missing required column is rejected
            bad_cols_path = tdir / "pred_bad.parquet"
            df.drop(columns=["valid_mask"]).to_parquet(bad_cols_path, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_cols_path, run_path, self.panel, self.stations)

            # Test split without locked_manifest is rejected
            test_path = tdir / "pred_test.parquet"
            _synthetic_v2_predictions(self.stations, split="test").to_parquet(test_path, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(test_path, run_path, self.panel, self.stations)

            # Final stage without locked_manifest is rejected
            final_run = tdir / "run_final.json"
            final_run.write_text(json.dumps({
                "run_id": "final_demo",
                "stage": "final",
                "contract_version": CONTRACT_VERSION,
            }), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, final_run, self.panel, self.stations)

    def test_built_dashboard_offline_integrity(self):
        html_path = ROOT / "dashboard" / "index.html"
        text = html_path.read_text(encoding="utf-8")
        self.assertNotIn("/*__DATA__*/", text)
        self.assertIsNone(re.search(r"<script[^>]+src=", text, re.I))
        self.assertIsNone(re.search(r"<link[^>]+href=", text, re.I))

        m = re.search(r"<script>(.*)</script>", text, re.S)
        self.assertIsNotNone(m)
        script = m.group(1)
        self.assertNotIn("fetch(", script)
        self.assertNotIn("XMLHttpRequest", script)

        data = self.mod.extract_embedded_data(html_path)
        self.assertEqual(data["meta"]["contract_version"], CONTRACT_VERSION)
        self.assertEqual(len(data["stations"]), 122)
        self.assertEqual(len(data["station_meta"]), 122)
        self.assertEqual(len(data["network"]["phys"]), 118)
        self.assertGreaterEqual(len(data["meta"]["runs"]), 4)

        node = shutil.which("node")
        if node:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as fh:
                fh.write(script)
                fh.flush()
                proc = subprocess.run([node, "--check", fh.name], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
