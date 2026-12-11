"""Tests for dashboard v2-F-3 station mapping, Link Load/OD validation, and prediction contract IO."""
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
from v2.mapping import direction_mask, load_mapping  # noqa: E402


def _load_build_module():
    spec = importlib.util.spec_from_file_location("build_dashboard", ROOT / "dashboard" / "build_dashboard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_run_meta(*, stage: str = "validation", split: str = "validation",
                        model_id: str = "synthetic_lgbm", seed: int = 42,
                        contract_version: str = CONTRACT_VERSION,
                        fit_cutoff: str = "2026-07-31 23:00") -> dict:
    return {
        "run_id": f"{stage}_demo",
        "stage": stage,
        "model_id": model_id,
        "graph": "physical",
        "seed": seed,
        "horizon": 1,
        "direction": "both",
        "split": split,
        "data_version": "panel_v1",
        "contract_version": contract_version,
        "information_mode": "operational",
        "fit_cutoff": fit_cutoff,
        "git_sha": "a" * 40,
        "config_hash": "b" * 64,
        "runtime_seconds": 1.2,
        "artifact_path": "results/v2/validation/demo/model.bin",
    }


def _synthetic_locked_manifest(model_id: str = "synthetic_lgbm", seed: int = 42) -> dict:
    return {
        "locked": True,
        "git_sha": "a" * 40,
        "panel_sha256": "1" * 64,
        "cohort_sha256": "2" * 64,
        "evaluation_config_sha256": "3" * 64,
        "runs": [{
            "model_id": model_id,
            "seed": seed,
            "artifact_sha256": "4" * 64,
            "config_sha256": "5" * 64,
        }],
        "alert_thresholds": {"tau1": 0.2, "tau2": 0.25},
    }


def _synthetic_v2_predictions(
    panel: pd.DataFrame,
    stations: list[str],
    dmask: np.ndarray,
    *,
    split: str = "validation",
    origin: pd.Timestamp | None = None,
    tz: str | None = None,
) -> pd.DataFrame:
    orig = origin if origin is not None else (
        pd.Timestamp("2026-08-01 07:00") if split == "validation" else pd.Timestamp("2026-09-01 07:00")
    )
    tgt = orig + pd.Timedelta(hours=1)
    p_slice = panel[panel["ts"] == tgt].assign(station=lambda d: d["station"].astype(str)).set_index("station")
    orig_out = orig.tz_localize("Asia/Taipei").tz_convert(tz) if tz else orig
    tgt_out = tgt.tz_localize("Asia/Taipei").tz_convert(tz) if tz else tgt
    rows = []
    for di, direction in enumerate(("entries", "exits")):
        for si, s in enumerate(stations):
            valid = bool(dmask[si, di])
            y_val = float(p_slice.loc[s, direction]) if s in p_slice.index else 100.0
            rows.append({
                "station_id": s,
                "origin_ts": orig_out,
                "target_ts": tgt_out,
                "horizon": 1,
                "direction": direction,
                "y_true": y_val,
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
        cls.mapping = load_mapping(cls.mod.V2_MAPPING_PATH)
        cls.dmask = direction_mask(cls.mapping, cls.stations)

    def test_network_aligns_with_v2_station_mapping(self):
        net, station_meta = self.mod.network(self.stations)
        audit = net["mapping_audit"]
        self.assertEqual(audit["contract_version"], CONTRACT_VERSION)
        self.assertEqual(audit["panel_names"], 122)
        self.assertEqual(audit["physical_nodes"], 118)
        self.assertEqual(audit["network_nodes"], 118)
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
        self.assertEqual(net["phys"][0]["id"], "PHY000")
        self.assertEqual(net["phys"][-1]["id"], "PHY117")

    def test_pack_auto_promotes_to_int32_on_overflow(self):
        small = self.mod.pack(np.array([[0.0, 123.0, np.nan]]), "uint16")
        self.assertEqual(small["dtype"], "uint16")
        big = self.mod.pack(np.array([[0.0, 70000.0, -5.0, np.nan]]), "uint16")
        self.assertEqual(big["dtype"], "int32")
        restored = self.mod.unpack_array(big)
        self.assertEqual(restored[0, 1], 70000.0)
        self.assertEqual(restored[0, 2], -5.0)
        self.assertTrue(np.isnan(restored[0, 3]))

    def test_validate_link_load_and_stats(self):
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
        ts = pd.DatetimeIndex(["2026-09-01 00:00", "2026-09-01 03:00", "2026-09-01 08:00"])
        lobs = np.array([[100.0, 0.0, 1000.0]])
        lpred = np.array([[110.0, 0.0, 1050.0]])
        st = self.mod.compute_link_load_stats(ts, lobs, lpred)
        self.assertAlmostEqual(st["all"]["mae"], 20.0, places=3)
        self.assertAlmostEqual(st["op0623"]["mae"], 50.0, places=3)
        self.assertAlmostEqual(st["svc"]["mae"], 30.0, places=3)

        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(ok_df.assign(u="不存在的站"), valid_phys)
        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(ok_df.assign(link_load_pred=-1.0), valid_phys)
        with self.assertRaises(ContractError):
            self.mod.validate_link_load_nodes(ok_df.assign(link_load_assigned_obs_entries=np.nan), valid_phys)

    def test_load_transfer_load_validation(self):
        net, _ = self.mod.network(self.stations)
        valid_phys = {p["name"] for p in net["phys"]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tr.csv"
            pd.DataFrame([{
                "station": "不存在",
                "am_peak_transfer": 10,
                "pm_peak_transfer": 10,
                "daily_transfer_avg": 100,
                "daily_gate_avg": 200,
                "transfer_to_gate_ratio": 0.5,
            }]).to_csv(p, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_transfer_load(p, valid_phys)

    def test_od_top_flows_enforces_train_cutoff(self):
        net, _ = self.mod.network(self.stations)
        phys_names = [p["name"] for p in net["phys"]]
        with self.assertRaises(ContractError):
            self.mod.od_top_flows(phys_names, ym_max="202608")
        od = self.mod.od_top_flows(phys_names)
        if od is not None:
            self.assertLessEqual(od["ym_max"], "2026-07")
            self.assertEqual(len(od["buckets"]["all"]["out"]), 118)
            self.assertEqual(len(od["buckets"]["am"]["in"]), 118)
            self.assertEqual(len(od["buckets"]["pm"]["out"]), 118)

    def test_load_v2_predictions_contract_and_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pred_path = tdir / "pred_val.parquet"
            run_path = tdir / "run_val.json"
            df = _synthetic_v2_predictions(self.panel, self.stations, self.dmask, split="validation")
            df.to_parquet(pred_path, index=False)
            run_path.write_text(json.dumps(_synthetic_run_meta()), encoding="utf-8")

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
            self.assertIsNone(sc["thr"][idx_bad])
            self.assertIsNotNone(sc["thr"][idx_ok])
            self.assertEqual(pred1_e[idx_ok, 0], 123.0)
            self.assertEqual(q1_e_lo[idx_ok, 0], 90.0)

            # tz-aware UTC timestamps are normalized to Asia/Taipei naive before validation
            tz_path = tdir / "pred_tz.parquet"
            _synthetic_v2_predictions(self.panel, self.stations, self.dmask, split="validation", tz="UTC").to_parquet(tz_path, index=False)
            sc_tz, _ = self.mod.load_v2_predictions(tz_path, run_path, self.panel, self.stations)
            self.assertEqual(sc_tz["start"], "2026-08-01 08:00:00")

            # Missing metadata field rejected
            bad_meta = tdir / "bad_meta.json"
            m_inc = _synthetic_run_meta()
            del m_inc["git_sha"]
            bad_meta.write_text(json.dumps(m_inc), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_meta, self.panel, self.stations)

            # Wrong contract_version rejected
            bad_ver = tdir / "bad_ver.json"
            bad_ver.write_text(json.dumps(_synthetic_run_meta(contract_version="v2-WRONG")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_ver, self.panel, self.stations)

            # fit_cutoff past TRAIN_END rejected
            bad_cut = tdir / "bad_cut.json"
            bad_cut.write_text(json.dumps(_synthetic_run_meta(fit_cutoff="2026-08-15 00:00")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_cut, self.panel, self.stations)

            # run.json split / model_id / seed mismatch rejected on non-test splits
            bad_split_meta = tdir / "bad_split.json"
            bad_split_meta.write_text(json.dumps(_synthetic_run_meta(split="backtest")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_split_meta, self.panel, self.stations)

            bad_model_meta = tdir / "bad_model.json"
            bad_model_meta.write_text(json.dumps(_synthetic_run_meta(model_id="wrong_model")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_model_meta, self.panel, self.stations)

            bad_seed_meta = tdir / "bad_seed.json"
            bad_seed_meta.write_text(json.dumps(_synthetic_run_meta(seed=99)), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(pred_path, bad_seed_meta, self.panel, self.stations)

            # Unparseable timestamp raises ContractError
            bad_ts = tdir / "bad_ts.parquet"
            df_ts = df.copy()
            df_ts["origin_ts"] = df_ts["origin_ts"].astype(str)
            df_ts.loc[0, "origin_ts"] = "not-a-timestamp"
            df_ts.to_parquet(bad_ts, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_ts, run_path, self.panel, self.stations)

            # Non-finite y_pred, non-finite y_true on valid finite panel cell, non-finite/crossed bounds rejected
            bad_yp = tdir / "bad_yp.parquet"
            df_yp = df.copy()
            df_yp.loc[df_yp["station_id"] == "台北車站", "y_pred"] = np.nan
            df_yp.to_parquet(bad_yp, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_yp, run_path, self.panel, self.stations)

            bad_yt_nan = tdir / "bad_yt_nan.parquet"
            df_yn = df.copy()
            df_yn.loc[df_yn["station_id"] == "台北車站", "y_true"] = np.nan
            df_yn.to_parquet(bad_yt_nan, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_yt_nan, run_path, self.panel, self.stations)

            bad_bnd = tdir / "bad_bnd.parquet"
            df_b = df.copy()
            df_b.loc[df_b["station_id"] == "台北車站", "lower"] = 250.0
            df_b.loc[df_b["station_id"] == "台北車站", "upper"] = 100.0
            df_b.to_parquet(bad_bnd, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_bnd, run_path, self.panel, self.stations)

            bad_bnd_nan = tdir / "bad_bnd_nan.parquet"
            df_bn = df.copy()
            df_bn.loc[df_bn["station_id"] == "台北車站", "lower"] = np.inf
            df_bn.to_parquet(bad_bnd_nan, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_bnd_nan, run_path, self.panel, self.stations)

            # Unknown station_id rejected
            bad_st = tdir / "bad_st.parquet"
            df_st = df.copy()
            df_st.loc[0, "station_id"] = "假車站"
            df_st.to_parquet(bad_st, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_st, run_path, self.panel, self.stations)

            # valid_mask=True on an invalid station direction rejected
            bad_mask = tdir / "bad_mask.parquet"
            df_m = df.copy()
            df_m.loc[(df_m["station_id"] == "O景安") & (df_m["direction"] == "entries"), "valid_mask"] = True
            df_m.to_parquet(bad_mask, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_mask, run_path, self.panel, self.stations)

            # y_true mismatch against panel rejected
            bad_y = tdir / "bad_y.parquet"
            df_y = df.copy()
            df_y.loc[df_y["station_id"] == "台北車站", "y_true"] = -999.0
            df_y.to_parquet(bad_y, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_y, run_path, self.panel, self.stations)

            # Mixed information_mode rejected
            bad_info = tdir / "bad_info.parquet"
            df_i = df.copy()
            df_i.loc[0, "information_mode"] = "retrospective"
            df_i.to_parquet(bad_info, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_info, run_path, self.panel, self.stations)

            # September timestamps disguised as split="validation" without locked_manifest rejected
            sneaky_test = tdir / "sneaky_test.parquet"
            _synthetic_v2_predictions(
                self.panel, self.stations, self.dmask, split="validation", origin=pd.Timestamp("2026-09-01 07:00")
            ).to_parquet(sneaky_test, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(sneaky_test, run_path, self.panel, self.stations)

            # Test split checks locked_manifest run registration
            test_path = tdir / "pred_test.parquet"
            test_run = tdir / "run_test.json"
            _synthetic_v2_predictions(self.panel, self.stations, self.dmask, split="test").to_parquet(test_path, index=False)
            test_run.write_text(json.dumps(_synthetic_run_meta(stage="final", split="test")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(test_path, test_run, self.panel, self.stations)

            wrong_manifest = tdir / "manifest_wrong.json"
            wrong_manifest.write_text(json.dumps(_synthetic_locked_manifest(model_id="other_model")), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(test_path, test_run, self.panel, self.stations, locked_manifest=wrong_manifest)

            ok_manifest = tdir / "manifest_ok.json"
            ok_manifest.write_text(json.dumps(_synthetic_locked_manifest()), encoding="utf-8")
            sc_test, _ = self.mod.load_v2_predictions(test_path, test_run, self.panel, self.stations, locked_manifest=ok_manifest)
            self.assertEqual(sc_test["start"], "2026-09-01 08:00:00")

            # Strict integer seed checks (reject bool, float, str)
            for bad_seed in (True, False, 42.0, "42"):
                bs_meta = tdir / "bad_seed_type.json"
                bs_meta.write_text(json.dumps(_synthetic_run_meta(seed=bad_seed)), encoding="utf-8")
                with self.assertRaises(ContractError):
                    self.mod.load_v2_predictions(pred_path, bs_meta, self.panel, self.stations)
            bool_manifest = tdir / "manifest_bool.json"
            bool_manifest.write_text(json.dumps(_synthetic_locked_manifest(seed=True)), encoding="utf-8")
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(test_path, test_run, self.panel, self.stations, locked_manifest=bool_manifest)

            # Reject numeric timestamps, sub-hourly timestamps, non-bool valid_mask, non-numeric y_true, partial bounds
            bad_num_ts = tdir / "bad_num_ts.parquet"
            df_nt = df.copy()
            df_nt["origin_ts"] = 123456789
            df_nt.to_parquet(bad_num_ts, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_num_ts, run_path, self.panel, self.stations)

            bad_subh = tdir / "bad_subh.parquet"
            df_sh = df.copy()
            df_sh["origin_ts"] = df_sh["origin_ts"] + pd.Timedelta(minutes=30)
            df_sh["target_ts"] = df_sh["target_ts"] + pd.Timedelta(minutes=30)
            df_sh.to_parquet(bad_subh, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_subh, run_path, self.panel, self.stations)

            bad_vm = tdir / "bad_vm.parquet"
            df_vm = df.copy()
            df_vm["valid_mask"] = np.where(df_vm["valid_mask"], "true", "false")
            df_vm.to_parquet(bad_vm, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_vm, run_path, self.panel, self.stations)

            bad_yt_str = tdir / "bad_yt_str.parquet"
            df_ys = df.copy()
            df_ys["y_true"] = df_ys["y_true"].astype(str)
            df_ys.loc[0, "y_true"] = "oops"
            df_ys.to_parquet(bad_yt_str, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_yt_str, run_path, self.panel, self.stations)

            bad_partial = tdir / "bad_partial.parquet"
            df.drop(columns=["upper"]).to_parquet(bad_partial, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_partial, run_path, self.panel, self.stations)

            # Reference panel routing: main-study 2026-08 keeps 122-station panel even when hist_panel is passed
            hist = self.mod.load_panel(hist=True)
            sc_with_hist, _ = self.mod.load_v2_predictions(
                pred_path, run_path, self.panel, self.stations, hist_panel=hist
            )
            obs_e = self.mod.unpack_array(sc_with_hist["arrays"]["obs_e"])
            for st_name in ("中原", "板新", "橋和"):
                self.assertTrue(np.isfinite(obs_e[self.stations.index(st_name), 0]), msg=f"{st_name} obs_e is NaN")
            self.assertEqual(sc_with_hist["thr"], sc["thr"])
            np.testing.assert_allclose(
                self.mod.unpack_array(sc_with_hist["arrays"]["ha_e"]),
                self.mod.unpack_array(sc["arrays"]["ha_e"]),
                equal_nan=True,
            )
            bad_zy = tdir / "bad_zy.parquet"
            df_zy = df.copy()
            df_zy.loc[(df_zy["station_id"] == "中原") & (df_zy["direction"] == "entries"), "y_true"] = 99999.0
            df_zy.to_parquet(bad_zy, index=False)
            with self.assertRaises(ContractError):
                self.mod.load_v2_predictions(bad_zy, run_path, self.panel, self.stations, hist_panel=hist)

            # panel_hist and pre-2025-10 route to hist_panel (and require hist_panel)
            self.assertIs(
                self.mod.select_v2_reference_panel("panel_hist", pd.Timestamp("2026-08-01 08:00"), self.panel, hist),
                hist,
            )
            self.assertIs(
                self.mod.select_v2_reference_panel("panel_v1", pd.Timestamp("2025-07-01 08:00"), self.panel, hist),
                hist,
            )
            with self.assertRaises(ContractError):
                self.mod.select_v2_reference_panel("panel_hist", pd.Timestamp("2026-08-01 08:00"), self.panel, None)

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
        self.assertNotIn("<!--", script)
        self.assertIn("nonroutine_hour_precision", script)
        self.assertIn("nonroutine_hour_recall", script)

        # Strict RFC 8259 JSON parse (rejects bare NaN / Infinity)
        data = self.mod.extract_embedded_data(html_path, strict_json=True)
        self.assertEqual(data["meta"]["contract_version"], CONTRACT_VERSION)
        self.assertEqual(len(data["stations"]), 122)
        self.assertEqual(len(data["station_meta"]), 122)
        self.assertEqual(len(data["network"]["phys"]), 118)
        self.assertEqual(data["network"]["mapping_audit"]["network_nodes"], 118)
        self.assertGreaterEqual(len(data["meta"]["runs"]), 6)

        sep = next(sc for sc in data["scenarios"] if sc["id"] == "sep")
        self.assertEqual(sep["link"]["horizons"], [1])
        self.assertIn("op0623", sep["link"]["stats"])
        self.assertIn("svc", sep["link"]["stats"])
        self.assertEqual(len(sep["link"].get("transfers", [])), 17)

        od = data["od_flows"]
        self.assertIsNotNone(od)
        self.assertLessEqual(od["ym_max"], "2026-07")
        self.assertEqual(len(od["buckets"]["all"]["out"]), 118)

        node = shutil.which("node")
        if node:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as fh:
                fh.write(script)
                fh.flush()
                proc = subprocess.run([node, "--check", fh.name], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
