"""Build the single authoritative v2 122-name mapping and derived mask."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "v2"

ENTRY_INVALID = {"O景安", "G大坪林", "O頭前庄"}
EXIT_INVALID = {"景安", "大坪林", "頭前庄", "Y板橋", "中和", "十四張", "幸福", "景平",
                "新北產業園區", "中原", "秀朗橋", "板新", "橋和", "新埔民生"}
TWINS = {"板橋": {"BL板橋", "Y板橋"}, "景安": {"景安", "O景安"},
         "大坪林": {"大坪林", "G大坪林"}, "頭前庄": {"頭前庄", "O頭前庄"}}


def build() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    stations = pd.read_csv(ROOT / "data" / "processed" / "stations.csv")
    lines = pd.read_csv(ROOT / "data" / "external" / "station_lines.csv")
    seq = pd.read_csv(ROOT / "data" / "external" / "station_line_seq.csv")
    cluster = pd.read_csv(ROOT / "results" / "cluster_features.csv")
    graph_order = list(dict.fromkeys(seq["station"].astype(str)))
    graph_index = {name: i for i, name in enumerate(graph_order)}
    physical_id = {name: f"PHY{i:03d}" for i, name in enumerate(graph_order)}
    kmeans_units = set(cluster["pstation"].astype(str))

    merged = stations.merge(lines, on="station", how="left", validate="one_to_one")
    rows = []
    for r in merged.itertuples(index=False):
        station, physical = str(r.station), str(r.physical_station)
        twin = TWINS.get(physical)
        if twin:
            mapping_reason = ("41_spatial_features.TWINS + station_lines.csv: "
                              f"{','.join(sorted(twin))} share verified physical station {physical}")
        else:
            mapping_reason = "station_lines.csv identity mapping; present in station_line_seq.csv"
        if station in ENTRY_INVALID:
            entry_reason = "structural missing: entries are recorded under the paired unprefixed TRTC name"
        else:
            entry_reason = "observed direction in OD-derived panel"
        if station in {"景安", "大坪林", "頭前庄"}:
            exit_reason = "structural missing: exits are recorded under the paired prefixed name"
        elif station in EXIT_INVALID:
            exit_reason = "structural missing: Y-line transfer gate has entries only in TRTC OD coding"
        else:
            exit_reason = "observed direction in OD-derived panel"
        if station in kmeans_units:
            ku = station
        elif physical in kmeans_units:
            ku = physical
        else:
            ku = ""
        included = bool(ku)
        k_reason = (f"included as K-means unit {ku}" if included else
                    "excluded from K-means: entry-only Y-line gate; assigned rule-based group in v1")
        rows.append({
            "panel_station": station, "physical_station_id": physical_id[physical],
            "physical_station": physical, "lines": r.lines,
            "entries_valid": station not in ENTRY_INVALID, "exits_valid": station not in EXIT_INVALID,
            "in_network_graph": True, "graph_node_index": graph_index[physical],
            "kmeans_included": included, "kmeans_unit": ku,
            "mapping_reason": mapping_reason,
            "direction_reason": f"entries: {entry_reason}; exits: {exit_reason}",
            "kmeans_reason": k_reason,
            "source_records": "stations.csv; station_lines.csv; station_line_seq.csv; cluster_features.csv; 41_spatial_features.TWINS",
        })
    mapping = pd.DataFrame(rows)
    mask = pd.DataFrame({
        "station": mapping["panel_station"],
        "entries_valid": mapping["entries_valid"], "exits_valid": mapping["exits_valid"],
        "entries_reason": mapping["direction_reason"].str.extract(r"entries: (.*); exits:", expand=False),
        "exits_reason": mapping["direction_reason"].str.extract(r"exits: (.*)$", expand=False),
    })
    # Aggregation is linear; verify both direction totals on the committed station summary.
    physical_summary = (stations.merge(mapping[["panel_station", "physical_station_id"]],
                                       left_on="station", right_on="panel_station", validate="one_to_one")
                               .groupby("physical_station_id")[["mean_entries", "mean_exits"]].sum())
    audit = {
        "panel_names": int(mapping.panel_station.nunique()),
        "physical_nodes": int(mapping.physical_station_id.nunique()),
        "network_nodes": int(mapping.loc[mapping.in_network_graph, "physical_station_id"].nunique()),
        "kmeans_units": int(mapping.loc[mapping.kmeans_included, "kmeans_unit"].nunique()),
        "invalid_entries": int((~mapping.entries_valid).sum()),
        "invalid_exits": int((~mapping.exits_valid).sum()),
        "mean_entries_before": float(stations.mean_entries.sum()),
        "mean_entries_after": float(physical_summary.mean_entries.sum()),
        "mean_exits_before": float(stations.mean_exits.sum()),
        "mean_exits_after": float(physical_summary.mean_exits.sum()),
        "conservation_source": "data/processed/stations.csv; full panel is checked by aggregate_to_physical at runtime",
    }
    assert (audit["panel_names"], audit["physical_nodes"], audit["network_nodes"], audit["kmeans_units"]) == (122, 118, 118, 108)
    assert audit["invalid_entries"] == 3 and audit["invalid_exits"] == 14
    assert abs(audit["mean_entries_before"] - audit["mean_entries_after"]) < 1e-9
    assert abs(audit["mean_exits_before"] - audit["mean_exits_after"]) < 1e-9
    return mapping, mask, audit


def main() -> None:
    mapping, mask, audit = build()
    OUT.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(OUT / "station_mapping.csv", index=False)
    mask.to_csv(OUT / "direction_mask.csv", index=False)
    (OUT / "station_mapping_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
