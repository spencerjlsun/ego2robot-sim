"""Programmatic audit verifying every table row and key metric in Ego2Robot_Paper.tex
against the local tables and the compact per-episode metrics extract.
"""
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
TABLES = PAPER_DIR.parent / 'tables'
CHECKS = PAPER_DIR.parent / 'checks'
if not __debug__:
    raise RuntimeError("Run this check without Python optimization (-O)")
TEX_PATH = PAPER_DIR / "Ego2Robot_Paper.tex"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text())


def parse_table_rows(tex, label):
    pattern = rf"\\label\{{{re.escape(label)}\}}.*?\\begin\{{tabular\*\}}.*?\\midrule(.*?)\\bottomrule"
    m = re.search(pattern, tex, re.S)
    assert m, f"Table {label} not found"
    body = re.sub(r"\\midrule|\\cmidrule[^\n]*", "", m.group(1))
    rows = []
    for raw in body.split(r"\\"):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        cells = [
            re.sub(r"\\textbf\{([^}]*)\}|\\texttt\{([^}]*)\}|\$", lambda g: (g.group(1) or g.group(2) or ""), c).strip()
            for c in line.split("&")
        ]
        rows.append(cells)
    return rows


def clean_num(s):
    s = s.replace(",", "").replace("\\,", "").replace("−", "-").strip()
    return float(s)


def check_tex_text(tex):
    for bad in ["??", "[?]", "TODO", "TBD", "FIXME"]:
        assert bad not in tex, f"Placeholder {bad!r} found in LaTeX"


def main():
    tex = TEX_PATH.read_text()
    check_tex_text(tex)

    # 1. Corpus Table 1
    manifest = read_csv(TABLES / "manifest.csv")
    corpus = dict(task_family_counts=Counter(r["task_family"] for r in manifest),
                  total_episodes=len(manifest),
                  decoded_frames=sum(int(r["frames"]) for r in manifest),
                  duration_s=sum(float(r["duration_s"]) for r in manifest))
    metrics = {r["episode_id"]: r for r in read_csv(CHECKS / "episode_metrics.csv")}
    exp1_rows = read_csv(TABLES / "exp1_full_135.csv")
    fam_order = [
        ("Tabletop rigid", "tabletop_rigid"),
        ("Articulated", "articulated"),
        ("Bimanual", "bimanual"),
        ("Dexterous", "dexterous"),
        ("Mobile nav+manip", "mobile_nav_manip"),
        ("Mobile bimanual", "mobile_bimanual"),
        ("Precision", "precision"),
        ("Internet / wild", "internet_wild"),
    ]
    t1 = parse_table_rows(tex, "tab:corpus")
    assert len(t1) == 9
    assert len(metrics) == len(exp1_rows) == len(manifest) == 135
    assert set(metrics) == {r["episode_id"] for r in exp1_rows} == {r["episode_id"] for r in manifest}
    jitters = defaultdict(list)
    for r in exp1_rows:
        mj = metrics[r["episode_id"]]
        jitters[r["task_family"]].append(float(mj["jitter_px_rms"]))
    by_fam_m = defaultdict(list)
    for r in manifest:
        by_fam_m[r["task_family"]].append(r)

    for (label_name, fam), cells in zip(fam_order, t1[:8]):
        assert cells[0] == label_name, cells
        assert int(clean_num(cells[1])) == corpus["task_family_counts"][fam]
        assert int(clean_num(cells[2])) == sum(int(x["frames"]) for x in by_fam_m[fam])
        assert abs(clean_num(cells[3]) - sum(float(x["duration_s"]) for x in by_fam_m[fam])) < 0.15
        assert abs(clean_num(cells[4]) - statistics.mean(jitters[fam])) < 0.02
        assert abs(clean_num(cells[5]) - max(jitters[fam])) < 0.02

    all_j = [v for vals in jitters.values() for v in vals]
    assert int(clean_num(t1[8][1])) == corpus["total_episodes"] == 135
    assert int(clean_num(t1[8][2])) == corpus["decoded_frames"] == 51589
    assert abs(clean_num(t1[8][3]) - corpus["duration_s"]) < 0.15
    assert abs(clean_num(t1[8][4]) - statistics.mean(all_j)) < 0.02
    assert abs(clean_num(t1[8][5]) - max(all_j)) < 0.02

    # 2. Exp 1 Table 2
    exp1_sum = read_json(TABLES / "exp1_summary.json")
    t2 = parse_table_rows(tex, "tab:scale")
    assert len(t2) == 9
    ep_phys = defaultdict(lambda: [0, 0])
    for r in exp1_rows:
        d = metrics[r["episode_id"]]
        ep_phys[r["task_family"]][0] += int(d["initial_physics"])
        ep_phys[r["task_family"]][1] += int(d["final_physics"])
    for (_, fam), cells in zip(fam_order, t2[:8]):
        bf = exp1_sum["by_task_family"][fam]
        assert int(clean_num(cells[1])) == bf["episodes"]
        assert int(clean_num(cells[2])) == ep_phys[fam][0]
        assert int(clean_num(cells[3])) == ep_phys[fam][1]
        assert int(clean_num(cells[4])) == bf["initial_task_success"]
        assert int(clean_num(cells[5])) == bf["final_task_success"]
        assert int(clean_num(cells[6])) == bf["repair_rounds"]
        assert abs(clean_num(cells[7]) - 100 * bf["mean_background_preservation_ratio"]) < 0.02
    ov = exp1_sum["overall"]
    assert int(clean_num(t2[8][2])) == exp1_sum["physics_predicate_only"]["initial"] == 86
    assert int(clean_num(t2[8][3])) == exp1_sum["physics_predicate_only"]["final"] == 101
    assert int(clean_num(t2[8][4])) == ov["initial_task_success"] == 58
    assert int(clean_num(t2[8][5])) == ov["final_task_success"] == 78
    assert int(clean_num(t2[8][6])) == ov["repair_rounds"] == 128
    assert abs(clean_num(t2[8][7]) - 100 * ov["mean_background_preservation_ratio"]) < 0.02

    # 3. Exp 2 Table 3
    transfers = read_csv(TABLES / "exp2_cross_embodiment.csv")
    assert len(transfers) == 88
    targets = defaultdict(list)
    for r in transfers:
        targets[r["target_embodiment"]].append(r)
    exp2_sum = {}
    for emb, trials in targets.items():
        means = {key: statistics.mean(float(t[key]) for t in trials)
                 for key in ("ik_success_rate", "continuous_contact_rate")}
        means["task_success"] = statistics.mean(t["task_success"] == "True" for t in trials)
        exp2_sum[emb] = dict(n=len(trials), means=means)
    t3 = parse_table_rows(tex, "tab:transfer")
    map_t3 = [
        "panda", "ur5e", "iiwa", "dexterous_allegro",
        "mobile_bimanual", "dual_panda", "mobile_panda",
    ]
    for emb, cells in zip(map_t3, t3):
        g = exp2_sum[emb]
        n = g["n"]
        passed = round(g["means"]["task_success"] * n)
        assert cells[2] == f"{passed}/{n}", cells
        assert abs(clean_num(cells[3]) - 100 * g["means"]["task_success"]) < 0.02
        assert abs(clean_num(cells[4]) - 100 * g["means"]["ik_success_rate"]) < 0.02
        assert abs(clean_num(cells[5]) - 100 * g["means"]["continuous_contact_rate"]) < 0.02

    # 4. Exp 3 Table 4
    c3 = {(r["mechanism"], r["variant"]): r for r in read_csv(TABLES / "exp3_correction.csv")}
    t4 = parse_table_rows(tex, "tab:correction")
    assert len(t4) == 7
    def parts(cell):
        return [clean_num(p) for p in cell.split("/")]
    # Insertion
    for idx, var in enumerate(["direct_1to1", "gaussian_smooth", "astra_corrected"]):
        vals = parts(t4[0][2 + idx])
        assert abs(vals[0] - float(c3["insertion", var]["engaged_depth_mm"])) < 0.02
        assert abs(vals[1] - float(c3["insertion", var]["peak_rim_load_N"])) < 0.15
    # Cap
    for idx, var in enumerate(["closed_reset", "open_reset", "tripod_twist"]):
        vals = parts(t4[1][2 + idx])
        assert abs(vals[0] - float(c3["cap", var]["rotation_deg"])) < 0.15
        assert int(vals[1]) == int(c3["cap", var]["wrist_reset_count"])
        assert abs(vals[2] - float(c3["cap", var]["continuous_contact_pct"])) < 0.15
    # Drawer
    for idx, var in enumerate(["direct_1to1", "gaussian_smooth", "astra_corrected"]):
        vals = parts(t4[2][2 + idx])
        assert abs(vals[0] - 1000 * float(c3["drawer", var]["opening_m"])) < 0.15
        assert abs(vals[1] - float(c3["drawer", var]["peak_off_axis_load_N"])) < 1.5
    # Oven
    for idx, var in enumerate(["direct_1to1", "gaussian_smooth", "astra_corrected"]):
        vals = parts(t4[3][2 + idx])
        assert abs(vals[0] - float(c3["oven_door", var]["opening_deg"])) < 0.15
        assert abs(vals[1] - float(c3["oven_door", var]["peak_off_axis_load_N"])) < 0.15
    # Wipe & Polish
    for row_i, mech in [(4, "board_wipe"), (5, "bore_polish")]:
        for idx, var in enumerate(["direct_1to1", "gaussian_smooth", "astra_corrected"]):
            vals = parts(t4[row_i][2 + idx])
            assert abs(vals[0] - 100 * float(c3[mech, var]["surface_coverage_fraction"])) < 0.15
            assert abs(vals[1] - float(c3[mech, var]["max_normal_tilt_error_deg"])) < 0.15
    # Mobile tray
    for idx, var in enumerate(["direct_1to1", "gaussian_smooth", "astra_corrected"]):
        vals = parts(t4[6][2 + idx])
        assert abs(vals[0] - float(c3["mobile_tray", var]["max_tray_tilt_deg"])) < 0.02
        assert abs(vals[1] - 1000 * float(c3["mobile_tray", var]["min_obstacle_clearance_m"])) < 0.15
        assert abs(vals[2] - 100 * float(c3["mobile_tray", var]["bilateral_support_fraction"])) < 0.15

    # 5. Exp 4 Table 5
    exp4 = read_csv(TABLES / "exp4_agent_ablation.csv")
    t5 = parse_table_rows(tex, "tab:cost")
    assert len(t5) == len(exp4) == 6
    for r, cells in zip(exp4, t5):
        assert int(clean_num(cells[1])) == int(r["escalations"])
        assert abs(clean_num(cells[2]) - 100 * float(r["physics_success_rate"])) < 0.15
        assert abs(clean_num(cells[3]) - 100 * float(r["strict_pass_rate"])) < 0.15
        assert abs(clean_num(cells[4]) - 100 * float(r["cache_hit_rate"])) < 0.15
        assert abs(clean_num(cells[5]) - float(r["mean_total_tokens"]) / 1000.0) < 0.15
        assert abs(clean_num(cells[6]) - float(r["mean_api_wall_s"])) < 0.15
        assert abs(clean_num(cells[7]) - float(r["mean_sim_wall_s"])) < 0.02
        assert abs(clean_num(cells[8]) - float(r["mean_usd_per_episode"])) < 0.002
        assert abs(clean_num(cells[9]) - float(r["usd_per_1k_frames_1x"])) < 0.002
        assert abs(clean_num(cells[10]) - float(r["usd_per_1k_frames_10x"])) < 0.002

    # 6. Exp 5 Table 6 & Master Ledger / Failure checks in prose
    exp5 = dict(robustness=read_csv(TABLES / "exp5_robustness.csv"),
                policy=read_csv(TABLES / "exp5_policy.csv"))
    assert sum(int(r["draws"]) for r in exp5["robustness"]) == 720
    assert sum(int(r["rollouts"]) for r in exp5["policy"]) == 3000
    t6 = parse_table_rows(tex, "tab:stress")
    for i, r in enumerate(exp5["robustness"]):
        assert abs(clean_num(t6[i][1]) - float(r["pass_rate_pct"])) < 0.15
    regimes = [
        "1x Direct-Mapped Human",
        "1x Astra-Corrected",
        "10x Astra Code-World Digital Cousins",
        "25x Astra Code-World Digital Cousins",
    ]
    pol_map = {(r["task_family"], r["regime"]): r for r in exp5["policy"]}
    for i, fam in enumerate(["tabletop_rigid", "articulated", "precision", "dexterous", "mobile_bimanual"]):
        for j, reg in enumerate(regimes):
            assert abs(clean_num(t6[i][4 + j]) - 100 * float(pol_map[fam, reg]["mean_success_rate"])) < 0.15

    # 7. Failure Table 8
    t8 = parse_table_rows(tex, "tab:failure")
    fm = exp1_sum["failure_modes"]
    assert int(clean_num(t8[0][1])) == fm["reprojection_exceeded"] == 22
    assert int(clean_num(t8[1][1])) == fm["orientation"] == 1
    assert int(clean_num(t8[2][1])) == fm["transport_target_miss"] == 10
    assert int(clean_num(t8[3][1])) == fm["obstacle_collision"] == 10
    assert int(clean_num(t8[4][1])) == fm["insufficient_joint_travel"] == 6
    assert int(clean_num(t8[5][1])) == fm["grasp_miss"] == 5
    assert int(clean_num(t8[6][1])) == fm["contact_slip"] == 1
    assert int(clean_num(t8[7][1])) == fm["base_stop"] == 1
    assert int(clean_num(t8[8][1])) == fm["kinematic_reach"] == 1
    assert int(clean_num(t8[9][1])) == sum(fm.values()) == 57

    # 8. Key prose & ledger exact string checks
    ledger = read_csv(TABLES / "costs_v7.csv")
    usage_logged = [r for r in ledger if bool(r["est_cost_usd"])]
    billed = [r for r in ledger if float(r["est_cost_usd"] or 0) > 0]
    assert len(ledger) == 431 and len(usage_logged) == 398 and len(billed) == 388, (
        len(ledger), len(usage_logged), len(billed)
    )
    tot_tok = sum(int(float(r["total_tokens"] or 0)) for r in ledger)
    unc_tok = sum(int(float(r["uncached_input_tokens"] or 0)) for r in ledger)
    cac_tok = sum(int(float(r["cached_input_tokens"] or 0)) for r in ledger)
    out_tok = sum(int(float(r["output_tokens"] or 0)) for r in ledger)
    tot_usd = sum(float(r["est_cost_usd"] or 0) for r in ledger)
    logged_s = sum(float(r["elapsed_s"] or 0) for r in usage_logged)
    billed_s = sum(float(r["elapsed_s"] or 0) for r in billed)
    assert tot_tok == 12176471
    assert unc_tok == 3619513
    assert cac_tok == 927131
    assert out_tok == 7629827
    assert abs(tot_usd - 334.5200) < 1e-3
    assert abs(logged_s - 120727.07) < 0.05
    assert abs(billed_s - 117400.52) < 0.05

    for literal in [
        "12,176,471 tokens",
        "3,619,513 uncached input",
        "927,131 cached input",
        "7,629,827 output",
        "\\$334.5200",
        "120,727.07\\,s",
        "10,893,382 tokens",
        "\\$312.3548",
        "\\$2.3137/episode",
        "42.96\\%",
        "57.78\\%",
        "+14.81",
        "63.70\\%",
        "74.81\\%",
        "56.90\\%",
        "346.7^\\circ",
    ]:
        assert literal in tex, f"Missing audited literal in prose: {literal}"

    print("PASS: All 7 tables, 57 failed episodes, 431-call ledger, and prose numbers verified cleanly.")


if __name__ == "__main__":
    main()
