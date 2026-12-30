"""Zero-mock tests for scripts/run_spcat_spfit_with_hook.py (`cochem.run-receipt/1`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SCRIPT = REPO_ROOT / "scripts" / "run_spcat_spfit_with_hook.py"


def _load_hook_module():
    spec = importlib.util.spec_from_file_location("run_spcat_spfit_with_hook", HOOK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE_FIT_CONVERGED = """\
H2-OCS rotational fit
LINES REQUESTED=    4 NUMBER OF PARAMETERS=    3 NUMBER OF ITERATIONS=    5
    1:  1  0  1  0  0  0        9412.12340   9412.12300    0.00040    0.00500   0.00100
    2:  2  0  2  1  0  1       18824.20110  18824.20150   -0.00040    0.00500   0.00100
    3:  2  1  2  1  1  1       18611.00500  18611.00460    0.00040    0.00500   0.00100
    4:  2  1  1  1  1  0       19037.41000  19037.41030   -0.00030    0.00500   0.00100
MICROWAVE AVG =   0.00002 MHz, IR AVG =  0.00000
MICROWAVE RMS =   0.00038 MHz, IR RMS =  0.00000
END OF ITERATION  1 OLD, NEW RMS ERROR=   0.12000   0.07600
"""

SAMPLE_CAT = """\
   9412.1230  0.0010 -4.1234 2    0.0000  3  303 1 0 1 0 0 0
  18824.2015  0.0012 -3.5120 2    0.3140  5  303 2 0 2 1 0 1
  18611.0046  0.0015 -3.7201 2    0.5200  5  303 2 1 2 1 1 1
"""

SAMPLE_LIN = """\
  1  0  1  0  0  0               9412.12340    0.00500
  2  0  2  1  0  1              18824.20110    0.00500
  2  1  2  1  1  1              18611.00500    0.00500
  2  1  1  1  1  0              19037.41000    0.00500
"""

SAMPLE_VAR = """\
H2-OCS test var
   3   4   5   0    0.0000E+00    1.0000E+06    1.0000E+00 1.0000000000
a   1  1  0 99  0  1  1  1  1 -1   0
     10000  24510.12345600 1.0000E-02 /A
     20000   4812.50000000 1.0000E-03 /B
     30000   4599.62300000 1.0000E-03 /C
"""


def test_parse_finished_spfit_and_spcat_receipts(tmp_path: Path) -> None:
    mod = _load_hook_module()
    fit_p = tmp_path / "h2_ocs.fit"
    cat_p = tmp_path / "h2_ocs.cat"
    lin_p = tmp_path / "h2_ocs.lin"
    var_p = tmp_path / "h2_ocs.var"
    fit_p.write_text(SAMPLE_FIT_CONVERGED, encoding="utf-8", newline="\n")
    cat_p.write_text(SAMPLE_CAT, encoding="utf-8", newline="\n")
    lin_p.write_text(SAMPLE_LIN, encoding="utf-8", newline="\n")
    var_p.write_text(SAMPLE_VAR, encoding="utf-8", newline="\n")

    receipt_out = tmp_path / "run_receipt.json"
    rec_fit = mod.run_spcat_spfit_with_hook(
        tool="spfit",
        work_dir=tmp_path,
        target_id="h2-ocs",
        run_id="spfit_001",
        slot_id="S01",
        stem="h2_ocs",
        parse_only=True,
        output_receipt=receipt_out,
    )
    assert rec_fit["schema"] == "cochem.run-receipt/1"
    assert rec_fit["status"] == "finished"
    assert rec_fit["rms_residual_mhz"] == 0.00038
    assert rec_fit["weighted_rms_error"] == 0.076
    assert rec_fit["line_count"] == 4
    assert rec_fit["target_id"] == "h2-ocs"
    assert rec_fit["sha256s"]["h2_ocs.fit"] == hashlib.sha256(fit_p.read_bytes()).hexdigest()
    assert rec_fit["sha256s"]["h2_ocs.cat"] == hashlib.sha256(cat_p.read_bytes()).hexdigest()
    assert rec_fit["metrics"]["rotational_constants_mhz"]["A"] == 24510.123456
    raw_bytes = receipt_out.read_bytes()
    assert b"\r" not in raw_bytes
    assert json.loads(raw_bytes.decode("utf-8"))["status"] == "finished"

    rec_cat = mod.run_spcat_spfit_with_hook(
        tool="spcat",
        work_dir=tmp_path,
        target_id="h2-ocs",
        run_id="spcat_001",
        stem="h2_ocs",
        parse_only=True,
    )
    assert rec_cat["status"] == "finished"
    assert rec_cat["line_count"] == 3
    assert rec_cat["metrics"]["freq_min_mhz"] == 9412.123
    assert rec_cat["metrics"]["freq_max_mhz"] == 18824.2015


def test_failed_diverged_nonzero_and_timeout_receipts(tmp_path: Path) -> None:
    mod = _load_hook_module()

    # 1. Diverging SPFIT fit
    div_dir = tmp_path / "diverged"
    div_dir.mkdir()
    (div_dir / "bad.fit").write_text("ITERATION 1 DIVERGING\n", encoding="utf-8", newline="\n")
    rec_div = mod.run_spcat_spfit_with_hook(
        tool="spfit",
        work_dir=div_dir,
        target_id="hcooh-ocs",
        run_id="spfit_div",
        stem="bad",
        parse_only=True,
    )
    assert rec_div["status"] == "failed"
    assert rec_div["failure_code"] == "SPFIT_DIVERGED"

    # 2. Subprocess non-zero exit captured as failed receipt
    nz_dir = tmp_path / "nonzero"
    nz_dir.mkdir()
    rec_nz = mod.run_spcat_spfit_with_hook(
        tool="spcat",
        work_dir=nz_dir,
        target_id="h2-ocs",
        run_id="spcat_err",
        command=[sys.executable, "-c", "import sys; sys.stderr.write('fortran runtime error\\n'); sys.exit(2)"],
    )
    assert rec_nz["status"] == "failed"
    assert rec_nz["exit_code"] == 2
    assert rec_nz["failure_code"] == "SPCAT_SPFIT_NONZERO_EXIT"
    assert "fortran runtime error" in rec_nz["stderr_excerpt"]

    # 3. Subprocess timeout captured as failed receipt
    to_dir = tmp_path / "timeout"
    to_dir.mkdir()
    rec_to = mod.run_spcat_spfit_with_hook(
        tool="spcat",
        work_dir=to_dir,
        target_id="h2-ocs",
        run_id="spcat_to",
        command=[sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_s=0.3,
    )
    assert rec_to["status"] == "failed"
    assert rec_to["timed_out"] is True
    assert rec_to["failure_code"] == "TIMEOUT"


def test_slot_id_validation_accepts_canonical_and_rejects_invalid(tmp_path: Path) -> None:
    mod = _load_hook_module()
    cat_p = tmp_path / "h2_ocs.cat"
    cat_p.write_text(SAMPLE_CAT, encoding="utf-8", newline="\n")

    valid_slots = (
        "S01",
        "S02",
        "S01_H2_OCS",
        "S02_HCOOH_OCS",
        "S01_LaneA",
        "S02_LaneB",
        "TEAM_01",
        "TEAM_42",
        "TEAM_99",
    )
    for slot in valid_slots:
        assert mod.validate_slot_id(slot) == slot
        rec = mod.run_spcat_spfit_with_hook(
            tool="spcat",
            work_dir=tmp_path,
            target_id="h2-ocs",
            run_id=f"spcat_{slot}",
            slot_id=slot,
            stem="h2_ocs",
            parse_only=True,
        )
        assert rec["status"] == "finished"
        assert rec["slot_id"] == slot

    invalid_slots = (
        "",
        "   ",
        " S01",
        "S01 ",
        "S03",
        "S01_INVALID",
        "../S01",
        "S01/../../etc/passwd",
        "TEAM_00",
        "TEAM_100",
        "TEAM_1",
        "student@example.edu",
        "A12345678",
    )
    for bad_slot in invalid_slots:
        raised = False
        try:
            mod.run_spcat_spfit_with_hook(
                tool="spcat",
                work_dir=tmp_path,
                target_id="h2-ocs",
                run_id="spcat_bad",
                slot_id=bad_slot,
                stem="h2_ocs",
                parse_only=True,
            )
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid slot_id {bad_slot!r}"


def test_zero_pii_guard_uses_neutral_privacy_wording(tmp_path: Path) -> None:
    mod = _load_hook_module()
    cat_p = tmp_path / "h2_ocs.cat"
    cat_p.write_text(SAMPLE_CAT, encoding="utf-8", newline="\n")

    err_msg = ""
    try:
        mod.run_spcat_spfit_with_hook(
            tool="spcat",
            work_dir=tmp_path,
            target_id="student@example.edu",
            run_id="spcat_pii",
            slot_id="S01_H2_OCS",
            stem="h2_ocs",
            parse_only=True,
        )
    except ValueError as exc:
        err_msg = str(exc)

    assert "PRIVACY_PII_FORBIDDEN" in err_msg
    assert "FERPA zero-PII guard" in err_msg
    assert "HC-4" not in err_msg
