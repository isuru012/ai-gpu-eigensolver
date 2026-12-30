"""Produce a review-only Git inclusion list. Never stages files."""
import csv
import re
import subprocess
from pathlib import Path

GROUPS={
 "01 numerical validation and Phase 2": ("NUMERICAL_THRESHOLD","PHASE2_","phase2/","analysis/"),
 "02 FP64/FP32 development and Stage H/I": ("PHASE3_","PRECISION_SWITCHING","SPECTRAL_GAP","STAGE_C_","STAGE_G_","STAGE_H_","STAGE_I_","STAGE_S_","phase3_","stage_c_results/","stage_g_results/","stage_h_results/","stage_i_results/","stage_p_results/","stage_s_results/"),
 "03 Stage J policy discovery and recovery": ("STAGE_J_","precision_policy_search/","stage_j_"),
 "04 Stage K portable runner and audited results": ("STAGE_K_","stage_k/","stage_k_local_analysis/","stage_k_cloud_analysis/"),
 "05 Stage L controlled calibration": ("STAGE_L_","stage_l/"),
 "06 Research storage and checkpoint": ("storage_checkpoint/", "RESEARCH_STORAGE_CHECKPOINT.md","RESEARCH_CHECKPOINT_CONTINUATION.md",".gitignore",".gitattributes"),
 "07 Application plan": ("REAL_WORLD_APPLICATION_PLAN.md",),
 "08 Phase 1 progress and assisted review": ("ai_lobpcg/",),
}
SECRET=re.compile(rb"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp_|github_pat_|sk-(?:proj-|svcacct-)?)\w[\w-]{23,}|\bAKIA[0-9A-Z]{16}\b|\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}|(?:access_token|refresh_token|api_key|password)\s*[\"']?\s*[:=]\s*[\"'][^\s\"'<>$]{12,}[\"'])",re.I)
SAFE={".py",".ps1",".sh",".md",".csv",".json",".sha256",".png",".pdf",".txt"}
PRIVATE=re.compile(r"(?i)(?:^|/)(?:auth|credentials?|events|request|response|transcript|stderr|stdout|worker-rows|session|prompt)(?:[._/-]|$)|researcher_audit")
def main():
    paths=subprocess.check_output(["git","ls-files","--others","--exclude-standard","-z"]).decode().split("\0")
    rows=[]
    paths=[p for p in paths if p!="storage_checkpoint/proposed-files.csv"]
    for name in sorted(set(filter(None,paths))|{".gitignore",".gitattributes"}):
        path=Path(name)
        if not path.is_file(): continue
        group=next((g for g,prefix in GROUPS.items() if name.startswith(prefix)),None)
        if name.startswith("tests/test_"):
            group=("03 Stage J policy discovery and recovery" if any(x in name for x in ("stage_j","precision_stage","precision_policy"))
                   else "02 FP64/FP32 development and Stage H/I" if "phase3" in name else
                   "08 Phase 1 progress and assisted review" if any(x in name for x in ("campaign","candidate")) else None)
        review=group is not None and (path.suffix in SAFE or name in {".gitignore",".gitattributes"})
        status="candidate" if review else "excluded_or_manual"
        reason=""
        if review and (PRIVATE.search(name) or path.stat().st_size>8*1024**2):
            status="manual";reason="sensitive filename or size"
        if review and path.suffix not in {".png",".pdf"} and SECRET.search(path.read_bytes()):
            status="manual";reason="credential-like text; inspect privately"
        if review and any(x in name for x in ("forensic","interruption","recovery","history/","readiness.json","attempts.csv","verified_calls.csv","feedback_inventory.csv","sources.csv")) and status=="candidate":
            status="manual";reason="review private provenance and historical snapshots before publication"
        if review and path.suffix in {".json",".csv",".md"} and status=="candidate" and re.search(rb"(?i)(?:C:[/\\\\]+LOBPCG-Pilot[/\\\\]+private|private_seed|prompt_text|transcript)",path.read_bytes()):
            status="manual";reason="review private paths, seeds or transcript references"
        if path.suffix in {".png",".pdf"} and review and status=="candidate":
            status="manual";reason="visual and metadata review before publication"
        rows.append((group or "Unassigned",name,status,reason,path.stat().st_size))
    w=csv.writer(__import__("sys").stdout,lineterminator="\n")
    w.writerow(("proposed_commit","file","disposition","review_note","bytes"));w.writerows(rows)

if __name__=="__main__": main()


