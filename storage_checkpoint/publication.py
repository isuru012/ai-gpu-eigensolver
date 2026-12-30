"""Final publication selection. Report paths and reasons only."""
import csv, re, subprocess
from pathlib import Path
from storage_checkpoint.review import SECRET

PRIVATE=re.compile(rb'(?i)(?:[A-Z]:[/\\]+(?:Users[/\\]+[^/\\\s\"\x27]+|LOBPCG-Pilot[/\\]+private)|private_seed|(?:^|[,"])prompt_text(?:[,"]|$))')
RAW=re.compile(r"(?i)(?:researcher_audit|interrupted_forensic|feedback_inventory|holdout_eigenpairs|/history/|verified_calls\.csv|attempts\.csv|sources\.csv)")
EVIDENCE=re.compile(r"(?i)(?:registration|recovery|readiness|continuation)\.json$")
with Path("storage_checkpoint/proposed-files.csv").open(encoding="utf-8-sig",newline="") as f:
    proposed=list(csv.DictReader(f))
rows=[]
for row in proposed:
    name=row["file"]
    p=Path(name)
    data=p.read_bytes()
    reason=""
    if p.name=="SHA256SUMS":
        reason="Mixed public/private historical inventory"
    elif len(data)>8*1024**2 or row["proposed_commit"]=="Unassigned":
        reason="oversize or unassigned"
    elif RAW.search(name) and not name.endswith(".py"):
        reason="raw/private or historical evidence"
    elif p.suffix not in {".pdf",".png"} and SECRET.search(data):
        reason="credential-pattern alert"
    elif (p.suffix in {".csv",".json",".md",".txt",".diff"} and PRIVATE.search(data)) or (p.suffix in {".py",".ps1"} and re.search(rb"(?i)[A-Z]:[/\\\\]+Users[/\\\\]+",data)):
        reason="private path or field"
    elif EVIDENCE.search(name) and row["disposition"]=="manual":
        reason="private operational registration"
    elif p.suffix==".png":
        from PIL import Image
        with Image.open(p) as img:
            meta=repr(img.info).encode()
            if PRIVATE.search(meta) or SECRET.search(meta):
                reason="private image metadata"
            img.verify()
    elif p.suffix==".pdf":
        png=p.with_suffix(".png")
        meta=subprocess.check_output(["pdfinfo",str(p)],stderr=subprocess.STDOUT)
        if not png.exists() or PRIVATE.search(meta) or SECRET.search(meta):
            reason="PDF needs additional review"
    elif row["disposition"]=="excluded_or_manual" and p.name!="SHA256SUMS":
        reason="historical operational evidence"
    rows.append((row["proposed_commit"],name,"publish" if not reason else "local",reason,len(data)))
with Path("storage_checkpoint/publication-review.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.writer(f);w.writerow(("group","file","decision","reason","bytes"));w.writerows(rows)


