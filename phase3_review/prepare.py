"""Construct standalone restricted payloads. No launcher or GPU execution here."""
from hashlib import sha256
from pathlib import Path
from phase3_mixed_precision.study import HERE, stage

ROOT=Path(__file__).resolve().parent


def payload(policy,profile=False):
    base=stage("M0")
    if sha256(base).hexdigest()!="a7693c069c11eb7e53aa812e6bece6b0a545376aae86b73ba5b1f19d17bbc6f1":
        raise RuntimeError("Qualification source drift")
    from .policies import POLICIES
    if policy not in POLICIES|{"M0"}:
        raise ValueError("Unknown policy")
    if type(profile)!=bool:
        raise ValueError("Profile flag")
    source=base.rsplit(b"\nlobpcg = bind",1)[0]
    for file in ("policies.py","profile_payload.py"):
        source+=b"\n"+(ROOT/file).read_bytes()
    return source+f"\nlobpcg=adapter(lobpcg,{policy!r},{profile!r})\n".encode()


if __name__=="__main__":
    from .policies import POLICIES
    for m in sorted(POLICIES|{"M0"}):
        for flag in (False, True):
            code=payload(m,flag)
            compile(code,"solver.py","exec")
            print(m,flag,sha256(code).hexdigest())
