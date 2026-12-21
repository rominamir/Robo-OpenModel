"""Stage pinned public evidence and RoboTwin infrastructure. No checkpoint substitution."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/RoboTwin-Platform/RoboTwin.git"
PIN = "13c3c47ff4312dd62484bcd51be034af55c062d1"
SITE_PIN = "3aa4ab13a8c507953173201a2883a11e9d727440"
FILES = {
    "2612.10458v1.pdf": "77bd3b4c0f935772e29d3bf361efaa2e336fe4e5e311cf7d9aef813f93bad47d",
    "2612.29333v1.pdf": "d3e120933b380d232ac232f46a2ecf91ad206ec2280903685fa5f60a21e35834",
    "2611.31715v2.pdf": "8140554a80f0c659e12989ff9a64c8af63af660e58ee0a765b00c2527573dcdf",
    "wisp.html": "a74a9f047242077c08923a850b4246c397d4ac018d0e1bc55669e3d35cf82b3b",
}
BLOCKERS = {
    "patch": ["SO-101 trained SmolVLA checkpoint and processor", "calibrated scenes and split",
              "strategy library and builder/checker protocol"],
    "wisp": ["hand environment, perturbations and observations", "visual policy authoring harness",
             "last-policy evaluation and baseline validation"],
    "targeted": ["original pi0.5 checkpoint and specialized basket checkpoint", "paper task assets and splits",
                 "agent tools and baseline validation"],
}
TASKS = ("beat_block_hammer", "click_bell", "move_can_pot", "turn_switch", "place_mixed_objects_basket")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def url(name):
    if name == "wisp.html":
        return f"https://raw.githubusercontent.com/UM-ARM-Lab/wisp/{SITE_PIN}/index.html"
    return "https://arxiv.org/pdf/" + name.removesuffix(".pdf")


def git(folder, *args):
    return subprocess.check_output(["git", "-C", folder, *args], text=True, timeout=150).strip()


def stage(data, repo):
    data.mkdir(exist_ok=True, parents=True)
    for name, pin in FILES.items():
        path = data / name
        if not path.exists():
            with urlopen(url(name), timeout=60) as response:
                blob = response.read(16 * 1024 * 1024)
            if hashlib.sha256(blob).hexdigest() != pin:
                raise ValueError(f"Review upstream change to {name} before updating the pin")
            with path.open("xb") as f:
                f.write(blob)
        if sha(path) != pin:
            raise ValueError(f"Unexpected local file {path}")
    if not repo.exists():
        repo.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=repo.parent) as folder:
            git(folder, "init", "-q")
            git(folder, "remote", "add", "origin", REPO)
            git(folder, "fetch", "--depth=1", "origin", PIN)
            git(folder, "checkout", "-q", "--detach", PIN)
            Path(folder).rename(repo)


def inspect(data, repo):
    evidence = {name: {"source": url(name), "sha256": sha(data/name) if (data/name).is_file() else None}
                for name in FILES}
    valid = all(evidence[k]["sha256"] == v for k, v in FILES.items())
    clean = ((repo / ".git").is_dir() and git(repo, "rev-parse", "HEAD") == PIN
             and not git(repo, "status", "--porcelain", "--untracked-files=all"))
    paths = [f"envs/{task}.py" for task in TASKS] + ["policy/pi05/deploy_policy.py"]
    files = {p: sha(repo/p) if clean and (repo/p).is_file() else None for p in paths}
    return {"driver_sha256": sha(Path(__file__)), "papers_and_site": evidence,
            "robotwin": {"repository": REPO, "revision_required": PIN, "clean_pinned_checkout": clean,
                         "file_hashes": files},
            "evidence_staged": valid and clean and all(files[p] for p in paths if "mixed_objects" not in p),
            "unverified_paper_dependencies": BLOCKERS, "execution_ready": False, "episodes": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "doctor"))
    args = parser.parse_args()
    data, repo = ROOT/"data/suite-evidence", ROOT/"external/RoboTwin"
    if args.action == "stage":
        stage(data, repo)
    report = inspect(data, repo)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if args.action == "stage" and report["evidence_staged"] else 2)
