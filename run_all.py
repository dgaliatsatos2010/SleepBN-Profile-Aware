"""Re-execute archived analytical scripts using an independently supplied input."""
from pathlib import Path
import argparse, hashlib, shutil, subprocess, sys
P = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
args = parser.parse_args()
data = args.data.resolve()
if hashlib.sha256(data.read_bytes()).hexdigest() != "13401b6398fdfca03fd7be46026eb7b5bcd85b7d8fea1c1404dde7a8aaeb3109":
    raise SystemExit("Input SHA256 differs from the original categorical file. Stop.")
def run(folder, script):
    subprocess.run([sys.executable, str(P/folder/script)], cwd=P/folder, check=True)
for folder in ("single_outcome", "joint_outcome", "stability_and_inference"):
    dst = P/folder/"Sleep_data_discretization1.csv"
    if data != dst: shutil.copyfile(data, dst)
run("single_outcome", "run.py")
shutil.copyfile(P/"single_outcome/predictions.csv", P/"joint_outcome/predictions.csv")
run("joint_outcome", "run_extension.py")
shutil.copyfile(P/"joint_outcome/joint_predictions.csv", P/"stability_and_inference/joint_predictions.csv")
run("stability_and_inference", "audit.py")
run("stability_and_inference", "build_network_figures.py")
subprocess.run([sys.executable, str(P/"verify_outputs.py")], check=True)
