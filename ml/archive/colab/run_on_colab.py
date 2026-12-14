# Paste into ONE Colab cell (Runtime > Change runtime type > T4 GPU). Runs one of the Kaggle
# experiment scripts on Colab's free GPU when the Kaggle GPU queue is stuck.
# One-time setup by the user (never by the assistant): Colab left bar > key icon (Secrets) >
# add KAGGLE_TOKEN = the KGAT_... token, and enable notebook access. Outputs land in /content/out.
JOB = "ml/kaggle_vlm/run.py"  # or "ml/kaggle_ft/run.py"
import os, subprocess, urllib.request
from google.colab import userdata
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
open(os.path.expanduser("~/.kaggle/access_token"), "w").write(userdata.get("KAGGLE_TOKEN"))
subprocess.run("pip -q install -U kaggle six", shell=True, check=True)
os.makedirs("/kaggle/input/modesty-train-data", exist_ok=True)
os.makedirs("/kaggle/working", exist_ok=True)
subprocess.run("kaggle datasets download nitayke/modesty-train-data -p /kaggle/input/modesty-train-data --unzip",
               shell=True, check=True)
# the experiment script is read from the dataset's code copy if present, else pasted below
