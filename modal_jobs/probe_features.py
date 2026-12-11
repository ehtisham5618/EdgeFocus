"""Quick sanity check of extracted per-frame features (distribution summary)."""
import modal

app = modal.App("edgefocus-probe")
vol = modal.Volume.from_name("edgefocus-rldd")
image = modal.Image.debian_slim(python_version="3.11").pip_install("pandas", "pyarrow")


@app.function(image=image, volumes={"/data": vol})
def probe(names: list[str]):
    import pandas as pd

    pd.set_option("display.width", 200)
    for n in names:
        d = pd.read_parquet(f"/data/features/{n}.parquet")
        print(n, len(d))
        print(d.describe(percentiles=[.05, .5, .95]).T[["mean", "std", "5%", "50%", "95%"]]
              .round(3).to_string())


@app.local_entrypoint()
def main(names: str = "fold1/01_0,fold1/01_10"):
    probe.remote(names.split(","))
