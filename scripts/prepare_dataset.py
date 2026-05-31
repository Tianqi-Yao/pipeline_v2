"""Dataset preparation script.

Convert raw annotations to COCO format under data/ so all three frameworks
can share the same files. Fill in per-dataset logic as needed.
"""

# ============================================================
# Hyperparameters
# ============================================================
SRC = "data/raw/<dataset>"      # raw dataset directory
DST = "data/<dataset>"          # output COCO-format directory
# ============================================================


def main():
    # TODO: implement per-dataset conversion logic
    raise NotImplementedError(f"Convert {SRC} -> {DST}")


if __name__ == "__main__":
    main()
